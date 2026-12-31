#!/usr/bin/env python3
"""Stage 1 (prepare): verify Kaggle raw JSON sha256, deduplicate spaCy sentence extraction, emit LPT matrix.

Canonical ls-intl-pipeline staging layout:
  - Reads  staging/{job_id}/kaggle_raw/
  - Writes staging/{job_id}/word_book_sentences/{book_id}_word_book_sentences.json
  - Writes staging/{job_id}/job_plan.json (including audio attribution metadata per book-version)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from worker.common import (
    AUDIO_ATTR_KEYS,
    discover_book_dirs,
    normalize_book_audio_version,
    parse_audio_version_num,
    read_book_meta,
    safe_extract_zip,
    sha256_file,
    write_compact_json,
)
from worker.extract_sentences import load_and_filter_book_sentences, load_spacy_nlp, load_vocab, run_extract_for_book
from worker.package_book import validate_and_collect_book
from worker.r2_io import (
    JSON_CONTENT_TYPE,
    create_r2_client,
    get_private_bucket,
    r2_download_prefix,
    r2_get_file,
    r2_list_objects,
    r2_put_file,
    r2_put_json,
    r2_upload_directory,
)


def _is_text_only_book(meta: dict[str, Any], manifest_entry: dict[str, Any] | None = None) -> bool:
    m_mode = str(meta.get("audio_mode") or "").strip().lower()
    mi_mode = str((manifest_entry or {}).get("audio_mode") or "").strip().lower()
    raw_av = str(meta.get("audio_version") or "").strip().lower()
    return m_mode == "text_only" or mi_mode == "text_only" or (meta.get("has_audio") is False and not raw_av)


def _estimate_book_duration_sec(book_dir: Path, manifest_entry: dict[str, Any] | None) -> int:
    if manifest_entry and isinstance(manifest_entry.get("estimated_duration_sec"), (int, float)):
        val = int(manifest_entry["estimated_duration_sec"])
        if val > 0:
            return val
    total_ms = 0
    for sub in ("chapters", "extras"):
        d = book_dir / sub
        if not d.is_dir():
            continue
        for jp in d.glob("*.json"):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                segs = data.get("trim_segments") or []
                if segs:
                    total_ms += sum(max(0, int(s.get("end_ms", 0)) - int(s.get("start_ms", 0))) for s in segs)
                else:
                    total_ms += max(0, int(data.get("trim_end_ms", 0)) - int(data.get("trim_start_ms", 0)))
            except Exception:
                continue
    return max(60, total_ms // 1000)


def _extract_audio_meta(book_meta: dict[str, Any], manifest_entry: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in AUDIO_ATTR_KEYS:
        val = (manifest_entry or {}).get(k)
        if val is None or (isinstance(val, str) and not val.strip()):
            val = book_meta.get(k)
        if isinstance(val, str) and val.strip():
            out[k] = val.strip()
    return out


def _write_gh_output(key: str, value: str) -> None:
    out_path = os.getenv("GITHUB_OUTPUT", "").strip()
    if out_path:
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def _parse_book_filter(raw: str) -> set[str]:
    return {x.strip().lower() for x in raw.split(",") if x.strip()}


def main() -> int:
    job_id = os.environ["JOB_ID"].strip()
    if not job_id:
        raise ValueError("JOB_ID is required")
    book_filter = _parse_book_filter(os.getenv("BOOK_FILTER", ""))
    max_per_word = int(os.getenv("MAX_PER_WORD", "2") or "2")
    spacy_model = os.getenv("SPACY_MODEL", "en_core_web_sm").strip() or "en_core_web_sm"

    client = create_r2_client(max_pool_connections=16)
    priv_bucket = get_private_bucket()

    with tempfile.TemporaryDirectory(prefix=f"gha_prep_{job_id}_") as td_s:
        td = Path(td_s)
        raw_dir = td / "raw"
        extract_dir = td / "extracted"
        sent_dir = td / "word_book_sentences"
        sent_dir.mkdir(parents=True, exist_ok=True)

        source_used = f"staging/{job_id}/kaggle_raw/"
        files = r2_download_prefix(client, priv_bucket, source_used, raw_dir, workers=8)
        if not files:
            raise RuntimeError(f"No Kaggle raw bundle found in {source_used}")

        print(f"[INFO] Downloaded {len(files)} file(s) from {source_used}")

        manifest_path = raw_dir / "manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError("Missing manifest.json in Kaggle raw bundle")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        expected_files: dict[str, Any] = manifest.get("files") or {}
        for rel_name, meta in expected_files.items():
            lp = raw_dir / Path(*rel_name.split("/"))
            if not lp.is_file():
                raise RuntimeError(f"Manifest file missing: {rel_name}")
            exp_sha = str(meta.get("sha256") or "").strip().lower()
            if exp_sha:
                actual_sha = sha256_file(lp)
                if actual_sha != exp_sha:
                    raise RuntimeError(f"SHA256 mismatch for {rel_name}: expected={exp_sha[:12]} actual={actual_sha[:12]}")
        print(f"[OK] SHA256 verification passed for {len(expected_files)} bundle file(s).")

        zips = sorted(raw_dir.glob("*.zip"))
        if not zips:
            raise RuntimeError("No .zip bundle found in Kaggle raw directory")
        for zp in zips:
            safe_extract_zip(zp, extract_dir / zp.stem)

        book_dirs = discover_book_dirs(extract_dir)
        if not book_dirs:
            raise RuntimeError("No book directories containing book.json found in bundle")

        def _sort_key(bd: Path) -> tuple[str, int, str]:
            m = read_book_meta(bd)
            bid = str(m.get("book_id") or "").strip()
            if _is_text_only_book(m):
                return (bid, 0, bd.name.lower())
            av = normalize_book_audio_version(m.get("audio_version"))
            return (bid, parse_audio_version_num(av), bd.name.lower())

        book_dirs.sort(key=_sort_key)

        m_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        for it in (manifest.get("items") or []):
            bid = str(it.get("book_id") or "").strip()
            if str(it.get("audio_mode") or "").strip().lower() == "text_only":
                m_lookup[(bid, "")] = it
            else:
                av = normalize_book_audio_version(it.get("audio_version"))
                m_lookup[(bid, av)] = it

        selected_dirs: list[Path] = []
        for bd in book_dirs:
            m = read_book_meta(bd)
            bid = str(m.get("book_id") or "").strip()
            is_to = _is_text_only_book(m, m_lookup.get((bid, "")))
            if is_to:
                book_key = f"{bid}__text_only"
            else:
                av = normalize_book_audio_version(m.get("audio_version"))
                book_key = f"{bid}__{av}"
            if book_filter and bid.lower() not in book_filter and book_key.lower() not in book_filter:
                continue
            selected_dirs.append(bd)

        if not selected_dirs:
            print(f"[WARN] No books matched filter={sorted(book_filter)}")
            _write_gh_output("has_items", "false")
            _write_gh_output("has_plan_items", "false")
            _write_gh_output("matrix", json.dumps({"include": []}))
            _write_gh_output("source_prefix", source_used)
            return 0

        # 先收集全部选中书目元信息与 overwrite_audio，并在派发 process-audio 前完成结构强校验
        all_candidates: list[dict[str, Any]] = []
        valid_candidates: list[dict[str, Any]] = []
        audio_meta_by_key: dict[str, dict[str, Any]] = {}
        for bd in selected_dirs:
            m = read_book_meta(bd)
            bid = str(m.get("book_id") or "").strip()
            is_to = _is_text_only_book(m, m_lookup.get((bid, "")))
            if is_to:
                av = ""
                book_key = f"{bid}__text_only"
                mi = m_lookup.get((bid, ""))
                est_sec = 0
                overwrite_audio = False
                entry = {
                    "book_id": bid,
                    "audio_version": "",
                    "audio_mode": "text_only",
                    "has_audio": False,
                    "book_key": book_key,
                    "dir_name": bd.name,
                    "estimated_duration_sec": 0,
                    "overwrite_audio": False,
                }
            else:
                av = normalize_book_audio_version(m.get("audio_version"))
                book_key = f"{bid}__{av}"
                mi = m_lookup.get((bid, av))
                est_sec = _estimate_book_duration_sec(bd, mi)
                overwrite_audio = bool((mi or {}).get("overwrite_audio", False)) or (os.getenv("FORCE_OVERWRITE", "").lower() == "true")
                reused_existing_text = bool(m.get("reused_existing_text") or (mi or {}).get("reused_existing_text"))
                audio_meta_by_key[book_key] = _extract_audio_meta(m, mi)
                entry = {
                    "book_id": bid,
                    "audio_version": av,
                    "audio_mode": str(m.get("audio_mode") or "book"),
                    "has_audio": True,
                    "book_key": book_key,
                    "dir_name": bd.name,
                    "estimated_duration_sec": est_sec,
                    "overwrite_audio": overwrite_audio,
                    "reused_existing_text": reused_existing_text,
                }
            all_candidates.append(entry)
            try:
                validate_and_collect_book(book_dir=bd, sentences_json=None)
            except Exception as val_exc:
                err_msg = f"preflight_validation_failed: {val_exc}"
                print(f"[FAIL] Pre-flight validation rejected {book_key}: {val_exc}")
                r2_put_json(
                    client,
                    priv_bucket,
                    f"staging/{job_id}/results/{book_key}/book_result.json",
                    {
                        "book_id": bid,
                        "audio_version": av,
                        "audio_mode": entry["audio_mode"],
                        "has_audio": entry["has_audio"],
                        "book_key": book_key,
                        "dir_name": bd.name,
                        "title": str(m.get("title") or bid),
                        "status": "failed",
                        "overwrite_audio": overwrite_audio,
                        "error": err_msg,
                        "total_sec": 0.0,
                    },
                )
                continue

            if is_to:
                # 纯文本书无需加载 vocab.json / spaCy，也无需派发 process-audio；直接写入 staging results 交由 aggregate 归档与裁封面
                r2_upload_directory(
                    client,
                    priv_bucket,
                    bd,
                    f"staging/{job_id}/results/{book_key}/book_json",
                    workers=8,
                )
                r2_put_json(
                    client,
                    priv_bucket,
                    f"staging/{job_id}/results/{book_key}/book_result.json",
                    {
                        "book_id": bid,
                        "audio_version": "",
                        "audio_mode": "text_only",
                        "has_audio": False,
                        "book_key": book_key,
                        "dir_name": bd.name,
                        "title": str(m.get("title") or bid),
                        "status": "ok",
                        "overwrite_audio": False,
                        "chapters_expected": len(m.get("chapters") or []),
                        "total_chapters": int(m.get("total_chapters") or len(m.get("chapters") or [])),
                        "total_sentences": int(m.get("total_sentences") or 0),
                        "total_words": int(m.get("total_words") or 0),
                        "total_duration_ms": 0,
                        "total_sec": 0.0,
                    },
                )
                print(f"[OK] Pre-flight passed for plain-text book {book_key} ({bd.name}); bypassing process-audio matrix.")
                continue

            valid_candidates.append({**entry, "bd": bd, "meta": m})

        rebuilding_v1_bids = {
            it["book_id"]
            for it in all_candidates
            if it["audio_version"] == "v1" and it["overwrite_audio"] and not it.get("reused_existing_text")
        }
        failed_v1_rebuild_bids = rebuilding_v1_bids - {
            it["book_id"]
            for it in valid_candidates
            if it["audio_version"] == "v1"
        }

        by_bid: dict[str, list[dict[str, Any]]] = {}
        for it in valid_candidates:
            by_bid.setdefault(it["book_id"], []).append(it)

        matrix_entries: list[dict[str, Any]] = []
        if by_bid:
            vocab_local = td / "vocab.json"
            vocab_objs = r2_list_objects(client, priv_bucket, "config/vocab.json")
            if "config/vocab.json" not in vocab_objs:
                raise RuntimeError("Missing config/vocab.json in private R2 bucket. Run local sync_vocab.py first.")
            r2_get_file(client, priv_bucket, "config/vocab.json", vocab_local)
            vocab_map = load_vocab(db_url=None, vocab_cache_path=vocab_local)
            nlp = load_spacy_nlp(spacy_model)

            for bid in sorted(by_bid.keys()):
                ver_items = sorted(by_bid[bid], key=lambda x: parse_audio_version_num(x["audio_version"]))
                if bid in failed_v1_rebuild_bids:
                    err_msg = "v1_preflight_failed_skipping_secondary_versions"
                    print(f"[FAIL] {bid}: {err_msg}")
                    for sec_it in ver_items:
                        r2_put_json(
                            client,
                            priv_bucket,
                            f"staging/{job_id}/results/{sec_it['book_key']}/book_result.json",
                            {
                                "book_id": bid,
                                "audio_version": sec_it["audio_version"],
                                "book_key": sec_it["book_key"],
                                "dir_name": sec_it["dir_name"],
                                "title": str(sec_it["meta"].get("title") or bid),
                                "status": "failed",
                                "overwrite_audio": sec_it["overwrite_audio"],
                                "error": err_msg,
                                "total_sec": 0.0,
                            },
                        )
                    continue
                primary = ver_items[0]
                primary_bd: Path = primary["bd"]
                out_json = sent_dir / f"{bid}_word_book_sentences.json"
                canonical_wbs_key = f"books/{bid}/text/word_book_sentences.json"
                existing_wbs = r2_list_objects(client, priv_bucket, canonical_wbs_key) if bid not in rebuilding_v1_bids else {}

                if bid not in rebuilding_v1_bids and canonical_wbs_key in existing_wbs:
                    # 非 v1 重建场景复用已入库权威例句表，确保新增 v2/v3 音频切片与主库 sentence_id 100% 一致
                    r2_get_file(client, priv_bucket, canonical_wbs_key, out_json)
                    r2_put_file(
                        client,
                        priv_bucket,
                        f"staging/{job_id}/word_book_sentences/{out_json.name}",
                        out_json,
                        content_type=JSON_CONTENT_TYPE,
                    )
                    print(f"[OK] Reused canonical {canonical_wbs_key} for {bid} (multi-version consistency)")
                    for it in ver_items:
                        matrix_entries.append({k: it[k] for k in ("book_id", "audio_version", "book_key", "dir_name", "estimated_duration_sec", "overwrite_audio")})
                    continue

                # 同批多版本（如 b10 v1+v2、b16 v1+v2）：先核验章节 ID 集合一致，再取合格句子交集，保证所有版本均能切出同一套例句
                surviving = [primary]
                primary_ch_ids = {
                    str(c.get("chapter_id") or "").strip()
                    for c in (primary["meta"].get("chapters") or [])
                    if isinstance(c, dict) and str(c.get("chapter_id") or "").strip()
                }
                for sec_it in ver_items[1:]:
                    sec_ch_ids = {
                        str(c.get("chapter_id") or "").strip()
                        for c in (sec_it["meta"].get("chapters") or [])
                        if isinstance(c, dict) and str(c.get("chapter_id") or "").strip()
                    }
                    if sec_ch_ids != primary_ch_ids:
                        err_msg = (
                            f"multi_version_chapter_mismatch: {sec_it['book_key']} chapters ({len(sec_ch_ids)}) "
                            f"!= {primary['book_key']} chapters ({len(primary_ch_ids)})"
                        )
                        print(f"[FAIL] {err_msg}")
                        r2_put_json(
                            client,
                            priv_bucket,
                            f"staging/{job_id}/results/{sec_it['book_key']}/book_result.json",
                            {
                                "book_id": bid,
                                "audio_version": sec_it["audio_version"],
                                "book_key": sec_it["book_key"],
                                "dir_name": sec_it["dir_name"],
                                "title": str(sec_it["meta"].get("title") or bid),
                                "status": "failed",
                                "overwrite_audio": sec_it["overwrite_audio"],
                                "error": err_msg,
                                "total_sec": 0.0,
                            },
                        )
                        continue
                    surviving.append(sec_it)

                allowed_sids: set[str] | None = None
                if len(surviving) >= 2:
                    sid_sets = [set(load_and_filter_book_sentences(it["bd"])[3].keys()) for it in surviving]
                    allowed_sids = set.intersection(*sid_sets) if sid_sets else set()
                    print(f"[INFO] {bid} same-batch multi-version ({[it['audio_version'] for it in surviving]}): intersected {len(allowed_sids)} common qualified sentence(s)")

                res = run_extract_for_book(
                    book_dir=primary_bd,
                    out_json=out_json,
                    vocab_map=vocab_map,
                    nlp=nlp,
                    spacy_model=spacy_model,
                    max_per_word=max_per_word,
                    allowed_sentence_ids=allowed_sids,
                )
                r2_put_file(
                    client,
                    priv_bucket,
                    f"staging/{job_id}/word_book_sentences/{out_json.name}",
                    out_json,
                    content_type=JSON_CONTENT_TYPE,
                )
                print(f"[OK] Extracted {bid}: {res.total_items} items / {res.matched_words} words")
                for it in surviving:
                    matrix_entries.append({k: it[k] for k in ("book_id", "audio_version", "book_key", "dir_name", "estimated_duration_sec", "overwrite_audio")})

        matrix_entries.sort(key=lambda x: (-int(x["estimated_duration_sec"]), x["book_id"], x["audio_version"]))
        all_candidates.sort(key=lambda x: (-int(x["estimated_duration_sec"]), x["book_id"], x["audio_version"]))

        plan_items = list(all_candidates)
        plan_audio_meta = dict(audio_meta_by_key)
        if book_filter:
            # 单书重跑时保留原 job_plan.json 中已成功的其他书，防止 aggregate 覆盖清掉先前结果
            plan_key = f"staging/{job_id}/job_plan.json"
            existing_plan_objs = r2_list_objects(client, priv_bucket, plan_key)
            if plan_key in existing_plan_objs:
                prev_plan_path = td / "prev_job_plan.json"
                r2_get_file(client, priv_bucket, plan_key, prev_plan_path)
                prev_plan = json.loads(prev_plan_path.read_text(encoding="utf-8"))
                merged_items: dict[str, dict[str, Any]] = {
                    str(it.get("book_key")): it
                    for it in (prev_plan.get("items") or [])
                    if isinstance(it, dict) and it.get("book_key")
                }
                for it in all_candidates:
                    merged_items[str(it["book_key"])] = it
                plan_items = sorted(
                    merged_items.values(),
                    key=lambda x: (-int(x.get("estimated_duration_sec") or 0), str(x.get("book_id") or ""), str(x.get("audio_version") or "")),
                )
                merged_meta = dict(prev_plan.get("audio_meta_by_key") or {})
                merged_meta.update(audio_meta_by_key)
                plan_audio_meta = merged_meta

        plan = {
            "job_id": job_id,
            "source_prefix": source_used,
            "items": plan_items,
            "audio_meta_by_key": plan_audio_meta,
            "kaggle_run_report": manifest.get("run_report") or {},
            "book_filter": sorted(book_filter),
        }
        plan_path = td / "job_plan.json"
        write_compact_json(plan_path, plan)
        r2_put_file(
            client,
            priv_bucket,
            f"staging/{job_id}/job_plan.json",
            plan_path,
            content_type=JSON_CONTENT_TYPE,
        )

        if not matrix_entries:
            if any(it.get("audio_mode") == "text_only" for it in all_candidates):
                print("[INFO] No audio matrix items; proceeding directly to aggregate for plain-text book(s).")
            else:
                print("[WARN] No valid book-version jobs survived pre-flight validation.")
            _write_gh_output("has_items", "false")
            _write_gh_output("has_plan_items", "true" if plan_items else "false")
            _write_gh_output("source_prefix", source_used)
            _write_gh_output("matrix", json.dumps({"include": []}))
            return 0

        print(f"[OK] Prepared {len(matrix_entries)} book-version job(s) in LPT order:")
        for idx, it in enumerate(matrix_entries, start=1):
            print(f"  {idx:>2}. {it['book_key']} ({it['dir_name']}) ~{it['estimated_duration_sec']}s overwrite={it['overwrite_audio']}")

        _write_gh_output("has_items", "true")
        _write_gh_output("has_plan_items", "true")
        _write_gh_output("source_prefix", source_used)
        _write_gh_output("matrix", json.dumps({"include": matrix_entries}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
