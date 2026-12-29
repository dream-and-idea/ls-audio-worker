#!/usr/bin/env python3
"""Permanent GitHub Actions 80-core worker: refresh word_book_sentences.json & re-slice sentence audio for existing books.

Runs inside ghcr.io/<owner>/ls-audio-worker:latest (zero local compute, zero GPU rerun).
Stages:
  - discover  : require explicit BOOKS_FILTER, verify config/vocab.json exists, list R2 timelines & book.json, emit LPT matrix
  - book      : 1 runner = 1 book (all audio versions), hydrate timestamps, extract WBS, slice & verify m4a on scratch,
                upload sentence clips FIRST, then atomically publish word_book_sentences.json
  - aggregate : collect artifacts, write pure-WBS import_manifest.json (NO text_prefix), summary.json, optional CDN purge
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from worker.audio_standard import pick_scratch_root
from worker.common import (
    get_media_md5_salt,
    r2_key_chapter_audio,
    r2_key_sentence_audio,
    sort_audio_versions,
)
from worker.extract_sentences import (
    load_and_filter_book_sentences,
    load_spacy_nlp,
    load_vocab,
    run_extract_for_book,
)
from worker.prepare_audio import slice_sentence_audios
from worker.r2_io import (
    AUDIO_CONTENT_TYPE,
    JSON_CONTENT_TYPE,
    create_r2_client,
    get_private_bucket,
    get_static_bucket,
    purge_cloudflare_cache,
    purge_cloudflare_everything,
    r2_exists,
    r2_get_file,
    r2_list_objects,
    r2_put_file,
    r2_put_json,
    r2_upload_media_map,
)

MAX_WBS_BYTES = 20 * 1024 * 1024  # 20 MB backend limit
_TIMELINE_KEY_RE = re.compile(r"^books/(b\d+)/audio_versions/(v[1-9]\d*)/chapters/([^/]+)\.timeline\.json$")
_BOOK_NUM_RE = re.compile(r"^b(\d+)$")


def _book_sort_key(bid: str) -> tuple[int, str]:
    m = _BOOK_NUM_RE.fullmatch(bid.strip().lower())
    return (int(m.group(1)), bid) if m else (10**9, bid)


def _write_gh_output(key: str, value: str) -> None:
    out_path = os.getenv("GITHUB_OUTPUT", "").strip()
    if out_path:
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def _parallel_download(
    client,
    bucket: str,
    pairs: list[tuple[str, Path]],
    *,
    workers: int = 8,
    label: str = "download",
) -> None:
    if not pairs:
        return
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pairs)))) as pool:
        futs = {pool.submit(r2_get_file, client, bucket, key, dst): key for key, dst in pairs}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                raise RuntimeError(f"[{label}] Download failed for {key}: {exc}") from exc


def _hydrate_book_for_version(
    text_raw_dir: Path,
    timelines_dir: Path,
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """Inject [start_ms, end_ms] from .timeline.json s[sid]['r'] back into pure-text chapters/*.json."""
    book_meta = json.loads((text_raw_dir / "book.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sid_to_cid: dict[str, str] = {}
    cid_to_audio_rel: dict[str, str] = {}

    for ch in book_meta.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        ch_idx = int(ch.get("chapter_index") or 0)
        cid = str(ch.get("chapter_id") or "").strip()
        rel = str(ch.get("json_file") or f"chapters/{ch_idx}.json").strip()
        audio_rel = str(ch.get("audio_file") or f"audio/{ch_idx}.m4a").strip()
        ch["audio_file"] = audio_rel
        cid_to_audio_rel[cid] = audio_rel

        src_ch = text_raw_dir / Path(*rel.split("/"))
        if not src_ch.is_file():
            continue
        ch_doc = json.loads(src_ch.read_text(encoding="utf-8"))
        tl_path = timelines_dir / f"{cid}.timeline.json"
        tl_doc = json.loads(tl_path.read_text(encoding="utf-8")) if tl_path.is_file() else {}
        s_map = tl_doc.get("s") if isinstance(tl_doc, dict) else {}
        if not isinstance(s_map, dict):
            s_map = {}

        if isinstance(tl_doc, dict) and isinstance(tl_doc.get("duration_ms"), int):
            ch_doc["duration_ms"] = int(tl_doc["duration_ms"])
            ch["duration_ms"] = int(tl_doc["duration_ms"])

        for para in ch_doc.get("paragraphs") or []:
            if not isinstance(para, dict):
                continue
            for sent in para.get("sentences") or []:
                if not isinstance(sent, dict):
                    continue
                sid = str(sent.get("sentence_id") or "").strip()
                if not sid:
                    continue
                sid_to_cid[sid] = cid
                t_entry = s_map.get(sid)
                if not isinstance(t_entry, dict):
                    continue
                rng = t_entry.get("r")
                if (
                    isinstance(rng, list)
                    and len(rng) == 2
                    and isinstance(rng[0], int)
                    and not isinstance(rng[0], bool)
                    and isinstance(rng[1], int)
                    and not isinstance(rng[1], bool)
                    and 0 <= rng[0] < rng[1]
                ):
                    sent["start_ms"] = rng[0]
                    sent["end_ms"] = rng[1]

        dst_ch = out_dir / Path(*rel.split("/"))
        dst_ch.parent.mkdir(parents=True, exist_ok=True)
        dst_ch.write_text(json.dumps(ch_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    (out_dir / "book.json").write_text(
        json.dumps(book_meta, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return book_meta, sid_to_cid, cid_to_audio_rel


def stage_discover() -> int:
    raw_filter = os.getenv("BOOKS_FILTER", "").strip()
    if not raw_filter:
        raise RuntimeError("BOOKS_FILTER is required: pass comma-separated book_ids (e.g. 'b1,b5') or 'all'")

    client = create_r2_client(max_pool_connections=16)
    priv_bucket = get_private_bucket()

    if not r2_exists(client, priv_bucket, "config/vocab.json"):
        raise RuntimeError("Missing config/vocab.json in private R2; run sync_vocab.py first")

    objs = r2_list_objects(client, priv_bucket, "books/")
    vers_by_book: dict[str, dict[str, int]] = {}
    for key in objs:
        m = _TIMELINE_KEY_RE.fullmatch(key)
        if not m:
            continue
        bid, ver, _cid = m.groups()
        vers_by_book.setdefault(bid, {})
        vers_by_book[bid][ver] = vers_by_book[bid].get(ver, 0) + 1

    if raw_filter.lower() == "all":
        selected_bids: list[str] = []
        for bid in sorted(vers_by_book.keys(), key=_book_sort_key):
            if f"books/{bid}/text/book.json" in objs:
                selected_bids.append(bid)
            else:
                print(f"[WARN] Skipping {bid}: missing books/{bid}/text/book.json in private R2")
        if not selected_bids:
            raise RuntimeError("No eligible books found in R2 with both audio_versions timelines and text/book.json")
    else:
        wanted: list[str] = []
        seen: set[str] = set()
        for part in raw_filter.split(","):
            bid = part.strip().lower()
            if bid and bid not in seen:
                seen.add(bid)
                wanted.append(bid)
        if not wanted:
            raise RuntimeError("BOOKS_FILTER contained no valid book_ids")
        missing_tl = [b for b in wanted if b not in vers_by_book]
        if missing_tl:
            raise RuntimeError(f"Requested book_id(s) not found in R2 audio_versions: {missing_tl}")
        missing_text = [b for b in wanted if f"books/{b}/text/book.json" not in objs]
        if missing_text:
            raise RuntimeError(f"Requested book_id(s) missing text/book.json in private R2: {missing_text}")
        selected_bids = wanted

    entries: list[dict[str, Any]] = []
    for bid in selected_bids:
        vers = sort_audio_versions(vers_by_book[bid].keys())
        weight = sum(vers_by_book[bid].values())
        entries.append({
            "book_id": bid,
            "versions": ",".join(vers),
            "weight": weight,
        })

    # LPT descending so heaviest books start first across parallel runners
    entries.sort(key=lambda x: (-int(x["weight"]), _book_sort_key(x["book_id"])))
    matrix_include = [{"book_id": e["book_id"], "versions": e["versions"]} for e in entries]

    job_id = os.getenv("JOB_ID", "").strip() or (
        "job_wbs_refresh_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )
    print(
        f"[DISCOVER] job_id={job_id} | books={len(matrix_include)} | "
        f"total_versions={sum(len(e['versions'].split(',')) for e in matrix_include)}"
    )
    for idx, e in enumerate(entries, start=1):
        print(f"  {idx:>2}. {e['book_id']:<4} versions={e['versions']:<6} timeline_chapters={e['weight']}")

    _write_gh_output("job_id", job_id)
    _write_gh_output("has_items", "true" if matrix_include else "false")
    _write_gh_output("matrix", json.dumps({"include": matrix_include}, ensure_ascii=False))
    return 0


def stage_book(result_dir: Path) -> int:
    t0 = time.monotonic()
    bid = os.environ["BOOK_ID"].strip().lower()
    versions = sort_audio_versions(v.strip() for v in os.environ["VERSIONS"].split(",") if v.strip())
    dry_run = os.getenv("DRY_RUN", "true").strip().lower() == "true"
    workers = int(os.getenv("AUDIO_WORKERS", "4") or "4")
    upload_workers = int(os.getenv("UPLOAD_WORKERS", "16") or "16")
    spacy_model = os.getenv("SPACY_MODEL", "en_core_web_sm").strip() or "en_core_web_sm"
    max_per_word = int(os.getenv("MAX_PER_WORD", "2") or "2")

    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"result_{bid}.json"

    try:
        salt = get_media_md5_salt()
        client = create_r2_client(max_pool_connections=max(24, upload_workers + 8))
        priv_bucket = get_private_bucket()
        static_bucket = get_static_bucket()

        scratch = pick_scratch_root(min_free_bytes=2_000_000_000)
        print(f"[START] book={bid} versions={versions} dry_run={dry_run} workers={workers} scratch={scratch}")

        with tempfile.TemporaryDirectory(prefix=f"wbs_{bid}_", dir=str(scratch)) as td_s:
            td = Path(td_s)
            text_raw_dir = td / "text_raw"
            media_dir = td / "r2_media"

            # 1) Load authoritative vocab.json from private R2 + spaCy
            vocab_path = td / "vocab.json"
            r2_get_file(client, priv_bucket, "config/vocab.json", vocab_path)
            vocab_map = load_vocab(db_url=None, vocab_cache_path=vocab_path)
            nlp = load_spacy_nlp(spacy_model)

            # 2) Read-only download of pure text (book.json + chapters/*.json)
            text_prefix = f"books/{bid}/text/"
            text_objs = r2_list_objects(client, priv_bucket, text_prefix)
            book_json_key = f"{text_prefix}book.json"
            if book_json_key not in text_objs:
                raise RuntimeError(f"Missing {book_json_key} in private R2")
            text_dl_pairs: list[tuple[str, Path]] = [(book_json_key, text_raw_dir / "book.json")]
            for k in sorted(text_objs):
                if k.startswith(f"{text_prefix}chapters/") and k.endswith(".json"):
                    rel = k[len(text_prefix):]
                    text_dl_pairs.append((k, text_raw_dir / Path(*rel.split("/"))))
            _parallel_download(client, priv_bucket, text_dl_pairs, workers=8, label=f"{bid}:text")
            print(f"[DL] {bid} text files={len(text_dl_pairs)}")

            # 3) Per-version timeline download & timestamp hydration
            per_ver_hydrated: dict[str, Path] = {}
            per_ver_sid_to_cid: dict[str, dict[str, str]] = {}
            per_ver_cid_to_audio_rel: dict[str, dict[str, str]] = {}
            per_ver_qualified_sids: list[set[str]] = []

            for ver in versions:
                tl_prefix = f"books/{bid}/audio_versions/{ver}/chapters/"
                tl_objs = r2_list_objects(client, priv_bucket, tl_prefix)
                tl_dir = td / "timelines" / ver
                tl_pairs = [(k, tl_dir / Path(k).name) for k in sorted(tl_objs) if k.endswith(".timeline.json")]
                if not tl_pairs:
                    raise RuntimeError(f"No .timeline.json found under {tl_prefix}")
                _parallel_download(client, priv_bucket, tl_pairs, workers=8, label=f"{bid}:{ver}:tl")

                hyd_dir = td / "hydrated" / ver
                _, sid_to_cid, cid_to_audio_rel = _hydrate_book_for_version(text_raw_dir, tl_dir, hyd_dir)
                _, _, _qual, sent_idx = load_and_filter_book_sentences(hyd_dir)
                per_ver_hydrated[ver] = hyd_dir
                per_ver_sid_to_cid[ver] = sid_to_cid
                per_ver_cid_to_audio_rel[ver] = cid_to_audio_rel
                per_ver_qualified_sids.append(set(sent_idx.keys()))
                print(f"[TL] {bid} ({ver}): timelines={len(tl_pairs)} qualified_sents={len(sent_idx)}")

            primary_ver = versions[0]
            if len(versions) >= 2:
                allowed_sids: set[str] | None = set.intersection(*per_ver_qualified_sids)
                print(f"[MULTI] {bid} ({versions}) intersected qualified sentences={len(allowed_sids)}")
            else:
                allowed_sids = None

            # 4) Extract & validate new word_book_sentences.json locally (do NOT upload until all clips succeed)
            wbs_local = td / f"{bid}_word_book_sentences.json"
            res = run_extract_for_book(
                book_dir=per_ver_hydrated[primary_ver],
                out_json=wbs_local,
                vocab_map=vocab_map,
                nlp=nlp,
                spacy_model=spacy_model,
                max_per_word=max_per_word,
                allowed_sentence_ids=allowed_sids,
            )
            wbs_bytes = wbs_local.stat().st_size
            if wbs_bytes > MAX_WBS_BYTES:
                raise RuntimeError(f"{bid} word_book_sentences.json {wbs_bytes / (1024 * 1024):.2f} MB > 20 MB")
            if res.total_items <= 0 or not res.unique_sentence_ids:
                raise RuntimeError(f"{bid} extracted 0 items")

            wbs_key = f"books/{bid}/text/word_book_sentences.json"
            print(
                f"[WBS] {bid}: words={res.matched_words} items={res.total_items} "
                f"unique_sids={len(res.unique_sentence_ids)} size={wbs_bytes / 1024:.1f}KB"
            )

            # 5) Download needed chapter .m4a, slice sentences per version on scratch, verify all non-zero
            upload_items: list[tuple[str, Path, str]] = []
            expected_total_clips = len(res.unique_sentence_ids) * len(versions)

            for ver in versions:
                sid_to_cid = per_ver_sid_to_cid[ver]
                cid_to_audio_rel = per_ver_cid_to_audio_rel[ver]
                missing_cids = [sid for sid in res.unique_sentence_ids if sid not in sid_to_cid]
                if missing_cids:
                    raise RuntimeError(
                        f"{bid} ({ver}) missing chapter mapping for {len(missing_cids)} sids: {missing_cids[:5]}"
                    )
                needed_cids = sorted({sid_to_cid[sid] for sid in res.unique_sentence_ids})

                ch_audio_dir = td / "ch_audio" / ver
                ch_dl_pairs: list[tuple[str, Path]] = []
                audio_source_map: dict[str, Path] = {}
                for cid in needed_cids:
                    ch_key = r2_key_chapter_audio(bid, cid, salt, ver)
                    local_m4a = ch_audio_dir / f"{cid}.m4a"
                    ch_dl_pairs.append((ch_key, local_m4a))
                    audio_source_map[cid_to_audio_rel[cid]] = local_m4a

                _parallel_download(client, static_bucket, ch_dl_pairs, workers=8, label=f"{bid}:{ver}:ch_audio")
                print(f"[DL] {bid} ({ver}) chapter audio files={len(ch_dl_pairs)}")

                slice_res = slice_sentence_audios(
                    book_dir=per_ver_hydrated[ver],
                    r2_media_dir=media_dir,
                    salt=salt,
                    unique_sentence_ids=res.unique_sentence_ids,
                    workers=workers,
                    overwrite=True,
                    audio_source_map=audio_source_map,
                    audio_version=ver,
                )
                if slice_res.failed > 0:
                    raise RuntimeError(f"{bid} ({ver}) slice failed {slice_res.failed}: {slice_res.errors[:5]}")

                bad_clips: list[str] = []
                for sid in res.unique_sentence_ids:
                    s_key = r2_key_sentence_audio(bid, sid, salt, ver)
                    s_path = media_dir / Path(*s_key.split("/"))
                    if not s_path.is_file() or s_path.stat().st_size <= 0:
                        bad_clips.append(sid)
                    else:
                        upload_items.append((s_key, s_path, AUDIO_CONTENT_TYPE))
                if bad_clips:
                    raise RuntimeError(f"{bid} ({ver}) missing/0-byte clips={len(bad_clips)}: {bad_clips[:5]}")

                shutil.rmtree(ch_audio_dir, ignore_errors=True)

            if len(upload_items) != expected_total_clips:
                raise RuntimeError(f"{bid} clip count mismatch: {len(upload_items)} != {expected_total_clips}")

            # 6) Atomic publish order: upload ALL sentence clips FIRST, then publish word_book_sentences.json
            uploaded_keys_sample: list[str] = []
            if not dry_run:
                up_new, up_ovw, up_skip, _ = r2_upload_media_map(
                    client,
                    static_bucket,
                    upload_items,
                    overwrite=True,
                    workers=upload_workers,
                    purge_cdn=False,
                )
                if len(upload_items) <= 500:
                    uploaded_keys_sample = [k for k, _, _ in upload_items]
                print(
                    f"[R2] {bid} uploaded {len(upload_items)} sentence clips "
                    f"(new={up_new}, ovw={up_ovw}, skip={up_skip})"
                )
                r2_put_file(client, priv_bucket, wbs_key, wbs_local, content_type=JSON_CONTENT_TYPE)
                print(f"[R2] Uploaded private WBS: {wbs_key}")
            else:
                print(f"[DRY-RUN] {bid} verified {len(upload_items)} non-zero sentence clips (ZERO R2 writes)")

            payload = {
                "book_id": bid,
                "versions": versions,
                "status": "ok",
                "dry_run": dry_run,
                "matched_words": res.matched_words,
                "total_items": res.total_items,
                "unique_sentences": len(res.unique_sentence_ids),
                "audio_clips": len(upload_items),
                "wbs_bytes": wbs_bytes,
                "wbs_key": wbs_key,
                "uploaded_keys_sample": uploaded_keys_sample,
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }
            result_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            print(f"[DONE] {bid} succeeded in {payload['elapsed_sec']}s")
            return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[FAIL] {bid}: {err_msg}", file=sys.stderr)
        result_path.write_text(
            json.dumps(
                {
                    "book_id": bid,
                    "versions": versions,
                    "status": "failed",
                    "dry_run": dry_run,
                    "error": err_msg,
                    "elapsed_sec": round(time.monotonic() - t0, 1),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        return 1


def stage_aggregate(artifacts_dir: Path) -> int:
    job_id = os.environ["JOB_ID"].strip()
    dry_run = os.getenv("DRY_RUN", "true").strip().lower() == "true"
    purge_cdn = os.getenv("PURGE_CDN", "false").strip().lower() == "true"

    rows: list[dict[str, Any]] = []
    for fp in sorted(artifacts_dir.rglob("result_*.json")):
        try:
            rows.append(json.loads(fp.read_text(encoding="utf-8")))
        except Exception as exc:
            rows.append({"book_id": fp.stem, "status": "failed", "error": f"parse_failed: {exc}"})

    rows.sort(key=lambda r: _book_sort_key(str(r.get("book_id") or "")))
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    failed_rows = [r for r in rows if r.get("status") != "ok"]

    manifest_books = [
        {
            "book_id": r["book_id"],
            "audio_versions": [],
            "word_book_sentences_key": r["wbs_key"],
        }
        for r in ok_rows
    ]
    manifest_key = f"jobs/{job_id}/import_manifest.json"
    summary_key = f"jobs/{job_id}/summary.json"
    manifest_payload = {
        "schema_version": 1,
        "job_id": job_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "books": manifest_books,
    }

    total_items = sum(int(r.get("total_items") or 0) for r in ok_rows)
    total_unique = sum(int(r.get("unique_sentences") or 0) for r in ok_rows)
    total_clips = sum(int(r.get("audio_clips") or 0) for r in ok_rows)

    cdn_status = "skipped"
    if not dry_run and manifest_books:
        client = create_r2_client(max_pool_connections=8)
        priv_bucket = get_private_bucket()
        r2_put_json(client, priv_bucket, manifest_key, manifest_payload)
        print(f"[OK] Uploaded pure-WBS import_manifest: {manifest_key}")

        if purge_cdn and total_clips > 0:
            all_sample_keys = [k for r in ok_rows for k in (r.get("uploaded_keys_sample") or [])]
            if total_clips > 500 or len(all_sample_keys) != total_clips:
                ok_all, err_all = purge_cloudflare_everything()
                cdn_status = "purged_everything" if ok_all else f"purge_failed:{err_all}"
            else:
                purged, errs = purge_cloudflare_cache(all_sample_keys)
                cdn_status = f"purged_{purged}_errors_{len(errs)}"

        summary_payload = {
            "job_id": job_id,
            "dry_run": False,
            "manifest_key": manifest_key,
            "books_ok": len(ok_rows),
            "books_failed": len(failed_rows),
            "total_items": total_items,
            "total_unique_sentences": total_unique,
            "total_audio_clips": total_clips,
            "cdn_purge": cdn_status,
            "failed": [{"book_id": r.get("book_id"), "error": r.get("error")} for r in failed_rows],
            "books": rows,
        }
        r2_put_json(client, priv_bucket, summary_key, summary_payload)
        print(f"[OK] Uploaded summary: {summary_key}")
    else:
        print(f"[DRY-RUN] Preview manifest ({len(manifest_books)} book(s), NOT uploaded to R2):")
        print(json.dumps(manifest_payload, ensure_ascii=False, indent=2))

    # Write Markdown summary to GitHub Step Summary
    summary_lines = [
        f"## Refresh WBS & Sentence Audio — `{job_id}`",
        "",
        f"- **Mode**: `{'DRY-RUN (no R2 writes)' if dry_run else 'LIVE'}`",
        f"- **Books**: `{len(ok_rows)}` ok / `{len(failed_rows)}` failed",
        f"- **Total WBS Items**: `{total_items}` | **Unique Sentences**: `{total_unique}` | **Sentence Audio Clips**: `{total_clips}`",
        f"- **Import Manifest Key**: `{manifest_key if (not dry_run and manifest_books) else '(DRY-RUN not uploaded)'}`",
        f"- **CDN Purge**: `{cdn_status}`",
        "",
        "| Book | Versions | Status | Words | Items | Unique Sents | Clips | WBS KB | Time | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        vers = ",".join(r.get("versions") or [])
        kb = f"{int(r.get('wbs_bytes') or 0) / 1024:.1f}" if r.get("wbs_bytes") else "-"
        t_s = f"{r.get('elapsed_sec', 0):.1f}s"
        err = str(r.get("error") or "")[:120]
        summary_lines.append(
            f"| `{r.get('book_id')}` | `{vers}` | `{r.get('status')}` | {r.get('matched_words', 0)} | "
            f"{r.get('total_items', 0)} | {r.get('unique_sentences', 0)} | {r.get('audio_clips', 0)} | {kb} | {t_s} | {err} |"
        )
    gh_sum = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as f:
            f.write("\n".join(summary_lines) + "\n")

    print("\n" + "\n".join(summary_lines[:10]))
    return 1 if failed_rows else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GitHub Actions WBS & sentence audio refresh runner")
    parser.add_argument("--stage", required=True, choices=("discover", "book", "aggregate"))
    parser.add_argument("--result-dir", type=Path, default=Path("wbs_results"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("wbs_artifacts"))
    args = parser.parse_args(argv)

    if args.stage == "discover":
        return stage_discover()
    if args.stage == "book":
        return stage_book(args.result_dir)
    return stage_aggregate(args.artifacts_dir)


if __name__ == "__main__":
    raise SystemExit(main())
