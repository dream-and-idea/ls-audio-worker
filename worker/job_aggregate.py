#!/usr/bin/env python3
"""Stage 3 (aggregate): canonical ls-intl-pipeline archiving + zero-orphan covers + import_manifest + optional webhook.

Canonical ls-intl-pipeline layout (strictly aligned with LS_INTL docs/图书多版本音频与私有桶规范.md):
  - books/{book_id}/text/                           (unique pure text, ZERO audio timestamps/URLs)
      * manifest.json / book.json / chapters/*.json / extras/*.json / endnotes.json / word_book_sentences.json
  - books/{book_id}/covers_raw/                     (ONLY for audio-succeeded books -> ZERO orphan covers)
  - books/{book_id}/audio_versions/{version}/       (isolated per version)
      * manifest.json / chapters/*.timeline.json / gpu_cache/* / report.json
  - jobs/{job_id}/
      * import_manifest.json                        (LS_INTL backend single pull entry)
      * summary.json                                (full pipeline report)
      * {job_id}_books.zip                          (local fallback import package matching new schema)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from worker.common import (
    COVER_LANGS,
    COVER_SIZES,
    parse_audio_version_num,
    r2_key_book_cover,
    write_compact_json,
)
from worker.package_book import run_package_batch, validate_and_collect_book
from worker.prepare_covers import IMAGE_EXTS, prepare_covers_for_book
from worker.r2_io import (
    COVER_CONTENT_TYPE,
    JSON_CONTENT_TYPE,
    create_r2_client,
    get_private_bucket,
    get_static_bucket,
    purge_cloudflare_cache,
    purge_cloudflare_everything,
    r2_delete_keys,
    r2_download_prefix,
    r2_get_file,
    r2_list_objects,
    r2_put_file,
    r2_put_json,
    r2_upload_directory,
    r2_upload_media_map,
)

_STRIP_BOOK_KEYS = {
    "audio_url", "total_duration_ms", "audio_version", "audio_mode",
    "audio_urls", "overwrite_audio", "source_audio_urls", "audio_rendered",
    "has_audio", "reuse_existing_text", "reused_existing_text", "skip_translate",
}
_STRIP_SECTION_KEYS = {
    "duration_ms", "trim_segments", "trim_start_ms", "trim_end_ms", "seam_cuts",
    "audio_file", "audio_url", "source_audio", "source_audio_url",
    "has_audio", "alignment_stats", "word_match_ratio", "raw_duration_ms", "low_quality",
}
_STRIP_PARA_KEYS = {"start_ms", "end_ms"}
_STRIP_SENT_KEYS = {"start_ms", "end_ms", "words", "aligned_by"}


def _build_pure_text_dir(
    src_book_dir: Path,
    dst_text_dir: Path,
    *,
    wbs_path: Path | None,
    book_id: str,
    job_id: str,
) -> str:
    """Create canonical pure-text directory (ZERO audio durations/timestamps/words/URLs) and return text_hash."""
    dst_text_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src_book_dir / "book.json").read_text(encoding="utf-8"))
    pure_meta = {k: v for k, v in meta.items() if k not in _STRIP_BOOK_KEYS}

    h = hashlib.sha256()

    for list_key in ("chapters", "extras"):
        raw_list = pure_meta.get(list_key)
        if not isinstance(raw_list, list):
            continue
        cleaned_list = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            cleaned_item = {k: v for k, v in item.items() if k not in _STRIP_SECTION_KEYS}
            rel = str(cleaned_item.get("json_file") or "").strip()
            if rel:
                src_p = src_book_dir / Path(*rel.replace("\\", "/").split("/"))
                if src_p.is_file():
                    ch_raw = json.loads(src_p.read_text(encoding="utf-8"))
                    pure_ch = {k: v for k, v in ch_raw.items() if k not in _STRIP_SECTION_KEYS}
                    pure_paras = []
                    for p in ch_raw.get("paragraphs") or []:
                        if not isinstance(p, dict):
                            continue
                        pp = {k: v for k, v in p.items() if k not in _STRIP_PARA_KEYS}
                        pp["sentences"] = [
                            {k: v for k, v in s.items() if k not in _STRIP_SENT_KEYS}
                            for s in (p.get("sentences") or [])
                            if isinstance(s, dict)
                        ]
                        pure_paras.append(pp)
                    pure_ch["paragraphs"] = pure_paras
                    dst_p = dst_text_dir / Path(*rel.replace("\\", "/").split("/"))
                    write_compact_json(dst_p, pure_ch)
                    h.update(dst_p.read_bytes())
            cleaned_list.append(cleaned_item)
        pure_meta[list_key] = cleaned_list

    # Copy endnotes.json if present
    endnotes_name = str(pure_meta.get("endnotes_file") or "endnotes.json").strip()
    ef_src = src_book_dir / Path(*endnotes_name.replace("\\", "/").split("/"))
    if ef_src.is_file():
        ef_dst = dst_text_dir / Path(*endnotes_name.replace("\\", "/").split("/"))
        ef_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ef_src, ef_dst)
        h.update(ef_dst.read_bytes())

    # Copy unique word_book_sentences.json if present
    if wbs_path is not None and wbs_path.is_file():
        shutil.copy2(wbs_path, dst_text_dir / "word_book_sentences.json")

    book_json_dst = dst_text_dir / "book.json"
    write_compact_json(book_json_dst, pure_meta)
    h.update(book_json_dst.read_bytes())
    text_hash = h.hexdigest()

    write_compact_json(dst_text_dir / "manifest.json", {
        "schema_version": 5,
        "book_id": book_id,
        "text_hash": text_hash,
        "job_id": job_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })
    return text_hash


def _process_book_cover_from_private(
    client,
    priv_bucket: str,
    static_bucket: str,
    job_id: str,
    book_id: str,
    work_dir: Path,
) -> dict[str, Any]:
    raw_cov_dir = work_dir / "covers_raw" / book_id
    out_cov_dir = work_dir / "covers_webp" / book_id
    staging_pref = f"staging/{job_id}/covers_raw/{book_id}/"
    arch_pref = f"books/{book_id}/covers_raw/"

    downloaded = r2_download_prefix(client, priv_bucket, staging_pref, raw_cov_dir, workers=4)
    src_pref = staging_pref
    if not downloaded:
        # 若本次无新封面，且公开静态桶已存在全部 6 张 WebP 封面，则直接跳过重编码，避免误回滚或冗余刷 CDN
        expected_static = {
            r2_key_book_cover(book_id, lang, sz)
            for lang in COVER_LANGS
            for sz in COVER_SIZES
        }
        existing_static = set(r2_list_objects(client, static_bucket, f"book_cover/{book_id}/").keys())
        if expected_static.issubset(existing_static):
            return {"status": "uploaded", "new": 0, "overwritten": 0, "overwritten_keys": [], "warnings": ["reused_existing_static_covers"]}
        downloaded = r2_download_prefix(client, priv_bucket, arch_pref, raw_cov_dir, workers=4)
        src_pref = arch_pref
    if not downloaded:
        return {"status": "missing", "message": "No cover found in private R2"}

    imgs = sorted(p for p in raw_cov_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    by_lang: dict[str, Path] = {}
    for p in imgs:
        stem = p.stem.strip().lower()
        if stem in COVER_LANGS:
            by_lang[stem] = p
        elif stem.endswith("_en"):
            by_lang.setdefault("en", p)
        elif stem.endswith("_zh_cn"):
            by_lang.setdefault("zh_cn", p)
        elif stem.endswith("_zh_tw"):
            by_lang.setdefault("zh_tw", p)

    missing_langs = [l for l in COVER_LANGS if l not in by_lang]
    if missing_langs:
        return {"status": "missing", "message": f"Incomplete cover languages: missing {missing_langs}"}

    try:
        cov_res = prepare_covers_for_book(book_id, by_lang, out_cov_dir)
        items = [(f.r2_key, f.local_path, COVER_CONTENT_TYPE) for f in cov_res.generated]
        up_new, up_ovw, _, cov_ovw_keys = r2_upload_media_map(
            client,
            static_bucket,
            items,
            overwrite=True,
            workers=6,
            purge_cdn=False,
        )
        # Archive raw cover sources permanently under books/{book_id}/covers_raw/（先清旧扩展名残留）
        if src_pref == staging_pref:
            stale_keys = list(r2_list_objects(client, priv_bucket, arch_pref).keys())
            if stale_keys:
                r2_delete_keys(client, priv_bucket, stale_keys)
            r2_upload_directory(client, priv_bucket, raw_cov_dir, arch_pref.rstrip("/"), workers=4)
        return {
            "status": "uploaded",
            "new": up_new,
            "overwritten": up_ovw,
            "overwritten_keys": cov_ovw_keys,
            "warnings": cov_res.warnings,
        }
    except Exception as exc:
        return {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}


def _notify_backend_webhook(
    manifest_key: str,
    job_id: str,
    *,
    overwrite_audio: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    webhook_url = os.getenv("BACKEND_WEBHOOK_URL", "").strip()
    token = os.getenv("BOOK_IMPORT_TOKEN", "").strip()
    if not webhook_url or not token:
        return {"status": "skipped", "reason": "BACKEND_WEBHOOK_URL or BOOK_IMPORT_TOKEN not set"}

    raw_body = json.dumps(
        {
            "manifest_key": manifest_key,
            "job_id": job_id,
            "overwrite_audio": bool(overwrite_audio),
            "force": bool(force),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    ts = str(int(time.time()))
    sig = hmac.new(token.encode("utf-8"), f"{ts}.".encode("utf-8") + raw_body, hashlib.sha256).hexdigest()
    headers = {
        "Content-Type": "application/json",
        "X-Timestamp": ts,
        "X-Signature": sig,
    }
    try:
        resp = requests.post(webhook_url, data=raw_body, headers=headers, timeout=20)
        return {"status": "sent", "http_status": resp.status_code, "body": resp.text[:300]}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


_ARCHIVE_ORG_ID_RE = re.compile(
    r"https?://(?:www\.)?archive\.org/(?:details|download|compress)/([^/?#]+)",
    re.IGNORECASE,
)
_EVIDENCE_META_KEYS = (
    "identifier",
    "title",
    "creator",
    "date",
    "publicdate",
    "addeddate",
    "runtime",
    "description",
    "subject",
    "language",
    "licenseurl",
    "collection",
)


def _extract_archive_org_id(audio_url: str) -> str:
    m = _ARCHIVE_ORG_ID_RE.search(str(audio_url or "").strip())
    return m.group(1).strip() if m else ""


def _fetch_archive_org_metadata(archive_id: str) -> dict[str, Any]:
    """Fetch trimmed Archive.org metadata snapshot for copyright evidence (best-effort, never blocks aggregation)."""
    if not archive_id:
        return {}
    url = f"https://archive.org/metadata/{archive_id}"
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "LS-BookFactory/1.0"})
        if resp.status_code != 200:
            print(f"[WARN] Archive.org metadata HTTP {resp.status_code} for {archive_id}")
            return {}
        raw_meta = (resp.json() or {}).get("metadata") or {}
        if not isinstance(raw_meta, dict):
            return {}
        return {k: raw_meta[k] for k in _EVIDENCE_META_KEYS if k in raw_meta and raw_meta[k] not in (None, "", [])}
    except Exception as exc:
        print(f"[WARN] Archive.org metadata fetch failed for {archive_id}: {type(exc).__name__}: {exc}")
        return {}


def _build_license_evidence(
    *,
    job_id: str,
    book_id: str,
    audio_version: str,
    audio_meta: dict[str, Any],
) -> tuple[dict[str, Any], str, str]:
    """Build permanent license_evidence.json and auto-fill missing recorded_date / license_url from Archive.org."""
    audio_url = str(audio_meta.get("audio_url") or "").strip()
    archive_id = _extract_archive_org_id(audio_url)
    snapshot = _fetch_archive_org_metadata(archive_id) if archive_id else {}

    recorded_date = str(audio_meta.get("recorded_date") or "").strip()[:32]
    if not recorded_date:
        raw_date = snapshot.get("date")
        if isinstance(raw_date, list):
            raw_date = raw_date[0] if raw_date else ""
        if raw_date:
            recorded_date = str(raw_date).strip()[:32]

    license_url = str(audio_meta.get("license_url") or "").strip()[:1000]
    if not license_url:
        raw_lurl = snapshot.get("licenseurl")
        if isinstance(raw_lurl, list):
            raw_lurl = raw_lurl[0] if raw_lurl else ""
        if raw_lurl:
            license_url = str(raw_lurl).strip()[:1000]
    if license_url.lower().startswith("http://creativecommons.org/"):
        license_url = "https://" + license_url[len("http://"):]

    evidence = {
        "schema_version": 1,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "job_id": job_id,
        "book_id": book_id,
        "audio_version": audio_version,
        "audio_source": str(audio_meta.get("audio_source") or ""),
        "audio_url": audio_url,
        "archive_id": archive_id,
        "narrator": str(audio_meta.get("narrator") or ""),
        "reader_type": str(audio_meta.get("reader_type") or "solo"),
        "gender": str(audio_meta.get("gender") or "unknown").strip().lower() or "unknown",
        "accent": str(audio_meta.get("accent") or ""),
        "recorded_date": recorded_date,
        "license": str(audio_meta.get("license") or ""),
        "license_url": license_url,
        "source_metadata_snapshot": snapshot,
    }
    return evidence, recorded_date, license_url


def _infer_text_license_defaults(text_url: str) -> tuple[str, str, str]:
    low = str(text_url or "").strip().lower()
    if "standardebooks.org" in low:
        return (
            "Standard Ebooks",
            "CC0 1.0 Universal (Public Domain Dedication)",
            "https://creativecommons.org/publicdomain/zero/1.0/",
        )
    if "gutenberg.org" in low:
        return (
            "Project Gutenberg",
            "Public Domain (Project Gutenberg License)",
            "https://www.gutenberg.org/policy/license.html",
        )
    return ("", "", "")


def _build_text_license_evidence(book_meta: dict[str, Any]) -> dict[str, Any]:
    text_url = str(book_meta.get("text_url") or "").strip()[:1000]
    p_src, p_lic, p_lurl = _infer_text_license_defaults(text_url)
    return {
        "schema_version": 1,
        "book_id": str(book_meta.get("book_id") or "").strip(),
        "title": str(book_meta.get("title") or "").strip(),
        "author": str(book_meta.get("author") or "").strip(),
        "text_source": (str(book_meta.get("text_source") or "").strip() or p_src)[:255],
        "text_url": text_url,
        "text_license": (str(book_meta.get("text_license") or "").strip() or p_lic)[:255],
        "text_license_url": (str(book_meta.get("text_license_url") or "").strip() or p_lurl)[:1000],
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": "",
    }


def _write_step_summary(summary: dict[str, Any]) -> None:
    path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if not path:
        return
    lines = [
        f"## Book Pipeline Report — `{summary['job_id']}`",
        "",
        f"- **Status**: `{summary['overall_status']}`",
        f"- **Succeeded**: {summary['succeeded_count']} | **Failed**: {summary['failed_count']} | **Covers Uploaded**: {summary['covers_uploaded']} | **Covers Missing/Failed**: {summary['covers_missing_or_failed']}",
        f"- **Import Manifest**: `{summary.get('import_manifest_key') or 'N/A'}`",
        f"- **Import ZIP (fallback)**: `{summary.get('import_zip_key') or 'N/A'}`",
        f"- **Backend Webhook**: `{summary.get('webhook', {}).get('status', '-')}`",
        "",
        "| Book | Version | Audio | Timelines | Denoise (none/gentle/mod) | Cover | Time | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in summary.get("books") or []:
        dn = r.get("denoise_stats") or {}
        dn_str = f"{dn.get('none', 0)}/{dn.get('gentle', 0)}/{dn.get('moderate', 0)}" if dn else "-"
        cov = r.get("cover") or {}
        cov_s = cov.get("status", "-")
        t_s = f"{r.get('total_sec', 0):.0f}s" if r.get("total_sec") else "-"
        note = r.get("error") or cov.get("message") or ""
        ver_label = r.get("audio_version") or ("text_only" if r.get("audio_mode") == "text_only" else "-")
        lines.append(
            f"| `{r['book_id']}` | `{ver_label}` | `{r['status']}` | {r.get('timelines_archived', 0)} | `{dn_str}` | `{cov_s}` | {t_s} | {note[:120]} |"
        )
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    job_id = os.environ["JOB_ID"].strip()
    client = create_r2_client(max_pool_connections=16)
    priv_bucket = get_private_bucket()
    static_bucket = get_static_bucket()

    with tempfile.TemporaryDirectory(prefix=f"gha_agg_{job_id}_") as td_s:
        td = Path(td_s)
        plan_path = td / "job_plan.json"
        plan_key = f"staging/{job_id}/job_plan.json"
        plan_objs = r2_list_objects(client, priv_bucket, plan_key)
        if plan_key not in plan_objs:
            raise RuntimeError(f"Missing {plan_key}")
        r2_get_file(client, priv_bucket, plan_key, plan_path)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        plan_items: list[dict[str, Any]] = plan.get("items") or []

        results_dir = td / "results"
        r2_download_prefix(client, priv_bucket, f"staging/{job_id}/results/", results_dir, workers=16)
        sent_dir = td / "word_book_sentences"
        r2_download_prefix(client, priv_bucket, f"staging/{job_id}/word_book_sentences/", sent_dir, workers=8)

        book_rows: list[dict[str, Any]] = []
        ok_by_book_id: dict[str, list[tuple[int, dict[str, Any], Path, Path]]] = {}
        ok_text_only_by_bid: dict[str, tuple[dict[str, Any], Path]] = {}
        overwritten_keys_by_bk: dict[str, list[str]] = {}

        for it in plan_items:
            bk = it["book_key"]
            bid = it["book_id"]
            av = str(it.get("audio_version") or "")
            it_mode = str(it.get("audio_mode") or "").strip().lower()
            is_to_item = it_mode == "text_only" or not av.strip()
            res_file = results_dir / bk / "book_result.json"
            if not res_file.is_file():
                book_rows.append({
                    "book_id": bid,
                    "audio_version": av,
                    "audio_mode": it_mode or ("text_only" if is_to_item else "book"),
                    "book_key": bk,
                    "status": "failed",
                    "error": "Runner exited without writing book_result.json",
                })
                continue
            r_data = json.loads(res_file.read_text(encoding="utf-8"))
            ovw_keys = [str(k) for k in (r_data.pop("overwritten_keys", None) or []) if str(k).strip()]
            r_data["overwritten_keys_count"] = len(ovw_keys)
            if ovw_keys:
                overwritten_keys_by_bk[bk] = ovw_keys
            if r_data.get("status") == "ok":
                b_json_dir = results_dir / bk / "book_json"
                r_mode = str(r_data.get("audio_mode") or it_mode).strip().lower()
                r_av = str(r_data.get("audio_version") or av).strip().lower()
                if r_mode == "text_only" or not r_av:
                    ok_text_only_by_bid[bid] = (r_data, b_json_dir)
                else:
                    b_tl_dir = results_dir / bk / "timelines"
                    ok_by_book_id.setdefault(bid, []).append((parse_audio_version_num(r_av), r_data, b_json_dir, b_tl_dir))
            book_rows.append(r_data)

        # Guard multi-version v1 rebuild: if planned v1 with overwrite_audio=True failed, do not publish its v2 in the same run
        planned_v1_rebuild_bids = {
            str(it.get("book_id") or "").strip()
            for it in plan_items
            if str(it.get("audio_version") or "").strip().lower() == "v1" and bool(it.get("overwrite_audio"))
        }
        for bid in sorted(planned_v1_rebuild_bids):
            vers = ok_by_book_id.get(bid) or []
            if vers and not any(str(r_d.get("audio_version") or "").lower() == "v1" for _, r_d, _, _ in vers):
                print(f"[FAIL] {bid}: v1 rebuild failed; skipping secondary versions in the same batch.")
                ok_by_book_id.pop(bid, None)
                for r in book_rows:
                    if r.get("book_id") == bid and r.get("status") == "ok":
                        r["status"] = "failed"
                        r["error"] = "v1_rebuild_failed_skipping_secondary_versions"

        # Archive canonical text + audio_versions/{ver}/ permanently under books/{book_id}/
        import_manifest_books: list[dict[str, Any]] = []
        package_inputs: list[tuple[Path, Path | None, dict[str, dict[str, Any]]]] = []
        package_errors: list[str] = []
        pure_text_root = td / "pure_text"
        validated_book_ids: list[str] = []
        all_overwritten_keys: list[str] = [k for ks in overwritten_keys_by_bk.values() for k in ks]

        for bid in sorted(ok_by_book_id.keys()):
            versions_sorted = sorted(ok_by_book_id[bid], key=lambda x: x[0])
            _, _, primary_json_dir, _ = versions_sorted[0]
            sp = sent_dir / f"{bid}_word_book_sentences.json"
            wbs_p = sp if sp.is_file() else None

            # 1) Build pure text & run strict validation BEFORE archiving to private R2 (拦截错位译文/脏数据)
            text_prefix = f"books/{bid}/text/"
            b_pure_dir = pure_text_root / bid
            _build_pure_text_dir(primary_json_dir, b_pure_dir, wbs_path=wbs_p, book_id=bid, job_id=job_id)
            try:
                validate_and_collect_book(book_dir=b_pure_dir, sentences_json=wbs_p)
            except Exception as val_exc:
                err_summary = str(val_exc)
                package_errors.append(f"{bid}: {err_summary}")
                print(f"[FAIL] Pre-archive validation rejected {bid}: {err_summary}")
                for r in book_rows:
                    if r.get("book_id") == bid and r.get("status") == "ok":
                        r["status"] = "failed"
                        r["error"] = f"package_validation_failed: {err_summary}"
                continue

            reused_existing_text = any(bool(r_data.get("reused_existing_text")) for _, r_data, _, _ in versions_sorted)
            should_overwrite_text = (not reused_existing_text) and any(
                bool(r_data.get("overwrite_audio")) and str(r_data.get("audio_version")) == "v1"
                for _, r_data, _, _ in versions_sorted
            )
            existing_text = r2_list_objects(client, priv_bucket, text_prefix)
            pure_meta_obj = json.loads((b_pure_dir / "book.json").read_text(encoding="utf-8"))
            text_evidence_key = f"{text_prefix}license_evidence.json"
            text_evidence_obj = _build_text_license_evidence(pure_meta_obj)
            wbs_key = f"{text_prefix}word_book_sentences.json"
            wbs_newly_uploaded = False

            if f"{text_prefix}book.json" not in existing_text or should_overwrite_text:
                if should_overwrite_text:
                    old_text_keys = list(existing_text.keys())
                    if old_text_keys:
                        r2_delete_keys(client, priv_bucket, old_text_keys)
                        print(f"[REWORK] Cleared {len(old_text_keys)} stale object(s) under {text_prefix} before v1 overwrite")
                r2_upload_directory(client, priv_bucket, b_pure_dir, text_prefix.rstrip("/"), workers=16)
                r2_put_json(client, priv_bucket, text_evidence_key, text_evidence_obj)
                print(f"[OK] Archived text license evidence: {text_evidence_key}")
            else:
                # 既有纯文本保留（纯文本补音频 v1 或追加 v2/v3）：仅增量补传缺失的 word_book_sentences.json 与存证
                if wbs_p is not None and wbs_key not in existing_text:
                    r2_put_file(client, priv_bucket, wbs_key, wbs_p, content_type=JSON_CONTENT_TYPE)
                    wbs_newly_uploaded = True
                    print(f"[OK] Uploaded missing word_book_sentences.json for audio backfill: {wbs_key}")
                if text_evidence_key not in existing_text:
                    r2_put_json(client, priv_bucket, text_evidence_key, text_evidence_obj)
                    print(f"[OK] Added missing text license evidence: {text_evidence_key}")

            # 2) Per-version isolated archive under books/{bid}/audio_versions/{ver}/
            av_entries_for_manifest: list[dict[str, Any]] = []
            audio_manifests_for_zip: dict[str, dict[str, Any]] = {}
            for _, r_data, b_json_dir, b_tl_dir in versions_sorted:
                av = str(r_data["audio_version"])
                av_prefix = f"books/{bid}/audio_versions/{av}"
                audio_meta = dict(r_data.get("audio_meta") or {})
                license_evidence, resolved_rec_date, resolved_license_url = _build_license_evidence(
                    job_id=job_id,
                    book_id=bid,
                    audio_version=av,
                    audio_meta=audio_meta,
                )
                av_manifest = {
                    "schema_version": 1,
                    "book_id": bid,
                    "version": av,
                    "label_zh_cn": str(audio_meta.get("label_zh_cn") or ""),
                    "label_zh_tw": str(audio_meta.get("label_zh_tw") or ""),
                    "label_en": str(audio_meta.get("label_en") or ""),
                    "narrator": str(audio_meta.get("narrator") or ""),
                    "reader_type": str(audio_meta.get("reader_type") or "solo"),
                    "gender": str(audio_meta.get("gender") or "unknown").strip().lower() or "unknown",
                    "accent": str(audio_meta.get("accent") or ""),
                    "audio_source": str(audio_meta.get("audio_source") or ""),
                    "audio_url": str(audio_meta.get("audio_url") or ""),
                    "recorded_date": resolved_rec_date,
                    "license": str(audio_meta.get("license") or ""),
                    "license_url": resolved_license_url,
                    "notes": str(audio_meta.get("notes") or ""),
                    "total_duration_ms": int(r_data.get("total_duration_ms") or 0),
                    "job_id": job_id,
                    "chapters": list(r_data.get("chapter_manifest_rows") or []),
                }
                r2_put_json(client, priv_bucket, f"{av_prefix}/manifest.json", av_manifest)
                r2_put_json(client, priv_bucket, f"{av_prefix}/license_evidence.json", license_evidence)
                r2_put_json(client, priv_bucket, f"{av_prefix}/report.json", r_data)
                if bool(r_data.get("overwrite_audio")):
                    for stale_sub in ("chapters/", "gpu_cache/"):
                        stale_pref = f"{av_prefix}/{stale_sub}"
                        stale_objs = list(r2_list_objects(client, priv_bucket, stale_pref).keys())
                        if stale_objs:
                            r2_delete_keys(client, priv_bucket, stale_objs)
                            print(f"[REWORK] Cleared {len(stale_objs)} stale object(s) under {stale_pref}")
                if b_tl_dir.is_dir():
                    r2_upload_directory(client, priv_bucket, b_tl_dir, f"{av_prefix}/chapters", workers=16)
                cache_dir = b_json_dir / "cache"
                if cache_dir.is_dir():
                    r2_upload_directory(client, priv_bucket, cache_dir, f"{av_prefix}/gpu_cache", workers=8)
                av_entries_for_manifest.append({
                    "version": av,
                    "manifest_key": f"{av_prefix}/manifest.json",
                })
                audio_manifests_for_zip[av] = av_manifest

            manifest_entry: dict[str, Any] = {
                "book_id": bid,
                "text_prefix": text_prefix,
                "audio_versions": av_entries_for_manifest,
            }
            if wbs_newly_uploaded:
                manifest_entry["word_book_sentences_key"] = wbs_key
            import_manifest_books.append(manifest_entry)
            package_inputs.append((b_pure_dir, wbs_p, audio_manifests_for_zip))
            validated_book_ids.append(bid)

        # 2.5) Archive plain-text-only books (audio_versions=[], ZERO audio artifacts, still validates + archives license_evidence + uploads covers)
        for bid in sorted(ok_text_only_by_bid.keys()):
            if bid in ok_by_book_id:
                continue
            r_data, b_json_dir = ok_text_only_by_bid[bid]
            text_prefix = f"books/{bid}/text/"
            b_pure_dir = pure_text_root / bid
            _build_pure_text_dir(b_json_dir, b_pure_dir, wbs_path=None, book_id=bid, job_id=job_id)
            try:
                validate_and_collect_book(book_dir=b_pure_dir, sentences_json=None)
            except Exception as val_exc:
                err_summary = str(val_exc)
                package_errors.append(f"{bid}: {err_summary}")
                print(f"[FAIL] Pre-archive validation rejected plain-text {bid}: {err_summary}")
                for r in book_rows:
                    if r.get("book_id") == bid and r.get("status") == "ok":
                        r["status"] = "failed"
                        r["error"] = f"package_validation_failed: {err_summary}"
                continue

            existing_text = r2_list_objects(client, priv_bucket, text_prefix)
            existing_avs = r2_list_objects(client, priv_bucket, f"books/{bid}/audio_versions/")
            if existing_avs:
                err_summary = (
                    f"plain_text_overwrite_blocked_existing_audio_versions: {bid} already has "
                    f"audio_versions in R2 ({len(existing_avs)} objects); refusing to overwrite text in text_only mode"
                )
                package_errors.append(f"{bid}: {err_summary}")
                print(f"[FAIL] {err_summary}")
                for r in book_rows:
                    if r.get("book_id") == bid and r.get("status") == "ok":
                        r["status"] = "failed"
                        r["error"] = err_summary
                continue

            pure_meta_obj = json.loads((b_pure_dir / "book.json").read_text(encoding="utf-8"))
            text_evidence_key = f"{text_prefix}license_evidence.json"
            text_evidence_obj = _build_text_license_evidence(pure_meta_obj)
            if existing_text:
                stale_text_keys = list(existing_text.keys())
                r2_delete_keys(client, priv_bucket, stale_text_keys)
                print(f"[REWORK] Cleared {len(stale_text_keys)} stale object(s) under {text_prefix} before plain-text overwrite")
            r2_upload_directory(client, priv_bucket, b_pure_dir, text_prefix.rstrip("/"), workers=16)
            r2_put_json(client, priv_bucket, text_evidence_key, text_evidence_obj)
            print(f"[OK] Archived plain-text & license evidence: {text_evidence_key}")

            import_manifest_books.append({
                "book_id": bid,
                "text_prefix": text_prefix,
                "audio_versions": [],
            })
            package_inputs.append((b_pure_dir, None, {}))
            validated_book_ids.append(bid)

        # 3) Covers ONLY for validated succeeded books -> ZERO orphan covers!
        covers_uploaded = 0
        covers_missing_or_failed = 0
        cover_status_by_bid: dict[str, dict[str, Any]] = {}
        for bid in validated_book_ids:
            c_res = _process_book_cover_from_private(client, priv_bucket, static_bucket, job_id, bid, td)
            all_overwritten_keys.extend(str(k) for k in (c_res.pop("overwritten_keys", None) or []) if str(k).strip())
            cover_status_by_bid[bid] = c_res
            if c_res["status"] == "uploaded":
                covers_uploaded += 1
            else:
                covers_missing_or_failed += 1

        # 3.5) Centralized CDN cache purge across all overwritten audio + cover objects
        unique_ovw_keys = sorted(set(all_overwritten_keys))
        if len(unique_ovw_keys) > 500:
            ok_all, err_all = purge_cloudflare_everything()
            if not ok_all:
                print(f"[WARN] purge_everything failed ({err_all}); falling back to batched URL purge ({len(unique_ovw_keys)} keys)")
                _, purge_errs = purge_cloudflare_cache(unique_ovw_keys)
                if purge_errs:
                    print(f"[WARN] CDN cache purge errors ({len(purge_errs)}): {purge_errs[:5]}")
        elif unique_ovw_keys:
            _, purge_errs = purge_cloudflare_cache(unique_ovw_keys)
            if purge_errs:
                print(f"[WARN] CDN cache purge errors ({len(purge_errs)}): {purge_errs[:5]}")
        for r in book_rows:
            if r["book_id"] in cover_status_by_bid:
                r["cover"] = cover_status_by_bid[r["book_id"]]
            elif r.get("status") != "ok":
                r["cover"] = {"status": "skipped_audio_failed"}

        # 4) Fallback local ZIP matching new pure-text + audio_versions/{ver}/manifest.json layout
        import_zip_key = ""
        package_warnings: list[str] = list(package_errors)
        if package_inputs:
            zip_out = td / f"{job_id}_books.zip"
            pkg_res = run_package_batch(
                [(bdir, wbs_p) for bdir, wbs_p, _ in package_inputs],
                zip_out,
                audio_manifests_by_book={
                    bdir.name: amap for bdir, _, amap in package_inputs
                },
            )
            for fb_name, fb_err in (getattr(pkg_res, "failed_books", None) or []):
                package_warnings.append(f"{fb_name}: {fb_err}")
            import_zip_key = f"jobs/{job_id}/{job_id}_books.zip"
            r2_put_file(client, priv_bucket, import_zip_key, zip_out, content_type="application/zip")
            print(f"[OK] Packaged & archived fallback ZIP: {import_zip_key}")

        # 5) Write canonical import_manifest.json (single pull entry for LS_INTL!)
        import_manifest_key = ""
        webhook_res: dict[str, Any] = {"status": "skipped", "reason": "no_succeeded_books"}
        if import_manifest_books:
            import_manifest_key = f"jobs/{job_id}/import_manifest.json"
            r2_put_json(client, priv_bucket, import_manifest_key, {
                "schema_version": 1,
                "job_id": job_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "books": import_manifest_books,
            })
            print(f"[OK] Wrote canonical import manifest: {import_manifest_key}")
            any_ovw = any(bool(r.get("overwrite_audio")) for r in book_rows if r.get("status") == "ok")
            webhook_res = _notify_backend_webhook(
                import_manifest_key,
                job_id,
                overwrite_audio=any_ovw,
                force=bool(plan.get("book_filter")) or any_ovw,
            )
            print(f"[WEBHOOK] {webhook_res}")

        # 6) Archive final comprehensive report under jobs/{job_id}/summary.json
        succeeded_count = sum(1 for r in book_rows if r.get("status") == "ok")
        failed_count = len(book_rows) - succeeded_count
        overall_status = (
            "success" if failed_count == 0 and succeeded_count > 0
            else "partial" if succeeded_count > 0
            else "failed"
        )
        summary: dict[str, Any] = {
            "job_id": job_id,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "overall_status": overall_status,
            "succeeded_count": succeeded_count,
            "failed_count": failed_count,
            "covers_uploaded": covers_uploaded,
            "covers_missing_or_failed": covers_missing_or_failed,
            "import_manifest_key": import_manifest_key,
            "import_zip_key": import_zip_key,
            "webhook": webhook_res,
            "package_warnings": package_warnings,
            "kaggle_run_report": plan.get("kaggle_run_report") or {},
            "books": book_rows,
        }
        report_key = f"jobs/{job_id}/summary.json"
        r2_put_json(client, priv_bucket, report_key, summary)
        print(f"[OK] Final report archived: {report_key}")

        _write_step_summary(summary)

        # 7) Clean staging/{job_id}/ ONLY if everything succeeded; retain for 1-click rerun otherwise
        if failed_count == 0 and covers_missing_or_failed == 0 and not plan.get("book_filter"):
            staging_keys = list(r2_list_objects(client, priv_bucket, f"staging/{job_id}/").keys())
            if staging_keys:
                deleted = r2_delete_keys(client, priv_bucket, staging_keys)
                print(f"[CLEAN] Removed {deleted} completed staging object(s) under staging/{job_id}/")
        else:
            print(f"[KEEP] Retaining staging/{job_id}/ for rerun (failed={failed_count}, cover_issues={covers_missing_or_failed}).")

        return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
