#!/usr/bin/env python3
"""Stage 3 (aggregate): validate & package _books.zip, transfer covers from private R2 to static R2, archive permanently.

Design rules:
  - Runs with `if: always()` even if some Matrix books failed, so succeeded books are always delivered!
  - Covers are fetched ONLY from private R2 (pending/{job_id}/covers_raw/{book_id}/ or archive/covers_raw/{job_id}/{book_id}/)
    and ONLY for books whose audio succeeded -> ZERO orphan covers in static R2 bucket!
  - Missing or failed cover NEVER fails the book; it is recorded cleanly in summary.json & Step Summary.
  - Permanent archive in private bucket:
      * archive/books_json/{job_id}/{book_key}/
      * archive/word_book_sentences/{job_id}/{book_id}_word_book_sentences.json
      * archive/import_zips/{job_id}/{job_id}_books.zip
      * archive/covers_raw/{job_id}/{book_id}/
      * archive/reports/{job_id}_summary.json
  - Cleans pending/{job_id}/ objects ONLY when ALL books in the job succeeded (keeps failed books for instant rerun).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from worker.common import (
    COVER_LANGS,
    parse_audio_version_num,
    write_compact_json,
)
from worker.package_book import run_package_batch
from worker.prepare_covers import IMAGE_EXTS, prepare_covers_for_book
from worker.r2_io import (
    COVER_CONTENT_TYPE,
    create_r2_client,
    get_private_bucket,
    get_static_bucket,
    r2_delete_keys,
    r2_download_prefix,
    r2_get_file,
    r2_list_objects,
    r2_put_file,
    r2_upload_directory,
    r2_upload_media_map,
)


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
    pending_pref = f"pending/{job_id}/covers_raw/{book_id}/"
    arch_pref = f"archive/covers_raw/{job_id}/{book_id}/"

    downloaded = r2_download_prefix(client, priv_bucket, pending_pref, raw_cov_dir, workers=4)
    src_pref = pending_pref
    if not downloaded:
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
        up_new, up_ovw, _, _ = r2_upload_media_map(
            client,
            static_bucket,
            items,
            overwrite=True,
            workers=6,
            purge_cdn=True,
        )
        # Archive raw cover sources permanently in private bucket
        if src_pref == pending_pref:
            r2_upload_directory(client, priv_bucket, raw_cov_dir, arch_pref.rstrip("/"), workers=4)
        return {
            "status": "uploaded",
            "new": up_new,
            "overwritten": up_ovw,
            "warnings": cov_res.warnings,
        }
    except Exception as exc:
        return {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}


def _write_step_summary(summary: dict[str, Any]) -> None:
    path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if not path:
        return
    lines = [
        f"## Book Pipeline Report — `{summary['job_id']}`",
        "",
        f"- **Status**: `{summary['overall_status']}`",
        f"- **Succeeded**: {summary['succeeded_count']} | **Failed**: {summary['failed_count']} | **Covers Uploaded**: {summary['covers_uploaded']} | **Covers Missing/Failed**: {summary['covers_missing_or_failed']}",
        f"- **Import ZIP**: `{summary.get('import_zip_key') or 'N/A'}`",
        "",
        "| Book | Version | Audio | Denoise (none/gentle/mod) | Cover | Time | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in summary.get("books") or []:
        dn = r.get("denoise_stats") or {}
        dn_str = f"{dn.get('none', 0)}/{dn.get('gentle', 0)}/{dn.get('moderate', 0)}" if dn else "-"
        cov = r.get("cover") or {}
        cov_s = cov.get("status", "-")
        t_s = f"{r.get('total_sec', 0):.0f}s" if r.get("total_sec") else "-"
        note = r.get("error") or cov.get("message") or ""
        lines.append(f"| `{r['book_id']}` | `{r['audio_version']}` | `{r['status']}` | `{dn_str}` | `{cov_s}` | {t_s} | {note[:120]} |")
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
        plan_objs = r2_list_objects(client, priv_bucket, f"pending/{job_id}/job_plan.json")
        if f"pending/{job_id}/job_plan.json" not in plan_objs:
            raise RuntimeError(f"Missing pending/{job_id}/job_plan.json")
        r2_get_file(client, priv_bucket, f"pending/{job_id}/job_plan.json", plan_path)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        plan_items: list[dict[str, Any]] = plan.get("items") or []

        # Collect book results + clamped JSONs
        results_dir = td / "results"
        r2_download_prefix(client, priv_bucket, f"pending/{job_id}/results/", results_dir, workers=16)
        sent_dir = td / "word_book_sentences"
        r2_download_prefix(client, priv_bucket, f"pending/{job_id}/word_book_sentences/", sent_dir, workers=8)

        book_rows: list[dict[str, Any]] = []
        ok_by_book_id: dict[str, list[tuple[int, dict[str, Any], Path]]] = {}

        for it in plan_items:
            bk = it["book_key"]
            bid = it["book_id"]
            av = it["audio_version"]
            res_file = results_dir / bk / "book_result.json"
            if not res_file.is_file():
                book_rows.append({
                    "book_id": bid,
                    "audio_version": av,
                    "book_key": bk,
                    "status": "failed",
                    "error": "Runner exited without writing book_result.json",
                })
                continue
            r_data = json.loads(res_file.read_text(encoding="utf-8"))
            if r_data.get("status") == "ok":
                b_json_dir = results_dir / bk / "book_json"
                # Archive final clamped JSON permanently to archive/books_json/{job_id}/{bk}/
                r2_upload_directory(
                    client,
                    priv_bucket,
                    b_json_dir,
                    f"archive/books_json/{job_id}/{bk}",
                    workers=16,
                )
                ok_by_book_id.setdefault(bid, []).append((parse_audio_version_num(av), r_data, b_json_dir))
            book_rows.append(r_data)

        # Archive deduplicated word_book_sentences permanently
        for sp in sorted(sent_dir.glob("*.json")):
            r2_put_file(
                client,
                priv_bucket,
                f"archive/word_book_sentences/{job_id}/{sp.name}",
                sp,
                content_type="application/json; charset=utf-8",
            )

        # Transfer covers from private bucket -> static bucket ONLY for succeeded books!
        covers_uploaded = 0
        covers_missing_or_failed = 0
        cover_status_by_bid: dict[str, dict[str, Any]] = {}
        for bid in sorted(ok_by_book_id.keys()):
            c_res = _process_book_cover_from_private(client, priv_bucket, static_bucket, job_id, bid, td)
            cover_status_by_bid[bid] = c_res
            if c_res["status"] == "uploaded":
                covers_uploaded += 1
            else:
                covers_missing_or_failed += 1
        for r in book_rows:
            if r["book_id"] in cover_status_by_bid:
                r["cover"] = cover_status_by_bid[r["book_id"]]
            elif r.get("status") != "ok":
                r["cover"] = {"status": "skipped_audio_failed"}

        # Package primary version (lowest version_num, e.g. v1) per succeeded book_id into <job_id>_books.zip
        package_inputs: list[tuple[Path, Path | None]] = []
        for bid in sorted(ok_by_book_id.keys()):
            versions_sorted = sorted(ok_by_book_id[bid], key=lambda x: x[0])
            _, _, primary_dir = versions_sorted[0]
            sp = sent_dir / f"{bid}_word_book_sentences.json"
            package_inputs.append((primary_dir, sp if sp.is_file() else None))

        import_zip_key = ""
        package_warnings: list[str] = []
        if package_inputs:
            zip_out = td / f"{job_id}_books.zip"
            pkg_res = run_package_batch(package_inputs, zip_out)
            package_warnings = list(getattr(pkg_res, "warnings", []) or [])
            import_zip_key = f"archive/import_zips/{job_id}/{job_id}_books.zip"
            r2_put_file(client, priv_bucket, import_zip_key, zip_out, content_type="application/zip")
            print(f"[OK] Packaged & archived import ZIP: {import_zip_key}")

        # Build & archive final comprehensive report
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
            "import_zip_key": import_zip_key,
            "package_warnings": package_warnings,
            "kaggle_run_report": plan.get("kaggle_run_report") or {},
            "books": book_rows,
        }
        report_path = td / f"{job_id}_summary.json"
        write_compact_json(report_path, summary)
        report_key = f"archive/reports/{job_id}_summary.json"
        r2_put_file(client, priv_bucket, report_key, report_path, content_type="application/json; charset=utf-8")
        print(f"[OK] Final report archived: {report_key}")

        _write_step_summary(summary)

        # Clean pending/{job_id}/ ONLY if everything succeeded; otherwise keep for 1-click rerun (7d lifecycle cleans up)
        if failed_count == 0 and covers_missing_or_failed == 0 and not plan.get("book_filter"):
            pending_keys = list(r2_list_objects(client, priv_bucket, f"pending/{job_id}/").keys())
            if pending_keys:
                deleted = r2_delete_keys(client, priv_bucket, pending_keys)
                print(f"[CLEAN] Removed {deleted} completed staging object(s) under pending/{job_id}/")
        else:
            print(f"[KEEP] Retaining pending/{job_id}/ for rerun (failed={failed_count}, cover_issues={covers_missing_or_failed}).")

        return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
