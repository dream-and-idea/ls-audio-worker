#!/usr/bin/env python3
"""Stage 2 (process-audio): 1 runner = 1 book_id__vN (4 vCPU full saturation + /dev/shm + adaptive denoise).

Atomic guarantee:
  - Renders & validates ALL chapters + ALL sentences in local fast scratch (/dev/shm with SSD fallback).
  - ONLY after 100% pass does it upload .m4a files (16 threads) to public static bucket (static R2 bucket)
    and write clamped final JSONs + book_result.json to private bucket pending/{job_id}/results/{book_key}/.
  - On ANY failure, writes book_result.json with status='failed' and exact error without polluting static R2 bucket.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from worker.common import (
    discover_book_dirs,
    get_media_md5_salt,
    normalize_book_audio_version,
    read_book_meta,
    safe_extract_zip,
    write_compact_json,
)
from worker.prepare_audio import print_audio_summary, run_prepare_audio_for_book
from worker.r2_io import (
    AUDIO_CONTENT_TYPE,
    create_r2_client,
    get_private_bucket,
    get_static_bucket,
    r2_download_prefix,
    r2_get_file,
    r2_put_file,
    r2_upload_directory,
    r2_upload_media_map,
)


def _write_result(client, priv_bucket: str, job_id: str, book_key: str, payload: dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory(prefix="gha_res_") as td_s:
        p = Path(td_s) / "book_result.json"
        write_compact_json(p, payload)
        r2_put_file(
            client,
            priv_bucket,
            f"pending/{job_id}/results/{book_key}/book_result.json",
            p,
            content_type="application/json; charset=utf-8",
        )


def _find_target_book_dir(extract_dir: Path, book_id: str, audio_version: str, dir_name: str) -> Path:
    dirs = discover_book_dirs(extract_dir)
    if dir_name:
        for bd in dirs:
            if bd.name == dir_name:
                return bd
    for bd in dirs:
        m = read_book_meta(bd)
        bid = str(m.get("book_id") or "").strip()
        av = normalize_book_audio_version(m.get("audio_version"))
        if bid == book_id and av == audio_version:
            return bd
    raise FileNotFoundError(f"Book directory not found for {book_id}__{audio_version} (dir={dir_name})")


def main() -> int:
    t0 = time.monotonic()
    job_id = os.environ["JOB_ID"].strip()
    book_id = os.environ["BOOK_ID"].strip()
    audio_version = normalize_book_audio_version(os.environ.get("AUDIO_VERSION", "v1"))
    book_key = os.environ.get("BOOK_KEY", f"{book_id}__{audio_version}").strip()
    dir_name = os.environ.get("DIR_NAME", "").strip()
    overwrite_audio = os.environ.get("OVERWRITE_AUDIO", "false").strip().lower() == "true"
    source_prefix = os.environ.get("SOURCE_PREFIX", f"pending/{job_id}/kaggle_raw/").strip()

    workers = int(os.getenv("AUDIO_WORKERS", str(max(1, os.cpu_count() or 4))))
    salt = get_media_md5_salt()
    client = create_r2_client(max_pool_connections=32)
    priv_bucket = get_private_bucket()
    static_bucket = get_static_bucket()

    shm = Path("/dev/shm")
    shm_free_mb = (shutil.disk_usage(shm).free / (1024 * 1024)) if shm.is_dir() else 0.0
    print(
        f"[START] job={job_id} book={book_key} workers={workers} overwrite={overwrite_audio} "
        f"/dev/shm_free={shm_free_mb:.0f}MB"
    )

    try:
        with tempfile.TemporaryDirectory(prefix=f"gha_work_{book_key}_") as td_s:
            td = Path(td_s)
            raw_dir = td / "raw"
            extract_dir = td / "extracted"
            media_dir = td / "r2_media"
            media_dir.mkdir(parents=True, exist_ok=True)

            # 1. Download raw bundle from private bucket (or archive on rerun)
            downloaded = r2_download_prefix(client, priv_bucket, source_prefix, raw_dir, workers=8)
            if not downloaded:
                alt = f"archive/kaggle_raw/{job_id}/"
                downloaded = r2_download_prefix(client, priv_bucket, alt, raw_dir, workers=8)
            zips = sorted(raw_dir.glob("*.zip"))
            if not zips:
                raise RuntimeError(f"No ZIP bundle found under {source_prefix}")
            for zp in zips:
                safe_extract_zip(zp, extract_dir / zp.stem)

            target_dir = _find_target_book_dir(extract_dir, book_id, audio_version, dir_name)

            # 2. Download deduplicated word_book_sentences JSON
            sent_json = td / f"{book_id}_word_book_sentences.json"
            r2_get_file(
                client,
                priv_bucket,
                f"pending/{job_id}/word_book_sentences/{sent_json.name}",
                sent_json,
            )

            # 3. Full-core render chapters (adaptive zero-harm denoise + 2-pass loudnorm + duration clamp)
            #    and slice sentences straight from lossless master WAV (/dev/shm)
            t_audio = time.monotonic()
            res = run_prepare_audio_for_book(
                book_dir=target_dir,
                r2_media_dir=media_dir,
                salt=salt,
                include_chapters=True,
                include_sentences=True,
                sentences_json=sent_json,
                workers=workers,
                overwrite=True,
                audio_version=audio_version,
            )
            print_audio_summary(res)
            audio_sec = round(time.monotonic() - t_audio, 2)

            # 4. Atomic pass gate: ZERO partial uploads to static R2 bucket!
            ch_res = res.chapters
            sent_res = res.sentences
            if ch_res is None or sent_res is None:
                raise RuntimeError("Missing chapter or sentence audio stage result")
            if ch_res.missing_source > 0:
                raise RuntimeError(f"Missing {ch_res.missing_source} chapter audio source(s): {ch_res.warnings[:5]}")
            if sent_res.failed > 0:
                raise RuntimeError(f"Failed {sent_res.failed} sentence slice(s): {sent_res.errors[:5]}")

            # Collect all produced .m4a files
            upload_items: list[tuple[str, Path, str]] = []
            for p in sorted(media_dir.rglob("*.m4a")):
                rel_key = p.relative_to(media_dir).as_posix()
                upload_items.append((rel_key, p, AUDIO_CONTENT_TYPE))

            if not upload_items:
                raise RuntimeError("No .m4a files generated for upload")

            # 5. 16-thread upload to public static bucket (CDN purge ONLY if overwrite actually replaced existing objects)
            t_up = time.monotonic()
            up_new, up_ovw, up_skip, _ = r2_upload_media_map(
                client,
                static_bucket,
                upload_items,
                overwrite=overwrite_audio,
                workers=16,
                purge_cdn=True,
            )
            up_sec = round(time.monotonic() - t_up, 2)
            print(f"[R2] {book_key}: new={up_new} overwritten={up_ovw} skipped={up_skip} ({up_sec:.1f}s)")

            # 6. Upload clamped final book JSONs to private bucket pending/{job_id}/results/{book_key}/book_json/
            r2_upload_directory(
                client,
                priv_bucket,
                target_dir,
                f"pending/{job_id}/results/{book_key}/book_json",
                workers=16,
            )

            meta = read_book_meta(target_dir)
            payload: dict[str, Any] = {
                "book_id": book_id,
                "audio_version": audio_version,
                "book_key": book_key,
                "dir_name": target_dir.name,
                "title": str(meta.get("title") or book_id),
                "status": "ok",
                "overwrite_audio": overwrite_audio,
                "chapters_rendered": ch_res.normalized_ok,
                "chapters_expected": ch_res.total_expected,
                "sentences_sliced": sent_res.sliced_ok,
                "sentences_repaired": sent_res.normalized_ok,
                "sentences_total": sent_res.total_unique,
                "uploaded_new": up_new,
                "uploaded_overwritten": up_ovw,
                "uploaded_skipped": up_skip,
                "denoise_stats": ch_res.denoise_stats,
                "chapter_metrics": ch_res.chapter_metrics,
                "audio_sec": audio_sec,
                "upload_sec": up_sec,
                "total_sec": round(time.monotonic() - t0, 2),
                "warnings": [*ch_res.warnings[:20], *sent_res.errors[:20]],
            }
            _write_result(client, priv_bucket, job_id, book_key, payload)
            print(f"[DONE] {book_key} succeeded in {payload['total_sec']:.1f}s | denoise={ch_res.denoise_stats}")
            return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[FAIL] {book_key}: {err_msg}", file=sys.stderr)
        _write_result(
            client,
            priv_bucket,
            job_id,
            book_key,
            {
                "book_id": book_id,
                "audio_version": audio_version,
                "book_key": book_key,
                "dir_name": dir_name,
                "status": "failed",
                "error": err_msg,
                "total_sec": round(time.monotonic() - t0, 2),
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
