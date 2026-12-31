#!/usr/bin/env python3
"""Stage 2 (process-audio): 1 runner = 1 book_id__vN (4 vCPU full saturation + /dev/shm + adaptive denoise).

Canonical outputs:
  - Static R2 bucket (ls-intl-static, PUBLIC):
      * book_audio/{book_id}/{version}/{md5}.m4a
      * book_sentence_audio/{book_id}/{version}/{md5}.m4a
      (NOTE: .timeline.json is NEVER uploaded to public static R2 to protect GPU alignment assets!)
  - Private R2 staging (staging/{job_id}/results/{book_key}/ -> archived to ls-intl-pipeline/books/{book_id}/audio_versions/{version}/):
      * book_result.json
      * timelines/{chapter_id}.timeline.json  (served via LS_INTL encrypted auth API only)
      * book_json/ (clamped full book JSONs; aggregate splits pure text + per-version gpu_cache)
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

from worker.audio_standard import pick_scratch_root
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
    r2_get_json,
    r2_put_json,
    r2_upload_directory,
    r2_upload_media_map,
)


def _write_result(client, priv_bucket: str, job_id: str, book_key: str, payload: dict[str, Any]) -> None:
    r2_put_json(client, priv_bucket, f"staging/{job_id}/results/{book_key}/book_result.json", payload)


def _find_target_book_dir(extract_dir: Path, book_id: str, audio_version: str, dir_name: str) -> Path:
    dirs = discover_book_dirs(extract_dir)
    # 优先严格匹配 (book_id, audio_version)，且若 dir_name 也一致则最优先，杜绝多版本同名目录错配
    if dir_name:
        for bd in dirs:
            if bd.name != dir_name:
                continue
            m = read_book_meta(bd)
            bid = str(m.get("book_id") or "").strip()
            av = normalize_book_audio_version(m.get("audio_version"))
            if bid == book_id and av == audio_version:
                return bd
    for bd in dirs:
        m = read_book_meta(bd)
        bid = str(m.get("book_id") or "").strip()
        av = normalize_book_audio_version(m.get("audio_version"))
        if bid == book_id and av == audio_version:
            return bd
    raise FileNotFoundError(f"Book directory not found for {book_id}__{audio_version} (dir={dir_name})")


def _build_compact_timeline_json(
    book_id: str,
    chapter_id: str,
    audio_version: str,
    ch_data: dict[str, Any],
) -> dict[str, Any]:
    """Build pure compact timing JSON strictly matching LS_INTL docs/图书多版本音频与私有桶规范.md §4.2."""
    p_map: dict[str, list[int]] = {}
    s_map: dict[str, dict[str, Any]] = {}
    for p in ch_data.get("paragraphs") or []:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("paragraph_id") or "").strip()
        ps, pe = p.get("start_ms"), p.get("end_ms")
        if pid and isinstance(ps, int) and isinstance(pe, int):
            p_map[pid] = [ps, pe]
        for s in p.get("sentences") or []:
            if not isinstance(s, dict):
                continue
            sid = str(s.get("sentence_id") or "").strip()
            ss, se = s.get("start_ms"), s.get("end_ms")
            if not sid or not isinstance(ss, int) or not isinstance(se, int):
                continue
            words_compact: list[list[Any]] = []
            for w in s.get("words") or []:
                if not isinstance(w, dict):
                    continue
                ws, we, wt = w.get("s"), w.get("e"), w.get("t")
                if isinstance(ws, int) and isinstance(we, int) and isinstance(wt, str):
                    words_compact.append([ws, we, wt])
            s_map[sid] = {"r": [ss, se], "w": words_compact}
    return {
        "v": 1,
        "book_id": book_id,
        "chapter_id": chapter_id,
        "audio_version": audio_version,
        "duration_ms": int(ch_data.get("duration_ms") or 0),
        "p": p_map,
        "s": s_map,
    }


def _export_book_timelines(
    book_dir: Path,
    book_id: str,
    audio_version: str,
    out_timeline_dir: Path,
) -> tuple[int, list[dict[str, Any]]]:
    """Generate .timeline.json for every chapter/extra with duration_ms > 0 (PRIVATE bucket only).

    Returns:
      - timeline_count: number of generated timeline JSON files
      - chapter_manifest_rows: [{"chapter_id", "duration_ms", "has_timeline", "has_sentence_audio"}, ...]
    """
    meta = read_book_meta(book_dir)
    out_timeline_dir.mkdir(parents=True, exist_ok=True)
    timeline_count = 0
    manifest_rows: list[dict[str, Any]] = []

    sections = [("chapter", c) for c in (meta.get("chapters") or [])]
    sections += [("extra", e) for e in (meta.get("extras") or [])]
    for sec_type, item in sections:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("chapter_id") if sec_type == "chapter" else item.get("extra_id") or "").strip()
        rel = str(item.get("json_file") or "").strip()
        if not cid or not rel:
            continue
        jp = book_dir / Path(*rel.replace("\\", "/").split("/"))
        dur_ms = int(item.get("duration_ms") or 0)
        has_timeline = False
        if jp.is_file() and dur_ms > 0:
            ch_data = json.loads(jp.read_text(encoding="utf-8"))
            real_dur = int(ch_data.get("duration_ms") or dur_ms)
            dur_ms = real_dur
            if real_dur > 0:
                tl_payload = _build_compact_timeline_json(book_id, cid, audio_version, ch_data)
                tl_path = out_timeline_dir / f"{cid}.timeline.json"
                write_compact_json(tl_path, tl_payload)
                timeline_count += 1
                has_timeline = True
        manifest_rows.append({
            "chapter_id": cid,
            "duration_ms": dur_ms,
            "has_timeline": has_timeline,
            "has_sentence_audio": (sec_type == "chapter" and dur_ms > 0),
        })
    return timeline_count, manifest_rows


def _audit_book_seams(book_dir: Path, hole_threshold_ms: int = 10_000) -> dict[str, Any]:
    """Audit internal seams on multi-part chapters (len(trim_segments) >= 2).

    Flags any internal seam where final word timestamps exhibit:
      - an unaligned gap > hole_threshold_ms straddling the seam (±500ms), or
      - a single word stretched > hole_threshold_ms across the seam (±500ms).
    """
    meta = read_book_meta(book_dir)
    multi_part_chapters = 0
    total_seams = 0
    leaked_seams: list[dict[str, Any]] = []
    chapter_rows: list[dict[str, Any]] = []

    for item in (meta.get("chapters") or []):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("chapter_id") or "").strip()
        rel = str(item.get("json_file") or "").strip()
        if not cid or not rel:
            continue
        jp = book_dir / Path(*rel.replace("\\", "/").split("/"))
        if not jp.is_file():
            continue
        ch_data = json.loads(jp.read_text(encoding="utf-8"))
        trim_segments = ch_data.get("trim_segments")
        if not isinstance(trim_segments, list) or len(trim_segments) < 2:
            continue

        multi_part_chapters += 1
        seam_offsets_ms: list[int] = []
        cum_ms = 0
        for sg in trim_segments[:-1]:
            if not isinstance(sg, dict):
                continue
            dur = max(0, int(sg.get("end_ms", 0)) - int(sg.get("start_ms", 0)))
            cum_ms += dur
            seam_offsets_ms.append(cum_ms)
        total_seams += len(seam_offsets_ms)

        words: list[tuple[int, int, str]] = []
        for p in ch_data.get("paragraphs") or []:
            if not isinstance(p, dict):
                continue
            for s in p.get("sentences") or []:
                if not isinstance(s, dict):
                    continue
                for w in s.get("words") or []:
                    if not isinstance(w, dict):
                        continue
                    ws, we = w.get("s"), w.get("e")
                    if isinstance(ws, int) and isinstance(we, int):
                        words.append((ws, we, str(w.get("t") or "")))
        words.sort(key=lambda x: (x[0], x[1]))

        ch_leaks: list[dict[str, Any]] = []
        for seam_idx, seam_ms in enumerate(seam_offsets_ms):
            for i, (ws, we, wt) in enumerate(words):
                if ws <= seam_ms + 500 and we >= seam_ms - 500 and (we - ws) > hole_threshold_ms:
                    leak = {
                        "chapter_id": cid,
                        "seam_index": seam_idx,
                        "seam_ms": seam_ms,
                        "kind": "stretched_word",
                        "hole_ms": we - ws,
                        "detail": f"word={wt!r} [{ws},{we}]",
                    }
                    ch_leaks.append(leak)
                    leaked_seams.append(leak)
                    break
                if i + 1 < len(words):
                    ns, _ne, nt = words[i + 1]
                    if we <= seam_ms + 500 and ns >= seam_ms - 500 and (ns - we) > hole_threshold_ms:
                        leak = {
                            "chapter_id": cid,
                            "seam_index": seam_idx,
                            "seam_ms": seam_ms,
                            "kind": "gap",
                            "hole_ms": ns - we,
                            "detail": f"{wt!r}->{nt!r} [{we},{ns}]",
                        }
                        ch_leaks.append(leak)
                        leaked_seams.append(leak)
                        break

        chapter_rows.append({
            "chapter_id": cid,
            "segment_count": len(trim_segments),
            "seam_offsets_ms": seam_offsets_ms,
            "seam_cuts": list(ch_data.get("seam_cuts") or []),
            "leaked_seams": ch_leaks,
        })

    return {
        "hole_threshold_ms": hole_threshold_ms,
        "multi_part_chapters": multi_part_chapters,
        "total_seams": total_seams,
        "leaked_seams": leaked_seams,
        "chapters": chapter_rows,
    }


def main() -> int:
    t0 = time.monotonic()
    seam_audit: dict[str, Any] | None = None
    job_id = os.environ["JOB_ID"].strip()
    book_id = os.environ["BOOK_ID"].strip()
    audio_version = normalize_book_audio_version(os.environ.get("AUDIO_VERSION", "v1"))
    book_key = os.environ.get("BOOK_KEY", f"{book_id}__{audio_version}").strip()
    dir_name = os.environ.get("DIR_NAME", "").strip()
    overwrite_audio = os.environ.get("OVERWRITE_AUDIO", "false").strip().lower() == "true"
    source_prefix = os.environ.get("SOURCE_PREFIX", f"staging/{job_id}/kaggle_raw/").strip()

    workers = int(os.getenv("AUDIO_WORKERS", str(max(1, os.cpu_count() or 4))))
    salt = get_media_md5_salt()
    client = create_r2_client(max_pool_connections=32)
    priv_bucket = get_private_bucket()
    static_bucket = get_static_bucket()

    scratch = pick_scratch_root(min_free_bytes=2_500_000_000)
    shm_free_mb = (shutil.disk_usage(scratch).free / (1024 * 1024))
    print(
        f"[START] job={job_id} book={book_key} workers={workers} overwrite={overwrite_audio} "
        f"scratch={scratch} free={shm_free_mb:.0f}MB"
    )

    try:
        with tempfile.TemporaryDirectory(prefix=f"gha_work_{book_key}_", dir=str(scratch)) as td_s:
            td = Path(td_s)
            raw_dir = td / "raw"
            extract_dir = td / "extracted"
            media_dir = td / "r2_media"
            timeline_dir = td / "timelines"
            media_dir.mkdir(parents=True, exist_ok=True)

            # 1. Download raw bundle from private staging
            downloaded = r2_download_prefix(client, priv_bucket, source_prefix, raw_dir, workers=8)
            if not downloaded:
                raise RuntimeError(f"No ZIP bundle found under {source_prefix}")
            zips = sorted(raw_dir.glob("*.zip"))
            if not zips:
                raise RuntimeError(f"No ZIP bundle found under {source_prefix}")
            for zp in zips:
                safe_extract_zip(zp, extract_dir / zp.stem)

            target_dir = _find_target_book_dir(extract_dir, book_id, audio_version, dir_name)
            # 立即释放 /dev/shm 与磁盘：删除原始压缩包与其他无关书籍目录
            shutil.rmtree(raw_dir, ignore_errors=True)
            target_resolved = target_dir.resolve()
            for sibling_bd in discover_book_dirs(extract_dir):
                sib_resolved = sibling_bd.resolve()
                if (
                    sib_resolved != target_resolved
                    and sib_resolved not in target_resolved.parents
                    and target_resolved not in sib_resolved.parents
                ):
                    shutil.rmtree(sibling_bd, ignore_errors=True)

            # Load optional audio attribution metadata from job_plan.json
            audio_meta: dict[str, Any] = {}
            try:
                plan = r2_get_json(client, priv_bucket, f"staging/{job_id}/job_plan.json")
                if isinstance(plan, dict):
                    audio_meta = dict((plan.get("audio_meta_by_key") or {}).get(book_key) or {})
            except Exception:
                pass

            # 2. Download deduplicated word_book_sentences JSON
            sent_json = td / f"{book_id}_word_book_sentences.json"
            r2_get_file(
                client,
                priv_bucket,
                f"staging/{job_id}/word_book_sentences/{sent_json.name}",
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
            if ch_res.normalized_ok < ch_res.total_expected:
                raise RuntimeError(
                    f"Chapter render incomplete ({ch_res.normalized_ok}/{ch_res.total_expected}): {ch_res.warnings[:5]}"
                )
            if sent_res.failed > 0:
                raise RuntimeError(f"Failed {sent_res.failed} sentence slice(s): {sent_res.errors[:5]}")

            # 4.5 Build compact pure-timing .timeline.json files (stored EXCLUSIVELY in private bucket)
            timelines_count, chapter_manifest_rows = _export_book_timelines(
                target_dir, book_id, audio_version, timeline_dir
            )

            # 4.6 Regression gate: block multi-part chapters with >10s unaligned seam holes before public upload
            seam_audit = _audit_book_seams(target_dir, hole_threshold_ms=10_000)
            if seam_audit["multi_part_chapters"] > 0:
                print(
                    f"[SeamAudit] {book_key}: multi_part_chapters={seam_audit['multi_part_chapters']} "
                    f"total_seams={seam_audit['total_seams']} leaked={len(seam_audit['leaked_seams'])}"
                )
            if seam_audit["leaked_seams"]:
                leaks = seam_audit["leaked_seams"]
                raise RuntimeError(
                    f"Seam audit gate blocked {book_key}: {len(leaks)} internal seam hole(s) > 10s detected: {leaks[:3]}"
                )

            # Collect produced .m4a files ONLY (never upload .timeline.json to public static bucket)
            upload_items: list[tuple[str, Path, str]] = []
            for p in sorted(media_dir.rglob("*.m4a")):
                rel_key = p.relative_to(media_dir).as_posix()
                upload_items.append((rel_key, p, AUDIO_CONTENT_TYPE))

            if not upload_items:
                raise RuntimeError("No .m4a files generated for upload")

            # 5. 16-thread upload to public static bucket (defer CDN purge to job_aggregate for centralized batching)
            t_up = time.monotonic()
            up_new, up_ovw, up_skip, overwritten_keys = r2_upload_media_map(
                client,
                static_bucket,
                upload_items,
                overwrite=overwrite_audio,
                workers=16,
                purge_cdn=False,
            )
            up_sec = round(time.monotonic() - t_up, 2)
            print(f"[R2] {book_key}: new={up_new} overwritten={up_ovw} skipped={up_skip} timelines_private={timelines_count} ({up_sec:.1f}s)")

            # 6. Upload timelines + clamped final book JSONs (including cache/) to private staging
            if timeline_dir.is_dir():
                r2_upload_directory(
                    client,
                    priv_bucket,
                    timeline_dir,
                    f"staging/{job_id}/results/{book_key}/timelines",
                    workers=16,
                )
            r2_upload_directory(
                client,
                priv_bucket,
                target_dir,
                f"staging/{job_id}/results/{book_key}/book_json",
                workers=16,
            )

            meta = read_book_meta(target_dir)
            total_dur_ms = int(sum(int(c.get("duration_ms") or 0) for c in chapter_manifest_rows))
            payload: dict[str, Any] = {
                "book_id": book_id,
                "audio_version": audio_version,
                "book_key": book_key,
                "dir_name": target_dir.name,
                "title": str(meta.get("title") or book_id),
                "status": "ok",
                "overwrite_audio": overwrite_audio,
                "reused_existing_text": bool(meta.get("reused_existing_text", False)),
                "chapters_rendered": ch_res.normalized_ok,
                "chapters_expected": ch_res.total_expected,
                "sentences_sliced": sent_res.sliced_ok,
                "sentences_repaired": sent_res.normalized_ok,
                "sentences_total": sent_res.total_unique,
                "timelines_archived": timelines_count,
                "total_duration_ms": total_dur_ms,
                "chapter_manifest_rows": chapter_manifest_rows,
                "audio_meta": audio_meta,
                "uploaded_new": up_new,
                "uploaded_overwritten": up_ovw,
                "uploaded_skipped": up_skip,
                "overwritten_keys": overwritten_keys,
                "denoise_stats": ch_res.denoise_stats,
                "chapter_metrics": ch_res.chapter_metrics,
                "seam_audit": seam_audit,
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
        fail_payload: dict[str, Any] = {
            "book_id": book_id,
            "audio_version": audio_version,
            "book_key": book_key,
            "dir_name": dir_name,
            "status": "failed",
            "error": err_msg,
            "total_sec": round(time.monotonic() - t0, 2),
        }
        if seam_audit is not None:
            fail_payload["seam_audit"] = seam_audit
        _write_result(
            client,
            priv_bucket,
            job_id,
            book_key,
            fail_payload,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
