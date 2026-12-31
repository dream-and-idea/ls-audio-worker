# ls-audio-worker

Public GitHub Actions worker for cloud audiobook audio processing (FFmpeg adaptive zero-harm denoise, 2-pass EBU R128 loudnorm, sentence slicing, multi-part seam regression gate, cover WebP conversion, and Django import archive packaging).

**Security Notice**: This repository contains ONLY generic processing scripts and workflow definitions. Zero secrets, tokens, business metadata, or audio assets are stored here.

## Workflow Stages

1. **`prepare`** (`worker/job_prepare.py`, 1 runner):
   - Verifies Kaggle raw JSON `sha256`, downloads `config/vocab.json`, runs deduplicated `spaCy` sentence extraction, and emits an LPT-sorted matrix.
   - Preserves canonical `books/<book_id>/text/word_book_sentences.json` for `reused_existing_text=true` repair/backfill jobs (even when `overwrite_audio=true` on `v1`).
   - When `book_filter` is set, merges with existing `staging/<job_id>/job_plan.json` so previously succeeded books remain intact for aggregation.
2. **`process-audio`** (`worker/job_process_book.py` + `worker/prepare_audio.py`, up to **20 runners × 4 vCPU = 80 vCPU**, `fail-fast: false`, native 6h limit):
   - Strict **1 runner = 1 `book_id__vN`**.
   - Dynamic `/dev/shm` scratch allocation and `probe_timeout` sizing for ultra-long single chapters (auto-fallback to SSD `/tmp`).
   - Adaptive zero-harm denoise: pristine studio recordings (`nf <= -55 dBFS` or `snr >= 40 dB && nf <= -50 dBFS`) skip `afftdn` (`highpass=f=80` only); light noise uses `afftdn=nr=6:tn=1`; moderate noise uses `afftdn=nr=10:tn=1`; 2-pass `-14.0 LUFS / -2.8 dBTP` loudness normalization.
   - Zero-duration (`end_ms <= start_ms`) or ultra-short (`<= 0.05s`) unvoiced sentences (e.g., footnotes/epigraphs exposed after clean seam stripping) are logged with `[WARN]` and marked `skipped` (recorded in `streamed_sids`, never failing the whole book or falling back to re-decode).
   - **Multi-part seam regression gate** (`_audit_book_seams()`): blocks upload if any internal seam on a multi-part chapter (`len(trim_segments) >= 2`) has an unaligned gap or stretched word `> 10s`; writes `seam_audit` into `report.json`.
   - Atomic book-level pass gate before uploading `.m4a` **only** to `R2_STATIC_BUCKET_NAME` (compact `.timeline.json` files stay strictly in private `R2_PRIVATE_BUCKET_NAME`).
3. **`aggregate`** (`worker/job_aggregate.py`, `if: always()`):
   - Splits canonical pure text (`books/<book_id>/text/`, stripping transient `seam_cuts`) and per-version archives (`books/<book_id>/audio_versions/<ver>/`).
   - Transfers/encodes 6 WebP covers **only for succeeded books** (reuses existing complete static covers when no new raw covers were staged).
   - Centralizes Cloudflare CDN cache purge (falls back to `purge_everything` when >500 keys).
   - Emits `jobs/<job_id>/import_manifest.json` + fallback `<job_id>_books.zip` + `summary.json`, optionally sends an HMAC-SHA256 webhook to `LS_INTL`, and cleans `staging/<job_id>/` when 100% succeeded without `book_filter`.

## Required GitHub Actions Secrets

- `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`
- `R2_STATIC_BUCKET_NAME`, `R2_STATIC_PUBLIC_DOMAIN`, `R2_PRIVATE_BUCKET_NAME`
- `MEDIA_MD5_SALT`, `CF_ZONE_ID`, `CF_API_TOKEN`
- Optional auto-import webhook: `BACKEND_WEBHOOK_URL`, `BOOK_IMPORT_TOKEN`

## Image Rebuild & Triggering Reruns

- Pushing changes to `Dockerfile`, `requirements.txt`, `worker/**`, or `.github/workflows/build-image.yml` on `main` automatically rebuilds `ghcr.io/<owner>/ls-audio-worker:latest`. **Wait for `Build Worker Image` to succeed before triggering `process-books.yml`.**
- **Matrix cap**: GitHub Actions allows at most **256 jobs per matrix**; keep batches at `<= 200` book-version items.
- **Triggering partial reruns (after a failure with `staging/<job_id>/` intact)**:
  - **API (`GITHUB_PAT` with `contents: write`)**: use `repository_dispatch` (`POST /repos/<owner>/<repo>/dispatches` with `{"event_type": "book_batch_ready", "client_payload": {"job_id": "<job_id>", "book_filter": "b26,b5"}}`). Note that `workflow_dispatch` returns HTTP `403` for PATs without `actions: write`.
  - **GitHub Web UI**: **Actions → Process Audiobook Batch → Run workflow**, enter `job_id`, and optionally set `book_filter` (comma-separated `book_id` or `book_id__vN`).
