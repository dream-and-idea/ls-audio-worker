# ls-audio-worker

Public GitHub Actions worker for cloud audiobook audio processing (FFmpeg adaptive zero-harm denoise, 2-pass EBU R128 loudnorm, sentence slicing, cover WebP conversion, and Django import ZIP packaging).

**Security Notice**: This repository contains ONLY generic processing scripts and workflow definitions. Zero secrets, tokens, business metadata, or audio assets are stored here.

## Workflow Stages

1. **`prepare`** (1 runner): verifies Kaggle raw JSON `sha256`, downloads `config/vocab.json`, runs deduplicated `spaCy` sentence extraction, and emits an LPT-sorted Matrix.
2. **`process-audio`** (up to **20 runners × 4 vCPU = 80 vCPU**, `fail-fast: false`, no artificial soft timeout cap — uses GitHub Actions native 6h limit):
   - Strict **1 runner = 1 `book_id__vN`**;
   - Uses `/dev/shm` RAM disk (auto-fallback to SSD `/tmp`);
   - Adaptive zero-harm denoise: pristine studio recordings (`nf <= -55 dBFS` or `snr >= 40 dB && nf <= -50 dBFS`) skip `afftdn` completely (`highpass=f=80` only); light noise uses `afftdn=nr=6:tn=1`; moderate noise uses `afftdn=nr=10:tn=1`;
   - Atomic book-level pass gate before uploading `.m4a` **only** to `R2_STATIC_BUCKET_NAME` (compact `.timeline.json` files are kept strictly in private `R2_PRIVATE_BUCKET_NAME` to protect GPU alignment outputs).
3. **`aggregate`** (`if: always()`): splits canonical pure text (`books/<book_id>/text/`) and per-version archives (`books/<book_id>/audio_versions/<ver>/`), transfers covers from private R2 to static R2 **only for succeeded books** (zero orphan covers), emits `jobs/<job_id>/import_manifest.json` + fallback `<job_id>_books.zip` + `summary.json`, optionally sends an HMAC-SHA256 webhook to `LS_INTL`, and cleans `staging/<job_id>/` when 100% succeeded.

## Required GitHub Actions Secrets

- `R2_ENDPOINT_URL`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_STATIC_BUCKET_NAME`
- `R2_STATIC_PUBLIC_DOMAIN`
- `R2_PRIVATE_BUCKET_NAME`
- `MEDIA_MD5_SALT`
- `CF_ZONE_ID`
- `CF_API_TOKEN`

### Optional Auto-Import Webhook Secrets

- `BACKEND_WEBHOOK_URL`
- `BOOK_IMPORT_TOKEN`

## Limits & Retry Notes

- **Matrix cap**: GitHub Actions allows at most **256 jobs per matrix**; keep each batch at `<= 200` book-version items (`max-parallel: 20`, 4 vCPU each = 80 vCPU burst).
- **Network retries & isolation**: `botocore` uses adaptive retries (`max_attempts=5`), CDN purge retries 3 times, `fail-fast: false` isolates per-book failures, and `aggregate` keeps `staging/<job_id>/` whenever any item fails so you can rerun with `book_filter`.
- **Webhook**: Leave `BACKEND_WEBHOOK_URL` / `BOOK_IMPORT_TOKEN` unset during local dev (manual pull in `LS_INTL` Admin UI `/fn/book-import/`). Set both secrets when deploying to production for HMAC-SHA256 auto-import.

## Manual Single-Book Rerun

Open **Actions → Process Audiobook Batch → Run workflow**, enter `job_id`, and optionally set `book_filter` (e.g. `b15` or `b15__v1`).
