# ls-audio-worker

Public GitHub Actions worker for cloud audiobook audio processing (FFmpeg adaptive zero-harm denoise, 2-pass EBU R128 loudnorm, sentence slicing, cover WebP conversion, and Django import ZIP packaging).

**Security Notice**: This repository contains ONLY generic processing scripts and workflow definitions. Zero secrets, tokens, business metadata, or audio assets are stored here.

## Workflow Stages

1. **`prepare`** (1 runner, 30 min cap): verifies Kaggle raw JSON `sha256`, downloads `config/vocab.json`, runs deduplicated `spaCy` sentence extraction, and emits an LPT-sorted Matrix.
2. **`process-audio`** (up to **20 runners × 4 vCPU = 80 vCPU**, `timeout-minutes: 330`, `fail-fast: false`):
   - Strict **1 runner = 1 `book_id__vN`**;
   - Uses `/dev/shm` RAM disk (auto-fallback to SSD `/tmp`);
   - Adaptive zero-harm denoise: pristine studio recordings (`nf <= -55 dBFS` or `snr >= 40 dB && nf <= -50 dBFS`) skip `afftdn` completely (`highpass=f=80` only); light noise uses `afftdn=nr=6:tn=1`; moderate noise uses `afftdn=nr=10:tn=1`;
   - Atomic book-level pass gate before uploading `.m4a` to `R2_STATIC_BUCKET_NAME`.
3. **`aggregate`** (`if: always()`, 45 min cap): transfers covers from private R2 to static R2 **only for succeeded books** (missing/failed covers are logged in the report without failing the book), packages `<job_id>_books.zip`, permanently archives all final JSONs & reports into private R2 `archive/`, and cleans `pending/<job_id>/` when 100% succeeded.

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

## Manual Single-Book Rerun

Open **Actions → Process Audiobook Batch → Run workflow**, enter `job_id`, and optionally set `book_filter` (e.g. `b15` or `b15__v1`).
