"""Cloudflare R2 S3 client & Cloudflare CDN cache purge helpers for cloud workers.

Security rules (public repo):
  - Never print secrets, account IDs, endpoints, salt values, or full public URLs containing sensitive tokens.
  - Strictly separate the private pipeline bucket (R2_PRIVATE_BUCKET_NAME) from the public static bucket (R2_STATIC_BUCKET_NAME).
  - Never write book media into any bucket containing 'dynamic' in its name.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
import requests
from botocore.config import Config
from botocore.exceptions import ClientError

AUDIO_CONTENT_TYPE = "audio/mp4"
COVER_CONTENT_TYPE = "image/webp"
JSON_CONTENT_TYPE = "application/json; charset=utf-8"
MEDIA_CACHE_CONTROL = "public, max-age=2592000, no-transform"
PURGE_BATCH_SIZE = 30


def get_static_bucket() -> str:
    bucket = os.getenv("R2_STATIC_BUCKET_NAME", "").strip()
    if not bucket:
        raise ValueError("Missing required env var R2_STATIC_BUCKET_NAME")
    if "dynamic" in bucket.lower():
        raise ValueError("Refusing to write static book media into a dynamic bucket")
    return bucket


def get_private_bucket() -> str:
    bucket = os.getenv("R2_PRIVATE_BUCKET_NAME", "").strip()
    if not bucket:
        raise ValueError("Missing required env var R2_PRIVATE_BUCKET_NAME")
    return bucket


def get_static_public_base_url() -> str:
    domain = os.getenv("R2_STATIC_PUBLIC_DOMAIN", "").strip()
    if not domain:
        raise ValueError("Missing required env var R2_STATIC_PUBLIC_DOMAIN")
    if not domain.startswith(("http://", "https://")):
        domain = f"https://{domain}"
    return domain.rstrip("/")


def create_r2_client(max_pool_connections: int = 32):
    endpoint = os.getenv("R2_ENDPOINT_URL", "").strip()
    access_key = os.getenv("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
    if not endpoint or not access_key or not secret_key:
        raise ValueError("Missing R2_ENDPOINT_URL / R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY")
    cfg = Config(
        signature_version="s3v4",
        region_name="auto",
        max_pool_connections=max(8, max_pool_connections),
        retries={"max_attempts": 5, "mode": "adaptive"},
        connect_timeout=15,
        read_timeout=120,
    )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=cfg,
    )


def r2_list_objects(client, bucket: str, prefix: str) -> dict[str, int]:
    """Return {key: size} for all objects under prefix."""
    found: dict[str, int] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents") or []:
            k = obj.get("Key")
            if k:
                found[str(k)] = int(obj.get("Size") or 0)
    return found


def r2_exists(client, bucket: str, key: str) -> bool:
    try:
        client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def r2_put_file(
    client,
    bucket: str,
    key: str,
    local_path: Path,
    *,
    content_type: str = "application/octet-stream",
    cache_control: str | None = None,
    retries: int = 3,
) -> int:
    extra: dict[str, Any] = {"ContentType": content_type}
    if cache_control:
        extra["CacheControl"] = cache_control
    size = local_path.stat().st_size
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with local_path.open("rb") as f:
                client.put_object(Bucket=bucket, Key=key, Body=f, **extra)
            return size
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(min(8.0, 1.5 * attempt))
    raise RuntimeError(f"R2 PUT failed for key={key}: {last_exc}")


def r2_get_file(client, bucket: str, key: str, local_path: Path, retries: int = 3) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + ".dl.tmp")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            client.download_file(bucket, key, str(tmp))
            os.replace(tmp, local_path)
            return local_path
        except Exception as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(8.0, 1.5 * attempt))
    raise RuntimeError(f"R2 GET failed for key={key}: {last_exc}")


def r2_put_json(
    client,
    bucket: str,
    key: str,
    payload: Any,
    *,
    cache_control: str | None = None,
    retries: int = 3,
) -> int:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tf.write(data)
        tmp_p = Path(tf.name)
    try:
        return r2_put_file(client, bucket, key, tmp_p, content_type=JSON_CONTENT_TYPE, cache_control=cache_control, retries=retries)
    finally:
        tmp_p.unlink(missing_ok=True)


def r2_get_json(client, bucket: str, key: str, retries: int = 3) -> Any:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        r2_get_file(client, bucket, key, tmp_p, retries=retries)
        return json.loads(tmp_p.read_text(encoding="utf-8"))
    finally:
        tmp_p.unlink(missing_ok=True)


def r2_delete_keys(client, bucket: str, keys: list[str]) -> int:
    deleted = 0
    for i in range(0, len(keys), 1000):
        chunk = [{"Key": k} for k in keys[i : i + 1000]]
        if not chunk:
            continue
        client.delete_objects(Bucket=bucket, Delete={"Objects": chunk, "Quiet": True})
        deleted += len(chunk)
    return deleted


def r2_upload_directory(
    client,
    bucket: str,
    local_dir: Path,
    prefix: str,
    *,
    workers: int = 16,
    content_type_fn=None,
    cache_control: str | None = None,
) -> tuple[int, int]:
    """Upload all files under local_dir to s3://bucket/prefix/ preserving relative paths."""
    base_prefix = prefix.strip("/")
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())
    if not files:
        return 0, 0

    def _one(p: Path) -> int:
        rel = p.relative_to(local_dir).as_posix()
        key = f"{base_prefix}/{rel}" if base_prefix else rel
        ct = content_type_fn(p) if content_type_fn else _guess_content_type(p)
        return r2_put_file(client, bucket, key, p, content_type=ct, cache_control=cache_control)

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(files)))) as pool:
        futs = [pool.submit(_one, p) for p in files]
        for fut in as_completed(futs):
            total_bytes += fut.result()
    return len(files), total_bytes


def r2_download_prefix(
    client,
    bucket: str,
    prefix: str,
    local_dir: Path,
    *,
    workers: int = 16,
) -> list[str]:
    norm_prefix = prefix if prefix.endswith("/") else f"{prefix}/"
    objs = r2_list_objects(client, bucket, norm_prefix)
    keys = sorted(objs.keys())
    if not keys:
        return []

    def _one(k: str) -> str:
        rel = k[len(norm_prefix) :]
        if not rel or rel.endswith("/"):
            return ""
        dst = local_dir / Path(*rel.split("/"))
        r2_get_file(client, bucket, k, dst)
        return rel

    downloaded: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(keys)))) as pool:
        futs = [pool.submit(_one, k) for k in keys]
        for fut in as_completed(futs):
            rel = fut.result()
            if rel:
                downloaded.append(rel)
    return sorted(downloaded)


def r2_upload_media_map(
    client,
    bucket: str,
    items: list[tuple[str, Path, str]],
    *,
    overwrite: bool,
    workers: int = 16,
    cache_control: str = MEDIA_CACHE_CONTROL,
    purge_cdn: bool = True,
) -> tuple[int, int, int, list[str]]:
    """Upload [(r2_key, local_path, content_type), ...] to static R2 bucket.

    Returns (uploaded_new, overwritten, skipped_existing, overwritten_keys).
    """
    if not items:
        return 0, 0, 0, []

    def _list_prefix_for_key(k: str) -> str:
        parts = k.split("/")
        # book_audio/{bid}/{ver}/file -> book_audio/{bid}/{ver}/ ; book_cover/{bid}/file -> book_cover/{bid}/
        if len(parts) >= 4:
            return "/".join(parts[:3]) + "/"
        if len(parts) >= 3:
            return "/".join(parts[:2]) + "/"
        return parts[0] + "/"

    prefixes = sorted({_list_prefix_for_key(k) for k, _, _ in items})
    existing_sizes: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(prefixes)))) as pool:
        for res in pool.map(lambda pref: r2_list_objects(client, bucket, pref), prefixes):
            existing_sizes.update(res)

    to_upload: list[tuple[str, Path, str, bool]] = []
    skipped = 0
    for key, lp, ct in items:
        existed = key in existing_sizes
        if existed and not overwrite:
            skipped += 1
            continue
        to_upload.append((key, lp, ct, existed))

    def _put_one(entry: tuple[str, Path, str, bool]) -> tuple[str, bool]:
        k, p, c, ex = entry
        r2_put_file(client, bucket, k, p, content_type=c, cache_control=cache_control)
        return k, ex

    uploaded_new = 0
    overwritten_keys: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(to_upload) or 1))) as pool:
        futs = [pool.submit(_put_one, e) for e in to_upload]
        for fut in as_completed(futs):
            k, ex = fut.result()
            if ex:
                overwritten_keys.append(k)
            else:
                uploaded_new += 1

    if purge_cdn and overwritten_keys:
        _, purge_errs = purge_cloudflare_cache(overwritten_keys)
        if purge_errs:
            print(f"[WARN] CDN cache purge errors ({len(purge_errs)}): {purge_errs[:5]}")

    return uploaded_new, len(overwritten_keys), skipped, overwritten_keys


def purge_cloudflare_cache(keys: list[str]) -> tuple[int, list[str]]:
    zone_id = os.getenv("CF_ZONE_ID", "").strip()
    api_token = os.getenv("CF_API_TOKEN", "").strip()
    if not zone_id or not api_token:
        print("[WARN] CF_ZONE_ID / CF_API_TOKEN not set; skipping CDN cache purge.")
        return 0, []
    base_url = get_static_public_base_url()
    urls = sorted({f"{base_url}/{urllib.parse.quote(k.lstrip('/'), safe='/')}" for k in keys if k.strip()})
    if not urls:
        return 0, []

    api_url = f"https://api.cloudflare.com/client/v4/zones/{zone_id}/purge_cache"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    purged = 0
    errors: list[str] = []
    throttle_sec = 0.15 if len(urls) > PURGE_BATCH_SIZE * 5 else 0.0
    for i in range(0, len(urls), PURGE_BATCH_SIZE):
        if i > 0 and throttle_sec > 0.0:
            time.sleep(throttle_sec)
        chunk = urls[i : i + PURGE_BATCH_SIZE]
        ok = False
        for attempt in range(1, 5):
            try:
                resp = requests.post(api_url, headers=headers, json={"files": chunk}, timeout=30)
                if resp.status_code == 200 and resp.json().get("success"):
                    purged += len(chunk)
                    ok = True
                    break
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                    wait_s = 2.0 * attempt
                    if resp.status_code == 429:
                        ra = str(resp.headers.get("Retry-After") or "").strip()
                        try:
                            wait_s = max(1.0, min(60.0, float(ra))) if ra else max(5.0, wait_s)
                        except ValueError:
                            wait_s = max(5.0, wait_s)
                    time.sleep(wait_s)
                    continue
                errors.append(f"HTTP {resp.status_code} on chunk {i // PURGE_BATCH_SIZE + 1}")
                break
            except Exception as exc:
                if attempt < 4:
                    time.sleep(2.0 * attempt)
                    continue
                errors.append(f"Purge exception on chunk {i // PURGE_BATCH_SIZE + 1}: {type(exc).__name__}")
                break
        if not ok:
            continue
    print(f"[CDN] Purged {purged}/{len(urls)} overwritten URLs (errors={len(errors)}).")
    return purged, errors


def purge_cloudflare_everything() -> tuple[bool, str]:
    zone_id = os.getenv("CF_ZONE_ID", "").strip()
    api_token = os.getenv("CF_API_TOKEN", "").strip()
    if not zone_id or not api_token:
        print("[WARN] CF_ZONE_ID / CF_API_TOKEN not set; skipping CDN purge_everything.")
        return False, "missing_cf_credentials"

    api_url = f"https://api.cloudflare.com/client/v4/zones/{zone_id}/purge_cache"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    for attempt in range(1, 5):
        try:
            resp = requests.post(api_url, headers=headers, json={"purge_everything": True}, timeout=30)
            if resp.status_code == 200 and resp.json().get("success"):
                print("[CDN] Executed purge_everything successfully.")
                return True, ""
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                wait_s = 2.0 * attempt
                if resp.status_code == 429:
                    ra = str(resp.headers.get("Retry-After") or "").strip()
                    try:
                        wait_s = max(1.0, min(60.0, float(ra))) if ra else max(5.0, wait_s)
                    except ValueError:
                        wait_s = max(5.0, wait_s)
                time.sleep(wait_s)
                continue
            return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as exc:
            if attempt < 4:
                time.sleep(2.0 * attempt)
                continue
            return False, f"exception: {type(exc).__name__}: {exc}"
    return False, "max_retries_exceeded"


def _guess_content_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".json":
        return "application/json; charset=utf-8"
    if ext == ".zip":
        return "application/zip"
    if ext == ".m4a":
        return AUDIO_CONTENT_TYPE
    if ext == ".webp":
        return COVER_CONTENT_TYPE
    if ext == ".png":
        return "image/png"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".md":
        return "text/markdown; charset=utf-8"
    return "application/octet-stream"
