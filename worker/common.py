"""Public worker shared helpers: R2 key rules (aligned with LS_INTL audio_paths.py) and safe JSON/ZIP utilities.

ZERO secrets are hardcoded. All credentials are read strictly from environment variables.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

COVER_LANGS = ("en", "zh_cn", "zh_tw")
COVER_SIZES = ("sm", "lg")
DEFAULT_BOOK_AUDIO_VERSION = "v1"
AUDIO_ATTR_KEYS = (
    "narrator",
    "label_zh_cn",
    "label_zh_tw",
    "label_en",
    "accent",
    "reader_type",
    "gender",
    "audio_source",
    "audio_url",
    "recorded_date",
    "license",
    "license_url",
    "notes",
)
_BOOK_AUDIO_VERSION_RE = re.compile(r"^v[1-9]\d*$")
SKIP_SCAN_DIRS = {".git", "__pycache__", "_extracted", "cache"}


def get_media_md5_salt(override: str | None = None) -> str:
    salt = override if override is not None else os.getenv("MEDIA_MD5_SALT", "")
    if not salt:
        raise ValueError("Missing required env var MEDIA_MD5_SALT")
    return salt


def md5_salted_id(salt: str, item_id: str) -> str:
    """Strictly aligned with backend audio_paths.py: strip() only, NO lower()."""
    val = item_id.strip()
    if not val:
        raise ValueError("ID for MD5 hashing cannot be empty")
    return hashlib.md5(f"{salt}{val}".encode("utf-8")).hexdigest()


def normalize_book_audio_version(version: str | None = None) -> str:
    if version is None or str(version).strip() == "":
        return DEFAULT_BOOK_AUDIO_VERSION
    norm = str(version).strip().lower()
    if not _BOOK_AUDIO_VERSION_RE.fullmatch(norm):
        raise ValueError(f"Invalid book audio version: {version!r} (expected v1, v2, ...)")
    return norm


def is_valid_book_audio_version(version: str | None) -> bool:
    if not version:
        return False
    return bool(_BOOK_AUDIO_VERSION_RE.fullmatch(str(version).strip().lower()))


def parse_audio_version_num(version: str) -> int:
    return int(normalize_book_audio_version(version)[1:])


def sort_audio_versions(versions: Iterable[str]) -> list[str]:
    valid = {normalize_book_audio_version(v) for v in versions if is_valid_book_audio_version(v)}
    return sorted(valid, key=parse_audio_version_num)


def r2_key_sentence_audio(
    book_id: str,
    sentence_id: str,
    salt: str,
    version: str | None = DEFAULT_BOOK_AUDIO_VERSION,
) -> str:
    ver = normalize_book_audio_version(version)
    return f"book_sentence_audio/{book_id.strip()}/{ver}/{md5_salted_id(salt, sentence_id)}.m4a"


def r2_key_chapter_audio(
    book_id: str,
    chapter_or_extra_id: str,
    salt: str,
    version: str | None = DEFAULT_BOOK_AUDIO_VERSION,
) -> str:
    ver = normalize_book_audio_version(version)
    return f"book_audio/{book_id.strip()}/{ver}/{md5_salted_id(salt, chapter_or_extra_id)}.m4a"


def r2_key_book_cover(book_id: str, lang: str, size: str = "lg") -> str:
    bid = book_id.strip()
    if not bid or len(bid) > 16 or "/" in bid or "\\" in bid:
        raise ValueError(f"Invalid book_id: {book_id!r}")
    norm_lang = lang.strip().lower()
    if norm_lang not in COVER_LANGS:
        raise ValueError(f"Unsupported cover lang: {lang!r}")
    norm_size = size.strip().lower()
    if norm_size not in COVER_SIZES:
        raise ValueError(f"Unsupported cover size: {size!r}")
    return f"book_cover/{bid}/{bid}_{norm_lang}_{norm_size}.webp"


def read_book_meta(book_dir: Path) -> dict[str, Any]:
    book_json = book_dir / "book.json"
    if not book_json.is_file():
        raise FileNotFoundError(f"Missing book.json: {book_json}")
    return json.loads(book_json.read_text(encoding="utf-8"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def safe_extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP not found: {zip_path}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    target_root = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_root / member.filename).resolve()
            if target_root not in member_path.parents and member_path != target_root:
                raise ValueError(f"Unsafe ZIP entry path: {member.filename}")
        zf.extractall(target_root)
    return target_root


def discover_book_dirs(scan_root: Path) -> list[Path]:
    root_p = scan_root.resolve()
    if (root_p / "book.json").is_file():
        return [root_p]
    found: list[Path] = []
    for root, dirs, files in os.walk(root_p):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_SCAN_DIRS)
        if "book.json" in files:
            found.append(Path(root))
            dirs[:] = []
    return sorted(found, key=lambda p: p.name.lower())


def write_compact_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def load_project_env() -> None:
    """No-op stub on cloud workers (GitHub Actions injects env vars natively)."""
    return None
