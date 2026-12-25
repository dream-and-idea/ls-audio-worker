#!/usr/bin/env python3
"""图书封面裁剪、缩放、WebP 编码与校验核心模块。

严格对齐后端定稿规范：
  - 存储路径 / R2 Key（明文不加盐）：book_cover/{book_id}/{book_id}_{lang}_{size}.webp
  - 每本书固定 6 张：{lang} ∈ (en, zh_cn, zh_tw) × {size} ∈ (sm, lg)
  - 标准竖版 2:3、有损 WebP（lossless=False）、RGB（透明通道先铺白底）、剥离 EXIF/ICC
  - lg：960 × 1440，quality=86, method=6（原图低于 960×1440 时不强行放大，保留原尺寸 2:3 并打印提示）
  - sm：360 × 540，quality=82, method=6
  - 缩放算法：Image.Resampling.LANCZOS
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from worker.common import COVER_LANGS, COVER_SIZES, r2_key_book_cover

COVER_CACHE_CONTROL = "public, max-age=2592000, no-transform"
COVER_CONTENT_TYPE = "image/webp"

# (target_w, target_h, quality)
COVER_SPECS: dict[str, tuple[int, int, int]] = {
    "lg": (960, 1440, 86),
    "sm": (360, 540, 82),
}

IMAGE_EXTS = {".webp", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class GeneratedCoverFile:
    lang: str
    size: str
    r2_key: str
    local_path: Path
    width: int
    height: int
    size_bytes: int


@dataclass(frozen=True)
class CoverPrepareResult:
    book_id: str
    generated: list[GeneratedCoverFile]
    warnings: list[str]
    source_files: dict[str, Path]


def _to_rgb_white_bg(img):
    """应用 EXIF 方向并将任意模式（含透明通道）干净转换为白底 RGB。"""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def _center_crop_2_3(img):
    """若原图比例非 2:3，居中裁切至 2:3（禁止拉伸变形）。"""
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"图片尺寸非法: {w}x{h}")

    # 目标比例 w / h = 2 / 3 -> 3*w == 2*h
    if 3 * w == 2 * h:
        return img

    if 3 * w > 2 * h:
        # 偏宽：保持高度，裁切左右
        new_w = max(2, int(round(h * 2 / 3)))
        left = max(0, (w - new_w) // 2)
        return img.crop((left, 0, left + new_w, h))
    else:
        # 偏高：保持宽度，裁切上下
        new_h = max(3, int(round(w * 3 / 2)))
        top = max(0, (h - new_h) // 2)
        return img.crop((0, top, w, top + new_h))


def _save_cover_webp(img, out_path: Path, target_w: int, target_h: int, quality: int, size_label: str) -> tuple[int, int, str | None]:
    from PIL import Image

    cropped = _center_crop_2_3(img)
    cw, ch = cropped.size
    warn: str | None = None

    if cw < target_w or ch < target_h:
        # 禁止强行放大变虚：保留原图 2:3 尺寸输出并给出提示
        final_img = cropped
        if size_label == "lg":
            warn = f"原图裁切后分辨率 {cw}x{ch} 低于目标 {target_w}x{target_h}，已保留原尺寸按 2:3 输出（未强行放大）"
    elif (cw, ch) == (target_w, target_h):
        final_img = cropped
    else:
        final_img = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".webp.tmp")
    # 不传 exif / icc_profile，彻底剥离冗余元数据
    final_img.save(
        tmp_path,
        format="WEBP",
        lossless=False,
        quality=quality,
        method=6,
    )
    os.replace(tmp_path, out_path)
    return final_img.width, final_img.height, warn


def prepare_covers_for_book(
    book_id: str,
    cover_sources: dict[str, Path],
    r2_to_upload_dir: Path,
) -> CoverPrepareResult:
    """为一本书生成全部 6 张标准 WebP 封面并写入 r2_to_upload/book_cover/{book_id}/。"""
    from PIL import Image

    bid = book_id.strip()
    if not bid or len(bid) > 16 or "/" in bid or "\\" in bid:
        raise ValueError(f"非法的 book_id: {book_id!r}")

    # 检查 3 种语言是否齐全
    resolved_sources: dict[str, Path] = {}
    for lang in COVER_LANGS:
        src = cover_sources.get(lang)
        if src is None or not Path(src).is_file():
            raise FileNotFoundError(f"书籍 {bid} 缺少语言 {lang!r} 的封面原图: {src}")
        resolved_sources[lang] = Path(src).resolve()

    # 避免对同一张原图重复解码（单图通用模式只需解码一次）
    decoded_cache: dict[Path, object] = {}
    generated: list[GeneratedCoverFile] = []
    warnings: list[str] = []

    try:
        for lang in COVER_LANGS:
            src_path = resolved_sources[lang]
            if src_path not in decoded_cache:
                with Image.open(src_path) as raw_img:
                    decoded_cache[src_path] = _to_rgb_white_bg(raw_img)
            rgb_img = decoded_cache[src_path]

            for size_label in COVER_SIZES:
                tw, th, qual = COVER_SPECS[size_label]
                r2_key = r2_key_book_cover(bid, lang, size_label)
                out_path = r2_to_upload_dir / Path(*r2_key.split("/"))
                out_w, out_h, warn = _save_cover_webp(rgb_img, out_path, tw, th, qual, size_label)
                if warn:
                    warnings.append(f"[{bid}/{lang}_{size_label}] {warn}")
                fsize = out_path.stat().st_size if out_path.is_file() else 0
                if fsize <= 0:
                    raise RuntimeError(f"生成的封面文件为空: {out_path}")
                generated.append(
                    GeneratedCoverFile(
                        lang=lang,
                        size=size_label,
                        r2_key=r2_key,
                        local_path=out_path,
                        width=out_w,
                        height=out_h,
                        size_bytes=fsize,
                    )
                )
    finally:
        for im in decoded_cache.values():
            try:
                im.close()
            except Exception:
                pass

    if len(generated) != 6:
        raise RuntimeError(f"书籍 {bid} 封面数量异常：期望 6 张，实际 {len(generated)} 张")

    return CoverPrepareResult(
        book_id=bid,
        generated=generated,
        warnings=warnings,
        source_files=resolved_sources,
    )


def discover_inbox_cover_tasks(inbox_covers_dir: Path) -> dict[str, dict[str, Path]]:
    """扫描 01_inbox/covers/，自动识别两种摆放方式：

    1) 单张通用原图：01_inbox/covers/{book_id}.webp（或 .png/.jpg） -> 三种语言共用该原图
    2) 按书分目录  ：01_inbox/covers/{book_id}/
         - 若含 en.* / zh_cn.* / zh_tw.* 则按语言各自映射（缺省语言自动回退到已有图）
         - 若只放了 1 张任意命名的原图（如 cover.webp），则三种语言共用该原图
    """
    tasks: dict[str, dict[str, Path]] = {}
    if not inbox_covers_dir.is_dir():
        return tasks

    for item in sorted(inbox_covers_dir.iterdir()):
        if item.name.startswith(".") or item.name.lower() == "readme.md":
            continue

        if item.is_file() and item.suffix.lower() in IMAGE_EXTS:
            bid = item.stem.strip()
            if not bid or len(bid) > 16:
                continue
            tasks[bid] = {lang: item for lang in COVER_LANGS}
            continue

        if item.is_dir():
            bid = item.name.strip()
            if not bid or len(bid) > 16:
                continue
            imgs = sorted(
                p for p in item.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
            )
            if not imgs:
                continue

            by_lang: dict[str, Path] = {}
            for p in imgs:
                stem_l = p.stem.strip().lower()
                if stem_l in COVER_LANGS:
                    by_lang[stem_l] = p
                elif stem_l.endswith("_en"):
                    by_lang.setdefault("en", p)
                elif stem_l.endswith("_zh_cn") or stem_l in ("zh-cn", "cn", "sc"):
                    by_lang.setdefault("zh_cn", p)
                elif stem_l.endswith("_zh_tw") or stem_l in ("zh-tw", "tw", "tc"):
                    by_lang.setdefault("zh_tw", p)

            fallback = by_lang.get("en") or by_lang.get("zh_cn") or by_lang.get("zh_tw") or imgs[0]
            tasks[bid] = {lang: by_lang.get(lang, fallback) for lang in COVER_LANGS}

    return tasks


def print_cover_summary(res: CoverPrepareResult) -> None:
    lg_sizes = [f.size_bytes / 1024 for f in res.generated if f.size == "lg"]
    sm_sizes = [f.size_bytes / 1024 for f in res.generated if f.size == "sm"]
    avg_lg = sum(lg_sizes) / len(lg_sizes) if lg_sizes else 0.0
    avg_sm = sum(sm_sizes) / len(sm_sizes) if sm_sizes else 0.0
    print(
        f"  [封面OK] {res.book_id} -> 已生成 6 张 WebP（lg 均 {avg_lg:.1f} KB / sm 均 {avg_sm:.1f} KB）"
    )
    for w in res.warnings:
        print(f"  [WARN] {w}")
