#!/usr/bin/env python3
"""模块 2：强一致性校验并打包后端唯一标准批量纯文本 JSON 导入包（<batch_id>_books.zip）。

严格对齐更新后的后端批量导入规范（data_management/book/book_import.py 与 word_book_sentences.py）：
- 唯一标准 .zip 结构（1 本书与多本书完全统一，不做兼容写法）：
    <batch_id>_books.zip
    ├── <book_id_1>/
    │   ├── book.json                     # 必填
    │   ├── chapters/*.json               # 必填
    │   ├── extras/*.json                 # 可选
    │   ├── endnotes.json                 # 可选
    │   └── word_book_sentences.json      # 可选
    └── <book_id_2>/
        └── ...
- 根目录直接放每本书的一级子目录（以 book_id 命名，按目录名排序），严禁根目录出现 book.json 或外层再套目录
- 严禁压缩包内出现重复 book_id；严禁打入音频、模型对齐缓存、运行报告/日志
- 打包后校验：ZIP 体积 ≤ 500 MB、文件数 ≤ 100,000、解压总大小 ≤ 2 GB；单本 word_book_sentences.json ≤ 20 MB
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from worker.common import read_book_meta
DEFAULT_OUTPUT_DIR = Path("/tmp/out")

MAX_ZIP_BYTES = 500 * 1024 * 1024             # 500 MB
MAX_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
MAX_ZIP_FILES = 100_000
MAX_WBS_JSON_BYTES = 20 * 1024 * 1024         # 20 MB（单文件 word_book_sentences.json 上限）


@dataclass(frozen=True)
class ValidatedBookBundle:
    book_id: str
    title: str
    entries: dict[str, bytes]  # 相对单本书根目录的路径，如 "book.json", "chapters/1.json"
    has_endnotes: bool
    has_word_sentences: bool
    word_sentence_count: int


@dataclass(frozen=True)
class BatchPackageResult:
    zip_path: Path
    book_ids: list[str]
    file_count: int
    zip_bytes: int
    uncompressed_bytes: int
    books_with_endnotes: int
    books_with_word_sentences: int
    failed_books: list[tuple[str, str]]  # [(book_label, error_msg)]


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _validate_rel_path(rel_str: Any, book_dir: Path, field_name: str, errors: list[str]) -> tuple[str, Path | None]:
    if not _is_non_empty_str(rel_str):
        errors.append(f"{field_name} 必须为非空相对路径")
        return "", None
    raw = str(rel_str).strip().replace("\\", "/")
    if raw.startswith("/") or ":" in raw:
        errors.append(f"{field_name} 禁止使用绝对路径或盘符: {raw}")
        return raw, None
    parts = [p for p in raw.split("/") if p]
    if ".." in parts:
        errors.append(f"{field_name} 禁止包含越界路径 '..': {raw}")
        return raw, None
    norm_rel = "/".join(parts)
    resolved_root = book_dir.resolve()
    target = (resolved_root / norm_rel).resolve()
    if resolved_root not in target.parents:
        errors.append(f"{field_name} 路径越出书籍目录: {raw}")
        return norm_rel, None
    if target.is_symlink():
        errors.append(f"{field_name} 禁止符号链接: {raw}")
        return norm_rel, None
    if not target.is_file():
        errors.append(f"{field_name} 指向的文件不存在: {norm_rel}")
        return norm_rel, None
    return norm_rel, target


def _load_json_utf8(path: Path, label: str, errors: list[str]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        errors.append(f"{label} 不是合法 UTF-8 编码: {path.name}")
    except json.JSONDecodeError as exc:
        errors.append(f"{label} JSON 解析失败 ({path.name}): {exc}")
    return None


def validate_and_collect_book(
    book_dir: Path,
    sentences_json: Path | None = None,
) -> ValidatedBookBundle:
    """对单本书执行后端导入全套强一致性校验，返回待写入 ZIP 的纯文本 JSON 字典。"""
    errors: list[str] = []
    book_meta_raw = read_book_meta(book_dir)
    if not isinstance(book_meta_raw, dict):
        raise ValueError("book.json 顶层必须是 JSON 对象。")

    book_meta = copy.deepcopy(book_meta_raw)

    # 1. book.json 基础字段校验
    book_id = book_meta.get("book_id")
    if not _is_non_empty_str(book_id) or len(book_id.strip()) > 16:
        errors.append(f"book.json.book_id 必须为非空字符串且长度 ≤ 16: {book_id!r}")
        book_id_str = str(book_id or "").strip()
    else:
        book_id_str = book_id.strip()
        if "/" in book_id_str or "\\" in book_id_str or ".." in book_id_str or book_id_str.startswith("."):
            errors.append(f"book.json.book_id 包含非法目录字符: {book_id_str!r}")

    title = book_meta.get("title")
    if not _is_non_empty_str(title) or len(title) > 255:
        errors.append(f"book.json.title 必须为非空字符串且长度 ≤ 255: {title!r}")
        title_str = str(title or book_dir.name)
    else:
        title_str = title

    level = book_meta.get("level")
    if not _is_non_empty_str(level) or len(level.strip()) > 8:
        errors.append(f"book.json.level 必须为非空字符串且长度 ≤ 8: {level!r}")

    for int_field in ("total_chapters", "total_paragraphs", "total_sentences", "total_words"):
        v = book_meta.get(int_field)
        if not _is_int(v) or v < 0:
            errors.append(f"book.json.{int_field} 必须为非负整数: {v!r}")
    if "total_duration_ms" in book_meta and book_meta["total_duration_ms"] is not None:
        v = book_meta["total_duration_ms"]
        if not _is_int(v) or v < 0:
            errors.append(f"book.json.total_duration_ms 必须为非负整数: {v!r}")

    # 1.1 对齐后端 data_management/book/book_import.py & api/models/book.py 扩展元信息与 URL 长度校验
    for url_field in ("text_url", "audio_url"):
        uv = book_meta.get(url_field)
        if uv is not None:
            if not isinstance(uv, str):
                errors.append(f"book.json.{url_field} 必须是字符串: {uv!r}")
            elif len(uv.strip()) > 1000:
                errors.append(f"book.json.{url_field} 长度 {len(uv.strip())} 超过后端数据库上限 1000")

    # api.0036 / api.0037 电子书文本来源与授权字段校验
    for lic_field, lic_max in (
        ("text_source", 255),
        ("text_license", 255),
        ("text_license_url", 1000),
    ):
        lv = book_meta.get(lic_field)
        if lv is not None:
            if not isinstance(lv, str):
                errors.append(f"book.json.{lic_field} 必须是字符串: {lv!r}")
            elif len(lv.strip()) > lic_max:
                errors.append(f"book.json.{lic_field} 长度 {len(lv.strip())} 超过后端数据库上限 {lic_max}")

    raw_author = book_meta.get("author")
    if raw_author is not None:
        if not isinstance(raw_author, str):
            errors.append(f"book.json.author 必须是字符串: {raw_author!r}")
        elif len(raw_author.strip()) > 255:
            errors.append(f"book.json.author 长度超过 255: {len(raw_author.strip())}")

    for tran_short_field in ("title_tran_zh", "author_tran_zh"):
        raw_short_tran = book_meta.get(tran_short_field)
        if raw_short_tran is not None:
            if not isinstance(raw_short_tran, dict):
                errors.append(f"book.json.{tran_short_field} 必须是对象")
            else:
                for tk in ("zh_cn", "zh_tw"):
                    tv = raw_short_tran.get(tk)
                    if tv is not None and (not isinstance(tv, str) or len(tv.strip()) > 255):
                        errors.append(f"book.json.{tran_short_field}.{tk} 必须是长度 ≤ 255 的字符串")

    for text_field, tran_field in (
        ("description", "description_tran_zh"),
        ("author_bio", "author_bio_tran_zh"),
    ):
        tv = book_meta.get(text_field)
        if tv is not None and not isinstance(tv, str):
            errors.append(f"book.json.{text_field} 必须是字符串: {tv!r}")
        trv = book_meta.get(tran_field)
        if trv is not None:
            if isinstance(trv, dict):
                for tk in ("zh_cn", "zh_tw"):
                    subv = trv.get(tk)
                    if subv is not None and not isinstance(subv, str):
                        errors.append(f"book.json.{tran_field}.{tk} 必须是字符串")
            elif not isinstance(trv, str):
                errors.append(f"book.json.{tran_field} 必须是对象或字符串")

    raw_year = book_meta.get("publish_year")
    if raw_year is not None:
        if not _is_int(raw_year) or not (1 <= raw_year <= 2100):
            errors.append(f"book.json.publish_year 必须是 1~2100 的整数: {raw_year!r}")

    raw_tags = book_meta.get("tags")
    if raw_tags is not None:
        if not isinstance(raw_tags, list):
            errors.append(f"book.json.tags 必须是字符串列表: {raw_tags!r}")
        else:
            seen_tags: set[str] = set()
            valid_tags: list[str] = []
            for t in raw_tags:
                if not isinstance(t, str):
                    errors.append(f"book.json.tags 项必须是字符串: {t!r}")
                    continue
                cleaned = t.strip()
                if not cleaned or cleaned in seen_tags:
                    continue
                if len(cleaned) > 32:
                    errors.append(f"book.json.tags 单标签长度超过 32: {cleaned!r}")
                    continue
                seen_tags.add(cleaned)
                valid_tags.append(cleaned)
            if len(valid_tags) > 10:
                errors.append(f"book.json.tags 最多 10 个，实际为 {len(valid_tags)}")

    chapters = book_meta.get("chapters")
    if not isinstance(chapters, list) or len(chapters) == 0:
        errors.append("book.json.chapters 必须为非空列表")
        chapters = []

    extras = book_meta.get("extras")
    if extras is None:
        extras = []
    elif not isinstance(extras, list):
        errors.append("book.json.extras 必须为列表或省略")
        extras = []

    # 2. 收集并校验 chapters 与 extras 元信息
    seen_section_ids: set[str] = set()
    section_files: list[tuple[str, str, dict[str, Any], str, Path | None]] = []

    for idx, ch in enumerate(chapters, start=1):
        if not isinstance(ch, dict):
            errors.append(f"chapters[{idx - 1}] 必须是对象")
            continue
        cid = ch.get("chapter_id")
        if not _is_non_empty_str(cid) or len(cid.strip()) > 24:
            errors.append(f"chapters[{idx - 1}].chapter_id 必须为非空字符串且长度 ≤ 24: {cid!r}")
        else:
            cid_s = cid.strip()
            if cid_s in seen_section_ids:
                errors.append(f"章节/附加页 ID 重复: {cid_s}")
            seen_section_ids.add(cid_s)

        cidx = ch.get("chapter_index")
        if not _is_int(cidx) or cidx < 1:
            errors.append(f"chapters[{idx - 1}].chapter_index 必须为正整数: {cidx!r}")

        ctitle = ch.get("title", "")
        if not isinstance(ctitle, str) or len(ctitle) > 255:
            errors.append(f"chapters[{idx - 1}].title 必须为字符串且长度 ≤ 255")

        cdur = ch.get("duration_ms", 0)
        if not _is_int(cdur) or cdur < 0:
            errors.append(f"chapters[{idx - 1}].duration_ms 必须为非负整数: {cdur!r}")

        rel, fpath = _validate_rel_path(ch.get("json_file"), book_dir, f"chapters[{idx - 1}].json_file", errors)
        section_files.append(("chapter", str(cid or f"ch_{idx}"), ch, rel, fpath))

    for idx, ext in enumerate(extras, start=1):
        if not isinstance(ext, dict):
            errors.append(f"extras[{idx - 1}] 必须是对象")
            continue
        eid = ext.get("extra_id")
        if not _is_non_empty_str(eid) or len(eid.strip()) > 24:
            errors.append(f"extras[{idx - 1}].extra_id 必须为非空字符串且长度 ≤ 24: {eid!r}")
        else:
            eid_s = eid.strip()
            if eid_s in seen_section_ids:
                errors.append(f"章节/附加页 ID 重复: {eid_s}")
            seen_section_ids.add(eid_s)

        eidx = ext.get("extra_index")
        if not _is_int(eidx) or eidx < 1:
            errors.append(f"extras[{idx - 1}].extra_index 必须为正整数: {eidx!r}")

        pos = ext.get("position")
        if pos not in ("front", "back"):
            errors.append(f"extras[{idx - 1}].position 只能是 'front' 或 'back': {pos!r}")

        etitle = ext.get("title", "")
        if not isinstance(etitle, str) or len(etitle) > 255:
            errors.append(f"extras[{idx - 1}].title 必须为字符串且长度 ≤ 255")

        edur = ext.get("duration_ms", 0)
        if not _is_int(edur) or edur < 0:
            errors.append(f"extras[{idx - 1}].duration_ms 必须为非负整数: {edur!r}")

        rel, fpath = _validate_rel_path(ext.get("json_file"), book_dir, f"extras[{idx - 1}].json_file", errors)
        section_files.append(("extra", str(eid or f"ex_{idx}"), ext, rel, fpath))

    # 3. 校验 endnotes.json（若有）
    endnote_ids: set[str] = set()
    endnote_indices: set[int] = set()
    endnotes_rel: str | None = None
    endnotes_bytes: bytes | None = None
    has_endnotes = False

    raw_ef = book_meta.get("endnotes_file")
    if isinstance(raw_ef, str) and raw_ef.strip():
        ef_rel, ef_path = _validate_rel_path(raw_ef, book_dir, "book.json.endnotes_file", errors)
        if ef_path is not None:
            endnotes_rel = ef_rel
            endnotes_bytes = ef_path.read_bytes()
    else:
        default_ef = book_dir / "endnotes.json"
        if default_ef.is_file() and not default_ef.is_symlink():
            endnotes_rel = "endnotes.json"
            endnotes_bytes = default_ef.read_bytes()

    if endnotes_bytes is not None and endnotes_rel is not None:
        ef_data = _load_json_utf8(book_dir / endnotes_rel, endnotes_rel, errors)
        if isinstance(ef_data, dict):
            if ef_data.get("book_id") is not None and str(ef_data.get("book_id")).strip() != book_id_str:
                errors.append(f"{endnotes_rel}.book_id 与 book.json 不一致: {ef_data.get('book_id')!r} != {book_id_str!r}")
            endnotes_list = ef_data.get("endnotes")
            if not isinstance(endnotes_list, list):
                errors.append(f"{endnotes_rel}.endnotes 必须是列表")
                endnotes_list = []
        elif isinstance(ef_data, list):
            endnotes_list = ef_data
        else:
            errors.append(f"{endnotes_rel} 顶层必须是对象或列表")
            endnotes_list = []

        endnotes_empty_cnt = 0
        for i, note in enumerate(endnotes_list):
            if not isinstance(note, dict):
                errors.append(f"{endnotes_rel}[{i}] 必须是对象")
                continue
            nid = note.get("endnote_id")
            if not _is_non_empty_str(nid) or len(nid.strip()) > 24:
                errors.append(f"{endnotes_rel}[{i}].endnote_id 必须为非空字符串且长度 ≤ 24: {nid!r}")
            else:
                nid_s = nid.strip()
                if nid_s in endnote_ids:
                    errors.append(f"endnote_id 重复: {nid_s}")
                endnote_ids.add(nid_s)

            nidx = note.get("endnote_index")
            if not _is_int(nidx) or nidx < 1:
                errors.append(f"{endnotes_rel}[{i}].endnote_index 必须为正整数: {nidx!r}")
            else:
                if nidx in endnote_indices:
                    errors.append(f"endnote_index 重复: {nidx}")
                endnote_indices.add(nidx)

            if not _is_non_empty_str(note.get("text")):
                errors.append(f"{endnotes_rel}[{i}].text 必须为非空字符串")
            n_tz = note.get("tran_zh")
            if n_tz is not None and not isinstance(n_tz, dict):
                errors.append(f"{endnotes_rel}[{i}].tran_zh 必须是对象")
            elif isinstance(n_tz, dict):
                note_has_empty = False
                for tk in ("zh_cn", "zh_tw"):
                    tv = n_tz.get(tk)
                    if not isinstance(tv, str):
                        errors.append(f"{endnotes_rel}[{i}].tran_zh.{tk} 必须是字符串")
                    elif not tv.strip():
                        note_has_empty = True
                if note_has_empty:
                    endnotes_empty_cnt += 1

        if len(endnotes_list) >= 10 and (endnotes_empty_cnt / len(endnotes_list)) >= 0.10:
            errors.append(
                f"{endnotes_rel} 空译文率过高: {endnotes_empty_cnt}/{len(endnotes_list)} "
                f"({endnotes_empty_cnt / len(endnotes_list):.2%} >= 10.0%)"
            )

        has_endnotes = len(endnotes_list) > 0
        if not has_endnotes:
            endnotes_rel = None
            endnotes_bytes = None
            book_meta.pop("endnotes_file", None)
    else:
        if not (isinstance(raw_ef, str) and raw_ef.strip()):
            book_meta.pop("endnotes_file", None)

    if "total_endnotes" in book_meta and book_meta["total_endnotes"] is not None:
        te = book_meta["total_endnotes"]
        if not _is_int(te) or te != len(endnote_ids):
            errors.append(f"book.json.total_endnotes ({te}) 与实际尾注数 ({len(endnote_ids)}) 不一致")

    # 4. 逐章/附加页校验段落、句子与尾注引用
    seen_paragraph_ids: set[str] = set()
    seen_sentence_ids: set[str] = set()
    sent_len_by_id: dict[str, int] = {}
    referenced_endnote_ids: set[str] = set()
    actual_chapter_paragraphs = 0
    actual_chapter_sentences = 0
    # 译文对齐质检统计（拦截跨句/跨章串行偏移与大面积空译文）
    tran_checked_sents = 0
    tran_empty_sents = 0
    tran_extreme_mismatch_sents = 0
    tran_mismatch_samples: list[str] = []

    book_entries: dict[str, bytes] = {}

    for kind, sec_id, sec_meta, rel_path, file_path in section_files:
        if file_path is None:
            continue
        sec_data = _load_json_utf8(file_path, rel_path, errors)
        if not isinstance(sec_data, dict) or not isinstance(sec_data.get("paragraphs"), list):
            errors.append(f"{rel_path} 顶层必须是对象且包含 paragraphs 列表")
            continue

        paragraphs = sec_data["paragraphs"]
        sec_para_count = len(paragraphs)
        sec_sent_count = 0
        sec_checked = 0
        sec_extreme = 0
        sec_samples: list[str] = []

        for p_i, para in enumerate(paragraphs):
            if not isinstance(para, dict):
                errors.append(f"{rel_path}.paragraphs[{p_i}] 必须是对象")
                continue
            pid = para.get("paragraph_id")
            if not _is_non_empty_str(pid) or len(pid.strip()) > 32:
                errors.append(f"{rel_path}.paragraphs[{p_i}].paragraph_id 必须为非空字符串且长度 ≤ 32: {pid!r}")
            else:
                pid_s = pid.strip()
                if pid_s in seen_paragraph_ids:
                    errors.append(f"paragraph_id 全书重复: {pid_s}")
                seen_paragraph_ids.add(pid_s)

            pidx = para.get("paragraph_index")
            if not _is_int(pidx) or pidx < 1:
                errors.append(f"{rel_path}.paragraphs[{p_i}].paragraph_index 必须为正整数: {pidx!r}")

            sentences = para.get("sentences")
            if not isinstance(sentences, list):
                errors.append(f"{rel_path}.paragraphs[{p_i}].sentences 必须是列表")
                continue

            for s_i, sent in enumerate(sentences):
                if not isinstance(sent, dict):
                    errors.append(f"{rel_path}.paragraphs[{p_i}].sentences[{s_i}] 必须是对象")
                    continue
                sec_sent_count += 1
                sid = sent.get("sentence_id")
                if not _is_non_empty_str(sid) or len(sid.strip()) > 40:
                    errors.append(f"{rel_path} sentence_id 必须为非空字符串且长度 ≤ 40: {sid!r}")
                    sid_s = f"{sec_id}_p{p_i}_s{s_i}"
                else:
                    sid_s = sid.strip()
                    if sid_s in seen_sentence_ids:
                        errors.append(f"sentence_id 全书重复: {sid_s}")
                    seen_sentence_ids.add(sid_s)

                if "text" not in sent or not isinstance(sent["text"], str):
                    errors.append(f"{rel_path} 句子 {sid_s} 缺少字符串类型的 text 字段")
                    sent_text = ""
                else:
                    sent_text = sent["text"]
                if _is_non_empty_str(sid):
                    sent_len_by_id[sid.strip()] = len(sent_text)

                en_s = sent_text.strip()
                if en_s:
                    tran_checked_sents += 1
                    sec_checked += 1
                    stz = sent.get("tran_zh")
                    zh_cn_s = str(stz.get("zh_cn") or "").strip() if isinstance(stz, dict) else ""
                    if not zh_cn_s:
                        tran_empty_sents += 1
                    else:
                        en_len = len(en_s)
                        zh_len = len(zh_cn_s)
                        if (en_len >= 80 and zh_len <= 12) or (en_len <= 18 and zh_len >= 35):
                            tran_extreme_mismatch_sents += 1
                            sec_extreme += 1
                            sample_s = f"{sid_s}: EN({en_len})={en_s[:40]!r} -> ZH({zh_len})={zh_cn_s[:25]!r}"
                            if len(tran_mismatch_samples) < 3:
                                tran_mismatch_samples.append(sample_s)
                            if len(sec_samples) < 3:
                                sec_samples.append(sample_s)

                notes = sent.get("notes")
                if notes is not None:
                    if not isinstance(notes, list):
                        errors.append(f"{rel_path} 句子 {sid_s} 的 notes 必须为 null 或列表")
                    else:
                        seen_sent_notes: set[tuple[str, int]] = set()
                        for n_i, note_ref in enumerate(notes):
                            if not isinstance(note_ref, dict):
                                errors.append(f"{rel_path} 句子 {sid_s} notes[{n_i}] 必须是对象")
                                continue
                            ref_eid = note_ref.get("endnote_id")
                            ref_off = note_ref.get("char_offset")
                            if not _is_non_empty_str(ref_eid):
                                errors.append(f"{rel_path} 句子 {sid_s} notes[{n_i}].endnote_id 必须为非空字符串")
                                continue
                            ref_eid_s = ref_eid.strip()
                            if ref_eid_s not in endnote_ids:
                                errors.append(f"{rel_path} 句子 {sid_s} 引用了不存在的尾注: {ref_eid_s}")
                            else:
                                referenced_endnote_ids.add(ref_eid_s)
                            if not _is_int(ref_off) or not (0 <= ref_off <= len(sent_text)):
                                errors.append(
                                    f"{rel_path} 句子 {sid_s} notes[{n_i}].char_offset 越界: {ref_off} (text len={len(sent_text)})"
                                )
                            else:
                                key = (ref_eid_s, ref_off)
                                if key in seen_sent_notes:
                                    errors.append(f"{rel_path} 句子 {sid_s} 存在重复尾注引用: {key}")
                                seen_sent_notes.add(key)

        if "paragraph_count" in sec_meta and sec_meta["paragraph_count"] is not None:
            if not _is_int(sec_meta["paragraph_count"]) or sec_meta["paragraph_count"] != sec_para_count:
                errors.append(
                    f"{rel_path} 实际段落数 ({sec_para_count}) 与 book.json.paragraph_count ({sec_meta['paragraph_count']}) 不一致"
                )
        if "sentence_count" in sec_meta and sec_meta["sentence_count"] is not None:
            if not _is_int(sec_meta["sentence_count"]) or sec_meta["sentence_count"] != sec_sent_count:
                errors.append(
                    f"{rel_path} 实际句子数 ({sec_sent_count}) 与 book.json.sentence_count ({sec_meta['sentence_count']}) 不一致"
                )

        if kind == "chapter" and sec_checked >= 30 and (sec_extreme / sec_checked) >= 0.10:
            errors.append(
                f"{rel_path} ({sec_id}) 译文对齐质检不通过: 极端长短失配 {sec_extreme}/{sec_checked} "
                f"({sec_extreme / sec_checked:.2%} >= 10.0%) | 样例: {sec_samples}"
            )

        if kind == "chapter":
            actual_chapter_paragraphs += sec_para_count
            actual_chapter_sentences += sec_sent_count

        book_entries[rel_path] = file_path.read_bytes()

    # 5. 正文总数一致性 & 孤儿尾注校验
    if _is_int(book_meta.get("total_chapters")) and book_meta["total_chapters"] != len(chapters):
        errors.append(f"book.json.total_chapters ({book_meta['total_chapters']}) != 实际章节数 ({len(chapters)})")
    if _is_int(book_meta.get("total_paragraphs")) and book_meta["total_paragraphs"] != actual_chapter_paragraphs:
        errors.append(
            f"book.json.total_paragraphs ({book_meta['total_paragraphs']}) != 实际正文段落数 ({actual_chapter_paragraphs})"
        )
    if _is_int(book_meta.get("total_sentences")) and book_meta["total_sentences"] != actual_chapter_sentences:
        errors.append(
            f"book.json.total_sentences ({book_meta['total_sentences']}) != 实际正文句子数 ({actual_chapter_sentences})"
        )

    if tran_checked_sents >= 50:
        mismatch_rate = tran_extreme_mismatch_sents / tran_checked_sents
        if mismatch_rate >= 0.03:
            errors.append(
                f"译文对齐质检不通过（疑似跨句/跨章串行偏移）: 极端长短失配 {tran_extreme_mismatch_sents}/{tran_checked_sents} "
                f"({mismatch_rate:.2%} >= 3.0%) | 样例: {tran_mismatch_samples}"
            )
        empty_rate = tran_empty_sents / tran_checked_sents
        if empty_rate >= 0.05:
            errors.append(
                f"译文空值率过高: {tran_empty_sents}/{tran_checked_sents} ({empty_rate:.2%} >= 5.0%)"
            )

    orphan_endnotes = sorted(endnote_ids - referenced_endnote_ids)
    if orphan_endnotes:
        errors.append(f"存在未被任何句子引用的孤儿尾注: {orphan_endnotes[:10]}")

    # 6. 可选 word_book_sentences.json 校验（含单文件 20MB 上限）
    has_word_sentences = False
    word_sentence_count = 0
    if sentences_json is not None and sentences_json.is_file():
        ws_bytes = sentences_json.read_bytes()
        if len(ws_bytes) > MAX_WBS_JSON_BYTES:
            errors.append(
                f"{sentences_json.name} 体积 {len(ws_bytes) / 1024 / 1024:.2f} MB 超过单文件上限 20 MB"
            )
        ws_data = _load_json_utf8(sentences_json, sentences_json.name, errors)
        if isinstance(ws_data, dict):
            ws_items = ws_data.get("items")
        elif isinstance(ws_data, list):
            ws_items = ws_data
        else:
            ws_items = None

        if not isinstance(ws_items, list):
            errors.append(f"{sentences_json.name} 顶层必须是列表或包含 items 列表的对象")
        else:
            seen_ws_pairs: set[tuple[str, str]] = set()
            for i, it in enumerate(ws_items):
                if not isinstance(it, dict):
                    errors.append(f"word_book_sentences[{i}] 必须是对象")
                    continue
                w = it.get("word")
                bid = it.get("book_id")
                sid = it.get("sentence_id")
                pos = it.get("pos")
                rank = it.get("rank_in_book")
                score = it.get("score")
                cs = it.get("char_start")
                ce = it.get("char_end")

                if not _is_non_empty_str(w):
                    errors.append(f"word_book_sentences[{i}].word 必须为非空字符串")
                if not _is_non_empty_str(bid) or len(bid.strip()) > 16 or bid.strip() != book_id_str:
                    errors.append(f"word_book_sentences[{i}].book_id 不合法或与本书不一致: {bid!r}")
                if not _is_non_empty_str(sid) or len(sid.strip()) > 40:
                    errors.append(f"word_book_sentences[{i}].sentence_id 长度超限或为空: {sid!r}")
                elif sid.strip() not in seen_sentence_ids:
                    errors.append(f"word_book_sentences[{i}].sentence_id 在本书正文中不存在: {sid!r}")
                if not _is_non_empty_str(pos) or len(pos.strip()) > 8:
                    errors.append(f"word_book_sentences[{i}].pos 必须为非空字符串且长度 ≤ 8: {pos!r}")
                if not _is_int(rank) or rank < 0:
                    errors.append(f"word_book_sentences[{i}].rank_in_book 必须为非负整数: {rank!r}")
                if not _is_int(score) or not (0 <= score <= 100):
                    errors.append(f"word_book_sentences[{i}].score 必须在 0~100 之间: {score!r}")
                if not _is_int(cs) or not _is_int(ce) or cs < 0 or ce < cs:
                    errors.append(f"word_book_sentences[{i}] char_start/char_end 不合法: {cs}..{ce}")
                elif _is_non_empty_str(sid) and sid.strip() in sent_len_by_id and ce > sent_len_by_id[sid.strip()]:
                    errors.append(
                        f"word_book_sentences[{i}] char_end ({ce}) 越出句子 {sid.strip()} 长度 ({sent_len_by_id[sid.strip()]})"
                    )
                if _is_non_empty_str(w) and _is_non_empty_str(sid):
                    pair = (w.strip(), sid.strip())
                    if pair in seen_ws_pairs:
                        errors.append(f"word_book_sentences 存在重复 (word, sentence_id): {pair}")
                    seen_ws_pairs.add(pair)

            has_word_sentences = True
            word_sentence_count = len(ws_items)
            book_entries["word_book_sentences.json"] = ws_bytes

    if errors:
        preview = "\n  - ".join(errors[:20])
        more = f"\n  ... 另有 {len(errors) - 20} 条错误" if len(errors) > 20 else ""
        raise ValueError(f"书籍 [{book_id_str or book_dir.name}] 强一致性校验失败（共 {len(errors)} 项）：\n  - {preview}{more}")

    book_entries["book.json"] = (json.dumps(book_meta, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    if endnotes_rel and endnotes_bytes is not None:
        book_entries[endnotes_rel] = endnotes_bytes

    return ValidatedBookBundle(
        book_id=book_id_str,
        title=title_str,
        entries=book_entries,
        has_endnotes=has_endnotes,
        has_word_sentences=has_word_sentences,
        word_sentence_count=word_sentence_count,
    )


def run_package_batch(
    book_inputs: list[tuple[Path, Path | None]],
    out_zip_path: Path,
    *,
    audio_manifests_by_book: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> BatchPackageResult:
    """将 1 本或多本书按唯一标准结构（<book_id>/book.json）打包为一个批量导入 ZIP。

    Args:
        book_inputs: [(book_dir, optional_sentences_json), ...]
        out_zip_path: 输出的批量 ZIP 文件路径（如 02_pending/<batch_id>/<batch_id>_books.zip）
    """
    if not book_inputs:
        raise ValueError("待打包的书籍列表不能为空。")

    bundles: list[ValidatedBookBundle] = []
    seen_book_ids: set[str] = set()
    failed_books: list[tuple[str, str]] = []

    for book_dir, sentences_json in book_inputs:
        try:
            bundle = validate_and_collect_book(book_dir=book_dir, sentences_json=sentences_json)
            if bundle.book_id in seen_book_ids:
                raise ValueError(f"批次内出现重复 book_id: {bundle.book_id}")
            seen_book_ids.add(bundle.book_id)
            bundles.append(bundle)
        except Exception as exc:
            failed_books.append((book_dir.name, str(exc)))

    if not bundles:
        err_detail = "\n".join(f"  - {name}: {msg}" for name, msg in failed_books)
        raise ValueError(f"本批次所有书籍均未通过校验，无法生成导入包：\n{err_detail}")

    # 按 book_id 排序，严格生成一级子目录 <book_id>/... 结构
    bundles.sort(key=lambda b: b.book_id)

    all_entries: list[tuple[str, bytes]] = []
    for bundle in bundles:
        ordered_rel = ["book.json"] + sorted(k for k in bundle.entries if k != "book.json")
        for rel in ordered_rel:
            all_entries.append((f"{bundle.book_id}/{rel}", bundle.entries[rel]))
        av_map = (audio_manifests_by_book or {}).get(bundle.book_id) or {}
        for ver in sorted(av_map.keys()):
            raw_m = json.dumps(av_map[ver], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            all_entries.append((f"{bundle.book_id}/audio_versions/{ver}/manifest.json", raw_m))

    if len(all_entries) > MAX_ZIP_FILES:
        raise ValueError(f"打包文件数 {len(all_entries)} 超过后端上限 {MAX_ZIP_FILES}")

    uncompressed_bytes = sum(len(b) for _, b in all_entries)
    if uncompressed_bytes > MAX_UNCOMPRESSED_BYTES:
        raise ValueError(
            f"解压总大小 {uncompressed_bytes / 1024 / 1024:.2f} MB 超过后端上限 {MAX_UNCOMPRESSED_BYTES // 1024 // 1024} MB"
        )

    out_zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip_path.with_suffix(".tmp.zip")
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for zip_rel, content in all_entries:
                zf.writestr(zip_rel, content)
        zip_size = tmp_zip.stat().st_size
        if zip_size > MAX_ZIP_BYTES:
            tmp_zip.unlink(missing_ok=True)
            raise ValueError(
                f"批量压缩包体积 {zip_size / 1024 / 1024:.2f} MB 超过后端上限 {MAX_ZIP_BYTES // 1024 // 1024} MB"
            )
        tmp_zip.replace(out_zip_path)
    except Exception:
        tmp_zip.unlink(missing_ok=True)
        raise

    return BatchPackageResult(
        zip_path=out_zip_path,
        book_ids=[b.book_id for b in bundles],
        file_count=len(all_entries),
        zip_bytes=zip_size,
        uncompressed_bytes=uncompressed_bytes,
        books_with_endnotes=sum(1 for b in bundles if b.has_endnotes),
        books_with_word_sentences=sum(1 for b in bundles if b.has_word_sentences),
        failed_books=failed_books,
    )


def print_batch_package_summary(res: BatchPackageResult) -> None:
    print(f"[模块 2 · 唯一标准批量导入包] -> {res.zip_path}")
    print(
        f"  已打入书籍={len(res.book_ids)} 本 ({', '.join(res.book_ids)})"
        f" | 文件数={res.file_count}"
        f" | ZIP={res.zip_bytes / 1024 / 1024:.2f} MB (上限 500 MB)"
        f" | 解压后={res.uncompressed_bytes / 1024 / 1024:.2f} MB"
        f" | 含映射表={res.books_with_word_sentences} 本"
    )
    if res.failed_books:
        print(f"  [WARN] 校验失败未打入={len(res.failed_books)} 本：")
        for name, err in res.failed_books:
            print(f"    - {name}: {err}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="模块 2：强一致性校验并按唯一标准结构（<book_id>/book.json）打包批量导入 ZIP。"
    )
    parser.add_argument(
        "--book-dir",
        required=True,
        action="append",
        type=Path,
        help="单本 V55 书籍目录（可多次传入 --book-dir 打包多本书）",
    )
    parser.add_argument(
        "--out-zip",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "books_batch.zip",
        help="输出的批量导入 .zip 路径",
    )
    parser.add_argument(
        "--sentences-dir",
        type=Path,
        default=None,
        help="可选：存放 <book_id>_word_book_sentences.json 的目录，自动按 book_id 匹配打入对应书目录",
    )
    args = parser.parse_args(argv)

    book_inputs: list[tuple[Path, Path | None]] = []
    for bd in args.book_dir:
        bd_res = bd.resolve()
        s_json: Path | None = None
        if args.sentences_dir is not None:
            meta = read_book_meta(bd_res)
            bid = str(meta.get("book_id", "")).strip()
            cand = args.sentences_dir.resolve() / f"{bid}_word_book_sentences.json"
            if cand.is_file():
                s_json = cand
        book_inputs.append((bd_res, s_json))

    res = run_package_batch(book_inputs=book_inputs, out_zip_path=args.out_zip.resolve())
    print_batch_package_summary(res)
    return 1 if res.failed_books else 0


if __name__ == "__main__":
    sys.exit(main())
