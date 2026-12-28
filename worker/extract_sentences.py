#!/usr/bin/env python3
"""模块 1：从 V55 (schema_version 4) 图书目录中筛选单词例句，生成 word_book_sentences.json。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from worker.common import load_project_env
DEFAULT_VOCAB_PATH = Path("/tmp/vocab.json")

MIN_DURATION_MS = 1_000
MAX_DURATION_MS = 20_000
MIN_WORD_COUNT = 4
MAX_WORD_COUNT = 42
MIN_WORDS_PER_SEC = 0.9     # 过慢通常是夹杂超长静音或时间戳对齐异常
MAX_WORDS_PER_SEC = 6.0     # 过快通常是时间戳对齐截断异常
COMPLEXITY_THRESHOLD = 36   # <36 归入清爽简单句池，>=36 归入进阶复杂句池（拉开两句体感层次）
RANDOM_POOL_SIZE = 6        # 在优质候选 Top-K 内随机抽样，提升全书多样性
USAGE_REUSE_PENALTY = 22.0  # 全局跨词防撞句惩罚：优先选尚未被其他单词用过的句子

# 词性短标签映射（严格满足后端 len(pos) <= 8 校验）
POS_MAP: dict[str, str] = {
    "NOUN": "n",
    "VERB": "v",
    "ADJ": "adj",
    "ADV": "adv",
    "ADP": "prep",
    "CCONJ": "conj",
    "SCONJ": "conj",
    "PRON": "pron",
    "DET": "det",
    "INTJ": "intj",
    "NUM": "num",
    "AUX": "aux",
    "PART": "part",
}

PURE_WORD_RE = re.compile(r"^[A-Za-z]+(?:-[A-Za-z]+)*$")
EN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
URL_OR_EMAIL_RE = re.compile(
    r"(?:https?://|www\.|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|\b[A-Za-z0-9-]+\.(?:com|org|net|edu|gov|io|co|uk)\b)",
    re.IGNORECASE,
)
ABNORMAL_SYMBOL_RE = re.compile(r"[@#$%^*_=+<>|\\/{}~§†‡\x00-\x1f\x7f]")
DIGIT_TOKEN_RE = re.compile(r"\d+")
VALID_ENDING_RE = re.compile(r"""(?:[.?!]|[.?!]["'”’]+)\s*$""")
LEADING_QUOTES_RE = re.compile(r"""^[\s"'“‘(\[]+""")
# 过滤有声书常见版权旁白、录播片头片尾、章节标题等不适合学单词的句子
BOILERPLATE_RE = re.compile(
    r"(?:\blibrivox\b|\bproject\s+gutenberg\b|\bpublic\s+domain\b|\brecorded\s+by\b"
    r"|\bend\s+of\s+(?:the\s+)?(?:chapter|book|section)\b|^\s*chapter\s+(?:[ivxlcdm]+|\d+)\b)",
    re.IGNORECASE,
)
# 识别重复单调的对话提示旁白标签（覆盖代词与人名，如 "he said" / "said Dorothy" / "“...,” asked Alice"），温和降权平衡占比而非禁用
_SPEECH_VERBS_PATTERN = (
    r"(?:said|replied|answered|asked|cried|exclaimed|whispered|murmured|muttered|"
    r"returned|added|continued|shouted|inquired|remarked|observed|repeated)"
)
DIALOGUE_TAG_RE = re.compile(
    rf"(?:[”\"’']\s*{_SPEECH_VERBS_PATTERN}\b"
    rf"|\b(?:he|she|i|they|it)\s+{_SPEECH_VERBS_PATTERN}\b"
    rf"|\b{_SPEECH_VERBS_PATTERN}\s+(?:he|she|i|they|it|the\s+[a-z]+|(?:Mr|Mrs|Ms|Miss|Dr|Sir|Lady|Captain|Uncle|Aunt)\.?\s+[A-Z][a-z]+|[A-Z][a-z]+)\b"
    rf"|\b(?:[A-Z][a-z]+|the\s+[a-z]+)\s+{_SPEECH_VERBS_PATTERN}(?:\s+to\s+\w+)?\s*[,:]\s*[“\"])",
    re.IGNORECASE,
)
# 当目标学习单词本身就是这类说话动词时，不施加对话旁白降权，确保这些词自身仍能选到最地道例句
SPEECH_TAG_TARGET_LEMMAS = frozenset({
    "say", "said", "reply", "answer", "ask", "cry", "exclaim", "whisper",
    "murmur", "mutter", "return", "add", "continue", "shout", "inquire",
    "remark", "observe", "repeat",
})
QUOTE_CHAR_RE = re.compile(r'["“”]')

# 面向现代英语学习者：对古英语与 19 世纪重方言词做分级软降权（不硬过滤，不丢词，目标词本身为古词时豁免）
ARCHAIC_STRONG_WORDS = frozenset({
    # 代词
    "thou", "thee", "thy", "thine", "thyself", "ye",
    # 明确古体动词/副词/虚词
    "hath", "doth", "hast", "dost", "shalt", "didst", "hadst",
    "wouldst", "shouldst", "couldst", "mightst", "canst", "mayst",
    "wast", "wert", "saith", "quoth", "methinks", "methought",
    "prithee", "forsooth", "knowest", "sayest", "goest", "comest",
    "seest", "hearest", "thinkest", "speakest", "makest", "takest",
    "givest", "livest", "lovest", "darest", "fearest", "lookest",
    "findest", "keepest", "tellest", "callest", "walkest", "bringest",
    "seekest", "weepest", "sleepest", "sittest", "standest",
    "hither", "thither", "whither", "wherefore", "betwixt", "ere",
    "nay", "fain", "hark", "verily", "behold", "beseech", "anon",
    "perchance", "peradventure", "mayhap", "aught", "naught", "nought",
    "yonder", "wot", "trow",
    # 19 世纪重方言（约克郡/航海口语）
    "mun", "nowt", "summat", "shoo", "maun",
})
ARCHAIC_STRONG_RE = re.compile(
    r"(?:\b(?:thou\s+(?:art|wilt)|(?:art|wilt)\s+thou)\b"
    r"|(?<!\w)['’](?:tis|twas|twere|twill|twould|twixt)\b"
    r"|\b(?:o|ne|e|whate|where|whene|howe|ta)['’](?:er|en)\b"
    r"|\b(?:wi|fro|th|o|t)['’](?=\s|$)"
    r"|\bd['’]ye\b)",
    re.IGNORECASE,
)
ARCHAIC_MILD_WORDS = frozenset({
    "alas", "aye", "thence", "whence", "thenceforth", "heretofore",
    "thereunto", "whereunto", "oft", "oftentimes", "nigh", "twain",
    "thrice", "morrow", "yesternight", "belike",
})
ARCHAIC_MILD_RE = re.compile(
    r"(?:(?<!\w)['’](?:em|un)\b|\b(?:ain|shan)['’]t\b)",
    re.IGNORECASE,
)
ARCHAIC_TARGET_WORDS = ARCHAIC_STRONG_WORDS | ARCHAIC_MILD_WORDS | frozenset({"wilt"})


def _detect_archaic_level(text: str, tokens: list[Any]) -> tuple[int, set[str]]:
    """检测句子古英语/重方言等级：2=强古体/重方言，1=轻度旧式文学词，0=现代英语；同时返回命中词集供目标词豁免。"""
    level = 0
    hit_words: set[str] = set()
    if ARCHAIC_STRONG_RE.search(text):
        level = 2
        hit_words.add("__regex_strong__")
    for tok in tokens:
        if tok.is_punct or tok.is_space:
            continue
        raw_lower = tok.text.lower()
        if raw_lower in ARCHAIC_STRONG_WORDS:
            level = 2
            hit_words.add(raw_lower)
        elif tok.pos_ in {"VERB", "AUX"}:
            if raw_lower == "art" or (raw_lower == "wilt" and tok.pos_ == "AUX"):
                level = 2
                hit_words.add(raw_lower)
            elif raw_lower.endswith("eth") and len(raw_lower) >= 5:
                level = 2
                hit_words.add(raw_lower)
        elif raw_lower in ARCHAIC_MILD_WORDS:
            if level < 1:
                level = 1
            hit_words.add(raw_lower)
    if ARCHAIC_MILD_RE.search(text):
        if level < 1:
            level = 1
        hit_words.add("__regex_mild__")
    return level, hit_words


@dataclass(frozen=True)
class SentenceRecord:
    book_id: str
    chapter_id: str
    chapter_index: int
    audio_file: str
    sentence_id: str
    text: str
    start_ms: int
    end_ms: int
    word_count: int


@dataclass(frozen=True)
class CandidateItem:
    word: str
    book_id: str
    chapter_id: str
    sentence_id: str
    pos: str
    score: int
    char_start: int
    char_end: int
    word_count: int
    complexity: int
    complex_score: int = 0             # 进阶复杂句池专用得分（放宽高频词限制，鼓励地道文学/进阶表达）
    style: str = "narrative"           # 句式风格：narrative / dialogue / question / exclamation
    surface_form: str = ""             # 目标词在句中实际词形（小写），用于鼓励原形+变形搭配
    has_dialogue_tag: bool = False     # 是否包含 he said / she replied 类对话提示标签
    starts_with_pronoun: bool = False  # 是否以人称代词开头（避免两句起手式雷同）
    archaic_level: int = 0             # 古英语/重方言等级：0=现代，1=轻度旧式，2=强古体/重方言


@dataclass(frozen=True)
class ExtractResult:
    book_id: str
    book_dir: Path
    out_json: Path
    total_sentences: int
    qualified_sentences: int
    matched_words: int
    full_count_words: int
    single_only_words: int
    total_items: int
    unique_sentence_ids: list[str]
    sent_index: dict[str, SentenceRecord]


# ============================================================================
# 第 1 步：加载词典词表
# ============================================================================

def _normalize_vocab_records(raw_words: list[str]) -> dict[str, str]:
    vocab_map: dict[str, str] = {}
    for raw in raw_words:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned or any(ch.isspace() for ch in cleaned):
            continue
        if not PURE_WORD_RE.match(cleaned):
            continue
        lower = cleaned.lower()
        if lower not in vocab_map or (cleaned == lower and vocab_map[lower] != lower):
            vocab_map[lower] = cleaned
    return vocab_map


def _parse_mysql_url(db_url: str) -> dict[str, Any]:
    normalized = db_url.strip()
    if normalized.startswith("mysql+pymysql://"):
        normalized = "mysql://" + normalized[len("mysql+pymysql://"):]
    parsed = urlparse(normalized)
    if parsed.scheme != "mysql":
        raise ValueError(f"不支持的数据库协议: {parsed.scheme!r}，请使用 mysql://user:pass@host:port/dbname")
    database = parsed.path.lstrip("/")
    if not database:
        raise ValueError("db-url 缺少数据库名称（例如 mysql://user:pass@127.0.0.1:3306/dbname）")
    return {
        "host": parsed.hostname or "127.0.0.1",
        "port": parsed.port or 3306,
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "database": database,
        "charset": "utf8mb4",
    }


# DEFAULT_VOCAB_PATH 已统一从 common.py 导入，指向 book_publish/vocab.json


def _extract_raw_words_from_json(data: Any, vocab_cache_path: Path) -> list[str]:
    if isinstance(data, dict):
        return [str(k) for k in data.keys()]
    raise ValueError(f"词表缓存格式必须为 {{\"word\": id}} 对象: {vocab_cache_path}")


def load_vocab(
    db_url: str | None = None,
    vocab_cache_path: Path | None = None,
    refresh_cache: bool = False,
) -> dict[str, str]:
    target_cache = vocab_cache_path or DEFAULT_VOCAB_PATH
    if target_cache.exists() and not refresh_cache:
        data = json.loads(target_cache.read_text(encoding="utf-8"))
        raw_list = _extract_raw_words_from_json(data, target_cache)
        vocab_map = _normalize_vocab_records(raw_list)
        print(f"[INFO] 已从本地词表加载: {target_cache}（原始 {len(raw_list)} 条，有效纯单词 {len(vocab_map)} 个）")
        return vocab_map

    if not db_url:
        raise ValueError(
            f"未找到本地词表 {target_cache}，且未提供 --db-url / DB_URL。"
            " 请先运行 book_publish\\export_vocab.py 拉取词表。"
        )

    import pymysql

    conn_kwargs = _parse_mysql_url(db_url)
    print(f"[INFO] 正在连接 MySQL 读取 word_dictionary: {conn_kwargs['host']}:{conn_kwargs['port']}/{conn_kwargs['database']}")
    vocab_kv: dict[str, int] = {}
    raw_words: list[str] = []
    conn = pymysql.connect(**conn_kwargs, read_timeout=60, write_timeout=60)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id, word FROM word_dictionary ORDER BY id ASC;")
            for row_id, word in cur.fetchall():
                if word is None or row_id is None:
                    continue
                cleaned = str(word).strip()
                if not cleaned:
                    continue
                raw_words.append(cleaned)
                if cleaned not in vocab_kv:
                    vocab_kv[cleaned] = int(row_id)
    finally:
        conn.close()

    vocab_map = _normalize_vocab_records(raw_words)
    print(f"[INFO] MySQL 读取完成：原始记录 {len(raw_words)} 条，有效纯单词 {len(vocab_map)} 个")

    if target_cache:
        target_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_cache.with_suffix(target_cache.suffix + ".tmp")
        tmp_path.write_text(json.dumps(vocab_kv, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, target_cache)
        print(f"[INFO] 已写入本地词表（{{\"word\": id}}）: {target_cache}")

    return vocab_map


def load_spacy_nlp(spacy_model: str = "en_core_web_sm"):
    import spacy
    # 启用 parser 句法分析，用于精确识别从句、并列句与句法树深度（区分简单句与复杂句）
    return spacy.load(spacy_model, disable=["ner"])


# ============================================================================
# 第 2 步：读取正文句子并做硬过滤
# ============================================================================

def _is_valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _passes_hard_filter(sent: dict[str, Any]) -> tuple[bool, str, int]:
    raw_text = sent.get("text")
    if not isinstance(raw_text, str):
        return False, "", 0
    text = raw_text.strip()
    if not text:
        return False, "", 0

    sentence_id = sent.get("sentence_id")
    if not isinstance(sentence_id, str) or not sentence_id.strip() or len(sentence_id.strip()) > 40:
        return False, "", 0

    start_ms = sent.get("start_ms")
    end_ms = sent.get("end_ms")
    if not (_is_valid_int(start_ms) and _is_valid_int(end_ms)):
        return False, "", 0
    if start_ms < 0 or end_ms <= start_ms:
        return False, "", 0
    duration_ms = end_ms - start_ms
    if not (MIN_DURATION_MS <= duration_ms <= MAX_DURATION_MS):
        return False, "", 0

    en_words = EN_WORD_RE.findall(text)
    word_count = len(en_words)
    if not (MIN_WORD_COUNT <= word_count <= MAX_WORD_COUNT):
        return False, "", 0

    # 语速合理性硬校验：过滤掉时间戳错位、漏句或夹杂超长停顿的异常对齐句
    wps = word_count / (duration_ms / 1000.0)
    if not (MIN_WORDS_PER_SEC <= wps <= MAX_WORDS_PER_SEC):
        return False, "", 0

    # 过滤残句（去引号后非大写字母开头）以及连珠炮式感叹/问号噪音句
    stripped = LEADING_QUOTES_RE.sub("", text)
    if not stripped or not stripped[0].isupper():
        return False, "", 0
    if (text.count("!") + text.count("?")) >= 3:
        return False, "", 0

    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars or all(ch.isupper() for ch in alpha_chars):
        return False, "", 0

    if URL_OR_EMAIL_RE.search(text) or ABNORMAL_SYMBOL_RE.search(text) or BOILERPLATE_RE.search(text):
        return False, "", 0

    digit_tokens = DIGIT_TOKEN_RE.findall(text)
    if len(digit_tokens) >= 3 or sum(len(tok) for tok in digit_tokens) >= 6:
        return False, "", 0

    if not VALID_ENDING_RE.search(text):
        return False, "", 0

    # 若句子携带 tran_zh 字段（字典），顺手校验简繁译文非空，防止漏翻句入选例句；未携带时兼容跳过
    if "tran_zh" in sent:
        tran_zh = sent.get("tran_zh")
        if not isinstance(tran_zh, dict):
            return False, "", 0
        zh_cn = tran_zh.get("zh_cn")
        zh_tw = tran_zh.get("zh_tw")
        if not (isinstance(zh_cn, str) and zh_cn.strip() and isinstance(zh_tw, str) and zh_tw.strip()):
            return False, "", 0

    return True, text, word_count


def load_and_filter_book_sentences(
    book_dir: Path,
    allowed_sentence_ids: set[str] | None = None,
) -> tuple[str, int, list[SentenceRecord], dict[str, SentenceRecord]]:
    book_json_path = book_dir / "book.json"
    if not book_json_path.is_file():
        raise FileNotFoundError(f"未找到 book.json: {book_json_path}")

    book_meta = json.loads(book_json_path.read_text(encoding="utf-8"))
    book_id = str(book_meta.get("book_id", "")).strip()
    if not book_id:
        raise ValueError(f"book.json 缺少有效的 book_id: {book_json_path}")
    if len(book_id) > 16:
        raise ValueError(f"book_id 超过 16 字符限制: {book_id!r}")

    chapters = book_meta.get("chapters", [])
    if not isinstance(chapters, list):
        raise ValueError(f"book.json 中 chapters 字段异常: {book_json_path}")

    total_sentences = 0
    qualified: list[SentenceRecord] = []
    sent_index: dict[str, SentenceRecord] = {}

    for ch in chapters:
        if not isinstance(ch, dict):
            continue
        if bool(ch.get("low_quality")):
            continue
        ch_idx = int(ch.get("chapter_index", 0))
        ch_id = str(ch.get("chapter_id", "")).strip() or f"{book_id}_c{ch_idx}"
        json_rel = str(ch.get("json_file", f"chapters/{ch_idx}.json"))
        audio_rel = str(ch.get("audio_file", f"audio/{ch_idx}.m4a"))
        ch_json_path = book_dir / json_rel
        if not ch_json_path.is_file():
            print(f"[WARN] 跳过缺失章节文件: {ch_json_path}")
            continue

        ch_data = json.loads(ch_json_path.read_text(encoding="utf-8"))
        if bool(ch_data.get("low_quality")):
            continue
        for para in ch_data.get("paragraphs", []):
            if not isinstance(para, dict):
                continue
            for sent in para.get("sentences", []):
                if not isinstance(sent, dict):
                    continue
                total_sentences += 1
                ok, text, word_count = _passes_hard_filter(sent)
                if not ok:
                    continue
                sid = str(sent["sentence_id"]).strip()
                if allowed_sentence_ids is not None and sid not in allowed_sentence_ids:
                    continue
                rec = SentenceRecord(
                    book_id=book_id,
                    chapter_id=ch_id,
                    chapter_index=ch_idx,
                    audio_file=audio_rel,
                    sentence_id=sid,
                    text=text,
                    start_ms=int(sent["start_ms"]),
                    end_ms=int(sent["end_ms"]),
                    word_count=word_count,
                )
                qualified.append(rec)
                sent_index[sid] = rec

    return book_id, total_sentences, qualified, sent_index


# ============================================================================
# 第 3 & 4 步：spaCy 句法提取、质量打分（0–100）与语法复杂度打分（0–100）
# ============================================================================

SUBORDINATE_CLAUSE_DEPS = {"advcl", "relcl", "ccomp", "xcomp", "acl", "csubj", "csubjpass", "parataxis"}


def _length_score(word_count: int) -> float:
    """基础句池长度分：偏好 6~16 词清爽完整句，4~5 词地道短句平滑衔接，17~24 词温和递减，25~42 词加速降权。"""
    if 6 <= word_count <= 16:
        return 40.0
    if word_count < 6:
        return max(34.0, 40.0 - (6 - word_count) * 3.0)
    if word_count <= 24:
        return 40.0 - (word_count - 16) * 1.5
    return max(8.0, 28.0 - (word_count - 24) * 2.0)


def _complex_length_score(word_count: int) -> float:
    """进阶复杂句池长度分：重点保护 12~26 词中长丰富句（12~24 词满分、25~26 词近满分），27~42 词明显软降权。"""
    if 12 <= word_count <= 24:
        return 40.0
    if word_count < 12:
        return max(26.0, 40.0 - (12 - word_count) * 2.0)
    if word_count <= 26:
        return 40.0 - (word_count - 24) * 1.0
    if word_count <= 32:
        return 38.0 - (word_count - 26) * 2.5
    return max(6.0, 23.0 - (word_count - 32) * 2.5)


def _classify_sentence_style(text: str) -> str:
    """识别句式与语体风格，避免两条例句全部落入平铺直叙的陈述句。"""
    trimmed = text.rstrip()
    core = trimmed.rstrip('"\'”’ ')
    if core.endswith("?"):
        return "question"
    if core.endswith("!"):
        return "exclamation"
    if QUOTE_CHAR_RE.search(text):
        return "dialogue"
    return "narrative"


def _cleanliness_score(
    text: str,
    propn_count: int,
    has_predicate: bool,
    word_count: int,
    has_dialogue_tag: bool = False,
    archaic_level: int = 0,
) -> float:
    score = 25.0
    stripped = LEADING_QUOTES_RE.sub("", text)
    if not stripped or not stripped[0].isupper():
        score -= 8.0
    if not has_predicate:
        # 无谓语动词的短语/残句大幅降权，防止冒充简单句
        score -= 15.0
    # 对话提示标签降权已统一收敛到 _pick_diverse_candidate 选句层面，此处不再重复扣分以免双重惩罚压低 score
    if archaic_level >= 2:
        # 面向现代英语学习者：强古英语/重方言句扣分，使其大幅后移且在跨书排序中处于弱势
        score -= 20.0
    elif archaic_level == 1:
        score -= 8.0
    if (text.count("“") != text.count("”")) or (text.count('"') % 2 != 0):
        # 跨句对话中仅带半边引号的残缺句适度降权，优先选用语义独立的完整例句
        score -= 8.0
    if "(" in text or ")" in text:
        score -= 5.0
    if "[" in text or "]" in text:
        score -= 5.0
    if "--" in text or "—" in text:
        score -= 1.0
    if ";" in text:
        score -= 1.0
    if propn_count > 3:
        score -= 5.0
    if any(ch.isdigit() for ch in text):
        score -= 5.0
    return max(0.0, score)


def _background_friendliness_score(mean_zipf: float) -> float:
    if mean_zipf >= 4.8:
        return 35.0
    return max(0.0, 35.0 - (4.8 - mean_zipf) * 9.0)


def _complex_pool_score(len_pts: float, clean_pts: float, mean_zipf: float, complexity: int) -> int:
    """进阶复杂句池专用质量分：放宽对中高级词汇（Zipf 3.7~4.8）的扣分，并奖励自然丰富的句法层次。"""
    if 3.7 <= mean_zipf <= 5.2:
        vocab_pts = 33.0
    elif mean_zipf > 5.2:
        vocab_pts = 28.0
    else:
        vocab_pts = max(12.0, 33.0 - (3.7 - mean_zipf) * 8.0)

    # 复杂度在 42~82 区间最适合进阶学习（既有从句/修饰层次，又不会晦涩难读）
    if 42 <= complexity <= 82:
        richness_bonus = 8.0
    elif complexity > 82:
        richness_bonus = 3.0
    else:
        richness_bonus = 4.0

    return max(0, min(100, int(round(len_pts + vocab_pts + clean_pts + richness_bonus - 5.0))))


def _dep_tree_depth(tokens: list[Any]) -> int:
    max_depth = 0
    for tok in tokens:
        if tok.is_punct or tok.is_space:
            continue
        depth = 0
        cur = tok
        while cur.head != cur and depth < 20:
            cur = cur.head
            depth += 1
        if depth > max_depth:
            max_depth = depth
    return max_depth


def _syntax_complexity_score(tokens: list[Any], word_count: int, mean_zipf: float) -> int:
    """评估句子语法复杂度（0–100）：综合从句数、并列谓语、介词短语、句法树深度与句长。"""
    sub_clauses = sum(1 for t in tokens if t.dep_ in SUBORDINATE_CLAUSE_DEPS)
    coord_verbs = sum(1 for t in tokens if t.dep_ == "conj" and t.pos_ in {"VERB", "AUX"})
    prep_phrases = sum(1 for t in tokens if t.dep_ == "prep")
    tree_depth = _dep_tree_depth(tokens)

    pts = 0.0
    pts += min(45.0, sub_clauses * 18.0)
    pts += min(20.0, coord_verbs * 12.0)
    pts += min(12.0, prep_phrases * 4.0)
    pts += min(16.0, max(0, tree_depth - 3) * 4.0)
    pts += min(18.0, max(0, word_count - 8) * 1.2)
    pts += min(10.0, max(0.0, 5.2 - mean_zipf) * 6.0)
    return max(0, min(100, int(round(pts))))


def extract_candidates(
    sentences: list[SentenceRecord],
    vocab_map: dict[str, str],
    nlp: Any = None,
    spacy_model: str = "en_core_web_sm",
    batch_size: int = 256,
) -> dict[str, list[CandidateItem]]:
    from wordfreq import zipf_frequency

    if nlp is None:
        nlp = load_spacy_nlp(spacy_model)

    has_hyphen_vocab = any("-" in w for w in vocab_map)
    content_pos_set = {"NOUN", "VERB", "ADJ", "ADV"}
    zipf_cache: dict[str, float] = {}

    def get_zipf(w: str) -> float:
        val = zipf_cache.get(w)
        if val is None:
            val = float(zipf_frequency(w, "en"))
            zipf_cache[w] = val
        return val

    candidates_by_word: dict[str, list[CandidateItem]] = defaultdict(list)
    texts = [s.text for s in sentences]

    for sent_rec, doc in zip(sentences, nlp.pipe(texts, batch_size=batch_size)):
        propn_count = 0
        content_entries: list[tuple[int, float]] = []
        fallback_entries: list[tuple[int, float]] = []
        matched_words: dict[str, tuple[str, int, int, set[int], str]] = {}

        tokens = list(doc)
        for i, tok in enumerate(tokens):
            if tok.pos_ == "PROPN":
                propn_count += 1
                continue
            if tok.is_punct or tok.is_space or tok.pos_ == "SYM":
                continue
            raw_tok = tok.text
            if any(ch.isdigit() for ch in raw_tok) or not any(ch.isalpha() for ch in raw_tok):
                continue

            raw_lower = raw_tok.lower()
            lemma_lower = tok.lemma_.strip().lower()
            tok_zipf = max(get_zipf(lemma_lower), get_zipf(raw_lower))
            if tok.pos_ in content_pos_set:
                content_entries.append((i, tok_zipf))
            else:
                fallback_entries.append((i, tok_zipf))

            prefer_raw = (
                tok.pos_ in {"ADJ", "NOUN", "ADV"}
                and tok.tag_ not in {"NNS", "NNPS"}
                and raw_lower != lemma_lower
            )
            if prefer_raw:
                db_word = vocab_map.get(raw_lower) or vocab_map.get(lemma_lower)
            else:
                db_word = vocab_map.get(lemma_lower) or vocab_map.get(raw_lower)
            if db_word and db_word not in matched_words:
                pos_tag = POS_MAP.get(tok.pos_, "other")
                matched_words[db_word] = (pos_tag, tok.idx, tok.idx + len(raw_tok), {i}, raw_lower)

        if has_hyphen_vocab and len(tokens) >= 3:
            for i in range(len(tokens) - 2):
                t1, t2, t3 = tokens[i], tokens[i + 1], tokens[i + 2]
                if t2.text != "-":
                    continue
                if t1.idx + len(t1.text) != t2.idx or t2.idx + len(t2.text) != t3.idx:
                    continue
                if t1.pos_ == "PROPN" or t3.pos_ == "PROPN":
                    continue
                hy_lower = f"{t1.text}-{t3.text}".lower()
                db_word = vocab_map.get(hy_lower)
                if db_word and db_word not in matched_words:
                    pos_tag = POS_MAP.get(t3.pos_, POS_MAP.get(t1.pos_, "other"))
                    matched_words[db_word] = (pos_tag, t1.idx, t3.idx + len(t3.text), {i, i + 2}, hy_lower)

        if not matched_words:
            continue

        has_predicate = any(t.pos_ in {"VERB", "AUX"} for t in tokens)
        has_dialogue_tag = bool(DIALOGUE_TAG_RE.search(sent_rec.text))
        sent_archaic_level, archaic_hits = _detect_archaic_level(sent_rec.text, tokens)
        sent_style = _classify_sentence_style(sent_rec.text)
        first_word_tok = next((t for t in tokens if not t.is_punct and not t.is_space), None)
        starts_with_pronoun = bool(first_word_tok is not None and first_word_tok.pos_ == "PRON")

        len_pts = _length_score(sent_rec.word_count)
        complex_len_pts = _complex_length_score(sent_rec.word_count)
        clean_pts_modern = _cleanliness_score(
            sent_rec.text,
            propn_count,
            has_predicate,
            sent_rec.word_count,
            has_dialogue_tag=False,
            archaic_level=0,
        )
        clean_pts_sent = (
            _cleanliness_score(
                sent_rec.text,
                propn_count,
                has_predicate,
                sent_rec.word_count,
                has_dialogue_tag=False,
                archaic_level=sent_archaic_level,
            )
            if sent_archaic_level > 0
            else clean_pts_modern
        )

        total_content_sum = sum(z for _, z in content_entries)
        total_content_cnt = len(content_entries)
        content_by_idx = dict(content_entries)

        total_fallback_sum = sum(z for _, z in fallback_entries)
        total_fallback_cnt = len(fallback_entries)
        fallback_by_idx = dict(fallback_entries)

        # 整句平均词频用于计算语法复杂度（不依赖具体目标词）
        sent_mean_zipf = (
            total_content_sum / total_content_cnt
            if total_content_cnt > 0
            else (total_fallback_sum / total_fallback_cnt if total_fallback_cnt > 0 else 5.0)
        )
        sent_complexity = _syntax_complexity_score(tokens, sent_rec.word_count, sent_mean_zipf)

        for db_word, (pos_tag, char_start, char_end, excluded_idxs, surface_form) in matched_words.items():
            exc_c_sum = sum(content_by_idx[idx] for idx in excluded_idxs if idx in content_by_idx)
            exc_c_cnt = sum(1 for idx in excluded_idxs if idx in content_by_idx)
            rem_c_cnt = total_content_cnt - exc_c_cnt

            if rem_c_cnt > 0:
                mean_zipf = (total_content_sum - exc_c_sum) / rem_c_cnt
            else:
                exc_f_sum = sum(fallback_by_idx[idx] for idx in excluded_idxs if idx in fallback_by_idx)
                exc_f_cnt = sum(1 for idx in excluded_idxs if idx in fallback_by_idx)
                rem_f_cnt = total_fallback_cnt - exc_f_cnt
                mean_zipf = (total_fallback_sum - exc_f_sum) / rem_f_cnt if rem_f_cnt > 0 else 5.0

            bg_pts = _background_friendliness_score(mean_zipf)
            w_lower = db_word.lower()
            is_speech_target = w_lower in SPEECH_TAG_TARGET_LEMMAS
            eff_has_dialogue_tag = False if is_speech_target else has_dialogue_tag
            is_archaic_exempt = (
                w_lower in ARCHAIC_TARGET_WORDS
                and (w_lower in ARCHAIC_STRONG_WORDS or archaic_hits == {w_lower})
            )
            eff_archaic_level = 0 if is_archaic_exempt else sent_archaic_level
            clean_pts = clean_pts_modern if eff_archaic_level == 0 else clean_pts_sent
            archaic_score_adj = -15 if eff_archaic_level >= 2 else 0
            total_score = max(0, min(100, int(round(len_pts + bg_pts + clean_pts)) + archaic_score_adj))
            c_score = max(0, min(100, _complex_pool_score(complex_len_pts, clean_pts, mean_zipf, sent_complexity) + archaic_score_adj))

            candidates_by_word[db_word].append(
                CandidateItem(
                    word=db_word,
                    book_id=sent_rec.book_id,
                    chapter_id=sent_rec.chapter_id,
                    sentence_id=sent_rec.sentence_id,
                    pos=pos_tag,
                    score=total_score,
                    char_start=char_start,
                    char_end=char_end,
                    word_count=sent_rec.word_count,
                    complexity=sent_complexity,
                    complex_score=c_score,
                    style=sent_style,
                    surface_form=surface_form,
                    has_dialogue_tag=eff_has_dialogue_tag,
                    starts_with_pronoun=starts_with_pronoun,
                    archaic_level=eff_archaic_level,
                )
            )

    return candidates_by_word


# ============================================================================
# 第 5 步：每词选 Top N 与写入前自检
# ============================================================================

def _pick_diverse_candidate(
    pool: list[CandidateItem],
    rng: random.Random,
    sentence_usage: dict[str, int],
    exclude_sids: set[str],
    *,
    for_complex: bool = False,
    prefer_base_form: str | None = None,
    avoid_chapter: str | None = None,
    prefer_diff_pos: str | None = None,
    avoid_style: str | None = None,
    avoid_surface_form: str | None = None,
    avoid_dialogue_tag: bool = False,
    avoid_pronoun_start: bool | None = None,
    avoid_long_sentence: bool = False,
    contrast_complexity: int | None = None,
) -> CandidateItem | None:
    """在候选池中兼顾高质量、全局防撞句、跨章节/跨词性/跨句式风格/跨词形与随机多样性，抽取 1 条例句。"""
    avail = [c for c in pool if c.sentence_id not in exclude_sids]
    if not avail:
        return None

    scored: list[tuple[float, float, CandidateItem]] = []
    for c in avail:
        prio = float(c.complex_score if for_complex else c.score)
        # 强烈偏好尚未被本书其他单词选过的句子；若全部用过则挑复用次数最少的
        prio -= USAGE_REUSE_PENALTY * sentence_usage[c.sentence_id]
        if prefer_base_form is not None and c.surface_form == prefer_base_form:
            prio += 3.0
        if avoid_chapter is not None and c.chapter_id != avoid_chapter:
            prio += 10.0
        if prefer_diff_pos is not None and c.pos != prefer_diff_pos:
            prio += 8.0
        if avoid_style is not None and c.style != avoid_style:
            # 鼓励搭配不同句式风格（疑问/感叹/无旁白标签的干净对话），避免倒贴加分拉高带 "said X" 旁白的对话句
            if not c.has_dialogue_tag:
                prio += 10.0
        if avoid_surface_form is not None and c.surface_form and c.surface_form != avoid_surface_form:
            # 鼓励同一单词两句覆盖不同词形（如原形 + 过去式/复数/分词）
            prio += 6.0
        if c.has_dialogue_tag:
            # 轻度软降权：有干净非旁白候选时优先选干净句，但仍保留足够比例且绝不丢词
            prio -= 10.0
        if avoid_dialogue_tag and c.has_dialogue_tag:
            # 避免两句都出现 "he said / she replied" 类对话提示标签
            prio -= 12.0
        if c.archaic_level >= 2:
            # 强古英语/重方言大幅软降权：只要存在任何现代候选（即便已被其他词复用）就绝不入选，无现代候选时仍保词不丢
            prio -= 120.0
        elif c.archaic_level == 1:
            prio -= 25.0
        if c.word_count >= 33:
            # 超长句（33~42 词）强软降权：有更短候选时尽量避开，无替代候选时仍正常保留不丢词
            prio -= 32.0
        elif c.word_count >= 27:
            # 较长句（27~32 词）温和软降权；21~26 词中长句不扣分，保留丰富语法多样性
            prio -= 10.0
        if avoid_long_sentence and c.word_count >= 27:
            # 同一词若前一句已偏长（>=22 词），进一步避免再搭一条长句造成阅读疲劳
            prio -= 8.0
        if avoid_pronoun_start is not None and c.starts_with_pronoun != avoid_pronoun_start:
            # 鼓励两句起手式不同，减少连续 "He ... / She ..." 单调感
            prio += 4.0
        if contrast_complexity is not None:
            prio += min(15.0, abs(c.complexity - contrast_complexity) * 0.5)
        scored.append((prio, rng.random(), c))

    # 同优先级按随机数打散，彻底消除对前几章的顺序偏好
    scored.sort(key=lambda x: (-x[0], x[1]))
    best_prio = scored[0][0]

    # 在接近最优优先级的优质候选中随机抽样（既保质量与防撞句，又防止被降权的旁白句轻易混入随机池）
    top_band = [item for item in scored if item[0] >= best_prio - 7.0]
    rng.shuffle(top_band)
    sample_pool = top_band[:RANDOM_POOL_SIZE]
    return rng.choice(sample_pool)[2]


def select_top_sentences(
    candidates_by_word: dict[str, list[CandidateItem]],
    max_per_word: int = 2,
    book_id: str = "",
) -> tuple[list[dict[str, Any]], int, int]:
    """为每个词精选多样性例句：默认「1 句清爽基础句 + 1 句丰富进阶句」，兼顾跨章节/跨词性/跨句式/跨词形与防撞句。"""
    seed_key = book_id or (next(iter(candidates_by_word.values()))[0].book_id if candidates_by_word else "default")
    seed_int = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)

    # 稀缺词优先选句，高频词候选充足，更容易避开已被占用的句子，最大限度减少跨词重复
    word_order = list(candidates_by_word.keys())
    word_order.sort(key=lambda w: (len(candidates_by_word[w]), rng.random()))

    sentence_usage: dict[str, int] = defaultdict(int)
    selected_by_word: dict[str, list[tuple[CandidateItem, int]]] = {}
    full_count_words = 0
    single_only_words = 0

    for word in word_order:
        cands = candidates_by_word[word]
        if not cands:
            continue

        word_lower = word.lower()
        simple_pool = [c for c in cands if c.complexity < COMPLEXITY_THRESHOLD]
        complex_pool = [c for c in cands if c.complexity >= COMPLEXITY_THRESHOLD]
        has_modern_all = any(c.archaic_level < 2 for c in cands)
        has_modern_simple = any(c.archaic_level < 2 for c in simple_pool)
        has_modern_complex = any(c.archaic_level < 2 for c in complex_pool)
        use_split_pools = (
            max_per_word >= 2
            and bool(simple_pool)
            and bool(complex_pool)
            and ((has_modern_simple and has_modern_complex) or not has_modern_all)
        )
        selected: list[tuple[CandidateItem, int]] = []
        used_sids: set[str] = set()

        if use_split_pools:
            # 黄金搭配：第 1 句清爽基础句（轻偏好原形） + 第 2 句丰富进阶句（跨章节、跨词性、跨句式、跨词形、防撞句）
            first = _pick_diverse_candidate(
                simple_pool,
                rng,
                sentence_usage,
                used_sids,
                for_complex=False,
                prefer_base_form=word_lower,
            )
            if first is not None:
                selected.append((first, first.score))
                used_sids.add(first.sentence_id)
                second = _pick_diverse_candidate(
                    complex_pool,
                    rng,
                    sentence_usage,
                    used_sids,
                    for_complex=True,
                    avoid_chapter=first.chapter_id,
                    prefer_diff_pos=first.pos,
                    avoid_style=first.style,
                    avoid_surface_form=first.surface_form,
                    avoid_dialogue_tag=first.has_dialogue_tag,
                    avoid_pronoun_start=first.starts_with_pronoun,
                    avoid_long_sentence=(first.word_count >= 22),
                )
                if second is not None:
                    selected.append((second, second.complex_score))
                    used_sids.add(second.sentence_id)
        else:
            # 单池候选 / 跨池现代句兜底（避免某池全是古英语时硬凑古句）：记录实际打分池分数
            only_complex = bool(complex_pool and not simple_pool)
            use_complex = only_complex or (has_modern_complex and not has_modern_simple)
            first = _pick_diverse_candidate(
                cands,
                rng,
                sentence_usage,
                used_sids,
                for_complex=use_complex,
                prefer_base_form=word_lower,
            )
            if first is not None:
                selected.append((first, first.complex_score if use_complex else first.score))
                used_sids.add(first.sentence_id)
            if max_per_word >= 2 and selected:
                first_cand = selected[0][0]
                second = _pick_diverse_candidate(
                    cands,
                    rng,
                    sentence_usage,
                    used_sids,
                    for_complex=use_complex,
                    avoid_chapter=first_cand.chapter_id,
                    prefer_diff_pos=first_cand.pos,
                    avoid_style=first_cand.style,
                    avoid_surface_form=first_cand.surface_form,
                    avoid_dialogue_tag=first_cand.has_dialogue_tag,
                    avoid_pronoun_start=first_cand.starts_with_pronoun,
                    avoid_long_sentence=(first_cand.word_count >= 22),
                    contrast_complexity=first_cand.complexity,
                )
                if second is not None:
                    selected.append((second, second.complex_score if use_complex else second.score))
                    used_sids.add(second.sentence_id)

        # 若 max_per_word > 2，继续补齐
        while len(selected) < max_per_word:
            prev = selected[-1][0] if selected else None
            use_complex_nxt = (len(selected) % 2 == 1)
            nxt = _pick_diverse_candidate(
                cands,
                rng,
                sentence_usage,
                used_sids,
                for_complex=use_complex_nxt,
                avoid_chapter=prev.chapter_id if prev else None,
                prefer_diff_pos=prev.pos if prev else None,
                avoid_style=prev.style if prev else None,
                avoid_surface_form=prev.surface_form if prev else None,
                avoid_dialogue_tag=prev.has_dialogue_tag if prev else False,
                avoid_pronoun_start=prev.starts_with_pronoun if prev else None,
                avoid_long_sentence=(prev.word_count >= 22) if prev else False,
            )
            if nxt is None:
                break
            selected.append((nxt, nxt.complex_score if use_complex_nxt else nxt.score))
            used_sids.add(nxt.sentence_id)

        for cand, _ in selected:
            sentence_usage[cand.sentence_id] += 1

        selected_by_word[word] = selected
        if len(selected) >= max_per_word:
            full_count_words += 1
        elif len(selected) == 1:
            single_only_words += 1

    items: list[dict[str, Any]] = []
    for word in sorted(selected_by_word.keys(), key=lambda w: (w.lower(), w)):
        for rank, (cand, used_score) in enumerate(selected_by_word[word], start=1):
            items.append(
                {
                    "word": cand.word,
                    "book_id": cand.book_id,
                    "sentence_id": cand.sentence_id,
                    "pos": cand.pos,
                    "rank_in_book": rank,
                    "score": used_score,
                    "char_start": cand.char_start,
                    "char_end": cand.char_end,
                }
            )

    return items, full_count_words, single_only_words


def validate_items(
    items: list[dict[str, Any]],
    sent_index: dict[str, SentenceRecord],
    max_per_word: int = 2,
) -> None:
    seen_pairs: set[tuple[str, str]] = set()
    allowed_ranks = set(range(1, max_per_word + 1))

    for idx, item in enumerate(items):
        word = item["word"]
        book_id = item["book_id"]
        sentence_id = item["sentence_id"]
        pos = item["pos"]
        rank = item["rank_in_book"]
        score = item["score"]
        char_start = item["char_start"]
        char_end = item["char_end"]

        if not isinstance(word, str) or not word:
            raise ValueError(f"第 {idx} 条记录 word 非法: {word!r}")
        if not isinstance(book_id, str) or not (1 <= len(book_id) <= 16):
            raise ValueError(f"第 {idx} 条记录 book_id 非法（需 1..16 字符）: {book_id!r}")
        if not isinstance(sentence_id, str) or not (1 <= len(sentence_id) <= 40):
            raise ValueError(f"第 {idx} 条记录 sentence_id 非法（需 1..40 字符）: {sentence_id!r}")
        if not isinstance(pos, str) or not (1 <= len(pos) <= 8):
            raise ValueError(f"第 {idx} 条记录 pos 非法（需 1..8 字符）: {pos!r}")
        if not _is_valid_int(score) or not (0 <= score <= 100):
            raise ValueError(f"第 {idx} 条记录 score 非法（需 0..100 整数）: {score!r}")
        if not _is_valid_int(rank) or rank not in allowed_ranks:
            raise ValueError(f"第 {idx} 条记录 rank_in_book 非法: {rank!r}")
        if not (_is_valid_int(char_start) and _is_valid_int(char_end)) or not (0 <= char_start <= char_end):
            raise ValueError(f"第 {idx} 条记录高亮偏移非法: {char_start}..{char_end}")

        rec = sent_index.get(sentence_id)
        if rec is not None and char_end > len(rec.text):
            raise ValueError(f"第 {idx} 条记录高亮越界: {char_start}..{char_end} > len(text)={len(rec.text)}")

        pair = (word, sentence_id)
        if pair in seen_pairs:
            raise ValueError(f"检测到重复映射 (word, sentence_id): {pair!r}")
        seen_pairs.add(pair)


def write_output_json(out_json: Path, items: list[dict[str, Any]]) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_json.with_suffix(out_json.suffix + ".tmp")
    # 使用紧凑 JSON 减少约 50% 文件体积，避免超长名著触发后端单文件 20 MB 上传上限
    tmp_path.write_text(json.dumps({"items": items}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp_path, out_json)


def run_extract_for_book(
    book_dir: Path,
    out_json: Path,
    vocab_map: dict[str, str],
    nlp: Any = None,
    spacy_model: str = "en_core_web_sm",
    max_per_word: int = 2,
    allowed_sentence_ids: set[str] | None = None,
) -> ExtractResult:
    book_id, total_sentences, qualified, sent_index = load_and_filter_book_sentences(
        book_dir,
        allowed_sentence_ids=allowed_sentence_ids,
    )
    candidates = extract_candidates(
        sentences=qualified,
        vocab_map=vocab_map,
        nlp=nlp,
        spacy_model=spacy_model,
    )
    items, full_words, single_words = select_top_sentences(candidates, max_per_word=max_per_word, book_id=book_id)
    validate_items(items, sent_index, max_per_word=max_per_word)
    write_output_json(out_json, items)
    unique_sids = sorted({item["sentence_id"] for item in items})

    return ExtractResult(
        book_id=book_id,
        book_dir=book_dir,
        out_json=out_json,
        total_sentences=total_sentences,
        qualified_sentences=len(qualified),
        matched_words=len(candidates),
        full_count_words=full_words,
        single_only_words=single_words,
        total_items=len(items),
        unique_sentence_ids=unique_sids,
        sent_index=sent_index,
    )


def print_extract_summary(res: ExtractResult, max_per_word: int = 2) -> None:
    print("\n" + "=" * 60)
    print(f"【模块 1：例句映射表生成完成】book_id={res.book_id} ({res.book_dir.name})")
    print(f"- 全书正文总句数：{res.total_sentences}")
    print(f"- 硬过滤后合格句数：{res.qualified_sentences}")
    print(
        f"- 命中词典单词数：{res.matched_words}"
        f"（选满 {max_per_word} 条：{res.full_count_words}，仅 1 条：{res.single_only_words}）"
    )
    print(f"- 最终生成映射总条数：{res.total_items}")
    print(f"- 去重后需切音频的唯一句子数：{len(res.unique_sentence_ids)}")
    print(f"- 输出 JSON：{res.out_json}")
    print("=" * 60)


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = argparse.ArgumentParser(description="模块 1：从单本 V55 图书筛选单词例句，生成 word_book_sentences.json。")
    parser.add_argument("--book-dir", required=True, type=Path, help="V55 图书目录")
    parser.add_argument("--out-json", required=True, type=Path, help="输出的 word_book_sentences.json 路径")
    parser.add_argument("--db-url", default=None, help="MySQL 连接串（或环境变量 DB_URL）")
    parser.add_argument("--vocab-cache", type=Path, default=None, help="本地词表缓存 JSON 路径")
    parser.add_argument("--refresh-vocab-cache", action="store_true", help="强制重新查库刷新缓存")
    parser.add_argument("--max-per-word", type=int, default=2, help="每词最多例句数（默认 2）")
    parser.add_argument("--spacy-model", default="en_core_web_sm", help="spaCy 模型名（默认 en_core_web_sm）")
    args = parser.parse_args(argv)

    if args.max_per_word < 1:
        print("[FAIL] --max-per-word 必须 >= 1", file=sys.stderr)
        return 1

    vocab_map = load_vocab(
        db_url=args.db_url or os.getenv("DB_URL"),
        vocab_cache_path=args.vocab_cache.resolve() if args.vocab_cache else None,
        refresh_cache=args.refresh_vocab_cache,
    )
    res = run_extract_for_book(
        book_dir=args.book_dir.resolve(),
        out_json=args.out_json.resolve(),
        vocab_map=vocab_map,
        spacy_model=args.spacy_model,
        max_per_word=args.max_per_word,
    )
    print_extract_summary(res, max_per_word=args.max_per_word)
    return 0


if __name__ == "__main__":
    sys.exit(main())
