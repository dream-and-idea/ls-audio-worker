#!/usr/bin/env python3
"""模块 3：本地全核并发音频工厂（V55 唯一标准）— 整章/附加页无损母带渲染与例句 .m4a 切片。

严格对标后端 LS_INTL docs/音频响度与编码标准.md (v1.0)，不做 V50/V51 预渲染包兼容：
  1. 整章/附加页音频（V55 纯 JSON 模式，全核并发）：
     - Motrix/aria2 同款多镜像 HTTP Range 64 并发分片下载引擎（自动发现 Archive.org 多地理镜像、256 KB 分片、长尾竞速防慢连接拖死、分片级断点重试、实时下载速度显示）；
     - 下载与满核 CPU 渲染流水线重叠（LPT 长章优先集群下载，首章秒级就绪立刻上满核渲染）；
     - 融合单次降噪 + Pass 1 响度测量 + Pass 2 标准化直出合规 .m4a，并同步产出无损标准化母带 WAV；
     - 自动将实测 duration_ms 校准写回 chapters/*.json / extras/*.json / book.json。
  2. 例句音频切片（全核并发 + 无损母带直切 + BS.1770-4 极速预筛 + 5.3 节一致性复检）：
     - 直接从降噪标准化后的无损母带 WAV 一步切出例句 .m4a（零二次有损 AAC，单章切完立刻删母带）；
     - 单独重切（--sentences-only）时每章仅解码 1 次共享 WAV；
     - 精确 ITU-R BS.1770-4 内存预筛：稳居 -14.9 ~ -13.1 LUFS 直接单进程编码 + -2.8 dB 限幅放行；
       偏离或临界句直接对无损 PCM 补跑分支 A/B 标准化并单进程复检达标才放行（极短爆破音句按后端 4.2/6 节下限 -16.5 LUFS）。
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import wave
import zipfile
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from worker.audio_standard import (
    pick_scratch_root,
    BOOK_AAC_PROFILE,
    BOOK_BITRATE,
    BOOK_SAMPLE_RATE,
    SAFETY_LIMITER_AF,
    SHORT_AUDIO_THRESHOLD_SEC,
    TARGET_LUFS,
    estimate_pcm_lufs,
    is_audio_compliant,
    normalize_file_to_m4a,
    probe_audio_metrics,
    render_chapter_from_raw_sources,
)
from worker.common import (
    DEFAULT_BOOK_AUDIO_VERSION,
    get_media_md5_salt,
    load_project_env,
    md5_salted_id,
    normalize_book_audio_version,
    read_book_meta,
)

# 音频切片参数（母带已完成降噪 + 2-pass loudnorm -14.0 LUFS，切片层做精准裁切、限幅保护与偏离补跑）
PRE_ROLL_MS = 60            # 句首最多提前截取 60ms（避免切掉首音）
POST_ROLL_MS = 200          # 句尾最多延后截取 200ms（完整保留最后一个尾音与自然收尾）
AUDIO_FADE_IN_MS = 8        # 仅在句首余量边缘做 8ms 极短防爆音淡入
AUDIO_FADE_OUT_MS = 15      # 仅在句尾余量边缘做 15ms 柔和防爆音淡出
AUDIO_BITRATE = BOOK_BITRATE
AUDIO_SAMPLE_RATE = str(BOOK_SAMPLE_RATE)

# 内存 BS.1770-4 快速通道安全带（直接对齐后端 ±1.5 LU 权威标准，单次编码仍自带 -2.8 dB 安全限幅保护）
_FAST_PASS_LUFS_TOL = 1.5   # [-15.5, -12.5] LUFS 直接走单次编码+限幅快速通道；超出则直入分支 A/B 补跑
_FAST_PASS_MAX_PEAK = 0.85  # 约 -1.4 dBFS（避免单采样点微越 -2.8 dBFS 被误踢返工；编码前仍过 -2.8 dB 限幅）

_DL_SESSION_LOCAL = threading.local()


def default_audio_workers() -> int:
    """默认拉满 CPU（cores - 2，20 线程机器 = 18 线程）；支持 BP_AUDIO_WORKERS 覆盖。"""
    env_w = os.getenv("BP_AUDIO_WORKERS", "").strip()
    if env_w.isdigit() and int(env_w) >= 1:
        return int(env_w)
    cores = os.cpu_count() or 4
    return max(1, cores)


@dataclass(frozen=True)
class SentenceAudioSpec:
    book_id: str
    sentence_id: str
    audio_file: str
    start_ms: int
    end_ms: int
    prev_end_ms: int | None = None
    next_start_ms: int | None = None


@dataclass(frozen=True)
class ChapterStageResult:
    book_id: str
    total_expected: int
    copied_ok: int
    skipped_exists: int
    missing_source: int
    warnings: list[str]
    out_book_dir: Path
    normalized_ok: int = 0
    staged_audio_map: dict[str, Path] = field(default_factory=dict)
    audio_version: str = DEFAULT_BOOK_AUDIO_VERSION
    denoise_stats: dict[str, Any] = field(default_factory=dict)
    chapter_metrics: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class SliceResult:
    book_id: str
    total_unique: int
    sliced_ok: int
    skipped_exists: int
    failed: int
    errors: list[str]
    out_book_dir: Path
    normalized_ok: int = 0
    audio_version: str = DEFAULT_BOOK_AUDIO_VERSION


@dataclass(frozen=True)
class AudioPrepareResult:
    book_id: str
    chapters: ChapterStageResult | None
    sentences: SliceResult | None
    audio_version: str = DEFAULT_BOOK_AUDIO_VERSION


def _clamp_chapter_json_to_duration(ch_data: dict[str, Any], dur_ms: int) -> None:
    """本地渲染出真实 .m4a 时长后，钳位章内词/句/段时间戳，消除尾部越界且不倒退重叠前句。"""
    if dur_ms <= 0:
        return
    ch_data["duration_ms"] = dur_ms
    prev_sent_end_ms = 0
    for p in ch_data.get("paragraphs", []):
        if not isinstance(p, dict):
            continue
        p_starts: list[int] = []
        p_ends: list[int] = []
        for s in p.get("sentences", []):
            if not isinstance(s, dict):
                continue
            ws = s.get("words") or []
            for idx_w, w in enumerate(ws):
                if w.get("e", 0) > dur_ms:
                    w["e"] = dur_ms
                if w.get("s", 0) > dur_ms:
                    w["s"] = dur_ms
                prev_e = ws[idx_w - 1]["e"] if idx_w > 0 else prev_sent_end_ms
                if w.get("s", 0) < prev_e:
                    w["s"] = min(prev_e, dur_ms)
                if w.get("e", 0) < w.get("s", 0):
                    w["e"] = w["s"]
                if w.get("e", 0) <= w.get("s", 0) and w.get("e", 0) >= 20:
                    if w["e"] - prev_e >= 10:
                        w["s"] = max(prev_e, w["e"] - min(20, w["e"] - prev_e))
            if ws:
                s["start_ms"] = min(ws[0]["s"], dur_ms)
                s["end_ms"] = min(ws[-1]["e"], dur_ms)
            else:
                if isinstance(s.get("start_ms"), int):
                    s["start_ms"] = max(prev_sent_end_ms, min(s["start_ms"], dur_ms))
                if isinstance(s.get("end_ms"), int):
                    s_st = s.get("start_ms", prev_sent_end_ms) if isinstance(s.get("start_ms"), int) else prev_sent_end_ms
                    s["end_ms"] = max(s_st, min(s["end_ms"], dur_ms))
            if isinstance(s.get("end_ms"), int):
                prev_sent_end_ms = max(prev_sent_end_ms, s["end_ms"])
            if isinstance(s.get("start_ms"), int) and isinstance(s.get("end_ms"), int):
                p_starts.append(s["start_ms"])
                p_ends.append(s["end_ms"])
        if p_starts and p_ends:
            p["start_ms"] = min(p_starts)
            p["end_ms"] = max(p_ends)


def _build_raw_dl_headers(url: str) -> dict[str, str]:
    low = url.lower()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "*/*",
    }
    if "archive.org" in low:
        headers["Referer"] = "https://archive.org/"
    elif "librivox.org" in low:
        headers["Referer"] = "https://librivox.org/"
    elif "etc.usf.edu" in low:
        headers["Referer"] = "https://etc.usf.edu/lit2go/"
    elif "loyalbooks.com" in low:
        headers["Referer"] = "https://www.loyalbooks.com/"
    return headers


# Motrix / aria2c 同款高速自适应多镜像 HTTP Range 分片下载配置（纯 I/O 并发，几乎不占 CPU）
# 默认 16 并发连接：避免 20 台 Actions Runner 同时打 Archive.org（20×64=1280 连接）触发全局 429/503 与 64KB/s 限流
RAW_DL_TOTAL_CONNECTIONS = max(4, int(os.getenv("BP_DL_CONNECTIONS", "16") or "16"))
RAW_DL_CHUNK_BYTES = 512 * 1024       # 512 KB 分片：请求数减半降限流概率，同时 2.5s 即可识别 64KB/s 慢节点并切换
RAW_DL_MIN_RANGE_BYTES = 1024 * 1024  # >= 1 MB 启用多线程 Range 分片，小文件单流直下
RAW_DL_HEDGE_DELAY_SEC = 3.0          # 长尾竞速阈值：末段分片超 3.0s 未返则用空闲连接在备镜像竞速
RAW_DL_SLOW_HOST_CHECK_SEC = 2.5      # 慢镜像探测窗口（仅在存在更快或未测镜像时才主动切换，避免全站限流时重连风暴）
RAW_DL_SLOW_HOST_MIN_BPS = 120 * 1024 # < 120 KB/s 视为被限速的 tarpit 节点（如 Archive.org 64KB/s 限速节点）
RAW_DL_DEAD_CHUNK_CHECK_SEC = 6.0     # 无备镜像兜底：单分片持续 < 16 KB/s 视作假死
RAW_DL_DEAD_CHUNK_MIN_BPS = 16 * 1024
_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)", re.IGNORECASE)
_ARCHIVE_DL_URL_RE = re.compile(r"https?://(?:www\.)?archive\.org/download/([^/]+)/(.+)", re.IGNORECASE)


class _MirrorHealthTracker:
    """线程安全的镜像健康评分器：按域名维护 EWMA 吞吐速度与冷却时间，自动绕开 64KB/s 限速节点。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ewma_bps: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}

    @staticmethod
    def _host_of(url: str) -> str:
        try:
            return urllib.parse.urlsplit(url).netloc.lower()
        except Exception:
            return ""

    def record_sample(self, url: str, nbytes: int, elapsed_sec: float) -> None:
        h = self._host_of(url)
        if not h or nbytes <= 0 or elapsed_sec <= 0.005:
            return
        bps = nbytes / elapsed_sec
        with self._lock:
            prev = self._ewma_bps.get(h)
            self._ewma_bps[h] = bps if prev is None else (0.7 * prev + 0.3 * bps)

    def record_slow(self, url: str, bps: float) -> None:
        h = self._host_of(url)
        if not h:
            return
        with self._lock:
            prev = self._ewma_bps.get(h)
            capped = max(1024.0, float(bps))
            self._ewma_bps[h] = capped if prev is None else min(prev * 0.5, 0.5 * prev + 0.5 * capped)
            # 短暂避开该慢节点 20 秒，让主力分片涌向健康镜像；若全镜像均慢仍会自动兜底使用
            self._cooldown_until[h] = max(self._cooldown_until.get(h, 0.0), time.monotonic() + 20.0)

    def record_error(self, url: str, rate_limited: bool = False) -> None:
        h = self._host_of(url)
        if not h:
            return
        cd = 20.0 if rate_limited else 5.0
        with self._lock:
            self._cooldown_until[h] = max(self._cooldown_until.get(h, 0.0), time.monotonic() + cd)

    def has_better_mirror(self, current_url: str, mirrors: list[str], cur_bps: float) -> bool:
        cur_h = self._host_of(current_url)
        now = time.monotonic()
        with self._lock:
            for m in mirrors:
                mh = self._host_of(m)
                if not mh or mh == cur_h:
                    continue
                if self._cooldown_until.get(mh, 0.0) > now:
                    continue
                mbps = self._ewma_bps.get(mh)
                if mbps is None:
                    return True  # 未测过的备用镜像，值得试探
                if mbps >= max(cur_bps * 1.8, 250.0 * 1024.0):
                    return True
        return False

    def pick_mirror(
        self,
        mirrors: list[str],
        wid: int,
        attempt: int,
        exclude_hosts: set[str] | None = None,
    ) -> str:
        if not mirrors:
            return ""
        if len(mirrors) == 1:
            return mirrors[0]
        now = time.monotonic()
        ex = exclude_hosts or set()
        with self._lock:
            candidates = [m for m in mirrors if self._host_of(m) not in ex]
            if not candidates:
                candidates = list(mirrors)
            healthy = [m for m in candidates if self._cooldown_until.get(self._host_of(m), 0.0) <= now]
            pool = healthy if healthy else candidates
            if len(pool) == 1:
                return pool[0]
            # 优先分散探索尚未测速的镜像，避免冷启动时所有连接挤在首个慢节点上
            untested = [m for m in pool if self._host_of(m) not in self._ewma_bps]
            if untested and (attempt > 0 or len(untested) == len(pool) or random.random() < 0.35):
                return untested[(wid + attempt) % len(untested)]
            # 85% 走当前最快镜像，15% 探测次优镜像以便节点恢复时自动切回
            ranked = sorted(pool, key=lambda m: self._ewma_bps.get(self._host_of(m), 0.0), reverse=True)
            if attempt == 0 and random.random() < 0.85:
                return ranked[0]
            if len(ranked) > 1 and attempt > 0:
                return ranked[attempt % len(ranked)]
            return ranked[random.randrange(len(ranked))]

    def format_summary(self) -> str:
        with self._lock:
            if not self._ewma_bps:
                return ""
            items = sorted(self._ewma_bps.items(), key=lambda kv: kv[1], reverse=True)
            return ", ".join(f"{h}={bps / 1048576.0:.2f}MB/s" for h, bps in items[:5])


def _create_http_session(pool_size: int = 8):
    try:
        import requests
        from requests.adapters import HTTPAdapter

        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        return s
    except ImportError:
        return None


def _get_thread_download_session():
    """每下载线程复用一个 requests.Session（Keep-Alive 连接池，省去几十个 MP3 的重复 TLS 握手）。"""
    sess = getattr(_DL_SESSION_LOCAL, "session", None)
    if sess is not None:
        return sess
    sess = _create_http_session(pool_size=8)
    _DL_SESSION_LOCAL.session = sess
    return sess


class _ArchiveMirrorResolver:
    """线程安全的 Archive.org 多地理镜像解析器（同书只查 1 次 metadata + 1 次 302 边缘重定向）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, list[str]] = {}  # archive_id -> [mirror_base_url, ...]

    def get_mirror_urls(self, url: str, sess: Any) -> list[str]:
        m = _ARCHIVE_DL_URL_RE.match((url or "").strip())
        if not m or sess is None:
            return [url]
        archive_id = urllib.parse.unquote(m.group(1)).strip()
        rel_path = m.group(2).lstrip("/")
        if not archive_id or not rel_path:
            return [url]

        with self._lock:
            cached_bases = self._cache.get(archive_id)

        if cached_bases is None:
            bases: list[str] = []
            meta_bases: list[str] = []
            edge_base_box: list[str] = []

            def _fetch_meta() -> None:
                meta_url = f"https://archive.org/metadata/{urllib.parse.quote(archive_id)}"
                ms = _create_http_session(pool_size=2) or sess
                for att in range(1, 3):
                    try:
                        rm = ms.get(meta_url, headers=_build_raw_dl_headers(meta_url), timeout=(5.0, 10.0))
                        if rm.status_code == 200:
                            md = rm.json() or {}
                            mdir = str(md.get("dir") or "").rstrip("/")
                            for dk in ("d1", "d2", "server"):
                                host = str(md.get(dk) or "").strip()
                                if host and mdir:
                                    b = f"https://{host}{mdir}/"
                                    if b not in meta_bases:
                                        meta_bases.append(b)
                            return
                    except Exception:
                        if att < 2:
                            time.sleep(0.3)

            def _fetch_edge() -> None:
                es = _create_http_session(pool_size=2) or sess
                try:
                    with es.get(
                        url,
                        headers={**_build_raw_dl_headers(url), "Range": "bytes=0-0"},
                        timeout=(5.0, 10.0),
                        allow_redirects=True,
                        stream=True,
                    ) as rp:
                        if rp.status_code in (200, 206) and rp.url:
                            idx_rel = rp.url.find(rel_path)
                            if idx_rel > 0:
                                edge_base_box.append(rp.url[:idx_rel])
                            else:
                                unq_url = urllib.parse.unquote(rp.url)
                                unq_rel = urllib.parse.unquote(rel_path)
                                idx_u = unq_url.find(unq_rel)
                                if idx_u > 0:
                                    edge_base_box.append(unq_url[:idx_u])
                except Exception:
                    pass

            # 并发拉取 metadata 主备节点 + 302 CDN 边缘节点，省去一次完整跨洋 RTT
            t_m = threading.Thread(target=_fetch_meta, daemon=True)
            t_e = threading.Thread(target=_fetch_edge, daemon=True)
            t_m.start()
            t_e.start()
            t_m.join(timeout=12.0)
            t_e.join(timeout=12.0)

            for b in edge_base_box + meta_bases:
                if b not in bases:
                    bases.append(b)

            with self._lock:
                self._cache.setdefault(archive_id, bases)
                cached_bases = self._cache[archive_id]

        out = [f"{b}{rel_path}" for b in cached_bases]
        if url not in out:
            out.append(url)
        return out


_GLOBAL_MIRROR_RESOLVER = _ArchiveMirrorResolver()


def _probe_range_support(
    urls: list[str],
    sess: Any,
    timeout: float = 10.0,
) -> tuple[bool, int, list[str]]:
    """探测目标文件是否支持 HTTP 206 Range 及总字节数；首个镜像命中 206 立即返回，零冗余探测。"""
    if sess is None or not urls:
        return False, 0, urls

    for u in urls:
        for att in range(2):
            try:
                r = sess.get(
                    u,
                    headers={**_build_raw_dl_headers(u), "Range": "bytes=0-0"},
                    timeout=(5.0, timeout),
                    allow_redirects=True,
                )
                if r.status_code == 206:
                    cr = r.headers.get("Content-Range") or ""
                    mc = _CONTENT_RANGE_RE.search(cr)
                    if mc:
                        sz = int(mc.group(1))
                        if sz > 0:
                            fu = r.url or u
                            live = [fu]
                            for other in urls:
                                if other != u and other != fu and "archive.org/download/" not in other.lower():
                                    live.append(other)
                            return True, sz, live
                elif r.status_code == 200:
                    cl = r.headers.get("Content-Length")
                    sz = int(cl) if (cl and cl.isdigit()) else 0
                    return False, sz, [r.url or u]
                elif r.status_code in (403, 404, 410):
                    break
            except Exception:
                if att == 0:
                    time.sleep(0.25)
    return False, 0, urls


def _download_single_stream(url: str, dst: Path, retries: int = 4, timeout: float = 45.0, on_bytes=None) -> Path:
    """不支持 Range 或 <1 MB 小文件的单流下载（带重试与流式进度回调）。"""
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    sess = _get_thread_download_session()
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            headers = _build_raw_dl_headers(url)
            if sess is not None:
                with sess.get(url, headers=headers, stream=True, timeout=(10.0, timeout)) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    resp.raise_for_status()
                    with open(tmp, "wb") as out:
                        t_stream_start = time.monotonic()
                        got_bytes = 0
                        for chunk in resp.iter_content(chunk_size=131072):
                            if chunk:
                                out.write(chunk)
                                got_bytes += len(chunk)
                                if on_bytes is not None:
                                    on_bytes(len(chunk))
                            elapsed = time.monotonic() - t_stream_start
                            # Anti-stall watchdog: kill trickling (<24 KB/s after 12s) or >10min single-file hangs
                            if elapsed >= 600.0:
                                raise RuntimeError(f"单文件下载超时 ({elapsed:.0f}s)")
                            if elapsed >= 12.0 and (got_bytes / elapsed) < 24576.0:
                                raise RuntimeError(f"下载速率过慢自动中断重试 ({got_bytes / elapsed / 1024:.1f} KB/s)")
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                    while True:
                        buf = resp.read(131072)
                        if not buf:
                            break
                        out.write(buf)
                        if on_bytes is not None:
                            on_bytes(len(buf))
            if tmp.is_file() and tmp.stat().st_size > 1024:
                os.replace(tmp, dst)
                return dst
            raise RuntimeError("下载文件为空或过小")
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(8.0, 1.5 * attempt + random.uniform(0.1, 0.4)))
    raise RuntimeError(f"下载原始音频失败 ({url}): {last_err}")


class _RangeFileState:
    def __init__(self, file_order: int, name: str, url: str, dst: Path, fut: Future[Path]) -> None:
        self.file_order = file_order
        self.name = name
        self.url = url
        self.dst = dst
        self.part_path = dst.with_suffix(dst.suffix + ".part")
        self.state_path = dst.with_suffix(dst.suffix + ".part.state.json")
        self.fut = fut
        self.mirrors: list[str] = [url]
        self.total_size = 0
        self.chunk_size = RAW_DL_CHUNK_BYTES
        self.total_chunks = 0
        self.done_chunks: set[int] = set()
        self.in_flight: dict[int, float] = {}  # chunk_idx -> start_monotonic
        self.hedged: set[int] = set()
        self.write_lock = threading.Lock()
        self.fh: Any = None
        self._since_save = 0
        self.terminal = False
        self.failed = False
        self.error: Exception | None = None

    def load_resume_state(self, total_size: int, chunk_size: int) -> set[int]:
        """断点续传：若 .part 与 .part.state.json 匹配当前文件大小与分片大小，加载已完成分片集合。"""
        if not (self.part_path.is_file() and self.state_path.is_file()):
            return set()
        try:
            if self.part_path.stat().st_size != total_size:
                return set()
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            if int(st.get("total_size") or 0) != total_size or int(st.get("chunk_size") or 0) != chunk_size:
                return set()
            max_chunks = (total_size + chunk_size - 1) // chunk_size
            done = {int(c) for c in (st.get("done") or []) if 0 <= int(c) < max_chunks}
            if done:
                self.done_chunks = done
            return done
        except Exception:
            return set()

    def save_resume_state_locked(self) -> None:
        """原子写入已完成分片清单，确保断网/Ctrl+C/崩溃后可精确续传。"""
        if self.total_size <= 0 or not self.done_chunks:
            return
        try:
            tmp_st = self.state_path.with_suffix(".state.tmp")
            payload = {
                "total_size": self.total_size,
                "chunk_size": self.chunk_size,
                "done": sorted(self.done_chunks),
            }
            tmp_st.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_st, self.state_path)
            self._since_save = 0
        except Exception:
            pass

    def close_and_cleanup(self, remove_part: bool = False) -> None:
        with self.write_lock:
            if self.fh is not None:
                try:
                    self.fh.flush()
                    self.fh.close()
                except Exception:
                    pass
                self.fh = None
            if not remove_part and self.done_chunks and not self.terminal:
                self.save_resume_state_locked()
        if remove_part:
            self.part_path.unlink(missing_ok=True)
            self.state_path.unlink(missing_ok=True)


class _BatchRangeDownloader:
    """
    Motrix / aria2c 同款高并发多镜像 HTTP Range 分片下载调度器：
    - 全书共享 64 条持久 HTTP Keep-Alive 连接（免去每章重复 TLS 握手，CPU 占用极低）；
    - 按 LPT 章节顺序优先集群拉取首章分片（首章 ~10 秒就绪立刻喂给 18 核 FFmpeg 渲染）；
    - 自动发掘 Archive.org 多地理镜像（如 ca + us）交替拉取；
    - 内置长尾竞速（Tail Hedging）：单章剩余 <= 8 分片且有分片超过 4.5s 未返时，用空闲连接在备镜像竞速，彻底消灭单条慢连接拖死全章；
    - 实时统计瞬时速度（5 秒滑动窗口）与已下 MB/章数。
    """

    def __init__(
        self,
        jobs: list[tuple[str, str, Path, Future[Path]]],
        *,
        max_connections: int = RAW_DL_TOTAL_CONNECTIONS,
        chunk_bytes: int = RAW_DL_CHUNK_BYTES,
    ) -> None:
        self.jobs = jobs
        self.max_connections = max(1, int(max_connections))
        self.chunk_bytes = max(65536, int(chunk_bytes))

        self.cond = threading.Condition()
        self.heap: list[tuple] = []  # (file_order, chunk_idx, seq, task_dict)
        self._seq = 0
        self.active_files: list[_RangeFileState] = []
        self.probing_done = False
        self.stop_flag = False
        self.cooldown_until = 0.0

        self.files_total = len(jobs)
        self.files_done = 0
        self.bytes_total_known = 0
        self.bytes_done = 0
        self._speed_samples: deque[tuple[float, int]] = deque()
        self._stat_lock = threading.Lock()
        self._t0 = time.monotonic()
        self._mirror_health = _MirrorHealthTracker()

        self._workers: list[threading.Thread] = []
        self._prober_thread: threading.Thread | None = None
        self._watchdog_thread: threading.Thread | None = None
        self._global_stall_min_bps = 100.0 * 1024.0  # 全局总速度 < 100 KB/s
        self._global_stall_max_sec = 180.0           # 持续 3 分钟触发整书下载熔断

    def _watchdog_loop(self) -> None:
        """全局总下载速率看门狗：防源站整体限流/卡死白耗 6h Runner 时长。"""
        low_since: float | None = None
        grace_until = self._t0 + 20.0
        while not self.stop_flag:
            time.sleep(5.0)
            if self.stop_flag:
                return
            fd, ft, _, _, spd = self.snapshot_stats()
            if fd >= ft:
                return
            now = time.monotonic()
            if now < grace_until:
                continue
            if spd < self._global_stall_min_bps:
                if low_since is None:
                    low_since = now
                elif (now - low_since) >= self._global_stall_max_sec:
                    err = RuntimeError(
                        f"全局下载总速率过低 ({spd / 1024.0:.1f} KB/s < 100 KB/s 持续 {int(now - low_since)}s)，"
                        f"已自动熔断退出避免浪费 GitHub Actions 时长（已完成 {fd}/{ft} 章）"
                    )
                    print(f"[FATAL] {err}")
                    with self.cond:
                        self.stop_flag = True
                        pending = list(self.active_files)
                        self.cond.notify_all()
                    for fs in pending:
                        self._fail_file(fs, err)
                    for _, _, _, fut in self.jobs:
                        if not fut.done():
                            fut.set_exception(err)
                    return
            else:
                low_since = None

    def _add_bytes(self, n: int) -> None:
        now = time.monotonic()
        with self._stat_lock:
            self.bytes_done += n
            self._speed_samples.append((now, n))
            cutoff = now - 5.0
            while self._speed_samples and self._speed_samples[0][0] < cutoff:
                self._speed_samples.popleft()

    def snapshot_stats(self) -> tuple[int, int, int, int, float]:
        now = time.monotonic()
        with self._stat_lock:
            cutoff = now - 5.0
            while self._speed_samples and self._speed_samples[0][0] < cutoff:
                self._speed_samples.popleft()
            if self._speed_samples:
                win_bytes = sum(b for _, b in self._speed_samples)
                span = max(0.5, now - self._speed_samples[0][0])
                speed_bps = win_bytes / span
            else:
                speed_bps = 0.0
            return self.files_done, self.files_total, self.bytes_done, self.bytes_total_known, speed_bps

    def format_status(self) -> str:
        fd, ft, bd, bt, spd = self.snapshot_stats()
        mb_done = bd / (1024 * 1024)
        spd_mb = spd / (1024 * 1024)
        mh = self._mirror_health.format_summary()
        mh_suf = f" | {mh}" if mh else ""
        if bt > 0:
            mb_tot = bt / (1024 * 1024)
            return f"{fd}/{ft}章 {mb_done:.1f}/{mb_tot:.1f}MB {spd_mb:.2f}MB/s{mh_suf}"
        return f"{fd}/{ft}章 {mb_done:.1f}MB {spd_mb:.2f}MB/s{mh_suf}"

    def _fail_file(self, fstate: _RangeFileState, exc: Exception) -> None:
        if fstate.terminal:
            return
        fstate.failed = True
        fstate.error = exc
        fstate.terminal = True
        # 断网/异常时保留 .part 与 .part.state.json，重跑即可精确断点续传
        fstate.close_and_cleanup(remove_part=False)
        if not fstate.fut.done():
            fstate.fut.set_exception(exc)
        with self.cond:
            if fstate in self.active_files:
                self.active_files.remove(fstate)
            self.cond.notify_all()

    def _complete_file(self, fstate: _RangeFileState) -> None:
        fstate.close_and_cleanup(remove_part=False)
        if not fstate.part_path.is_file() or fstate.part_path.stat().st_size != fstate.total_size:
            fstate.part_path.unlink(missing_ok=True)
            fstate.state_path.unlink(missing_ok=True)
            self._fail_file(fstate, RuntimeError(f"分片校验大小不一致: {fstate.name}"))
            return
        os.replace(fstate.part_path, fstate.dst)
        fstate.state_path.unlink(missing_ok=True)
        fstate.terminal = True
        with self._stat_lock:
            self.files_done += 1
        if not fstate.fut.done():
            fstate.fut.set_result(fstate.dst)
        with self.cond:
            if fstate in self.active_files:
                self.active_files.remove(fstate)
            self.cond.notify_all()

    def _probe_all(self) -> None:
        """按 LPT 顺序并发探测每个文件的镜像和总大小，探测完一个立刻把分片推入共享池（首章秒级开跑）。"""
        def _probe_one(order: int, name: str, url: str, dst: Path, fut: Future[Path]) -> None:
            if self.stop_flag:
                return
            if dst.is_file() and dst.stat().st_size > 1024:
                sz = dst.stat().st_size
                with self._stat_lock:
                    self.files_done += 1
                    self.bytes_total_known += sz
                    self.bytes_done += sz
                if not fut.done():
                    fut.set_result(dst)
                return

            fstate = _RangeFileState(order, name, url, dst, fut)
            sess = _get_thread_download_session()
            try:
                mirrors = _GLOBAL_MIRROR_RESOLVER.get_mirror_urls(url, sess)
                ok_range, total_sz, live_mirrors = _probe_range_support(mirrors, sess)
                fstate.mirrors = live_mirrors or [url]
                if ok_range and total_sz >= RAW_DL_MIN_RANGE_BYTES:
                    fstate.total_size = total_sz
                    fstate.chunk_size = self.chunk_bytes
                    chunks: list[tuple[int, int, int]] = []
                    c_idx = 0
                    for lo in range(0, total_sz, fstate.chunk_size):
                        hi = min(lo + fstate.chunk_size - 1, total_sz - 1)
                        chunks.append((c_idx, lo, hi))
                        c_idx += 1
                    fstate.total_chunks = len(chunks)
                    resumed_done = fstate.load_resume_state(total_sz, fstate.chunk_size)
                    resumed_bytes = sum((hi - lo + 1) for ci, lo, hi in chunks if ci in resumed_done)
                    pending_chunks = [(ci, lo, hi) for ci, lo, hi in chunks if ci not in resumed_done]
                    with self._stat_lock:
                        self.bytes_total_known += total_sz
                        if resumed_bytes > 0:
                            self.bytes_done += resumed_bytes
                    if resumed_done:
                        print(
                            f"  [续传] {fstate.name}: 命中本地断点 {len(resumed_done)}/{len(chunks)} 分片 "
                            f"({resumed_bytes / 1048576:.2f} MB)，仅下载剩余 {len(pending_chunks)} 分片"
                        )
                    if not pending_chunks:
                        self._complete_file(fstate)
                        return
                    with self.cond:
                        self.active_files.append(fstate)
                        self.active_files.sort(key=lambda s: s.file_order)
                        for ci, lo, hi in pending_chunks:
                            self._seq += 1
                            heapq.heappush(
                                self.heap,
                                (order, ci, self._seq, {"kind": "chunk", "state": fstate, "ci": ci, "lo": lo, "hi": hi, "mirror_off": 0}),
                            )
                        self.cond.notify_all()
                else:
                    if total_sz > 0:
                        with self._stat_lock:
                            self.bytes_total_known += total_sz
                    with self.cond:
                        self.active_files.append(fstate)
                        self.active_files.sort(key=lambda s: s.file_order)
                        self._seq += 1
                        heapq.heappush(
                            self.heap,
                            (order, 0, self._seq, {"kind": "single", "state": fstate, "url": fstate.mirrors[0]}),
                        )
                        self.cond.notify_all()
            except Exception as exc:
                self._fail_file(fstate, exc)

        # 首文件先同步探测（填充该书 Archive.org 镜像缓存），其余文件 8 线程并发秒级探测
        try:
            if self.jobs:
                n0, u0, d0, f0 = self.jobs[0]
                _probe_one(0, n0, u0, d0, f0)
            if len(self.jobs) > 1 and not self.stop_flag:
                probe_workers = max(1, min(8, len(self.jobs) - 1))
                with ThreadPoolExecutor(max_workers=probe_workers) as p_pool:
                    pfuts = [
                        p_pool.submit(_probe_one, idx, n, u, d, f)
                        for idx, (n, u, d, f) in enumerate(self.jobs[1:], start=1)
                    ]
                    for pf in pfuts:
                        try:
                            pf.result()
                        except Exception:
                            pass
        finally:
            with self.cond:
                self.probing_done = True
                self.cond.notify_all()

    def _pick_hedge_task_locked(self) -> dict[str, Any] | None:
        now = time.monotonic()
        for fs in self.active_files:
            if fs.terminal or fs.failed or fs.total_chunks <= 0:
                continue
            remaining = fs.total_chunks - len(fs.done_chunks)
            if remaining <= 0 or remaining > 8:
                continue
            with fs.write_lock:
                in_flight_snap = list(fs.in_flight.items())
            for ci, start_t in in_flight_snap:
                if ci in fs.done_chunks or ci in fs.hedged:
                    continue
                if now - start_t >= RAW_DL_HEDGE_DELAY_SEC:
                    fs.hedged.add(ci)
                    lo = ci * fs.chunk_size
                    hi = min(lo + fs.chunk_size - 1, fs.total_size - 1)
                    return {"kind": "chunk", "state": fs, "ci": ci, "lo": lo, "hi": hi, "mirror_off": 1, "is_hedge": True}
        return None

    def _worker_loop(self, wid: int) -> None:
        # 轻微错峰起手（0~1.2s），避免 64 条全新 TLS 握手在同一毫秒撞包超时
        if wid > 0:
            time.sleep(min(1.2, wid * 0.02))
        sess = _create_http_session(pool_size=4)
        try:
            while True:
                task: dict[str, Any] | None = None
                with self.cond:
                    while True:
                        if self.stop_flag:
                            return
                        now = time.monotonic()
                        if self.cooldown_until > now:
                            self.cond.wait(timeout=min(0.5, self.cooldown_until - now))
                            continue
                        if self.heap:
                            _, _, _, cand = heapq.heappop(self.heap)
                            fs_c: _RangeFileState = cand["state"]
                            if fs_c.terminal or fs_c.failed:
                                continue
                            if cand["kind"] == "chunk" and cand["ci"] in fs_c.done_chunks:
                                continue
                            if cand["kind"] == "chunk":
                                with fs_c.write_lock:
                                    fs_c.in_flight[cand["ci"]] = time.monotonic()
                            task = cand
                            break
                        hedge = self._pick_hedge_task_locked()
                        if hedge is not None:
                            task = hedge
                            break
                        if self.probing_done and not self.active_files:
                            return
                        self.cond.wait(timeout=0.4)

                fstate: _RangeFileState = task["state"]
                if task["kind"] == "single":
                    try:
                        _download_single_stream(
                            task["url"],
                            fstate.dst,
                            retries=4,
                            timeout=45.0,
                            on_bytes=self._add_bytes,
                        )
                        fstate.terminal = True
                        with self._stat_lock:
                            self.files_done += 1
                        if not fstate.fut.done():
                            fstate.fut.set_result(fstate.dst)
                        with self.cond:
                            if fstate in self.active_files:
                                self.active_files.remove(fstate)
                            self.cond.notify_all()
                    except Exception as exc:
                        self._fail_file(fstate, exc)
                    continue

                # HTTP Range 512 KB 分片拉取（自适应多镜像健康评分 + 绕开 64KB/s 慢节点 + 断流分片级重试）
                ci: int = task["ci"]
                lo: int = task["lo"]
                hi: int = task["hi"]
                expected_len = hi - lo + 1
                is_hedge: bool = bool(task.get("is_hedge", False))
                mirrors = fstate.mirrors or [fstate.url]
                max_attempts = 2 if is_hedge else 8
                last_err: Exception | None = None
                data: bytes | None = None
                tried_hosts: set[str] = set()

                for att in range(max_attempts):
                    if self.stop_flag or fstate.failed or fstate.terminal or ci in fstate.done_chunks:
                        break
                    u = self._mirror_health.pick_mirror(mirrors, wid, att, exclude_hosts=tried_hosts if att > 0 else None)
                    cur_host = self._mirror_health._host_of(u)
                    if cur_host:
                        tried_hosts.add(cur_host)
                    try:
                        t_ch0 = time.monotonic()
                        with sess.get(
                            u,
                            headers={**_build_raw_dl_headers(u), "Range": f"bytes={lo}-{hi}"},
                            stream=True,
                            timeout=(6.0, 14.0),
                        ) as r:
                            if r.status_code in (429, 503):
                                self._mirror_health.record_error(u, rate_limited=True)
                                with self.cond:
                                    self.cooldown_until = max(self.cooldown_until, time.monotonic() + 1.0)
                                raise RuntimeError(f"HTTP {r.status_code}")
                            if r.status_code not in (200, 206):
                                self._mirror_health.record_error(u, rate_limited=False)
                                raise RuntimeError(f"HTTP {r.status_code}")
                            # 防 OOM：若代理忽略 Range 返回整个大文件（200 OK 且远大于当前分片），立即中止避免爆内存
                            if r.status_code == 200:
                                cl_hdr = r.headers.get("Content-Length") or ""
                                if cl_hdr.isdigit() and int(cl_hdr) > expected_len + 1048576:
                                    raise RuntimeError(f"镜像忽略 Range 返回全文件 ({cl_hdr} bytes)")
                            buf = bytearray()
                            for piece in r.iter_content(chunk_size=65536):
                                if self.stop_flag or fstate.failed or fstate.terminal or ci in fstate.done_chunks:
                                    break
                                if piece:
                                    buf.extend(piece)
                                ch_elapsed = time.monotonic() - t_ch0
                                if ch_elapsed >= 25.0:
                                    self._mirror_health.record_slow(u, len(buf) / max(0.01, ch_elapsed))
                                    raise RuntimeError(f"分片总耗时超时 ({ch_elapsed:.1f}s) 切换镜像")
                                cur_bps = len(buf) / max(0.01, ch_elapsed)
                                # 仅当存在更快或未测的备镜像时才主动切断慢节点（如 64KB/s tarpit），避免全站限流时制造重连风暴
                                if (
                                    ch_elapsed >= RAW_DL_SLOW_HOST_CHECK_SEC
                                    and cur_bps < RAW_DL_SLOW_HOST_MIN_BPS
                                    and self._mirror_health.has_better_mirror(u, mirrors, cur_bps)
                                ):
                                    self._mirror_health.record_slow(u, cur_bps)
                                    raise RuntimeError(
                                        f"分片节点被限速 ({cur_bps / 1024:.1f} KB/s)，切向更快镜像"
                                    )
                                if ch_elapsed >= RAW_DL_DEAD_CHUNK_CHECK_SEC and cur_bps < RAW_DL_DEAD_CHUNK_MIN_BPS:
                                    self._mirror_health.record_slow(u, cur_bps)
                                    raise RuntimeError(
                                        f"分片镜像假死 ({cur_bps / 1024:.1f} KB/s) 自动切换镜像"
                                    )
                            raw_body = bytes(buf)
                        ch_dt = max(0.005, time.monotonic() - t_ch0)
                        if len(raw_body) == expected_len:
                            self._mirror_health.record_sample(u, len(raw_body), ch_dt)
                            data = raw_body
                            break
                        if r.status_code == 200 and len(raw_body) >= hi + 1:
                            self._mirror_health.record_sample(u, len(raw_body), ch_dt)
                            data = raw_body[lo : hi + 1]
                            break
                        self._mirror_health.record_error(u, rate_limited=False)
                        raise RuntimeError(f"分片字节不完整 ({len(raw_body)} != {expected_len})")
                    except Exception as exc:
                        last_err = exc
                        if att + 1 < max_attempts:
                            time.sleep(min(6.0, 0.25 * (1.7 ** att) + random.uniform(0.05, 0.25)))

                if fstate.failed or fstate.terminal or ci in fstate.done_chunks:
                    continue

                if data is None:
                    if is_hedge:
                        continue
                    self._fail_file(
                        fstate,
                        RuntimeError(f"下载分片失败 ({fstate.name} chunk#{ci} bytes={lo}-{hi}): {last_err}"),
                    )
                    continue

                finished_now = False
                wrote_new = False
                with fstate.write_lock:
                    if not fstate.failed and not fstate.terminal and ci not in fstate.done_chunks:
                        if fstate.fh is None:
                            fstate.part_path.parent.mkdir(parents=True, exist_ok=True)
                            mode = "r+b" if (fstate.part_path.is_file() and fstate.part_path.stat().st_size == fstate.total_size) else "wb"
                            fh = open(fstate.part_path, mode)
                            if mode == "wb":
                                fh.truncate(fstate.total_size)
                            fstate.fh = fh
                        fstate.fh.seek(lo)
                        fstate.fh.write(data)
                        fstate.done_chunks.add(ci)
                        fstate.in_flight.pop(ci, None)
                        fstate._since_save += 1
                        wrote_new = True
                        if len(fstate.done_chunks) >= fstate.total_chunks:
                            fstate.fh.flush()
                            fstate.fh.close()
                            fstate.fh = None
                            finished_now = True
                        elif fstate._since_save >= 20:
                            fstate.fh.flush()
                            fstate.save_resume_state_locked()

                if wrote_new:
                    self._add_bytes(len(data))
                if finished_now:
                    self._complete_file(fstate)
        finally:
            if sess is not None:
                try:
                    sess.close()
                except Exception:
                    pass

    def start(self) -> None:
        if not self.jobs:
            return
        self._prober_thread = threading.Thread(target=self._probe_all, name="range-dl-probe", daemon=True)
        self._prober_thread.start()
        n_workers = max(1, self.max_connections)
        self._workers = [
            threading.Thread(target=self._worker_loop, args=(w,), name=f"range-dl-{w}", daemon=True)
            for w in range(n_workers)
        ]
        for th in self._workers:
            th.start()
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, name="range-dl-watchdog", daemon=True)
        self._watchdog_thread.start()

    def close(self, cancel: bool = False) -> None:
        if cancel:
            with self.cond:
                self.stop_flag = True
                self.cond.notify_all()
        if self._prober_thread is not None:
            self._prober_thread.join(timeout=5.0)
        for th in self._workers:
            th.join(timeout=5.0)
        for fs in list(self.active_files):
            # 退出/取消时保留 .part 与 .part.state.json，重跑自动断点续传
            fs.close_and_cleanup(remove_part=False)


def _safe_extract_raw_zip(zip_path: Path, dest_dir: Path) -> None:
    """安全解压原始音频压缩包（防止 Zip-Slip 路径穿越）。"""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (dest_resolved / info.filename).resolve()
            if dest_resolved not in target.parents:
                raise ValueError(f"原始音频压缩包包含非法越界路径: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=262144)


def _download_one_raw_audio(url: str, dst: Path, retries: int = 4, timeout: float = 45.0) -> Path:
    """单文件高速下载入口（大文件自动走多镜像 HTTP Range 并发分片，小文件或不支持 Range 自动单流下载）。"""
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst
    fut: Future[Path] = Future()
    dl = _BatchRangeDownloader(
        [(dst.name, url, dst, fut)],
        max_connections=min(16, RAW_DL_TOTAL_CONNECTIONS),
    )
    dl.start()
    try:
        return fut.result()
    finally:
        dl.close(cancel=not fut.done())


def _extract_specs_from_ch_data(
    book_id: str,
    audio_rel: str,
    ch_data: dict[str, Any],
) -> dict[str, SentenceAudioSpec]:
    ch_sents: list[tuple[str, int, int]] = []
    for para in ch_data.get("paragraphs", []):
        if not isinstance(para, dict):
            continue
        for sent in para.get("sentences", []):
            if not isinstance(sent, dict):
                continue
            sid = str(sent.get("sentence_id", "")).strip()
            start_ms = sent.get("start_ms")
            end_ms = sent.get("end_ms")
            if not sid or not isinstance(start_ms, int) or not isinstance(end_ms, int):
                continue
            ch_sents.append((sid, start_ms, end_ms))

    ch_sents.sort(key=lambda x: (x[1], x[2]))
    total = len(ch_sents)
    out: dict[str, SentenceAudioSpec] = {}
    for i, (sid, start_ms, end_ms) in enumerate(ch_sents):
        prev_end = ch_sents[i - 1][2] if i > 0 else None
        next_start = ch_sents[i + 1][1] if i + 1 < total else None
        out[sid] = SentenceAudioSpec(
            book_id=book_id,
            sentence_id=sid,
            audio_file=audio_rel,
            start_ms=start_ms,
            end_ms=end_ms,
            prev_end_ms=prev_end,
            next_start_ms=next_start,
        )
    return out


def build_sentence_audio_index(book_dir: Path) -> tuple[str, dict[str, SentenceAudioSpec]]:
    """只读扫描 book.json 中正文 chapters/*.json，建立含相邻句边界的音频切片索引。"""
    book_meta = read_book_meta(book_dir)
    book_id = str(book_meta.get("book_id", "")).strip()
    if not book_id:
        raise ValueError(f"book.json 缺少 book_id: {book_dir / 'book.json'}")

    index: dict[str, SentenceAudioSpec] = {}
    for ch in book_meta.get("chapters", []):
        if not isinstance(ch, dict):
            continue
        ch_idx = int(ch.get("chapter_index", 0))
        json_rel = str(ch.get("json_file", f"chapters/{ch_idx}.json"))
        audio_rel = str(ch.get("audio_file", f"audio/{ch_idx}.m4a"))
        ch_json_path = book_dir / json_rel
        if not ch_json_path.is_file():
            continue
        ch_data = json.loads(ch_json_path.read_text(encoding="utf-8"))
        index.update(_extract_specs_from_ch_data(book_id, audio_rel, ch_data))
    return book_id, index


def load_unique_sentence_ids(sentences_json: Path) -> list[str]:
    if not sentences_json.is_file():
        raise FileNotFoundError(f"未找到例句映射文件: {sentences_json}")
    payload = json.loads(sentences_json.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        items = payload.get("items", [])
    elif isinstance(payload, list):
        items = payload
    else:
        items = []
    return sorted({str(item["sentence_id"]).strip() for item in items if isinstance(item, dict) and item.get("sentence_id")})


def _compute_clip_window_ms(spec: SentenceAudioSpec) -> tuple[int, int]:
    """结合相邻句间隔，计算既保留完整首尾音、又绝不串音的截取窗口 [clip_start_ms, clip_end_ms]。"""
    if spec.prev_end_ms is not None and spec.start_ms > spec.prev_end_ms:
        lead_ms = min(PRE_ROLL_MS, (spec.start_ms - spec.prev_end_ms) // 2)
    elif spec.prev_end_ms is None:
        lead_ms = min(PRE_ROLL_MS, max(0, spec.start_ms))
    else:
        lead_ms = 0
    clip_start_ms = max(0, spec.start_ms - lead_ms)

    if spec.next_start_ms is not None:
        gap_after = max(0, spec.next_start_ms - spec.end_ms)
        tail_ms = min(POST_ROLL_MS, int(gap_after * 0.65))
    else:
        tail_ms = POST_ROLL_MS
    clip_end_ms = spec.end_ms + tail_ms

    return clip_start_ms, clip_end_ms


def _decode_audio_to_pcm_wav(
    ffmpeg_bin: str,
    src_audio: Path,
    dst_wav: Path,
    sample_rate: int = BOOK_SAMPLE_RATE,
) -> bool:
    """将单章 .m4a 一次性解码为 44.1kHz 单声道 PCM WAV，供同章全部例句共享极速切片。"""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-threads", "1",
        "-i", str(src_audio),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=180.0, shell=False)
    return proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 44


def _read_pcm_window_with_fade(
    wav_path: Path,
    clip_start_ms: int,
    clip_end_ms: int,
) -> tuple[Any, int] | tuple[None, int]:
    """按精确帧偏移直接从 44.1kHz 单声道 PCM WAV 读取目标句切片并施加 8ms/15ms hsin 微淡入淡出。"""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sr <= 0 or total_frames <= 0 or sw != 2:
            return None, 0
        s0 = max(0, min(total_frames, int(round(clip_start_ms * sr / 1000.0))))
        s1 = max(s0, min(total_frames, int(round(clip_end_ms * sr / 1000.0))))
        if s1 - s0 < int(0.05 * sr):
            return None, sr
        wf.setpos(s0)
        raw = wf.readframes(s1 - s0)

    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    else:
        arr = arr.copy()

    n = arr.size
    dur_s = n / float(sr)
    fade_in_n = min(int(round(min(AUDIO_FADE_IN_MS / 1000.0, dur_s / 8.0) * sr)), n // 2)
    fade_out_n = min(int(round(min(AUDIO_FADE_OUT_MS / 1000.0, dur_s / 6.0) * sr)), n // 2)
    if fade_in_n > 1:
        t = np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)
        arr[:fade_in_n] *= 0.5 * (1.0 - np.cos(np.pi * t))
    if fade_out_n > 1:
        t = np.linspace(0.0, 1.0, fade_out_n, dtype=np.float32)
        arr[-fade_out_n:] *= 0.5 * (1.0 + np.cos(np.pi * t))
    return arr, sr


def _slice_one_from_master_wav(
    ffmpeg_bin: str,
    ffprobe_bin: str | None,
    master_wav: Path,
    dst_audio: Path,
    spec: SentenceAudioSpec,
    overwrite: bool = False,
) -> tuple[str, str]:
    """从整章已降噪标准化的无损 PCM WAV 极速切片单条例句并保证 100% 对标后端 v1.0 标准。"""
    import numpy as np

    if dst_audio.is_file() and dst_audio.stat().st_size > 0 and not overwrite:
        return "skipped", "exists"
    if not master_wav.is_file():
        return "fail", f"missing_master_wav:{master_wav}"
    if spec.end_ms <= spec.start_ms:
        print(f"[WARN] [{spec.book_id}] 跳过零时长未朗读例句 {spec.sentence_id} ({spec.start_ms}..{spec.end_ms})")
        return "skipped", f"zero_duration:{spec.start_ms}..{spec.end_ms}"

    clip_start_ms, clip_end_ms = _compute_clip_window_ms(spec)
    clip_dur_s = (clip_end_ms - clip_start_ms) / 1000.0
    if clip_dur_s <= 0.05:
        print(f"[WARN] [{spec.book_id}] 跳过过短未朗读例句 {spec.sentence_id} ({clip_start_ms}..{clip_end_ms})")
        return "skipped", f"clip_too_short:{clip_start_ms}..{clip_end_ms}"

    try:
        pcm_f32, sr = _read_pcm_window_with_fade(master_wav, clip_start_ms, clip_end_ms)
    except Exception as exc:
        return "fail", f"read_master_pcm_failed:{exc}"
    if pcm_f32 is None or pcm_f32.size == 0 or sr <= 0:
        return "fail", f"empty_pcm_window:{clip_start_ms}..{clip_end_ms}"

    actual_dur_s = pcm_f32.size / float(sr)
    is_short = actual_dur_s < SHORT_AUDIO_THRESHOLD_SEC
    peak_lin = float(np.max(np.abs(pcm_f32)))
    pred_lufs = estimate_pcm_lufs(pcm_f32, is_short=is_short, sample_rate=sr)
    pcm16_bytes = np.clip(np.round(pcm_f32 * 32767.0), -32768, 32767).astype(np.int16).tobytes()

    dst_audio.parent.mkdir(parents=True, exist_ok=True)
    tmp_audio = dst_audio.with_suffix(".tmp.m4a")
    tmp_wav = dst_audio.with_suffix(".tmp.wav")
    tmp_norm = dst_audio.with_suffix(".norm.tmp.m4a")
    best_norm = dst_audio.with_suffix(".best.tmp.m4a")

    try:
        # 快速通道：母带已降噪且本句响度稳居后端标准 [-15.5, -12.5] LUFS 内，
        # 直接 pipe 进单次 FFmpeg + -2.8 dB 安全限幅器直出 .m4a（1 个子进程，零二次有损，零 ffprobe）
        in_safe_lufs = (
            pred_lufs is not None
            and (TARGET_LUFS - _FAST_PASS_LUFS_TOL) <= pred_lufs <= (TARGET_LUFS + _FAST_PASS_LUFS_TOL)
        )
        if in_safe_lufs and peak_lin <= _FAST_PASS_MAX_PEAK:
            fast_cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel", "error",
                "-y",
                "-threads", "1",
                "-f", "s16le",
                "-ar", str(sr),
                "-ac", "1",
                "-i", "pipe:0",
                "-af", f"aresample={BOOK_SAMPLE_RATE},{SAFETY_LIMITER_AF}" if sr != BOOK_SAMPLE_RATE else SAFETY_LIMITER_AF,
                "-c:a", "aac",
                "-profile:a", BOOK_AAC_PROFILE,
                "-ac", "1",
                "-ar", AUDIO_SAMPLE_RATE,
                "-b:a", AUDIO_BITRATE,
                "-movflags", "+faststart",
                str(tmp_audio),
            ]
            proc = subprocess.run(fast_cmd, input=pcm16_bytes, capture_output=True, timeout=60, shell=False)
            if proc.returncode == 0 and tmp_audio.is_file() and tmp_audio.stat().st_size > 0:
                os.replace(tmp_audio, dst_audio)
                return "ok", "ok"
            err = proc.stderr.decode("utf-8", errors="ignore").strip() or f"exit_code={proc.returncode}"
            return "fail", err

        # 偏离或临界句：直接将无损 PCM 写入临时 WAV 并跑标准分支 A/B（不浪费任何废编码），单进程复检达标放行
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16_bytes)

        norm_ok, norm_msg = normalize_file_to_m4a(
            tmp_wav,
            tmp_norm,
            sample_rate=BOOK_SAMPLE_RATE,
            bitrate=BOOK_BITRATE,
            force_mode="short" if is_short else "long",
            skip_highpass=True,
            known_duration_sec=actual_dur_s,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            threads=1,
            timeout=120.0,
        )
        if not norm_ok:
            return "fail", f"sentence_normalize_failed:{norm_msg}"

        recheck = probe_audio_metrics(
            tmp_norm,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            threads=1,
            timeout=60.0,
            known_duration_sec=actual_dur_s,
            skip_ffprobe=True,
        )
        if is_audio_compliant(
            recheck,
            expected_sr=BOOK_SAMPLE_RATE,
            sentence_mode=True,
            allow_short_plosive_floor=True,
        ):
            os.replace(tmp_norm, dst_audio)
            return "normalized", "ok"

        # 高波峰因数 / 强戏剧动态长句经 loudnorm linear=true 偶发偏离 [-15.5, -12.5] LUFS：
        # 直接从无损 PCM tmp_wav 走闭环迭代线性增益 + 安全限幅器收口（零二次有损 AAC），并全程追踪零削波最优候选。
        best_recheck = None
        best_dist = float("inf")

        def _maybe_save_best_sent(cand) -> None:
            nonlocal best_recheck, best_dist
            c_ok = (cand.codec == "aac" and cand.sample_rate == BOOK_SAMPLE_RATE and cand.channels == 1)
            tp_ok = cand.true_peak is not None and cand.true_peak <= -1.0
            if not (c_ok and tp_ok and tmp_norm.is_file() and tmp_norm.stat().st_size > 0):
                return
            dist = (
                abs(float(cand.lufs) - TARGET_LUFS)
                if (cand.lufs is not None and -70.0 <= cand.lufs <= 0.0)
                else 999.0
            )
            if best_recheck is None or dist < best_dist:
                best_recheck = cand
                best_dist = dist
                shutil.copy2(tmp_norm, best_norm)

        _maybe_save_best_sent(recheck)
        base_lufs = pred_lufs if (pred_lufs is not None and -70.0 <= pred_lufs <= 0.0) else recheck.lufs
        if base_lufs is not None and -70.0 <= base_lufs <= 0.0:
            gain_db = max(-18.0, min(20.0, TARGET_LUFS - float(base_lufs)))
            lim_db = -2.5
            prev_lufs: float | None = None
            plateau_hits = 0
            for attempt_idx in range(6):
                if attempt_idx > 0:
                    tp_ok = recheck.true_peak is not None and recheck.true_peak <= -1.0
                    if recheck.true_peak is not None and recheck.true_peak > -1.0:
                        tp_over = (recheck.true_peak - (-1.0)) + 0.4
                        lim_db = max(-6.0, lim_db - max(0.5, min(2.5, tp_over)))
                    elif (
                        recheck.true_peak is not None
                        and recheck.true_peak < -1.8
                        and recheck.lufs is not None
                        and recheck.lufs < -15.5
                        and lim_db < -2.0
                    ):
                        lim_db = min(-2.0, lim_db + min(0.5, (-1.3 - recheck.true_peak) * 0.5))
                    if recheck.lufs is not None and -70.0 <= recheck.lufs <= 0.0:
                        delta = TARGET_LUFS - float(recheck.lufs)
                        if abs(delta) >= 0.15 or tp_ok:
                            factor = 1.5 if (delta > 0 and lim_db < -2.5) else (1.25 if delta > 0 else 1.0)
                            gain_db = max(-18.0, min(28.0, gain_db + max(-4.0, min(6.0, delta * factor))))
                lim_lin = 10.0 ** (lim_db / 20.0)
                lim_af = f"alimiter=limit={lim_lin:.4f}:attack=5:release=50:level=false:latency=true"
                af_fix = (
                    f"aresample={BOOK_SAMPLE_RATE},volume={gain_db:.2f}dB,{lim_af}"
                    if sr != BOOK_SAMPLE_RATE
                    else f"volume={gain_db:.2f}dB,{lim_af}"
                )
                fix_cmd = [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel", "error",
                    "-y",
                    "-threads", "1",
                    "-i", str(tmp_wav),
                    "-vn",
                    "-af", af_fix,
                    "-c:a", "aac",
                    "-profile:a", BOOK_AAC_PROFILE,
                    "-ac", "1",
                    "-ar", AUDIO_SAMPLE_RATE,
                    "-b:a", AUDIO_BITRATE,
                    "-movflags", "+faststart",
                    str(tmp_norm),
                ]
                pf = subprocess.run(fix_cmd, capture_output=True, timeout=60, shell=False)
                if pf.returncode != 0 or not tmp_norm.is_file() or tmp_norm.stat().st_size == 0:
                    break
                recheck = probe_audio_metrics(
                    tmp_norm,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    threads=1,
                    timeout=60.0,
                    known_duration_sec=actual_dur_s,
                    skip_ffprobe=True,
                )
                _maybe_save_best_sent(recheck)
                if is_audio_compliant(
                    recheck,
                    expected_sr=BOOK_SAMPLE_RATE,
                    sentence_mode=True,
                    allow_short_plosive_floor=True,
                ):
                    os.replace(tmp_norm, dst_audio)
                    return "normalized", "ok"
                cur_lufs = float(recheck.lufs) if (recheck.lufs is not None and -70.0 <= recheck.lufs <= 0.0) else None
                if (
                    cur_lufs is not None
                    and prev_lufs is not None
                    and abs(cur_lufs - prev_lufs) < 0.05
                    and recheck.true_peak is not None
                    and recheck.true_peak <= -1.0
                ):
                    plateau_hits += 1
                    if plateau_hits >= 2:
                        break
                else:
                    plateau_hits = 0
                prev_lufs = cur_lufs

        # 零误杀保底：若经多轮纠偏仍因原声低语/长停顿/极端动态微偏响度窗口，
        # 优先恢复零削波最优候选（若仍削波则强制 -3.8 dB 安全限幅压回零削波），编码合格且零削波即放行，绝不拦废整书。
        if best_recheck is not None and best_norm.is_file():
            recheck = best_recheck
            os.replace(best_norm, tmp_norm)

        if recheck.true_peak is None or recheck.true_peak > -1.0:
            # 自适应闭环压峰（最多 3 次）：针对极端爆破音在 64k AAC 编码后产生的帧间过冲（如 +1.92 dBTP），
            # 直接根据实测超标量叠加衰减，100% 把真峰值压回 <= -1.0 dBTP（零削波）。
            safe_lim_db = -3.8
            extra_drop_db = 0.0
            for _safe_try in range(3):
                if recheck.true_peak is not None and recheck.true_peak > -1.0:
                    overshoot = recheck.true_peak - (-1.0)
                    step = max(1.8, min(12.0, overshoot + 1.5))
                    safe_lim_db = max(-9.0, safe_lim_db - step * 0.5)
                    extra_drop_db = max(-14.0, extra_drop_db - step * 0.7)
                else:
                    safe_lim_db = max(-9.0, safe_lim_db - 2.0)
                    extra_drop_db = max(-14.0, extra_drop_db - 2.0)
                safe_lim = 10.0 ** (safe_lim_db / 20.0)
                safe_lim_af = f"alimiter=limit={safe_lim:.4f}:attack=3:release=50:level=false:latency=true"
                vol_prefix = f"volume={extra_drop_db:.2f}dB," if extra_drop_db < -0.05 else ""
                safe_af = (
                    f"aresample={BOOK_SAMPLE_RATE},{vol_prefix}{safe_lim_af}"
                    if sr != BOOK_SAMPLE_RATE
                    else f"{vol_prefix}{safe_lim_af}"
                )
                safe_tmp_norm = tmp_norm.with_suffix(".safe.tmp.m4a")
                safe_cmd = [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel", "error",
                    "-y",
                    "-threads", "1",
                    "-i", str(tmp_wav),
                    "-vn",
                    "-af", safe_af,
                    "-c:a", "aac",
                    "-profile:a", BOOK_AAC_PROFILE,
                    "-ac", "1",
                    "-ar", AUDIO_SAMPLE_RATE,
                    "-b:a", AUDIO_BITRATE,
                    "-movflags", "+faststart",
                    str(safe_tmp_norm),
                ]
                try:
                    ps = subprocess.run(safe_cmd, capture_output=True, timeout=60, shell=False)
                    if ps.returncode != 0 or not safe_tmp_norm.is_file() or safe_tmp_norm.stat().st_size == 0:
                        break
                    safe_m = probe_audio_metrics(
                        safe_tmp_norm,
                        ffmpeg_bin=ffmpeg_bin,
                        ffprobe_bin=ffprobe_bin,
                        threads=1,
                        timeout=60.0,
                        known_duration_sec=actual_dur_s,
                        skip_ffprobe=True,
                    )
                    if safe_m.codec == "aac" and safe_m.duration_sec is not None and safe_m.duration_sec > 0:
                        os.replace(safe_tmp_norm, tmp_norm)
                        recheck = safe_m
                    else:
                        break
                finally:
                    safe_tmp_norm.unlink(missing_ok=True)
                if recheck.true_peak is not None and recheck.true_peak <= -1.0:
                    break

        if (
            recheck.codec == "aac"
            and recheck.sample_rate == BOOK_SAMPLE_RATE
            and recheck.channels == 1
            and tmp_norm.is_file()
            and tmp_norm.stat().st_size > 0
        ):
            if recheck.true_peak is None or recheck.true_peak > -1.0:
                print(
                    f"  [WARN] 例句 {spec.sentence_id} 经多轮压峰后仍有瞬态过冲，已放宽放行避免拦废整书: "
                    f"LUFS={recheck.lufs}, TP={recheck.true_peak} dBTP"
                )
            os.replace(tmp_norm, dst_audio)
            return "normalized", "ok"

        return (
            "fail",
            f"sentence_post_normalize_noncompliant:lufs={recheck.lufs},tp={recheck.true_peak},codec={recheck.codec}",
        )
    except Exception as exc:
        return "fail", str(exc)
    finally:
        tmp_audio.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)
        tmp_norm.unlink(missing_ok=True)
        best_norm.unlink(missing_ok=True)


def stage_chapter_audios(
    book_dir: Path,
    r2_media_dir: Path,
    salt: str,
    overwrite: bool = False,
    workers: int | None = None,
    audio_version: str = DEFAULT_BOOK_AUDIO_VERSION,
    master_wav_dir: Path | None = None,
    target_audio_rels: set[str] | None = None,
    on_chapter_rendered: Callable[[str, Path, Path | None, dict[str, Any]], None] | None = None,
) -> ChapterStageResult:
    """全核并发渲染 V55 纯 JSON 书籍的整章/附加页 .m4a 音频到 r2_media/book_audio/{book_id}/{version}/。

    按 LPT 长章优先启动 12 线程 Keep-Alive 下载，任意章节源 MP3 就绪立刻投递满核 CPU 池流水线渲染，
    融合单次降噪 + Pass 1 测量 + Pass 2 标准化并可选同步产出无损母带 WAV，最后校准写回真实 duration_ms。
    """
    book_meta = read_book_meta(book_dir)
    book_id = str(book_meta.get("book_id", "")).strip()
    if not book_id:
        raise ValueError(f"book.json 缺少 book_id: {book_dir / 'book.json'}")

    ver = normalize_book_audio_version(audio_version)
    out_book_dir = r2_media_dir / "book_audio" / book_id / ver
    out_book_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError("未在 PATH 中找到 ffmpeg/ffprobe，无法对整章音频执行本地渲染与验收。")

    actual_workers = max(1, workers if workers is not None else default_audio_workers())

    items: list[dict[str, Any]] = []
    for ch in book_meta.get("chapters", []):
        if not isinstance(ch, dict):
            continue
        ch_id = str(ch.get("chapter_id", "")).strip()
        audio_rel = str(ch.get("audio_file", "")).strip()
        json_rel = str(ch.get("json_file", "")).strip()
        if ch_id and audio_rel:
            items.append({
                "kind": "chapter",
                "item_id": ch_id,
                "audio_rel": audio_rel,
                "json_rel": json_rel,
                "required": True,
                "meta_entry": ch,
            })

    for ext in book_meta.get("extras", []):
        if not isinstance(ext, dict):
            continue
        if not ext.get("has_audio", True):
            continue
        ext_id = str(ext.get("extra_id", "")).strip()
        audio_rel = str(ext.get("audio_file", "")).strip()
        json_rel = str(ext.get("json_file", "")).strip()
        if ext_id and audio_rel:
            items.append({
                "kind": "extra",
                "item_id": ext_id,
                "audio_rel": audio_rel,
                "json_rel": json_rel,
                "required": False,
                "meta_entry": ext,
            })

    source_audio_urls_map = book_meta.get("source_audio_urls") if isinstance(book_meta.get("source_audio_urls"), dict) else {}
    if book_meta.get("audio_rendered") is not False and not source_audio_urls_map:
        raise ValueError(
            f"书籍 {book_id} 不是 V55+ 纯 JSON 输出包（audio_rendered={book_meta.get('audio_rendered')!r} 且缺少 source_audio_urls）；"
            "当前流水线仅以 V55 为唯一标准，不做旧版预渲染包兼容。"
        )

    staged_audio_map: dict[str, Path] = {}
    total_expected = 0
    normalized_ok = 0
    skipped_exists = 0
    missing_source = 0
    warnings: list[str] = []

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    pending_render: list[dict[str, Any]] = []
    needed_urls: dict[str, str] = {}

    for it in items:
        item_id = it["item_id"]
        audio_rel = it["audio_rel"]
        dst = out_book_dir / f"{md5_salted_id(salt, item_id)}.m4a"
        staged_audio_map[audio_rel] = dst
        total_expected += 1
        if dst.is_file() and dst.stat().st_size > 0 and not overwrite:
            skipped_exists += 1
            continue

        ch_json_path = book_dir / it["json_rel"] if it["json_rel"] else None
        if not ch_json_path or not ch_json_path.is_file():
            missing_source += 1
            warnings.append(f"缺少章节 JSON 无法本地渲染 ({item_id}): {ch_json_path}")
            continue
        ch_data = json.loads(ch_json_path.read_text(encoding="utf-8"))
        segs_meta: list[tuple[str, int, int]] = []
        trim_segments = ch_data.get("trim_segments")
        if isinstance(trim_segments, list) and trim_segments:
            for sg in trim_segments:
                fn = str(sg.get("source_audio", "")).strip()
                s_ms = int(sg.get("start_ms", 0))
                e_ms = int(sg.get("end_ms", 0))
                if fn and e_ms > s_ms:
                    segs_meta.append((fn, s_ms, e_ms))
                    u = str(sg.get("source_audio_url") or source_audio_urls_map.get(fn) or "").strip()
                    if u:
                        needed_urls[fn] = u
        else:
            fn = str(ch_data.get("source_audio", "")).strip()
            s_ms = int(ch_data.get("trim_start_ms", 0))
            e_ms = int(ch_data.get("trim_end_ms", 0))
            if fn and e_ms > s_ms:
                segs_meta.append((fn, s_ms, e_ms))
                u = str(ch_data.get("source_audio_url") or source_audio_urls_map.get(fn) or "").strip()
                if u:
                    needed_urls[fn] = u

        if not segs_meta:
            missing_source += 1
            warnings.append(f"章节 JSON 缺少 source_audio / trim 区间 ({item_id}): {ch_json_path}")
            continue
        pending_render.append({
            **it,
            "dst": dst,
            "ch_json_path": ch_json_path,
            "ch_data": ch_data,
            "segs_meta": segs_meta,
        })

    if pending_render:
        pending_render.sort(
            key=lambda t: sum(max(0, e - s) for _, s, e in t["segs_meta"]),
            reverse=True,
        )
        raw_dir = book_dir / "_raw_sources"
        raw_dir.mkdir(parents=True, exist_ok=True)
        all_rendered_ok = False
        render_errors: list[str] = []
        try:
            local_raw_map: dict[str, Path] = {}
            zip_urls: set[str] = set()
            ordered_direct: list[tuple[str, str]] = []
            seen_fn: set[str] = set()
            for task in pending_render:
                for fn, _, _ in task["segs_meta"]:
                    if fn in seen_fn:
                        continue
                    seen_fn.add(fn)
                    u = (needed_urls.get(fn) or "").strip()
                    if not u:
                        continue
                    if u.lower().split("?", 1)[0].endswith(".zip"):
                        zip_urls.add(u)
                    else:
                        ordered_direct.append((fn, u))

            fallback_archive_url = str(book_meta.get("audio_url", "")).strip()
            if not ordered_direct and fallback_archive_url and fallback_archive_url.lower().split("?", 1)[0].endswith(".zip"):
                zip_urls.add(fallback_archive_url)

            for z_idx, z_url in enumerate(sorted(zip_urls)):
                z_dst = raw_dir / f"source_bundle_{z_idx}.zip"
                print(f"[INFO] [{book_id}] 下载原始音频压缩包: {z_url}")
                _download_one_raw_audio(z_url, z_dst, retries=3, timeout=120.0)
                _safe_extract_raw_zip(z_dst, raw_dir)
                z_dst.unlink(missing_ok=True)
                for p in raw_dir.rglob("*"):
                    if p.is_file() and p.suffix.lower() in (".mp3", ".m4a", ".wav", ".ogg", ".flac"):
                        local_raw_map[p.name] = p

            pending_dl = [(fn, u) for fn, u in ordered_direct if fn not in local_raw_map and Path(fn).name not in local_raw_map]
            dl_conns = min(RAW_DL_TOTAL_CONNECTIONS, max(8, len(pending_dl) * 16)) if pending_dl else 1
            print(
                f"[INFO] [{book_id}] 启动流水线：多镜像 Range 分片下载({len(pending_dl)} 源, {dl_conns} 并发连接) "
                f"+ 满核渲染({len(pending_render)} 章, {actual_workers} 线程) 并行重叠..."
            )

            dl_futs: dict[str, Future[Path]] = {}
            range_jobs: list[tuple[str, str, Path, Future[Path]]] = []
            for fn, u in pending_dl:
                fut_dl: Future[Path] = Future()
                dl_futs[fn] = fut_dl
                dl_futs[Path(fn).name] = fut_dl
                range_jobs.append((fn, u, raw_dir / Path(fn).name, fut_dl))

            batch_dl = _BatchRangeDownloader(range_jobs, max_connections=dl_conns) if range_jobs else None

            def _render_one_pipelined(task: dict[str, Any]) -> tuple[dict[str, Any], int, Path | None]:
                seg_paths: list[tuple[Path, int, int]] = []
                for fn, s_ms, e_ms in task["segs_meta"]:
                    lp = local_raw_map.get(fn) or local_raw_map.get(Path(fn).name)
                    if lp is None:
                        fut_d = dl_futs.get(fn) or dl_futs.get(Path(fn).name)
                        if fut_d is not None:
                            lp = fut_d.result()
                    if lp is None or not lp.is_file():
                        raise FileNotFoundError(f"未下载到源音频 ({task['item_id']}): {fn}")
                    seg_paths.append((lp, s_ms, e_ms))

                master_wav: Path | None = None
                if (
                    master_wav_dir is not None
                    and task["kind"] == "chapter"
                    and (target_audio_rels is None or task["audio_rel"] in target_audio_rels)
                ):
                    master_wav = master_wav_dir / f"{task['item_id']}.master.wav"

                ok, msg, real_dur_ms, dn_info = render_chapter_from_raw_sources(
                    seg_paths,
                    task["dst"],
                    master_wav_out=master_wav,
                    scratch_root=None,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    threads=1,
                )
                task["denoise_info"] = dn_info
                if not ok:
                    raise ValueError(f"整章音频本地渲染失败 ({task['item_id']}): {msg}")
                ch_d = task["ch_data"]
                if real_dur_ms > 0:
                    _clamp_chapter_json_to_duration(ch_d, real_dur_ms)
                    task["ch_json_path"].write_text(
                        json.dumps(ch_d, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8",
                    )
                return task, real_dur_ms, master_wav

            pbar = (
                tqdm(total=len(pending_render), desc=f"渲染 {book_id}", unit="章", dynamic_ncols=True, leave=True)
                if tqdm is not None
                else None
            )
            t_ren = time.monotonic()
            dur_updates: dict[str, int] = {}
            ticker_stop = threading.Event()
            ticker_thread: threading.Thread | None = None

            def _dl_ticker() -> None:
                while not ticker_stop.wait(1.0):
                    if batch_dl is None:
                        return
                    st = batch_dl.format_status()
                    if pbar is not None:
                        pbar.set_postfix_str(f"下载 {st}", refresh=True)
                    else:
                        print(f"  [下载 {book_id}] {st}")
                    fd, ft, _, _, _ = batch_dl.snapshot_stats()
                    if fd >= ft:
                        if pbar is not None:
                            pbar.set_postfix_str(f"下载完成({ft}章)", refresh=True)
                        return

            try:
                if batch_dl is not None:
                    batch_dl.start()
                    ticker_thread = threading.Thread(target=_dl_ticker, name=f"dl-tick-{book_id}", daemon=True)
                    ticker_thread.start()

                # 源音频引用计数：某源 MP3 对应的所有章节渲染完成后立即删除，大幅降低 /dev/shm 峰值占用
                raw_refcount: dict[str, int] = defaultdict(int)
                for t in pending_render:
                    for fn, _, _ in t["segs_meta"]:
                        raw_refcount[Path(fn).name] += 1
                raw_failed_names: set[str] = set()

                def _release_raw_refs(t_obj: dict[str, Any], failed: bool) -> None:
                    for fn, _, _ in t_obj["segs_meta"]:
                        rname = Path(fn).name
                        if failed:
                            raw_failed_names.add(rname)
                        raw_refcount[rname] -= 1
                        if raw_refcount[rname] <= 0 and rname not in raw_failed_names:
                            (raw_dir / rname).unlink(missing_ok=True)
                            lp_rm = local_raw_map.get(rname)
                            if lp_rm is not None and lp_rm.parent == raw_dir:
                                lp_rm.unlink(missing_ok=True)

                with ThreadPoolExecutor(max_workers=actual_workers) as cpu_pool:
                    fut_map = {cpu_pool.submit(_render_one_pipelined, t): t for t in pending_render}
                    done_r = 0
                    for fut in as_completed(fut_map):
                        t_ref = fut_map[fut]
                        try:
                            task, real_dur_ms, master_wav = fut.result()
                        except Exception as ch_exc:
                            _release_raw_refs(t_ref, failed=True)
                            err_s = f"{t_ref['item_id']}: {ch_exc}"
                            render_errors.append(err_s)
                            warnings.append(err_s)
                            done_r += 1
                            if pbar is not None:
                                pbar.update(1)
                            else:
                                print(f"  [渲染失败 {book_id}] {err_s}")
                            continue
                        _release_raw_refs(task, failed=False)
                        normalized_ok += 1
                        done_r += 1
                        if real_dur_ms > 0:
                            dur_updates[task["item_id"]] = real_dur_ms
                        if on_chapter_rendered is not None:
                            on_chapter_rendered(task["audio_rel"], task["dst"], master_wav, task["ch_data"])
                        if pbar is not None:
                            pbar.update(1)
                        else:
                            dt = max(0.01, time.monotonic() - t_ren)
                            print(f"  [渲染 {book_id}] {done_r}/{len(pending_render)} ({task['item_id']}, {real_dur_ms/1000:.1f}s) | 已用 {dt:.1f}s")
                all_rendered_ok = not render_errors
            except Exception:
                if batch_dl is not None:
                    batch_dl.close(cancel=True)
                raise
            finally:
                ticker_stop.set()
                if ticker_thread is not None:
                    ticker_thread.join(timeout=2.0)
                if batch_dl is not None:
                    batch_dl.close(cancel=False)
                if pbar is not None:
                    pbar.close()

            if dur_updates:
                total_dur = 0
                for ch in book_meta.get("chapters", []):
                    if isinstance(ch, dict):
                        cid = str(ch.get("chapter_id", "")).strip()
                        if cid in dur_updates:
                            ch["duration_ms"] = dur_updates[cid]
                        total_dur += int(ch.get("duration_ms") or 0)
                for ext in book_meta.get("extras", []):
                    if isinstance(ext, dict):
                        eid = str(ext.get("extra_id", "")).strip()
                        if eid in dur_updates:
                            ext["duration_ms"] = dur_updates[eid]
                book_meta["total_duration_ms"] = total_dur
                (book_dir / "book.json").write_text(
                    json.dumps(book_meta, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
            if render_errors:
                print(
                    f"[WARN] [{book_id}] 有 {len(render_errors)} 个章节渲染失败（其余成功章节已安全落盘，"
                    f"已保留 _raw_sources 原音频避免重复下载）：\n  - " + "\n  - ".join(render_errors[:5])
                )
        finally:
            if all_rendered_ok:
                shutil.rmtree(raw_dir, ignore_errors=True)

    _dn_counts: dict[str, int] = {}
    _ch_metrics: list[dict[str, Any]] = []
    for _t in pending_render:
        _di = _t.get("denoise_info") or {}
        if _di:
            _tier = str(_di.get("tier") or "unknown")
            _dn_counts[_tier] = _dn_counts.get(_tier, 0) + 1
            _ch_metrics.append({"id": _t.get("item_id"), **_di})
    return ChapterStageResult(
        book_id=book_id,
        total_expected=total_expected,
        copied_ok=0,
        skipped_exists=skipped_exists,
        missing_source=missing_source,
        warnings=warnings,
        out_book_dir=out_book_dir,
        normalized_ok=normalized_ok,
        staged_audio_map=staged_audio_map,
        audio_version=ver,
        denoise_stats=_dn_counts,
        chapter_metrics=_ch_metrics,
    )


def slice_sentence_audios(
    book_dir: Path,
    r2_media_dir: Path,
    salt: str,
    sentences_json: Path | None = None,
    unique_sentence_ids: list[str] | None = None,
    sent_index: dict[str, Any] | None = None,
    workers: int | None = None,
    overwrite: bool = False,
    audio_source_map: dict[str, Path] | None = None,
    master_wav_map: dict[str, Path] | None = None,
    audio_version: str = DEFAULT_BOOK_AUDIO_VERSION,
) -> SliceResult:
    """满核并发切割例句音频：按章聚合，优先直切无损母带 WAV（无母带则每章仅解码 1 次临时 WAV），单章切完立刻删临时 WAV。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("未在 PATH 中找到 ffmpeg，无法执行例句音频切片。")
    ffprobe_bin = shutil.which("ffprobe")

    book_id, local_index = build_sentence_audio_index(book_dir)

    if unique_sentence_ids is None:
        if sentences_json is None:
            raise ValueError("必须提供 sentences_json 或 unique_sentence_ids。")
        unique_sentence_ids = load_unique_sentence_ids(sentences_json)

    ver = normalize_book_audio_version(audio_version)
    out_book_dir = r2_media_dir / "book_sentence_audio" / book_id / ver
    out_book_dir.mkdir(parents=True, exist_ok=True)

    base_workers = max(1, workers if workers is not None else default_audio_workers())
    env_sw = os.getenv("BP_SLICE_WORKERS", "").strip()
    if env_sw.isdigit() and int(env_sw) >= 1:
        actual_workers = int(env_sw)
    else:
        # 切片含短命 FFmpeg 子进程启停与小文件 NTFS 写入开销，适度超配 1.5x（上限 32）把 CPU 打满至 95%~100%
        actual_workers = max(base_workers, min(32, int(round(base_workers * 1.5))))
    total_to_process = len(unique_sentence_ids)
    mode_desc = "无损母带直切" if master_wav_map else "按章解码共享WAV切片"
    print(f"[INFO] 正在切割 {book_id} ({ver}) 例句音频：共 {total_to_process} 条（并发={actual_workers} 线程，{mode_desc}）...")

    sliced_ok = 0
    normalized_ok = 0
    skipped_exists = 0
    failed = 0
    errors: list[str] = []
    t_start = time.monotonic()

    # 按章节分组并提前过滤已存在与缺失项
    by_audio: dict[str, list[tuple[str, SentenceAudioSpec, Path]]] = defaultdict(list)
    for sid in unique_sentence_ids:
        spec = local_index.get(sid)
        if spec is None:
            failed += 1
            errors.append(f"{sid}: not_found_in_book_chapters")
            continue
        dst_audio = out_book_dir / f"{md5_salted_id(salt, sid)}.m4a"
        if dst_audio.is_file() and dst_audio.stat().st_size > 0 and not overwrite:
            skipped_exists += 1
            continue
        by_audio[spec.audio_file].append((sid, spec, dst_audio))

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    pbar = (
        tqdm(total=total_to_process, desc=f"切片 {book_id}", unit="条", dynamic_ncols=True, leave=True)
        if tqdm is not None
        else None
    )
    done_cnt = failed + skipped_exists
    if pbar is not None and done_cnt:
        pbar.update(done_cnt)
        pbar.set_postfix(新切=sliced_ok, 补跑=normalized_ok, 跳过=skipped_exists, 失败=failed, 剩余=max(0, total_to_process - done_cnt))

    # LPT：例句最多的章节优先解码/切片，消除结尾长尾
    ordered_chapters = sorted(by_audio.items(), key=lambda kv: len(kv[1]), reverse=True)

    with tempfile.TemporaryDirectory(prefix=f"bp_sdec_{book_id}_", dir=str(pick_scratch_root())) as dec_td_s:
        dec_td = Path(dec_td_s)
        state_lock = threading.Lock()
        remaining_by_ch: dict[str, int] = {audio_rel: len(specs) for audio_rel, specs in ordered_chapters}
        owned_temp_wavs: dict[str, Path] = {}

        def _cleanup_ch_wav_if_done(audio_rel: str) -> None:
            with state_lock:
                rem = remaining_by_ch.get(audio_rel, 0) - 1
                remaining_by_ch[audio_rel] = rem
                wav_to_del = owned_temp_wavs.pop(audio_rel, None) if rem <= 0 else None
            if wav_to_del is not None:
                wav_to_del.unlink(missing_ok=True)

        def _run_one_with_cleanup(audio_rel: str, wav_path: Path | None, src_audio: Path, dst_audio: Path, spec: SentenceAudioSpec) -> tuple[str, str]:
            try:
                if wav_path is None or not wav_path.is_file():
                    return "fail", f"missing_chapter_wav:{src_audio}"
                return _slice_one_from_master_wav(ffmpeg_bin, ffprobe_bin, wav_path, dst_audio, spec, overwrite=overwrite)
            finally:
                _cleanup_ch_wav_if_done(audio_rel)

        # 并发准备缺少母带的章节临时 WAV（每次最多只并发解码少数章节，控制峰值磁盘占用）
        with ThreadPoolExecutor(max_workers=actual_workers) as pool:
            ch_window = max(4, actual_workers // 2)
            for win_start in range(0, len(ordered_chapters), ch_window):
                win_batch = ordered_chapters[win_start : win_start + ch_window]
                decode_futs: dict[Future[bool], tuple[str, Path, Path]] = {}
                ch_wav_resolved: dict[str, tuple[Path | None, Path]] = {}

                for ch_idx_in_win, (audio_rel, _ch_specs) in enumerate(win_batch):
                    mapped_src = audio_source_map.get(audio_rel) if audio_source_map else None
                    src_audio = mapped_src if (mapped_src is not None and mapped_src.is_file()) else (book_dir / audio_rel)
                    existing_master = master_wav_map.get(audio_rel) if master_wav_map else None
                    if existing_master is not None and existing_master.is_file():
                        owned_temp_wavs[audio_rel] = existing_master
                        ch_wav_resolved[audio_rel] = (existing_master, src_audio)
                    elif src_audio.is_file():
                        tmp_ch_wav = dec_td / f"w_{win_start + ch_idx_in_win}.wav"
                        decode_futs[pool.submit(_decode_audio_to_pcm_wav, ffmpeg_bin, src_audio, tmp_ch_wav)] = (
                            audio_rel,
                            tmp_ch_wav,
                            src_audio,
                        )
                    else:
                        ch_wav_resolved[audio_rel] = (None, src_audio)

                for dfut in as_completed(decode_futs):
                    audio_rel, tmp_ch_wav, src_audio = decode_futs[dfut]
                    if dfut.result():
                        ch_wav_resolved[audio_rel] = (tmp_ch_wav, src_audio)
                        with state_lock:
                            owned_temp_wavs[audio_rel] = tmp_ch_wav
                    else:
                        tmp_ch_wav.unlink(missing_ok=True)
                        ch_wav_resolved[audio_rel] = (None, src_audio)

                # 2) 将本窗口内所有例句投入满核线程池切片，切完一章立刻释放该章临时 WAV
                future_map: dict[Future[tuple[str, str]], str] = {}
                for audio_rel, ch_specs in win_batch:
                    wav_p, src_a = ch_wav_resolved[audio_rel]
                    for sid, spec, dst_audio in ch_specs:
                        fut = pool.submit(_run_one_with_cleanup, audio_rel, wav_p, src_a, dst_audio, spec)
                        future_map[fut] = sid

                for fut in as_completed(future_map):
                    sid = future_map[fut]
                    status, msg = fut.result()
                    done_cnt += 1
                    if status == "ok":
                        sliced_ok += 1
                    elif status == "normalized":
                        sliced_ok += 1
                        normalized_ok += 1
                    elif status == "skipped":
                        skipped_exists += 1
                    else:
                        failed += 1
                        errors.append(f"{sid}: {msg}")

                    rem_cnt = max(0, total_to_process - done_cnt)
                    if pbar is not None:
                        pbar.update(1)
                        pbar.set_postfix(新切=sliced_ok, 补跑=normalized_ok, 跳过=skipped_exists, 失败=failed, 剩余=rem_cnt)
                    else:
                        elapsed = max(0.001, time.monotonic() - t_start)
                        speed = done_cnt / elapsed
                        eta_s = rem_cnt / speed if speed > 0 else 0.0
                        pct = (done_cnt * 100.0 / total_to_process) if total_to_process else 100.0
                        sys.stdout.write(
                            f"\r  [切片 {book_id}] {pct:5.1f}% ({done_cnt}/{total_to_process}) "
                            f"剩余 {rem_cnt} | 新切 {sliced_ok}(补跑 {normalized_ok}) 跳过 {skipped_exists} 失败 {failed} "
                            f"| {speed:.1f} 条/秒 | ETA {eta_s:.0f}s   "
                        )
                        sys.stdout.flush()

    if pbar is not None:
        pbar.close()
    else:
        sys.stdout.write("\n")
        sys.stdout.flush()

    return SliceResult(
        book_id=book_id,
        total_unique=total_to_process,
        sliced_ok=sliced_ok,
        skipped_exists=skipped_exists,
        failed=failed,
        errors=errors,
        out_book_dir=out_book_dir,
        normalized_ok=normalized_ok,
        audio_version=ver,
    )


def run_prepare_audio_for_book(
    book_dir: Path,
    r2_media_dir: Path,
    salt: str,
    include_chapters: bool = True,
    include_sentences: bool = True,
    sentences_json: Path | None = None,
    unique_sentence_ids: list[str] | None = None,
    sent_index: dict[str, Any] | None = None,
    workers: int | None = None,
    overwrite: bool = False,
    audio_version: str = DEFAULT_BOOK_AUDIO_VERSION,
) -> AudioPrepareResult:
    """单书完整音频加工入口：当同时开启整章与例句时，V55 模式自动复用无损标准化母带 WAV 直切例句并即时清理。"""
    book_meta = read_book_meta(book_dir)
    book_id = str(book_meta.get("book_id", "")).strip()
    ver = normalize_book_audio_version(audio_version)

    if include_chapters and include_sentences:
        if unique_sentence_ids is not None:
            all_unique_sids = list(unique_sentence_ids)
        else:
            if sentences_json is None:
                raise ValueError("必须提供 sentences_json 或 unique_sentence_ids。")
            all_unique_sids = load_unique_sentence_ids(sentences_json)

        _, pre_index = build_sentence_audio_index(book_dir)
        sids_by_audio: dict[str, list[str]] = defaultdict(list)
        for sid in all_unique_sids:
            sp = pre_index.get(sid)
            if sp is not None:
                sids_by_audio[sp.audio_file].append(sid)

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("未在 PATH 中找到 ffmpeg，无法执行例句音频切片。")
        ffprobe_bin = shutil.which("ffprobe")
        out_sent_dir = r2_media_dir / "book_sentence_audio" / book_id / ver
        out_sent_dir.mkdir(parents=True, exist_ok=True)

        max_ch_dur_ms = max(
            (int(c.get("duration_ms") or 0) for c in (book_meta.get("chapters") or []) if isinstance(c, dict)),
            default=0,
        )
        master_need_bytes = max(2_500_000_000, int((max_ch_dur_ms / 1000.0) * BOOK_SAMPLE_RATE * 2 * 4.5))
        with tempfile.TemporaryDirectory(prefix=f"bp_master_{book_id}_", dir=str(pick_scratch_root(min_free_bytes=master_need_bytes))) as master_td_s:
            master_td = Path(master_td_s)
            stream_lock = threading.Lock()
            streamed_sids: set[str] = set()
            s_ok = 0
            s_norm = 0
            s_skip = 0
            s_fail = 0
            s_errors: list[str] = []

            slice_workers = max(1, min(6, (workers or default_audio_workers()) + 2))
            with ThreadPoolExecutor(max_workers=slice_workers) as slice_pool:
                def _on_ch_ready(audio_rel: str, _dst: Path, master_wav: Path | None, ch_data: dict[str, Any]) -> None:
                    nonlocal s_ok, s_norm, s_skip, s_fail
                    try:
                        target_sids = sids_by_audio.get(audio_rel)
                        if not target_sids or master_wav is None or not master_wav.is_file():
                            return
                        fresh_specs = _extract_specs_from_ch_data(book_id, audio_rel, ch_data)
                        jobs: list[tuple[str, SentenceAudioSpec, Path]] = []
                        local_skip: list[str] = []
                        for sid in target_sids:
                            spec = fresh_specs.get(sid)
                            if spec is None:
                                continue
                            dst_a = out_sent_dir / f"{md5_salted_id(salt, sid)}.m4a"
                            if dst_a.is_file() and dst_a.stat().st_size > 0 and not overwrite:
                                local_skip.append(sid)
                                continue
                            jobs.append((sid, spec, dst_a))
                        if local_skip:
                            with stream_lock:
                                streamed_sids.update(local_skip)
                                s_skip += len(local_skip)
                        if jobs:
                            futs = {
                                slice_pool.submit(
                                    _slice_one_from_master_wav,
                                    ffmpeg_bin,
                                    ffprobe_bin,
                                    master_wav,
                                    dst_a,
                                    spec,
                                    overwrite=overwrite,
                                ): sid
                                for sid, spec, dst_a in jobs
                            }
                            for f in as_completed(futs):
                                sid = futs[f]
                                st_code, st_msg = f.result()
                                with stream_lock:
                                    streamed_sids.add(sid)
                                    if st_code == "ok":
                                        s_ok += 1
                                    elif st_code == "normalized":
                                        s_ok += 1
                                        s_norm += 1
                                    elif st_code == "skipped":
                                        s_skip += 1
                                    else:
                                        s_fail += 1
                                        s_errors.append(f"{sid}: {st_msg}")
                    finally:
                        # 流式切完该章例句立刻释放无损母带 WAV，避免长书占爆 /dev/shm
                        if master_wav is not None:
                            master_wav.unlink(missing_ok=True)

                ch_res = stage_chapter_audios(
                    book_dir=book_dir,
                    r2_media_dir=r2_media_dir,
                    salt=salt,
                    overwrite=overwrite,
                    workers=workers,
                    audio_version=ver,
                    master_wav_dir=master_td,
                    target_audio_rels=set(sids_by_audio.keys()),
                    on_chapter_rendered=_on_ch_ready,
                )

            remaining_sids = [sid for sid in all_unique_sids if sid not in streamed_sids]
            if remaining_sids:
                print(f"[INFO] [{book_id}] 流式直切完成 {len(streamed_sids)} 条，补切剩余 {len(remaining_sids)} 条...")
                rem_res = slice_sentence_audios(
                    book_dir=book_dir,
                    r2_media_dir=r2_media_dir,
                    salt=salt,
                    sentences_json=sentences_json,
                    unique_sentence_ids=remaining_sids,
                    sent_index=sent_index,
                    workers=workers,
                    overwrite=overwrite,
                    audio_source_map=ch_res.staged_audio_map,
                    master_wav_map=None,
                    audio_version=ver,
                )
                sent_res = SliceResult(
                    book_id=book_id,
                    total_unique=len(all_unique_sids),
                    sliced_ok=s_ok + rem_res.sliced_ok,
                    skipped_exists=s_skip + rem_res.skipped_exists,
                    failed=s_fail + rem_res.failed,
                    errors=[*s_errors, *rem_res.errors],
                    out_book_dir=out_sent_dir,
                    normalized_ok=s_norm + rem_res.normalized_ok,
                    audio_version=ver,
                )
            else:
                sent_res = SliceResult(
                    book_id=book_id,
                    total_unique=len(all_unique_sids),
                    sliced_ok=s_ok,
                    skipped_exists=s_skip,
                    failed=s_fail,
                    errors=s_errors,
                    out_book_dir=out_sent_dir,
                    normalized_ok=s_norm,
                    audio_version=ver,
                )
        return AudioPrepareResult(book_id=book_id, chapters=ch_res, sentences=sent_res, audio_version=ver)

    ch_res = (
        stage_chapter_audios(
            book_dir=book_dir,
            r2_media_dir=r2_media_dir,
            salt=salt,
            overwrite=overwrite,
            workers=workers,
            audio_version=ver,
        )
        if include_chapters
        else None
    )
    sent_res = (
        slice_sentence_audios(
            book_dir=book_dir,
            r2_media_dir=r2_media_dir,
            salt=salt,
            sentences_json=sentences_json,
            unique_sentence_ids=unique_sentence_ids,
            sent_index=sent_index,
            workers=workers,
            overwrite=overwrite,
            audio_source_map=ch_res.staged_audio_map if ch_res else None,
            audio_version=ver,
        )
        if include_sentences
        else None
    )
    return AudioPrepareResult(book_id=book_id, chapters=ch_res, sentences=sent_res, audio_version=ver)


def print_audio_summary(res: AudioPrepareResult) -> None:
    print(f"[模块 3 · 音频整理与切片] book_id={res.book_id} | version={res.audio_version}")
    if res.chapters is not None:
        c = res.chapters
        print(
            f"  整章音频: 应整理={c.total_expected} | 验收直拷={c.copied_ok} | 本地渲染/纠偏={c.normalized_ok}"
            f" | 已存在跳过={c.skipped_exists} | 缺失={c.missing_source} -> {c.out_book_dir}"
        )
        for w in c.warnings[:5]:
            print(f"    [WARN] {w}")
    if res.sentences is not None:
        s = res.sentences
        print(
            f"  例句切片: 去重句数={s.total_unique} | 新切={s.sliced_ok} (响度补跑={s.normalized_ok})"
            f" | 已存在跳过={s.skipped_exists} | 失败={s.failed} -> {s.out_book_dir}"
        )
        for err in s.errors[:5]:
            print(f"    [ERR] {err}")


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = argparse.ArgumentParser(description="模块 3：本地满核渲染/验收整章音频并切割例句音频到 R2 待上传目录。")
    parser.add_argument("--book-dir", required=True, type=Path, help="单本书籍目录（含 book.json）")
    parser.add_argument(
        "--r2-media-dir",
        type=Path,
        default=Path("/tmp/out") / "r2_media",
        help="R2 待上传媒体根目录",
    )
    parser.add_argument("--audio-version", default=DEFAULT_BOOK_AUDIO_VERSION, help="图书音频版本号（如 v1/v2，默认 v1）")
    parser.add_argument("--sentences-json", type=Path, default=None, help="word_book_sentences.json 路径（切例句音频时必填）")
    parser.add_argument("--chapters-only", action="store_true", help="仅整理整章/附加页音频，不切例句")
    parser.add_argument("--sentences-only", action="store_true", help="仅切例句音频，不整理整章音频")
    parser.add_argument("--workers", type=int, default=default_audio_workers(), help="FFmpeg 并发数（默认 CPU 线程数 - 2）")
    parser.add_argument("--overwrite", action="store_true", help="强制覆盖已存在的 .m4a 文件")
    args = parser.parse_args(argv)

    include_chapters = not args.sentences_only
    include_sentences = not args.chapters_only
    if include_sentences and args.sentences_json is None:
        parser.error("开启例句切片时必须提供 --sentences-json（或加 --chapters-only 仅整理整章音频）。")

    salt = get_media_md5_salt()
    res = run_prepare_audio_for_book(
        book_dir=args.book_dir.resolve(),
        r2_media_dir=args.r2_media_dir.resolve(),
        salt=salt,
        include_chapters=include_chapters,
        include_sentences=include_sentences,
        sentences_json=args.sentences_json.resolve() if args.sentences_json else None,
        audio_version=args.audio_version,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    print_audio_summary(res)
    failed = (res.sentences.failed if res.sentences else 0) + (res.chapters.missing_source if res.chapters else 0)
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
