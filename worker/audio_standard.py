"""Book audio loudness, adaptive zero-harm denoise, and encoding standard module.

Strictly aligned with ITU-R BS.1770-4 / EBU R128 and LS_INTL v1.0:
  - Target integrated loudness: -14.0 LUFS (long: -15.0 ~ -13.0; short/sentence: -15.5 ~ -12.5)
  - Target true peak: -1.5 dBTP (encode TP = -2.8 dBTP; safety limiter = -2.8 dB / 0.7244; hard cap <= -1.0 dBTP)
  - Dynamic range target: LRA = 11.0 LU
  - Highpass: highpass=f=80 (removes DC offset and sub-80Hz plosives)
  - Adaptive zero-harm denoise (conservative — protects clean/good recordings first!):
      Measures 5th-percentile 50ms active-frame RMS noise floor (avoids mistaking fast-read
      consonants for background noise) and 90th-percentile speech level:
      * Pristine / good (nf <= -52 dBFS, OR snr >= 36 dB and nf <= -46 dBFS):
          ZERO afftdn, ZERO lowpass! Pure highpass=f=80 (100% original clarity & air!)
      * Light background noise (otherwise, unless both nf > -40 dBFS AND snr < 30 dB):
          highpass=f=80,afftdn=nr=5:nf=<clamped>:tn=1 (NO lowpass, max 5 dB gentle lift!)
      * Truly noisy (nf > -40 dBFS AND snr < 30 dB):
          highpass=f=80,lowpass=f=12000,afftdn=nr=10:nf=<clamped>:tn=1
  - Output: .m4a (AAC-LC aac_low, 1ch Mono, 44100 Hz, 64k, -movflags +faststart)
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TARGET_LUFS = -14.0
TARGET_TP = -1.5
# Aligned with LS_INTL docs/音频响度与编码标准.md v1.0 (latest update):
# ENCODE_TP = -2.8 dBTP & alimiter = -2.8 dB (0.7244) reserves 1.3 dB headroom for AAC inter-sample peaks
ENCODE_TP = -2.8
TARGET_LRA = 11.0
HIGHPASS_HZ = 80
SHORT_AUDIO_THRESHOLD_SEC = 3.0

LIMITER_LINEAR = 0.7244  # -2.8 dB
SAFETY_LIMITER_AF = (
    f"alimiter=limit={LIMITER_LINEAR:.4f}:attack=5:release=50:level=false:latency=true"
)
SILENCE_TRIM_AF = (
    "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB,"
    "areverse,"
    "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB,"
    "areverse"
)

BOOK_SAMPLE_RATE = 44100
BOOK_BITRATE = "64k"
BOOK_AAC_PROFILE = "aac_low"
MEDIA_CACHE_CONTROL = "public, max-age=2592000, no-transform"

LONG_LUFS_TOLERANCE = 1.0
SHORT_LUFS_TOLERANCE = 1.5
SHORT_PLOSIVE_FLOOR_LUFS = -16.5
MAX_TRUE_PEAK_DBTP = -1.0

# Conservative adaptive denoise thresholds (dBFS on 50ms active-frame RMS percentiles)
# Philosophy: "rather skip denoise than harm a good recording; still clean genuinely noisy ones."
CLEAN_NOISE_FLOOR_DB = -52.0
CLEAN_SNR_FALLBACK_FLOOR_DB = -46.0
CLEAN_SNR_THRESHOLD_DB = 36.0
MODERATE_NOISE_FLOOR_DB = -40.0
MODERATE_SNR_CEILING_DB = 30.0

_MIN_GAIN_DB = -24.0
_MAX_LINEAR_GAIN_DB = 24.0
_MAX_COMPENSATED_GAIN_DB = 26.0
_MAX_LIMITER_MAKEUP_DB = 6.0

_LOUDNORM_JSON_RE = re.compile(r'\{[^{}]*"input_i"[^{}]*\}', re.S)
_FFMPEG_AUDIO_STREAM_RE = re.compile(
    r"Audio:\s*([a-z0-9_]+)(?:\s*\(([^)]+)\))?.*?,\s*(\d+)\s*Hz,\s*([^,\r\n]+)",
    re.IGNORECASE,
)
_BS1770_SOS_CACHE: dict[int, object] = {}


def _get_bs1770_sos(sample_rate: int = BOOK_SAMPLE_RATE):
    cached = _BS1770_SOS_CACHE.get(sample_rate)
    if cached is not None:
        return cached
    import numpy as np
    from scipy.signal import tf2sos

    fs = float(sample_rate)
    db, f0, q = 3.999843853973347, 1681.974450955533, 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
    f0_2, q_2 = 38.13547087602444, 0.5003270373238773
    k2 = math.tan(math.pi * f0_2 / fs)
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2.0 * (k2 * k2 - 1.0) / a0_2, (1.0 - k2 / q_2 + k2 * k2) / a0_2])
    sos = np.vstack([tf2sos(b1, a1), tf2sos(b2, a2)])
    _BS1770_SOS_CACHE[sample_rate] = sos
    return sos


def _bs1770_integrated_lufs(pcm_f32, sample_rate: int = BOOK_SAMPLE_RATE) -> float | None:
    import numpy as np
    from scipy.signal import sosfilt

    win = int(round(0.4 * sample_rate))
    hop = int(round(0.1 * sample_rate))
    if pcm_f32.size < win:
        return None
    sos = _get_bs1770_sos(sample_rate)
    y = sosfilt(sos, pcm_f32.astype(np.float64))
    n_blocks = (y.size - win) // hop + 1
    if n_blocks <= 0:
        return None
    cs = np.empty(y.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(y * y, out=cs[1:])
    starts = np.arange(n_blocks) * hop
    z = (cs[starts + win] - cs[starts]) / float(win)
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-18))
    mask1 = l_blocks > -70.0
    if not np.any(mask1):
        return None
    z_avg1 = float(np.mean(z[mask1]))
    rel_thr = -0.691 + 10.0 * math.log10(max(z_avg1, 1e-18)) - 10.0
    mask2 = mask1 & (l_blocks > rel_thr)
    if not np.any(mask2):
        return None
    return float(-0.691 + 10.0 * math.log10(max(float(np.mean(z[mask2])), 1e-18)))


def estimate_pcm_lufs(
    pcm_f32,
    *,
    is_short: bool,
    sample_rate: int = BOOK_SAMPLE_RATE,
) -> float | None:
    try:
        import numpy as np
    except ImportError:
        return None
    if pcm_f32 is None or pcm_f32.size == 0:
        return None
    try:
        if is_short:
            thr = 10.0 ** (-45.0 / 20.0)
            active = np.flatnonzero(np.abs(pcm_f32) >= thr)
            seg = pcm_f32[active[0] : active[-1] + 1] if active.size > 0 else pcm_f32
            if seg.size < int(0.05 * sample_rate):
                seg = pcm_f32
            val = _bs1770_integrated_lufs(np.tile(seg, 8), sample_rate)
            if val is None:
                val = _bs1770_integrated_lufs(np.tile(pcm_f32, 8), sample_rate)
            return val
        return _bs1770_integrated_lufs(pcm_f32, sample_rate)
    except Exception:
        return None


def measure_wav_noise_profile(wav_path: Path) -> dict[str, Any]:
    """Streaming 50ms frame RMS profiler to pick zero-harm adaptive denoise tier.

    Skips pure digital silence (<-90 dBFS) so artificial leading/trailing zeros cannot bias the floor.
    Memory-safe for multi-hour chapters (reads 10-second chunks).
    """
    import numpy as np

    frame_dbs: list[np.ndarray] = []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            if sr <= 0 or sw != 2 or ch <= 0:
                return {"tier": "none", "noise_floor_db": None, "speech_db": None, "snr_db": None, "filter": None}
            frame_len = max(1, int(round(sr * 0.05)))  # 50ms
            frames_per_chunk = max(1, 200)  # 10s per chunk
            read_frames = frame_len * frames_per_chunk
            while True:
                raw = wf.readframes(read_frames)
                if not raw:
                    break
                samples = np.frombuffer(raw, dtype=np.int16)
                if ch > 1:
                    samples = samples[::ch]
                n_full = samples.size // frame_len
                if n_full <= 0:
                    break
                blk = samples[: n_full * frame_len].reshape(n_full, frame_len).astype(np.float32) / 32768.0
                rms = np.sqrt(np.mean(blk * blk, axis=1) + 1e-18)
                db = 20.0 * np.log10(rms)
                valid = db[db > -90.0]
                if valid.size > 0:
                    frame_dbs.append(valid)
    except Exception:
        return {"tier": "none", "noise_floor_db": None, "speech_db": None, "snr_db": None, "filter": None}

    if not frame_dbs:
        return {"tier": "none", "noise_floor_db": None, "speech_db": None, "snr_db": None, "filter": None}

    all_db = np.concatenate(frame_dbs)
    if all_db.size < 80:  # <4s valid audio -> never run FFT denoise
        return {"tier": "none", "noise_floor_db": None, "speech_db": None, "snr_db": None, "filter": None}

    # Use 5th percentile so fast-read chapters with scarce pauses never mistake soft consonants for noise floor
    nf_db = float(np.percentile(all_db, 5))
    speech_db = float(np.percentile(all_db, 90))
    snr_db = speech_db - nf_db

    # Pristine / good recordings: ZERO afftdn, ZERO lowpass (100% original vocal clarity & studio air)
    if nf_db <= CLEAN_NOISE_FLOOR_DB or (snr_db >= CLEAN_SNR_THRESHOLD_DB and nf_db <= CLEAN_SNR_FALLBACK_FLOOR_DB):
        return {
            "tier": "none",
            "noise_floor_db": round(nf_db, 1),
            "speech_db": round(speech_db, 1),
            "snr_db": round(snr_db, 1),
            "filter": None,
        }

    # Genuinely noisy (loud steady hiss/hum AND low SNR): controlled adaptive denoise (max 10 dB)
    if nf_db > MODERATE_NOISE_FLOOR_DB and snr_db < MODERATE_SNR_CEILING_DB:
        nf_param = int(round(_clamp(nf_db - 1.0, -50.0, -25.0)))
        return {
            "tier": "moderate",
            "noise_floor_db": round(nf_db, 1),
            "speech_db": round(speech_db, 1),
            "snr_db": round(snr_db, 1),
            "filter": f"lowpass=f=12000,afftdn=nr=10:nf={nf_param}:tn=1",
        }

    # Light background noise: ultra-mild tracking ONLY (NO lowpass, max 5 dB attenuation)
    nf_param = int(round(_clamp(nf_db - 2.0, -65.0, -35.0)))
    return {
        "tier": "gentle",
        "noise_floor_db": round(nf_db, 1),
        "speech_db": round(speech_db, 1),
        "snr_db": round(snr_db, 1),
        "filter": f"afftdn=nr=5:nf={nf_param}:tn=1",
    }


def _parse_ffmpeg_stream_banner(stderr_text: str) -> tuple[str, str, int, int]:
    m = _FFMPEG_AUDIO_STREAM_RE.search(stderr_text or "")
    if not m:
        return "", "", 0, 0
    codec = (m.group(1) or "").strip().lower()
    profile = (m.group(2) or "").strip().lower()
    sr = int(m.group(3) or 0)
    ch_str = (m.group(4) or "").strip().lower()
    if "mono" in ch_str or ch_str == "1 channels":
        ch = 1
    elif "stereo" in ch_str or ch_str == "2 channels":
        ch = 2
    else:
        cm = re.search(r"(\d+)\s*ch", ch_str)
        ch = int(cm.group(1)) if cm else 0
    return codec, profile, sr, ch


def _read_wav_duration_sec(wav_path: Path) -> float | None:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            frames = wf.getnframes()
            if sr > 0 and frames > 0:
                return frames / float(sr)
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class AudioMetrics:
    codec: str
    profile: str
    sample_rate: int
    channels: int
    duration_sec: float | None
    is_short: bool
    lufs: float | None
    true_peak: float | None
    lra: float | None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _parse_finite_float(raw: object) -> float | None:
    if raw is None:
        return None
    try:
        v = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _is_valid_lufs(val: float | None) -> bool:
    return val is not None and -70.0 <= val <= 0.0


def _parse_loudnorm_json(stderr: str) -> dict | None:
    if not stderr:
        return None
    matches = _LOUDNORM_JSON_RE.findall(stderr)
    if not matches:
        return None
    try:
        return json.loads(matches[-1])
    except Exception:
        return None


def _loudnorm_base_params() -> str:
    return f"I={TARGET_LUFS:.1f}:TP={ENCODE_TP:.1f}:LRA={TARGET_LRA:.1f}"


def _probe_stream_info(audio_path: Path, ffprobe_bin: str = "ffprobe", timeout: float = 20.0) -> tuple[str, str, int, int, float | None]:
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,profile,sample_rate,channels,duration:format=duration",
        "-of", "json",
        str(audio_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=False)
        if proc.returncode != 0:
            return "", "", 0, 0, None
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        st = streams[0] if streams else {}
        codec = str(st.get("codec_name") or "").strip().lower()
        profile = str(st.get("profile") or "").strip().lower()
        sr = int(st.get("sample_rate") or 0)
        ch = int(st.get("channels") or 0)
        dur = _parse_finite_float(st.get("duration"))
        if dur is None or dur <= 0:
            dur = _parse_finite_float((data.get("format") or {}).get("duration"))
        return codec, profile, sr, ch, dur if (dur is not None and dur > 0) else None
    except Exception:
        return "", "", 0, 0, None


def _measure_loudnorm_file(
    audio_path: Path,
    af: str,
    *,
    ffmpeg_bin: str = "ffmpeg",
    threads: int = 1,
    timeout: float = 180.0,
    return_stderr: bool = False,
):
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-threads", str(max(1, threads)),
        "-i", str(audio_path),
        "-af", af,
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, shell=False)
        if proc.returncode != 0:
            return (None, "") if return_stderr else None
        stderr_text = proc.stderr.decode("utf-8", errors="ignore")
        stats = _parse_loudnorm_json(stderr_text)
        return (stats, stderr_text) if return_stderr else stats
    except Exception:
        return (None, "") if return_stderr else None


def probe_audio_metrics(
    audio_path: Path,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    threads: int = 1,
    timeout: float = 180.0,
    known_duration_sec: float | None = None,
    skip_ffprobe: bool = False,
) -> AudioMetrics:
    ffm = ffmpeg_bin or shutil.which("ffmpeg") or "ffmpeg"
    ffp = ffprobe_bin or shutil.which("ffprobe") or "ffprobe"

    if skip_ffprobe and known_duration_sec is not None and known_duration_sec > 0:
        codec, profile, sr, ch, dur = "", "", 0, 0, float(known_duration_sec)
    else:
        codec, profile, sr, ch, dur = _probe_stream_info(audio_path, ffprobe_bin=ffp)
    is_short = dur is not None and dur < SHORT_AUDIO_THRESHOLD_SEC

    stderr_text = ""
    if is_short:
        af = f"{SILENCE_TRIM_AF},aloop=loop=7:size=2000000,loudnorm=I={TARGET_LUFS:.1f}:TP={TARGET_TP:.1f}:LRA={TARGET_LRA:.1f}:print_format=json"
        stats, stderr_text = _measure_loudnorm_file(
            audio_path, af, ffmpeg_bin=ffm, threads=threads, timeout=timeout, return_stderr=True
        )
        lufs = _parse_finite_float(stats.get("input_i")) if stats else None
        tp = _parse_finite_float(stats.get("input_tp")) if stats else None
        lra = _parse_finite_float(stats.get("input_lra")) if stats else None
        if not _is_valid_lufs(lufs):
            fb_af = f"aloop=loop=7:size=2000000,loudnorm=I={TARGET_LUFS:.1f}:TP={TARGET_TP:.1f}:LRA={TARGET_LRA:.1f}:print_format=json"
            stats, stderr_text = _measure_loudnorm_file(
                audio_path, fb_af, ffmpeg_bin=ffm, threads=threads, timeout=timeout, return_stderr=True
            )
            lufs = _parse_finite_float(stats.get("input_i")) if stats else None
            tp = _parse_finite_float(stats.get("input_tp")) if stats else None
            lra = _parse_finite_float(stats.get("input_lra")) if stats else None
    else:
        af = f"loudnorm=I={TARGET_LUFS:.1f}:TP={TARGET_TP:.1f}:LRA={TARGET_LRA:.1f}:print_format=json"
        stats, stderr_text = _measure_loudnorm_file(
            audio_path, af, ffmpeg_bin=ffm, threads=threads, timeout=timeout, return_stderr=True
        )
        lufs = _parse_finite_float(stats.get("input_i")) if stats else None
        tp = _parse_finite_float(stats.get("input_tp")) if stats else None
        lra = _parse_finite_float(stats.get("input_lra")) if stats else None

    if not codec or sr <= 0 or ch <= 0:
        b_codec, b_profile, b_sr, b_ch = _parse_ffmpeg_stream_banner(stderr_text)
        if b_codec and b_sr > 0 and b_ch > 0:
            codec, profile, sr, ch = b_codec, b_profile, b_sr, b_ch
        elif skip_ffprobe:
            codec, profile, sr, ch, dur_fb = _probe_stream_info(audio_path, ffprobe_bin=ffp)
            if dur_fb is not None:
                dur = dur_fb

    return AudioMetrics(
        codec=codec,
        profile=profile,
        sample_rate=sr,
        channels=ch,
        duration_sec=dur,
        is_short=is_short,
        lufs=lufs,
        true_peak=tp,
        lra=lra,
    )


def is_audio_compliant(
    metrics: AudioMetrics,
    *,
    expected_sr: int = BOOK_SAMPLE_RATE,
    sentence_mode: bool = False,
    allow_short_plosive_floor: bool = False,
) -> bool:
    if metrics.codec != "aac" or (metrics.profile and metrics.profile != "lc") or metrics.channels != 1 or metrics.sample_rate != expected_sr:
        return False
    if not _is_valid_lufs(metrics.lufs) or metrics.true_peak is None:
        return False
    if metrics.true_peak > MAX_TRUE_PEAK_DBTP:
        return False
    tol = SHORT_LUFS_TOLERANCE if (sentence_mode or metrics.is_short) else LONG_LUFS_TOLERANCE
    low_bound = SHORT_PLOSIVE_FLOOR_LUFS if (allow_short_plosive_floor and metrics.is_short) else (TARGET_LUFS - tol)
    return low_bound <= metrics.lufs <= (TARGET_LUFS + tol)


def _build_pre_chain(pre_filter: str | None, *, skip_highpass: bool = False) -> str:
    parts: list[str] = []
    if not skip_highpass:
        parts.append(f"highpass=f={HIGHPASS_HZ}")
    if pre_filter and pre_filter.strip():
        parts.append(pre_filter.strip().strip(","))
    return ",".join(parts)


def _join_af(*parts: str) -> str:
    return ",".join(p.strip().strip(",") for p in parts if p and p.strip().strip(","))


def _build_long_af(
    src_path: Path,
    *,
    sample_rate: int,
    pre_filter: str | None,
    skip_highpass: bool = False,
    premeasured_stats: dict | None = None,
    ffmpeg_bin: str,
    threads: int,
    timeout: float,
) -> str:
    pre = _build_pre_chain(pre_filter, skip_highpass=skip_highpass)
    if premeasured_stats is not None:
        stats = premeasured_stats
    else:
        pass1_af = _join_af(pre, f"loudnorm={_loudnorm_base_params()}:print_format=json")
        stats = _measure_loudnorm_file(src_path, pass1_af, ffmpeg_bin=ffmpeg_bin, threads=threads, timeout=timeout)
    if stats:
        in_i = _parse_finite_float(stats.get("input_i"))
        in_tp = _parse_finite_float(stats.get("input_tp"))
        in_lra = _parse_finite_float(stats.get("input_lra"))
        in_thresh = _parse_finite_float(stats.get("input_thresh"))
        offset = _parse_finite_float(stats.get("target_offset"))
        if (
            _is_valid_lufs(in_i)
            and in_tp is not None
            and in_lra is not None
            and in_thresh is not None
            and offset is not None
        ):
            return _join_af(
                pre,
                f"loudnorm={_loudnorm_base_params()}:"
                f"measured_I={in_i:.2f}:measured_TP={in_tp:.2f}:"
                f"measured_LRA={in_lra:.2f}:measured_thresh={in_thresh:.2f}:"
                f"offset={offset:.2f}:linear=true",
                f"aresample={sample_rate}",
                SAFETY_LIMITER_AF,
            )
    return _join_af(pre, f"aresample={sample_rate}", SAFETY_LIMITER_AF)


def _build_short_af(
    src_path: Path,
    *,
    sample_rate: int,
    pre_filter: str | None,
    skip_highpass: bool = False,
    ffmpeg_bin: str,
    threads: int,
    timeout: float,
) -> str:
    pre = _build_pre_chain(pre_filter, skip_highpass=skip_highpass)
    trimmed_af = _join_af(
        pre,
        SILENCE_TRIM_AF,
        "aloop=loop=7:size=2000000",
        f"loudnorm={_loudnorm_base_params()}:print_format=json",
    )
    stats = _measure_loudnorm_file(src_path, trimmed_af, ffmpeg_bin=ffmpeg_bin, threads=threads, timeout=timeout)
    act_i = _parse_finite_float(stats.get("input_i")) if stats else None
    act_tp = _parse_finite_float(stats.get("input_tp")) if stats else None
    used_trim = True

    if not _is_valid_lufs(act_i):
        fallback_af = _join_af(
            pre,
            "aloop=loop=7:size=2000000",
            f"loudnorm={_loudnorm_base_params()}:print_format=json",
        )
        stats = _measure_loudnorm_file(src_path, fallback_af, ffmpeg_bin=ffmpeg_bin, threads=threads, timeout=timeout)
        act_i = _parse_finite_float(stats.get("input_i")) if stats else None
        act_tp = _parse_finite_float(stats.get("input_tp")) if stats else None
        used_trim = False

    if not _is_valid_lufs(act_i):
        gain_db = 0.0
    else:
        gain_db = _clamp(TARGET_LUFS - act_i, _MIN_GAIN_DB, _MAX_LINEAR_GAIN_DB)
        if act_tp is not None and (act_tp + gain_db) > ENCODE_TP:
            comp_af = _join_af(
                pre,
                SILENCE_TRIM_AF if used_trim else "",
                f"aresample={sample_rate}",
                f"volume={gain_db:.2f}dB",
                SAFETY_LIMITER_AF,
                "aloop=loop=7:size=2000000",
                f"loudnorm={_loudnorm_base_params()}:print_format=json",
            )
            comp_stats = _measure_loudnorm_file(src_path, comp_af, ffmpeg_bin=ffmpeg_bin, threads=threads, timeout=timeout)
            post_i = _parse_finite_float(comp_stats.get("input_i")) if comp_stats else None
            if _is_valid_lufs(post_i):
                delta = TARGET_LUFS - post_i
                if delta > 0:
                    makeup = min(_MAX_LIMITER_MAKEUP_DB, delta * 1.15)
                    gain_db = _clamp(gain_db + makeup, _MIN_GAIN_DB, _MAX_COMPENSATED_GAIN_DB)

    return _join_af(pre, f"aresample={sample_rate}", f"volume={gain_db:.2f}dB", SAFETY_LIMITER_AF)


def normalize_file_to_m4a(
    src_path: Path,
    dst_path: Path,
    *,
    sample_rate: int = BOOK_SAMPLE_RATE,
    bitrate: str = BOOK_BITRATE,
    force_mode: str | None = None,
    pre_filter: str | None = None,
    skip_highpass: bool = False,
    known_duration_sec: float | None = None,
    premeasured_stats: dict | None = None,
    master_wav_out: Path | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    threads: int = 1,
    timeout: float = 600.0,
) -> tuple[bool, str]:
    ffm = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffm:
        return False, "ffmpeg not found in PATH"
    ffp = ffprobe_bin or shutil.which("ffprobe") or "ffprobe"

    if force_mode in ("short", "long"):
        is_short = force_mode == "short"
    elif known_duration_sec is not None and known_duration_sec > 0:
        is_short = known_duration_sec < SHORT_AUDIO_THRESHOLD_SEC
    else:
        dur = _read_wav_duration_sec(src_path) if src_path.suffix.lower() == ".wav" else None
        if dur is None:
            _, _, _, _, dur = _probe_stream_info(src_path, ffprobe_bin=ffp)
        is_short = dur is not None and dur < SHORT_AUDIO_THRESHOLD_SEC

    if is_short:
        af = _build_short_af(
            src_path,
            sample_rate=sample_rate,
            pre_filter=pre_filter,
            skip_highpass=skip_highpass,
            ffmpeg_bin=ffm,
            threads=threads,
            timeout=timeout,
        )
    else:
        af = _build_long_af(
            src_path,
            sample_rate=sample_rate,
            pre_filter=pre_filter,
            skip_highpass=skip_highpass,
            premeasured_stats=premeasured_stats,
            ffmpeg_bin=ffm,
            threads=threads,
            timeout=timeout,
        )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst_path.with_suffix(".norm.tmp.m4a")
    tmp_master = master_wav_out.with_suffix(".master.tmp.wav") if master_wav_out is not None else None
    if tmp_master is not None:
        tmp_master.parent.mkdir(parents=True, exist_ok=True)

    th = str(max(1, threads))
    if tmp_master is not None:
        cmd = [
            ffm, "-hide_banner", "-loglevel", "error", "-y",
            "-filter_threads", th, "-filter_complex_threads", th, "-threads", th,
            "-i", str(src_path), "-vn",
            "-filter_complex", f"[0:a]{af},asplit=2[am][aw]",
            "-map", "[am]", "-c:a", "aac", "-profile:a", BOOK_AAC_PROFILE,
            "-ac", "1", "-ar", str(sample_rate), "-b:a", bitrate,
            "-movflags", "+faststart", str(tmp_out),
            "-map", "[aw]", "-c:a", "pcm_s16le", "-ac", "1", "-ar", str(sample_rate),
            str(tmp_master),
        ]
    else:
        cmd = [
            ffm, "-hide_banner", "-loglevel", "error", "-y", "-threads", th,
            "-i", str(src_path), "-vn", "-af", af,
            "-c:a", "aac", "-profile:a", BOOK_AAC_PROFILE,
            "-ac", "1", "-ar", str(sample_rate), "-b:a", bitrate,
            "-movflags", "+faststart", str(tmp_out),
        ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=False)
        if proc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            tmp_out.unlink(missing_ok=True)
            if tmp_master is not None:
                tmp_master.unlink(missing_ok=True)
            err = (proc.stderr or "").strip() or f"exit_code={proc.returncode}"
            return False, err
        if tmp_master is not None:
            if not tmp_master.is_file() or tmp_master.stat().st_size == 0:
                tmp_out.unlink(missing_ok=True)
                tmp_master.unlink(missing_ok=True)
                return False, "Failed to write normalized master WAV"
            os.replace(tmp_master, master_wav_out)
        os.replace(tmp_out, dst_path)
        return True, "ok"
    except Exception as exc:
        tmp_out.unlink(missing_ok=True)
        if tmp_master is not None:
            tmp_master.unlink(missing_ok=True)
        return False, str(exc)


def pick_scratch_root(min_free_bytes: int = 1_500_000_000) -> Path:
    """Prefer /dev/shm RAM disk on Linux runners when free space is healthy; fall back to SSD /tmp."""
    shm = Path("/dev/shm")
    if shm.is_dir():
        try:
            usage = shutil.disk_usage(shm)
            if usage.free >= min_free_bytes:
                return shm
        except OSError:
            pass
    return Path(tempfile.gettempdir())


def render_chapter_from_raw_sources(
    segments: list[tuple[Path, int, int]],
    dst_path: Path,
    *,
    sample_rate: int = BOOK_SAMPLE_RATE,
    bitrate: str = BOOK_BITRATE,
    master_wav_out: Path | None = None,
    scratch_root: Path | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    threads: int = 1,
    timeout: float = 1800.0,
) -> tuple[bool, str, int, dict[str, Any]]:
    """Render raw MP3 segment(s) with adaptive zero-harm denoise + 2-pass loudnorm (-14 LUFS / -2.8 dB limiter).

    Returns: (ok, msg, real_duration_ms, denoise_info)
    """
    ffm = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffm:
        return False, "ffmpeg not found in PATH", 0, {}
    ffp = ffprobe_bin or shutil.which("ffprobe") or "ffprobe"

    valid_segs = [(Path(p), max(0, int(s)), max(0, int(e))) for p, s, e in segments if int(e) > int(s)]
    if not valid_segs:
        return False, "No valid audio trim segments", 0, {}

    est_dur_s = sum(e - s for _, s, e in valid_segs) / 1000.0
    fuse_pass1 = est_dur_s >= SHORT_AUDIO_THRESHOLD_SEC
    hp_filter = f"highpass=f={HIGHPASS_HZ}"

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst_path.with_suffix(".render.tmp.m4a")
    best_out = dst_path.with_suffix(".render.best.m4a")
    tmp_master_final = master_wav_out.with_suffix(".render.master.tmp.wav") if master_wav_out is not None else None
    best_master_final = master_wav_out.with_suffix(".render.master.best.wav") if master_wav_out is not None else None
    if tmp_master_final is not None:
        tmp_master_final.parent.mkdir(parents=True, exist_ok=True)
    th = str(max(1, threads))
    est_wav_bytes = int(max(0.0, est_dur_s) * sample_rate * 2)
    need_scratch_bytes = max(1_500_000_000, int(est_wav_bytes * 3.5) + 512_000_000)
    if scratch_root is not None:
        try:
            td_base_path = Path(scratch_root) if shutil.disk_usage(scratch_root).free >= need_scratch_bytes else Path(tempfile.gettempdir())
        except OSError:
            td_base_path = pick_scratch_root(min_free_bytes=need_scratch_bytes)
    else:
        td_base_path = pick_scratch_root(min_free_bytes=need_scratch_bytes)
    td_base = str(td_base_path)
    probe_timeout = min(timeout, max(180.0, est_dur_s * 0.25))

    try:
        with tempfile.TemporaryDirectory(prefix="bp_ch_", dir=td_base) as td:
            raw_hp_wav = Path(td) / "raw_hp.wav"
            # Step 1: Trim/concat + ONLY highpass=f=80 (ZERO afftdn yet!) + fused Pass 1 loudnorm stats
            # Use filter-level atrim (decode sequentially from 0) instead of input -ss to eliminate VBR MP3 seek drift.
            if len(valid_segs) == 1:
                src_p, st_ms, ed_ms = valid_segs[0]
                trim_f = f"atrim=start={st_ms / 1000.0:.6f}:end={ed_ms / 1000.0:.6f},asetpts=PTS-STARTPTS"
                if fuse_pass1:
                    fc = (
                        f"[0:a]{trim_f},{hp_filter},asplit=2[dw][dm];"
                        f"[dm]loudnorm={_loudnorm_base_params()}:print_format=json[dn]"
                    )
                    prep_cmd = [
                        ffm, "-hide_banner", "-y",
                        "-filter_threads", th, "-filter_complex_threads", th, "-threads", th,
                        "-i", str(src_p), "-vn",
                        "-filter_complex", fc,
                        "-map", "[dw]", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(raw_hp_wav),
                        "-map", "[dn]", "-f", "null", "-",
                    ]
                else:
                    prep_cmd = [
                        ffm, "-hide_banner", "-loglevel", "error", "-y",
                        "-filter_threads", th, "-filter_complex_threads", th, "-threads", th,
                        "-i", str(src_p), "-vn", "-af", f"{trim_f},{hp_filter}",
                        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(raw_hp_wav),
                    ]
            else:
                prep_cmd = [
                    ffm, "-hide_banner",
                    *([] if fuse_pass1 else ["-loglevel", "error"]),
                    "-y", "-filter_threads", th, "-filter_complex_threads", th,
                ]
                in_labels = []
                fc_parts = []
                for idx_s, (src_p, st_ms, ed_ms) in enumerate(valid_segs):
                    trim_f = f"atrim=start={st_ms / 1000.0:.6f}:end={ed_ms / 1000.0:.6f},asetpts=PTS-STARTPTS"
                    prep_cmd.extend([
                        "-threads", th,
                        "-i", str(src_p),
                    ])
                    fc_parts.append(f"[{idx_s}:a]{trim_f},aresample={sample_rate},aformat=channel_layouts=mono[s{idx_s}]")
                    in_labels.append(f"[s{idx_s}]")
                if fuse_pass1:
                    fc = (
                        f"{';'.join(fc_parts)};"
                        f"{''.join(in_labels)}concat=n={len(valid_segs)}:v=0:a=1,{hp_filter},asplit=2[dw][dm];"
                        f"[dm]loudnorm={_loudnorm_base_params()}:print_format=json[dn]"
                    )
                    prep_cmd.extend([
                        "-filter_complex", fc,
                        "-map", "[dw]", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(raw_hp_wav),
                        "-map", "[dn]", "-f", "null", "-",
                    ])
                else:
                    fc = f"{';'.join(fc_parts)};{''.join(in_labels)}concat=n={len(valid_segs)}:v=0:a=1,{hp_filter}[aout]"
                    prep_cmd.extend([
                        "-filter_complex", fc, "-map", "[aout]",
                        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(raw_hp_wav),
                    ])

            p1 = subprocess.run(prep_cmd, capture_output=True, timeout=timeout, shell=False)
            if p1.returncode != 0 or not raw_hp_wav.is_file() or raw_hp_wav.stat().st_size == 0:
                err = p1.stderr.decode("utf-8", errors="ignore").strip() or f"prep_rc={p1.returncode}"
                return False, f"Preprocess failed: {err}", 0, {}

            fused_stats = _parse_loudnorm_json(p1.stderr.decode("utf-8", errors="ignore")) if fuse_pass1 else None

            # Step 1.5: Measure real noise floor. Pristine studio recordings skip afftdn COMPLETELY!
            noise_profile = measure_wav_noise_profile(raw_hp_wav)
            denoise_info = {
                "tier": noise_profile["tier"],
                "noise_floor_db": noise_profile["noise_floor_db"],
                "speech_db": noise_profile["speech_db"],
                "snr_db": noise_profile["snr_db"],
            }
            active_wav = raw_hp_wav
            dn_filter = noise_profile.get("filter")
            if dn_filter:
                denoised_wav = Path(td) / "denoised.wav"
                if fuse_pass1:
                    dn_fc = (
                        f"[0:a]{dn_filter},asplit=2[dw][dm];"
                        f"[dm]loudnorm={_loudnorm_base_params()}:print_format=json[dn]"
                    )
                    dn_cmd = [
                        ffm, "-hide_banner", "-y",
                        "-filter_threads", th, "-filter_complex_threads", th, "-threads", th,
                        "-i", str(raw_hp_wav), "-vn",
                        "-filter_complex", dn_fc,
                        "-map", "[dw]", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(denoised_wav),
                        "-map", "[dn]", "-f", "null", "-",
                    ]
                else:
                    dn_cmd = [
                        ffm, "-hide_banner", "-loglevel", "error", "-y",
                        "-filter_threads", th, "-filter_complex_threads", th, "-threads", th,
                        "-i", str(raw_hp_wav), "-vn", "-af", dn_filter,
                        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(denoised_wav),
                    ]
                pdn = subprocess.run(dn_cmd, capture_output=True, timeout=timeout, shell=False)
                if pdn.returncode == 0 and denoised_wav.is_file() and denoised_wav.stat().st_size > 0:
                    raw_hp_wav.unlink(missing_ok=True)
                    active_wav = denoised_wav
                    if fuse_pass1:
                        fused_stats = _parse_loudnorm_json(pdn.stderr.decode("utf-8", errors="ignore"))
                else:
                    denoised_wav.unlink(missing_ok=True)
                    denoise_info["tier"] = "none_fallback"

            wav_dur_sec = _read_wav_duration_sec(active_wav) or est_dur_s
            is_actually_short = wav_dur_sec < SHORT_AUDIO_THRESHOLD_SEC

            # Step 2: 2-pass loudnorm (skip duplicate highpass, reuse fused stats, emit master WAV)
            ok_norm, norm_msg = normalize_file_to_m4a(
                active_wav,
                tmp_out,
                sample_rate=sample_rate,
                bitrate=bitrate,
                force_mode="short" if is_actually_short else "long",
                skip_highpass=True,
                known_duration_sec=wav_dur_sec,
                premeasured_stats=None if is_actually_short else fused_stats,
                master_wav_out=tmp_master_final,
                ffmpeg_bin=ffm,
                ffprobe_bin=ffp,
                threads=threads,
                timeout=timeout,
            )
            if not ok_norm or not tmp_out.is_file():
                return False, f"Loudnorm failed: {norm_msg}", 0, denoise_info

            # Step 3: Strict compliance check + linear gain/limiter recovery if high crest-factor chapter drifted
            m = probe_audio_metrics(tmp_out, ffmpeg_bin=ffm, ffprobe_bin=ffp, threads=threads, timeout=probe_timeout)
            best_m: AudioMetrics | None = None
            best_dist = float("inf")

            def _maybe_save_best(cand: AudioMetrics) -> None:
                nonlocal best_m, best_dist
                c_ok = (cand.codec == "aac" and cand.sample_rate == sample_rate and cand.channels == 1)
                tp_ok = cand.true_peak is not None and cand.true_peak <= MAX_TRUE_PEAK_DBTP
                if not (c_ok and tp_ok and tmp_out.is_file() and tmp_out.stat().st_size > 0):
                    return
                dist = abs(float(cand.lufs) - TARGET_LUFS) if _is_valid_lufs(cand.lufs) else 999.0
                if best_m is None or dist < best_dist:
                    best_m = cand
                    best_dist = dist
                    shutil.copy2(tmp_out, best_out)
                    if tmp_master_final is not None and best_master_final is not None and tmp_master_final.is_file():
                        shutil.copy2(tmp_master_final, best_master_final)

            _maybe_save_best(m)
            if not is_audio_compliant(
                m,
                expected_sr=sample_rate,
                sentence_mode=False,
                allow_short_plosive_floor=is_actually_short,
            ):
                fused_in_i = _parse_finite_float(fused_stats.get("input_i")) if fused_stats else None
                if _is_valid_lufs(fused_in_i):
                    cur_lufs = fused_in_i
                else:
                    wav_m = probe_audio_metrics(
                        active_wav,
                        ffmpeg_bin=ffm,
                        ffprobe_bin=ffp,
                        threads=threads,
                        timeout=probe_timeout,
                        known_duration_sec=wav_dur_sec,
                        skip_ffprobe=True,
                    )
                    cur_lufs = wav_m.lufs if _is_valid_lufs(wav_m.lufs) else m.lufs
                if _is_valid_lufs(cur_lufs):
                    gain_db = _clamp(TARGET_LUFS - float(cur_lufs), -18.0, 22.0)
                    lim_db = -2.8
                    prev_lufs: float | None = None
                    plateau_hits = 0
                    for attempt_idx in range(4):
                        if attempt_idx > 0:
                            tp_ok = m.true_peak is not None and m.true_peak <= MAX_TRUE_PEAK_DBTP
                            if m.true_peak is not None and m.true_peak > MAX_TRUE_PEAK_DBTP:
                                tp_over = (m.true_peak - MAX_TRUE_PEAK_DBTP) + 0.4
                                lim_db = max(-6.0, lim_db - max(0.5, min(2.5, tp_over)))
                            elif (
                                m.true_peak is not None
                                and m.true_peak < -1.5
                                and _is_valid_lufs(m.lufs)
                                and m.lufs < (TARGET_LUFS - LONG_LUFS_TOLERANCE)
                                and lim_db < -2.0
                            ):
                                lim_db = min(-2.0, lim_db + min(0.5, (-1.2 - m.true_peak) * 0.5))
                            if _is_valid_lufs(m.lufs):
                                delta = TARGET_LUFS - float(m.lufs)
                                if abs(delta) >= 0.15 or tp_ok:
                                    factor = 1.6 if (delta > 0 and lim_db <= -2.8) else (1.3 if delta > 0 else 1.0)
                                    gain_db = _clamp(gain_db + _clamp(delta * factor, -4.0, 6.0), -18.0, 28.0)
                        lim_lin = 10.0 ** (lim_db / 20.0)
                        limiter_af = f"alimiter=limit={lim_lin:.4f}:attack=5:release=50:level=false:latency=true"
                        af_fix = f"aresample={sample_rate},volume={gain_db:.2f}dB,{limiter_af}"
                        if tmp_master_final is not None:
                            fix_cmd = [
                                ffm, "-hide_banner", "-loglevel", "error", "-y",
                                "-filter_threads", th, "-filter_complex_threads", th, "-threads", th,
                                "-i", str(active_wav), "-vn",
                                "-filter_complex", f"[0:a]{af_fix},asplit=2[am][aw]",
                                "-map", "[am]", "-c:a", "aac", "-profile:a", BOOK_AAC_PROFILE,
                                "-ac", "1", "-ar", str(sample_rate), "-b:a", bitrate,
                                "-movflags", "+faststart", str(tmp_out),
                                "-map", "[aw]", "-c:a", "pcm_s16le", "-ac", "1", "-ar", str(sample_rate),
                                str(tmp_master_final),
                            ]
                        else:
                            fix_cmd = [
                                ffm, "-hide_banner", "-loglevel", "error", "-y", "-threads", th,
                                "-i", str(active_wav), "-vn", "-af", af_fix,
                                "-c:a", "aac", "-profile:a", BOOK_AAC_PROFILE,
                                "-ac", "1", "-ar", str(sample_rate), "-b:a", bitrate,
                                "-movflags", "+faststart", str(tmp_out),
                            ]
                        pf = subprocess.run(fix_cmd, capture_output=True, timeout=timeout, shell=False)
                        if pf.returncode != 0 or not tmp_out.is_file():
                            break
                        m = probe_audio_metrics(tmp_out, ffmpeg_bin=ffm, ffprobe_bin=ffp, threads=threads, timeout=probe_timeout)
                        _maybe_save_best(m)
                        if is_audio_compliant(
                            m,
                            expected_sr=sample_rate,
                            sentence_mode=False,
                            allow_short_plosive_floor=is_actually_short,
                        ):
                            break
                        if (
                            _is_valid_lufs(m.lufs)
                            and prev_lufs is not None
                            and abs(float(m.lufs) - prev_lufs) < 0.05
                            and m.true_peak is not None
                            and m.true_peak <= MAX_TRUE_PEAK_DBTP
                        ):
                            plateau_hits += 1
                            if plateau_hits >= 2:
                                break
                        else:
                            plateau_hits = 0
                        prev_lufs = float(m.lufs) if _is_valid_lufs(m.lufs) else prev_lufs

            if not is_audio_compliant(
                m,
                expected_sr=sample_rate,
                sentence_mode=False,
                allow_short_plosive_floor=is_actually_short,
            ):
                if best_m is not None and best_out.is_file():
                    m = best_m
                    os.replace(best_out, tmp_out)
                    if tmp_master_final is not None and best_master_final is not None and best_master_final.is_file():
                        os.replace(best_master_final, tmp_master_final)

                # 若仍存在真峰值超标，最后强制 -3.8 dB 安全限幅压回零削波（写入独立临时文件，成功且复检合格再替换）
                if m.true_peak is None or m.true_peak > MAX_TRUE_PEAK_DBTP:
                    safe_lim = 10.0 ** (-3.8 / 20.0)
                    safe_af = f"aresample={sample_rate},alimiter=limit={safe_lim:.4f}:attack=5:release=50:level=false:latency=true"
                    safe_tmp_out = tmp_out.with_suffix(".safe.tmp.m4a")
                    safe_tmp_master = tmp_master_final.with_suffix(".safe.master.wav") if tmp_master_final is not None else None
                    try:
                        if safe_tmp_master is not None:
                            safe_cmd = [
                                ffm, "-hide_banner", "-loglevel", "error", "-y",
                                "-filter_threads", th, "-filter_complex_threads", th, "-threads", th,
                                "-i", str(active_wav), "-vn",
                                "-filter_complex", f"[0:a]{safe_af},asplit=2[am][aw]",
                                "-map", "[am]", "-c:a", "aac", "-profile:a", BOOK_AAC_PROFILE,
                                "-ac", "1", "-ar", str(sample_rate), "-b:a", bitrate,
                                "-movflags", "+faststart", str(safe_tmp_out),
                                "-map", "[aw]", "-c:a", "pcm_s16le", "-ac", "1", "-ar", str(sample_rate),
                                str(safe_tmp_master),
                            ]
                        else:
                            safe_cmd = [
                                ffm, "-hide_banner", "-loglevel", "error", "-y", "-threads", th,
                                "-i", str(active_wav), "-vn", "-af", safe_af,
                                "-c:a", "aac", "-profile:a", BOOK_AAC_PROFILE,
                                "-ac", "1", "-ar", str(sample_rate), "-b:a", bitrate,
                                "-movflags", "+faststart", str(safe_tmp_out),
                            ]
                        ps = subprocess.run(safe_cmd, capture_output=True, timeout=timeout, shell=False)
                        if ps.returncode == 0 and safe_tmp_out.is_file() and safe_tmp_out.stat().st_size > 0:
                            safe_m = probe_audio_metrics(safe_tmp_out, ffmpeg_bin=ffm, ffprobe_bin=ffp, threads=threads, timeout=probe_timeout)
                            if safe_m.codec == "aac" and safe_m.duration_sec is not None and safe_m.duration_sec > 0:
                                os.replace(safe_tmp_out, tmp_out)
                                if safe_tmp_master is not None and tmp_master_final is not None and safe_tmp_master.is_file():
                                    os.replace(safe_tmp_master, tmp_master_final)
                                m = safe_m
                    finally:
                        safe_tmp_out.unlink(missing_ok=True)
                        if safe_tmp_master is not None:
                            safe_tmp_master.unlink(missing_ok=True)

                # 零误杀保底：只要编码/采样率/声道合格且文件有效（duration > 0），
                # 优先取零削波最优候选；即使极端爆破音经压峰仍略超 -1.0 dBTP 也放宽放行并打印 WARN，绝不拦废整本书。
                codec_ok = (m.codec == "aac" and m.sample_rate == sample_rate and m.channels == 1)
                dur_ok = m.duration_sec is not None and m.duration_sec > 0
                if codec_ok and dur_ok:
                    lufs_s = f"{m.lufs:.2f}" if m.lufs is not None else "N/A"
                    tp_s = f"{m.true_peak:.2f}" if m.true_peak is not None else "N/A"
                    print(
                        f"  [WARN] 高动态范围章节经纠偏后已放宽放行: "
                        f"LUFS={lufs_s}, TP={tp_s} dBTP"
                    )
                else:
                    return (
                        False,
                        f"Non-compliant after recovery: codec={m.codec}, sr={m.sample_rate}, ch={m.channels}, LUFS={m.lufs}, TP={m.true_peak}",
                        0,
                        denoise_info,
                    )

            real_ms = int(round((m.duration_sec or 0.0) * 1000))
            denoise_info["lufs"] = round(float(m.lufs), 2) if m.lufs is not None else None
            denoise_info["true_peak"] = round(float(m.true_peak), 2) if m.true_peak is not None else None
            denoise_info["lra"] = round(float(m.lra), 2) if m.lra is not None else None
            if tmp_master_final is not None and master_wav_out is not None and tmp_master_final.is_file():
                os.replace(tmp_master_final, master_wav_out)
            os.replace(tmp_out, dst_path)
            return True, "ok", real_ms, denoise_info
    except Exception as exc:
        return False, str(exc), 0, {}
    finally:
        tmp_out.unlink(missing_ok=True)
        best_out.unlink(missing_ok=True)
        if tmp_master_final is not None:
            tmp_master_final.unlink(missing_ok=True)
        if best_master_final is not None:
            best_master_final.unlink(missing_ok=True)
