"""Beat detection + smoothed, ratio-capped time-stretch to a constant BPM."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt

SUPPORTED_SUFFIXES = {".wav", ".mp3", ".flac", ".aiff", ".aif", ".m4a", ".ogg"}

# |rate-1| under this copies the grain. 0.002 is about 3.5 cents, wider than
# the old 1e-4 and still under a just-noticeable pitch move. The grid length
# is still forced afterwards.
COPY_RATE_EPS = 2e-3
# Independent grains only. Assembly stays in beat order.
STRETCH_WORKERS = 4
# librubberband: do not spawn a thread pool inside each short grain, and
# stretch every channel in that one state.
_RB_THREADING_NEVER = 0x00010000
_RB_CHANNELS_TOGETHER = 0x10000000
# R3. A key-frame map on this engine does not keep the requested duration
# (an 8% map comes out near 3%). Constant-ratio R3 does, and it holds pitch.
# R2 keeps the map's duration but shifts a 440 Hz tone to about 446 Hz.
_RB_ENGINE_FINER = 0x20000000
# Crisp transients leave a hole at each short-grain boundary on a sustained
# tone. Smooth keeps the same grid and clears the click gate.
_RB_TRANSIENTS_SMOOTH = 0x00000200
_RB_LIB = None
_RB_TRIED = False


@dataclass
class StabilizeResult:
    audio: np.ndarray
    sample_rate: int
    source_bpm: float
    target_bpm: float
    drift_pct: float
    stretch_applied: bool
    message: str
    beat_count: int
    mean_stretch_ratio: float
    max_stretch_ratio: float
    anchor_sec: float = 0.0
    anchor_kind: str = ""  # kick | hihat | rim
    # None = legacy path (follow stretch_applied). BeatLock sets this explicitly.
    ready_for_check: bool | None = None
    pre_lock_onbeat: float | None = None
    pre_lock_slope: float | None = None
    splice_ticks: int | None = None
    # Near-silence held for a few dozen milliseconds, then a jump back.
    # splice_ticks stays 0 through that hole.
    freeze_glitches: int | None = None


def _smooth_intervals(intervals: np.ndarray, kernel: int = 5) -> np.ndarray:
    if len(intervals) < 3:
        return intervals.copy()
    k = min(kernel, len(intervals) if len(intervals) % 2 == 1 else len(intervals) - 1)
    k = max(3, k)
    if k % 2 == 0:
        k -= 1
    return median_filter(intervals.astype(np.float64), size=k, mode="nearest")


def _cap_ratios(ratios: np.ndarray, max_ratio_dev: float) -> np.ndarray:
    """Clamp stretch ratios into [1-dev, 1+dev] relative to 1.0 speed factor."""
    lo = 1.0 - max_ratio_dev
    hi = 1.0 + max_ratio_dev
    return np.clip(ratios, lo, hi)


def _clean_beat_samples(beat_samples: np.ndarray, sr: int) -> np.ndarray:
    """Drop false double-beats and a tiny trailing stub that causes extreme stretch."""
    beats = np.unique(np.asarray(beat_samples, dtype=np.int64))
    if beats.size < 3:
        return beats
    intervals = np.diff(beats)
    med = float(np.median(intervals))
    if med <= 0:
        return beats
    cleaned = [int(beats[0])]
    for b in beats[1:]:
        gap = b - cleaned[-1]
        # Skip near-duplicate detections (common with synth hits)
        if gap < 0.62 * med:
            continue
        cleaned.append(int(b))
    beats = np.asarray(cleaned, dtype=np.int64)
    # Drop trailing stub shorter than half a beat (often EOF marker)
    if beats.size >= 3:
        tail = beats[-1] - beats[-2]
        if tail < 0.5 * med:
            beats = beats[:-1]
    return beats


def detect_beats(y: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Return beat sample indices and estimated BPM (light onset snap only)."""
    tempo, beat_frames = librosa.beat.beat_track(
        y=y, sr=sr, units="frames", trim=False, tightness=100
    )
    beat_samples = librosa.frames_to_samples(beat_frames).astype(np.int64)
    beat_samples = np.unique(np.clip(beat_samples, 0, len(y) - 1))

    # Mild snap only (±12ms) — aggressive snap caused Jump pumping
    if beat_samples.size:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, units="frames", backtrack=True
        )
        onset_samples = librosa.frames_to_samples(onset_frames)
        window = max(1, int(0.012 * sr))
        refined = []
        for b in beat_samples:
            nearby = onset_samples[(onset_samples >= b - window) & (onset_samples <= b + window)]
            refined.append(int(nearby[np.argmin(np.abs(nearby - b))]) if nearby.size else int(b))
        beat_samples = np.unique(np.asarray(refined, dtype=np.int64))

    beat_samples = _clean_beat_samples(beat_samples, sr)

    if beat_samples.size == 0:
        beat_samples = np.array([0, max(1, len(y) - 1)], dtype=np.int64)
    elif beat_samples[0] > int(0.25 * sr):
        # Keep musical start; don't force sample 0 unless intro is short
        pass
    if beat_samples[-1] < len(y) - 1:
        # Only append EOF if leftover is roughly one beat or more
        gaps = np.diff(beat_samples)
        med = float(np.median(gaps)) if gaps.size else sr * 0.5
        if (len(y) - 1 - beat_samples[-1]) >= 0.5 * med:
            beat_samples = np.concatenate((beat_samples, [len(y) - 1]))
        beat_samples = _clean_beat_samples(beat_samples, sr)

    bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
    if beat_samples.size >= 2 and bpm <= 0:
        intervals = np.diff(beat_samples) / sr
        bpm = 60.0 / float(np.median(intervals))
    return beat_samples.astype(np.int64), bpm


def _fit_length(segment: np.ndarray, target_len: int) -> np.ndarray:
    """Resample to an exact sample count.

    A hard trim or a block of zeros at the cut is a click, especially once
    the next beat is only a few milliseconds of crossfade away. Grid length
    stays exact; the edge is not chopped to silence.
    """
    if target_len <= 0:
        return segment[:0]
    src_len = len(segment) if segment.ndim == 1 else segment.shape[0]
    if src_len == target_len:
        return segment
    if src_len < 2 or target_len < 2:
        if segment.ndim == 1:
            out = np.zeros(target_len, dtype=np.float32)
            if src_len and target_len:
                out[: min(src_len, target_len)] = segment[: min(src_len, target_len)]
            return out
        out = np.zeros((target_len, segment.shape[1]), dtype=np.float32)
        if src_len and target_len:
            n = min(src_len, target_len)
            out[:n] = segment[:n]
        return out
    src_pos = np.linspace(0.0, 1.0, src_len)
    dst_pos = np.linspace(0.0, 1.0, target_len)
    if segment.ndim == 1:
        return np.interp(dst_pos, src_pos, segment).astype(np.float32)
    cols = [
        np.interp(dst_pos, src_pos, segment[:, c]).astype(np.float32)
        for c in range(segment.shape[1])
    ]
    return np.stack(cols, axis=1)


def _rb_lib():
    """Process-local librubberband. None when the shared library is absent."""
    global _RB_LIB, _RB_TRIED
    if _RB_TRIED:
        return _RB_LIB
    _RB_TRIED = True
    try:
        lib = ctypes.CDLL("librubberband.so.2")
    except OSError:
        _RB_LIB = None
        return None
    lib.rubberband_new.restype = ctypes.c_void_p
    lib.rubberband_new.argtypes = [
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.rubberband_delete.argtypes = [ctypes.c_void_p]
    lib.rubberband_set_max_process_size.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    lib.rubberband_set_expected_input_duration.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    lib.rubberband_set_time_ratio.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.rubberband_set_pitch_scale.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.rubberband_get_engine_version.restype = ctypes.c_int
    lib.rubberband_get_engine_version.argtypes = [ctypes.c_void_p]
    lib.rubberband_calculate_stretch.argtypes = [ctypes.c_void_p]
    ptr = ctypes.POINTER(ctypes.c_float)
    pptr = ctypes.POINTER(ptr)
    lib.rubberband_study.argtypes = [ctypes.c_void_p, pptr, ctypes.c_uint, ctypes.c_int]
    lib.rubberband_process.argtypes = [ctypes.c_void_p, pptr, ctypes.c_uint, ctypes.c_int]
    lib.rubberband_available.restype = ctypes.c_int
    lib.rubberband_available.argtypes = [ctypes.c_void_p]
    lib.rubberband_retrieve.restype = ctypes.c_uint
    lib.rubberband_retrieve.argtypes = [ctypes.c_void_p, pptr, ctypes.c_uint]
    if hasattr(lib, "rubberband_get_process_size_limit"):
        lib.rubberband_get_process_size_limit.restype = ctypes.c_size_t
        lib.rubberband_get_process_size_limit.argtypes = [ctypes.c_void_p]
    _RB_LIB = lib
    return lib


def _channel_major(segment: np.ndarray) -> tuple[np.ndarray, bool]:
    """(channels, samples) float32, and whether the caller passed mono."""
    x = np.asarray(segment, dtype=np.float32)
    if x.ndim == 1:
        return np.ascontiguousarray(x.reshape(1, -1)), True
    # Engine layout is (samples, channels).
    return np.ascontiguousarray(np.swapaxes(x, 0, 1)), False


def _from_channel_major(ch_major: np.ndarray, mono: bool) -> np.ndarray:
    if mono:
        return np.ascontiguousarray(ch_major[0], dtype=np.float32)
    return np.ascontiguousarray(np.swapaxes(ch_major, 0, 1), dtype=np.float32)


def _librubberband_stretch(
    segment: np.ndarray, sr: int, rate: float, smooth: bool = False
) -> np.ndarray | None:
    """One in-process stretch for every channel. None if the library is missing."""
    lib = _rb_lib()
    if lib is None or segment.size == 0:
        return None
    ch_major, mono = _channel_major(segment)
    n_ch, n = ch_major.shape
    if n < 8 or n_ch < 1 or n_ch > 8:
        return None
    opt = _RB_THREADING_NEVER | _RB_CHANNELS_TOGETHER
    if smooth:
        opt |= _RB_TRANSIENTS_SMOOTH
    state = lib.rubberband_new(
        int(sr), int(n_ch), ctypes.c_int(opt).value, float(1.0 / rate), 1.0
    )
    if not state:
        return None
    try:
        lib.rubberband_set_max_process_size(state, int(n))
        lib.rubberband_set_expected_input_duration(state, int(n))
        in_ptrs = (ctypes.POINTER(ctypes.c_float) * n_ch)(
            *(
                ch_major[c].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                for c in range(n_ch)
            )
        )
        lib.rubberband_study(state, in_ptrs, int(n), 1)
        lib.rubberband_process(state, in_ptrs, int(n), 1)
        chunks: list[np.ndarray] = []
        for _ in range(8):
            avail = int(lib.rubberband_available(state))
            if avail <= 0:
                break
            out = np.zeros((n_ch, avail), dtype=np.float32)
            out_ptrs = (ctypes.POINTER(ctypes.c_float) * n_ch)(
                *(
                    out[c].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    for c in range(n_ch)
                )
            )
            got = int(lib.rubberband_retrieve(state, out_ptrs, avail))
            if got <= 0:
                break
            chunks.append(out[:, :got].copy())
        if not chunks:
            return None
        merged = np.concatenate(chunks, axis=1)
        return _from_channel_major(merged, mono)
    finally:
        lib.rubberband_delete(state)


def _librosa_time_stretch(segment: np.ndarray, rate: float) -> np.ndarray:
    """Last-resort stretch. One phase vocoder over all channels."""
    x = np.asarray(segment, dtype=np.float32)
    if x.ndim == 1:
        return librosa.effects.time_stretch(np.ascontiguousarray(x), rate=rate).astype(np.float32)
    specs = [
        librosa.stft(np.ascontiguousarray(x[:, c]))
        for c in range(x.shape[1])
    ]
    packed = librosa.phase_vocoder(np.stack(specs, axis=0), rate=rate)
    target = max(1, int(round(x.shape[0] / rate)))
    waves = [
        librosa.istft(packed[c], length=target).astype(np.float32)
        for c in range(x.shape[1])
    ]
    return np.stack(waves, axis=1)


def _rubberband_cli_stretch(segment: np.ndarray, sr: int, rate: float) -> np.ndarray | None:
    """One CLI process for the whole segment. Fallback when the library is absent."""
    if shutil.which("rubberband") is None:
        return None
    mono = segment.ndim == 1
    to_write = segment.reshape(-1, 1) if mono else segment
    with tempfile.TemporaryDirectory(prefix="beatlock_") as tmp:
        tmp_path = Path(tmp)
        inp = tmp_path / "in.wav"
        out = tmp_path / "out.wav"
        sf.write(inp, np.asarray(to_write, dtype=np.float32), sr)
        cmd = [
            "rubberband",
            "--quiet",
            "--tempo",
            f"{rate:.8f}",
            "-3",
            str(inp),
            str(out),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            stretched, _ = sf.read(out, always_2d=False)
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
    stretched = np.asarray(stretched, dtype=np.float32)
    if mono and stretched.ndim > 1:
        stretched = stretched[:, 0]
    return stretched


def _rubberband_stretch(
    segment: np.ndarray, sr: int, rate: float, smooth: bool = False
) -> np.ndarray:
    """Time-stretch. rate>1 = faster/shorter. Channels share one call.

    ``smooth`` is for low-energy grains (breakdowns). Loud kicks stay crisp
    so the attack is not smeared onto the back of the beat.
    """
    if segment.size == 0 or abs(rate - 1.0) < COPY_RATE_EPS:
        return segment
    stretched = _librubberband_stretch(segment, sr, rate, smooth=smooth)
    if stretched is not None and stretched.size:
        return stretched
    stretched = _rubberband_cli_stretch(segment, sr, rate)
    if stretched is not None and stretched.size:
        return stretched
    return _librosa_time_stretch(segment, rate)


def _stretch_to_length(
    segment: np.ndarray, sr: int, target_len: int, smooth: bool = False
) -> np.ndarray:
    """Time-stretch a segment then force an exact output length."""
    src_len = len(segment) if segment.ndim == 1 else segment.shape[0]
    if src_len <= 0:
        if segment.ndim == 1:
            return np.zeros(target_len, dtype=np.float32)
        return np.zeros((target_len, segment.shape[1]), dtype=np.float32)
    rate = src_len / float(target_len)
    if abs(rate - 1.0) < COPY_RATE_EPS:
        return _fit_length(segment, target_len)
    return _fit_length(_rubberband_stretch(segment, sr, rate, smooth=smooth), target_len)


def _mono_mix(segment: np.ndarray) -> np.ndarray:
    if segment.size == 0:
        return np.asarray([], dtype=np.float64)
    if segment.ndim == 1:
        return segment.astype(np.float64)
    return np.mean(segment, axis=1).astype(np.float64)


def _rms(segment: np.ndarray) -> float:
    x = _mono_mix(segment)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def _crest(segment: np.ndarray) -> float:
    x = _mono_mix(segment)
    if x.size == 0:
        return 1.0
    rms = float(np.sqrt(np.mean(np.square(x)))) + 1e-8
    return float(np.max(np.abs(x)) / rms)


def _equal_power_weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n <= 1:
        one = np.ones(max(n, 0), dtype=np.float32)
        return one, one
    theta = np.linspace(0.0, np.pi / 2.0, n, dtype=np.float32)
    return np.cos(theta), np.sin(theta)


def _best_overlap_offset(tail: np.ndarray, nxt: np.ndarray, fade: int, search: int) -> int:
    """Sample offset into ``nxt`` whose ``fade`` samples best match ``tail``.

    Independent phase-vocoder grains come out of phase. A short fade of
    opposite-phase audio is a tick. Aligning the overlap removes that null.
    """
    if search <= 0 or fade < 8 or len(tail) < fade or len(nxt) < fade:
        return 0
    tail_m = tail[-fade:] if tail.ndim == 1 else np.mean(tail[-fade:], axis=1)
    nxt_m = nxt if nxt.ndim == 1 else np.mean(nxt, axis=1)
    last = min(len(nxt_m) - fade, 2 * search)
    if last <= 0:
        return 0
    # One correlation over the legal offsets, not a Python loop per sample.
    window = nxt_m[: fade + last]
    corr = np.correlate(window, tail_m, mode="valid")
    return int(np.argmax(corr))


def _mix_overlap(prev: np.ndarray, sl: np.ndarray) -> None:
    fade = len(sl) if sl.ndim == 1 else sl.shape[0]
    fade = min(fade, len(prev) if prev.ndim == 1 else prev.shape[0])
    if fade < 2:
        return
    out_w, in_w = _equal_power_weights(fade)
    if prev.ndim == 1:
        prev[-fade:] = prev[-fade:] * out_w + sl[:fade] * in_w
    else:
        prev[-fade:] = prev[-fade:] * out_w[:, None] + sl[:fade] * in_w[:, None]


def _take(segment: np.ndarray, start: int, length: int) -> np.ndarray:
    if segment.ndim == 1:
        return segment[start : start + length]
    return segment[start : start + length, :]


def _tick_spans(y: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """Sample ranges of short holes that open and close at the same level."""
    x = np.asarray(y)
    if x.ndim == 2:
        if x.shape[0] <= 8 and x.shape[0] < x.shape[1]:
            x = np.mean(x, axis=0)
        else:
            x = np.mean(x, axis=1)
    x = x.astype(np.float64)
    if x.size < sr // 10:
        return []
    win = max(4, int(0.002 * sr))
    env = np.sqrt(np.convolve(x * x, np.ones(win) / win, mode="same"))
    med_win = max(win + 2, int(0.050 * sr))
    if med_win % 2 == 0:
        med_win += 1
    base = median_filter(env, size=med_win)
    dip = (env < 0.40 * (base + 1e-12)) & (base > 1e-3)
    spans: list[tuple[int, int]] = []
    i = 0
    n = int(dip.size)
    min_len = int(0.0015 * sr)
    max_len = int(0.012 * sr)
    shoulder = int(0.008 * sr)
    while i < n:
        if not dip[i]:
            i += 1
            continue
        j = i + 1
        while j < n and dip[j]:
            j += 1
        dur = j - i
        if min_len <= dur <= max_len:
            left = env[max(0, i - shoulder)]
            right = env[min(n - 1, j + shoulder)]
            louder = max(left, right)
            if (
                left > 0.70 * base[i]
                and right > 0.70 * base[max(0, j - 1)]
                and louder >= 0.012
                and min(left, right) >= 0.75 * louder
            ):
                spans.append((i, j))
        i = j
    return spans


def repair_splice_ticks(y: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Bridge splice holes with a cosine ramp between the two edges.

    Only holes that return to the same level are filled. A kick decay does
    not, so this does not sand the drums to chase an in-grid number.
    """
    spans = _tick_spans(y, sr)
    if not spans:
        return y, 0
    out = np.array(y, copy=True, dtype=np.float32)
    mono = out.ndim == 1
    for i, j in spans:
        left = max(0, i - 2)
        right = min((len(out) if mono else out.shape[0]) - 1, j + 2)
        if right - left < 3:
            continue
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, right - left))).astype(np.float32)
        if mono:
            out[left:right] = out[left] * (1.0 - ramp) + out[right] * ramp
        else:
            out[left:right] = out[left] * (1.0 - ramp[:, None]) + out[right] * ramp[:, None]
    return out, len(spans)


def count_splice_ticks(y: np.ndarray, sr: int) -> int:
    """Short envelope holes that open and close again.

    A phase-cancellation splice does that. A kick decay does not: it does
    not recover inside 12 ms. Numbers here describe that hole, not in-grid.
    """
    return len(_tick_spans(y, sr))


def _as_mono(y: np.ndarray) -> np.ndarray:
    x = np.asarray(y, dtype=np.float64)
    if x.ndim == 1:
        return x
    if x.shape[0] <= 8 and x.shape[0] < x.shape[1]:
        return np.mean(x, axis=0)
    return np.mean(x, axis=1)


def _quiet_core(x: np.ndarray, s0: int, s1: int, sr: int) -> np.ndarray:
    """Drop the loud edges of a valley so the hold is what gets measured."""
    w = max(8, int(0.002 * sr))
    lo, hi = max(0, s0), min(int(x.size), s1)
    while lo + w < hi:
        edge = float(np.sqrt(np.mean(x[lo : lo + w] ** 2)))
        if edge <= 0.012:
            break
        lo += w // 2
    while hi - w > lo:
        edge = float(np.sqrt(np.mean(x[hi - w : hi] ** 2)))
        if edge <= 0.012:
            break
        hi -= w // 2
    return x[lo:hi]


def _held_frame(seg: np.ndarray) -> bool:
    """True when a short valley is a repeated frame or near-digital silence."""
    seg = np.asarray(seg, dtype=np.float64)
    if seg.size < 16:
        return False
    centered = seg - float(np.mean(seg))
    energy = float(np.dot(centered, centered))
    if energy < 1e-10:
        return True
    best = 0.0
    for lag in (16, 32, 64, 128, 256, 512):
        if lag >= seg.size // 2:
            break
        a = centered[:-lag]
        b = centered[lag:]
        denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b))) + 1e-12
        best = max(best, abs(float(np.dot(a, b) / denom)))
    return best >= 0.98


def count_freeze_glitches(y: np.ndarray, sr: int) -> int:
    """Held near-silence with loud audio on both sides within about 40 ms.

    Rubberband on a half-beat kick pair does this: one frame repeats, the
    level falls to about 0.004, then the next samples jump back up. A kick
    decay fails because the quiet side stays quiet. A rest between kicks
    fails because the hole is longer than a few dozen milliseconds.
    ``count_splice_ticks`` does not see it.
    """
    x = np.ascontiguousarray(_as_mono(y))
    if x.size < int(0.2 * sr):
        return 0
    win = max(8, int(0.010 * sr))
    hop = max(4, int(0.005 * sr))
    n = 1 + (x.size - win) // hop
    if n < 8:
        return 0
    sq = np.empty(x.size + 1, dtype=np.float64)
    sq[0] = 0.0
    np.cumsum(x * x, out=sq[1:])
    starts = np.arange(n, dtype=np.int64) * hop
    rms = np.sqrt(np.maximum(sq[starts + win] - sq[starts], 0.0) / float(win))
    ahead = max(2, int(round(0.040 * sr / hop)))
    hits: list[float] = []
    i = ahead
    last = n - ahead - 1
    while i < last:
        if rms[i] > 0.012:
            i += 1
            continue
        left = float(np.max(rms[i - ahead : i]))
        right = float(np.max(rms[i + 1 : i + ahead + 1]))
        valley = float(rms[i]) + 1e-8
        if left < max(0.02, 5.0 * valley) or right < max(0.02, 5.0 * valley):
            i += 1
            continue
        a_i = i
        while a_i > 0 and rms[a_i] <= 0.012:
            a_i -= 1
        b_i = i
        while b_i < n - 1 and rms[b_i] <= 0.012:
            b_i += 1
        dur = (b_i - a_i) * hop / float(sr)
        if dur < 0.008 or dur > 0.080:
            i = max(i + 1, b_i)
            continue
        s0 = int(a_i * hop)
        s1 = min(int(x.size), int(b_i * hop + win))
        core = _quiet_core(x, s0, s1, sr)
        if core.size >= int(0.008 * sr) and _held_frame(core):
            center = s0 / float(sr)
            if not hits or center - hits[-1] >= 0.10:
                hits.append(center)
        i = b_i + 1
    return len(hits)


def _stretch_grain(job: tuple[np.ndarray, int, int, bool]) -> np.ndarray:
    seg, sr, target, smooth = job
    return _stretch_to_length(seg, sr, target, smooth=smooth)


def _beats_with_kick(
    src_times: np.ndarray, kick_times: np.ndarray | None
) -> list[bool]:
    """A beat that contains a kick attack is not a breakdown grain."""
    n_beats = int(src_times.size) - 1
    if n_beats <= 0:
        return []
    if kick_times is None:
        return [False] * n_beats
    kicks = np.asarray(kick_times, dtype=np.float64)
    kicks = kicks[np.isfinite(kicks)]
    if kicks.size == 0:
        return [False] * n_beats
    flags: list[bool] = []
    for i in range(n_beats):
        t0 = float(src_times[i])
        t1 = float(src_times[i + 1])
        # Include an attack the cut placed a few milliseconds early.
        # Leave the last sliver for the next beat's attack.
        hit = bool(np.any((kicks >= t0 - 0.04) & (kicks < t1 - 0.015)))
        flags.append(hit)
    return flags


def plan_lock_groups(
    audio: np.ndarray,
    mono: bool,
    sr: int,
    src_times: np.ndarray,
    kick_times: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], list[bool]]:
    """Group source beats into stretch grains.

    Returns ``(groups, low)``. ``low`` is the energy flag before kick pinning.

    A breakdown with no kick is one grain up to about 2s. A beat that
    already holds a kick stays one-to-one, even when that kick is quieter
    than the chorus. Merging it is what lets the verse drift off the grid.
    """
    n_beats = int(src_times.size) - 1
    if n_beats <= 0:
        return []
    hops: list[int] = []
    rms: list[float] = []
    crests: list[float] = []
    for i in range(n_beats):
        s0 = int(round(float(src_times[i]) * sr))
        s1 = int(round(float(src_times[i + 1]) * sr))
        s0 = max(0, min(s0, len(audio) - 1))
        s1 = max(s0 + 1, min(s1, len(audio)))
        seg = audio[s0:s1] if mono else audio[s0:s1, :]
        hops.append(max(1, s1 - s0))
        rms.append(_rms(seg))
        crests.append(_crest(seg))
    rms_arr = np.asarray(rms, dtype=np.float64) if rms else np.zeros(1)
    loud = float(np.percentile(rms_arr, 75)) if rms_arr.size else 0.0
    low = [
        c < 4.5 or (loud > 1e-5 and r < 0.62 * loud) for r, c in zip(rms, crests)
    ]
    pinned = _beats_with_kick(src_times, kick_times)
    groups: list[tuple[int, int]] = []
    i = 0
    while i < n_beats:
        if pinned[i] or not low[i]:
            groups.append((i, i + 1))
            i += 1
            continue
        j = i + 1
        acc = hops[i]
        while (
            j < n_beats
            and low[j]
            and not pinned[j]
            and (j - i) < 8
            and acc < int(2.0 * sr)
        ):
            acc += hops[j]
            j += 1
        groups.append((i, j))
        i = j
    return groups, low


def _pin_source_attack(stretched: np.ndarray, source: np.ndarray, sr: int) -> np.ndarray:
    """Keep the source transient at sample 0 of a grid slot.

    Rubberband can slide a kick inside the slot. The slot length stays the
    rigid hop, so the next attack is one beat later instead of at the
    source gap.
    """
    if stretched.size == 0 or source.size == 0:
        return stretched
    src_n = int(source.shape[0])
    dst_n = int(stretched.shape[0])
    n = min(int(0.012 * sr), src_n // 2, dst_n // 3)
    if n < 8:
        return stretched
    out = np.array(stretched, dtype=np.float32, copy=True)
    fade = max(4, n // 5)
    if out.ndim == 1:
        out[: n - fade] = source[: n - fade]
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[n - fade : n] = source[n - fade : n] * (1.0 - ramp) + out[n - fade : n] * ramp
    else:
        out[: n - fade] = source[: n - fade]
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        out[n - fade : n] = source[n - fade : n] * (1.0 - ramp) + out[n - fade : n] * ramp
    return out


def _lock_stretch_beats(
    audio: np.ndarray,
    mono: bool,
    sr: int,
    src_times: np.ndarray,
    dest_times: np.ndarray,
    kick_times: np.ndarray | None = None,
) -> np.ndarray:
    """Map every beat onto the rigid dest grid. Kicks are not left at source length.

    Copying a kick at its source length walks the later beats off the lock.
    Each kick slot is stretched to that slot's dest hop, with the source
    attack pinned at the start of the slot. A kick-free breakdown is still
    one long grain, and its length is the sum of those grid hops.
    """
    n_beats = int(src_times.size) - 1
    if n_beats <= 0:
        return audio if mono else audio.T

    spans = []
    hops = []
    for i in range(n_beats):
        s0 = int(round(float(src_times[i]) * sr))
        s1 = int(round(float(src_times[i + 1]) * sr))
        s0 = max(0, min(s0, len(audio) - 1))
        s1 = max(s0 + 1, min(s1, len(audio)))
        desired = max(1, int(round(float(dest_times[i + 1] - dest_times[i]) * sr)))
        hops.append(desired)
        spans.append((s0, s1))
    groups, low = plan_lock_groups(audio, mono, sr, src_times, kick_times)
    pinned = _beats_with_kick(src_times, kick_times)

    jobs: list[tuple[np.ndarray, int, int, bool]] = []
    fades: list[int] = []
    searches: list[int] = []
    desireds: list[int] = []
    sources: list[np.ndarray] = []
    pin_attack: list[bool] = []
    for g0, g1 in groups:
        s0 = spans[g0][0]
        s1 = spans[g1 - 1][1]
        desired = max(1, int(sum(hops[g0:g1])))
        group_low = (g1 - g0) > 1 or (not pinned[g0] and low[g0])
        seg = audio[s0:s1] if mono else audio[s0:s1, :]
        seg = np.ascontiguousarray(seg, dtype=np.float32)
        fade = int(0.064 * sr) if group_low else int(0.008 * sr)
        search = int(0.006 * sr) if group_low else 0
        fade = int(min(fade, max(8, int(0.35 * max(desired, 1)))))
        search = int(min(search, max(0, fade // 2)))
        extra = fade + 2 * search
        jobs.append((seg, sr, desired + extra, group_low))
        sources.append(seg)
        pin_attack.append((not group_low) and (g1 - g0) == 1)
        fades.append(fade)
        searches.append(search)
        desireds.append(desired)
    _rb_lib()
    if len(jobs) >= 8:
        workers = max(1, min(STRETCH_WORKERS, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            stretched_grains = list(pool.map(_stretch_grain, jobs, chunksize=1))
    else:
        stretched_grains = [_stretch_grain(job) for job in jobs]
    stretched_grains = [
        _pin_source_attack(grain, src, sr) if pin else grain
        for grain, src, pin in zip(stretched_grains, sources, pin_attack)
    ]

    pieces: list[np.ndarray] = []
    for stretched, desired, fade, search, pin in zip(
        stretched_grains, desireds, fades, searches, pin_attack
    ):
        # Kick slot: attack stays at sample 0 and the piece is exactly one hop.
        # Dropping the fade would park that attack in the previous beat.
        if pin or search == 0:
            piece = _take(stretched, 0, desired)
            if (len(piece) if piece.ndim == 1 else piece.shape[0]) < desired:
                piece = _fit_length(piece, desired)
            if pieces and fade > 8:
                blend = min(fade, desired // 4)
                prev_n = len(pieces[-1]) if pieces[-1].ndim == 1 else pieces[-1].shape[0]
                blend = min(blend, prev_n // 4, desired // 4)
                if blend > 8:
                    _mix_overlap(pieces[-1], _take(piece, 0, blend))
            pieces.append(np.ascontiguousarray(piece, dtype=np.float32))
            continue
        if not pieces:
            start = search
            pieces.append(_take(stretched, start, desired).astype(np.float32))
            continue
        offset = _best_overlap_offset(pieces[-1], stretched, fade, search)
        offset = int(min(offset, max(0, len(stretched) - fade - desired)))
        sl = _take(stretched, offset, fade)
        _mix_overlap(pieces[-1], sl)
        hop = _take(stretched, offset + fade, desired)
        if (len(hop) if hop.ndim == 1 else hop.shape[0]) < desired:
            hop = _fit_length(hop, desired)
        pieces.append(hop.astype(np.float32))

    if mono:
        return np.concatenate(pieces) if pieces else audio
    return np.concatenate(pieces, axis=0) if pieces else audio


def _prepare_channels(y: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return (samples, channels) layout and whether originally mono."""
    if y.ndim == 1:
        return y.astype(np.float32), True
    # librosa load is (channels, samples) when mono=False
    if y.shape[0] <= 8 and y.shape[0] < y.shape[1]:
        return y.T.astype(np.float32), False
    return y.astype(np.float32), False


def _parabolic_peak_offset(ym1: float, y0: float, yp1: float) -> float:
    """Sub-sample peak offset in [-0.5, 0.5] from 3 points."""
    denom = ym1 - 2.0 * y0 + yp1
    if abs(denom) < 1e-12:
        return 0.0
    return float(0.5 * (ym1 - yp1) / denom)


def _refine_kick_time_sec(kick_sig: np.ndarray, sr: int, rough_sec: float, window_ms: float = 25.0) -> float:
    """
    Snap a rough onset to the true kick transient using low-band |signal| peak
    + parabolic interpolation (typically sub-millisecond).
    """
    center = int(round(rough_sec * sr))
    half = max(1, int(sr * window_ms / 1000.0))
    lo = max(1, center - half)
    hi = min(len(kick_sig) - 2, center + half)
    if hi <= lo + 2:
        return float(np.clip(rough_sec, 0.0, (len(kick_sig) - 1) / sr))

    env = np.abs(kick_sig[lo : hi + 1])
    # Prefer the first sharp rise peak near the onset (not a later boom)
    peak_i = int(np.argmax(env))
    peak_i = int(np.clip(peak_i, 1, len(env) - 2))
    # Walk back toward the attack local maximum
    for i in range(peak_i, 1, -1):
        if env[i] >= env[i - 1] and env[i] >= env[i + 1] and env[i] > env[peak_i] * 0.72:
            peak_i = i
            break
    peak_i = int(np.clip(peak_i, 1, len(env) - 2))

    abs_i = lo + peak_i
    if 0 < abs_i < len(kick_sig) - 1:
        off = _parabolic_peak_offset(
            float(np.abs(kick_sig[abs_i - 1])),
            float(np.abs(kick_sig[abs_i])),
            float(np.abs(kick_sig[abs_i + 1])),
        )
        abs_i_f = abs_i + off
    else:
        abs_i_f = float(abs_i)
    return float(np.clip(abs_i_f / sr, 0.0, (len(kick_sig) - 1) / sr))


def detect_kicks_with_strength(
    y_mono: np.ndarray, sr: int, min_bpm: float = 70.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (times_sec, strengths, kick_sig) for kick-band onsets.
    Times are refined to the low-band attack peak (high precision).
    """
    # Band-limit the mix for kick energy. (HPSS→bandpass can zero-out onset_strength.)
    nyq = sr * 0.5
    lo, hi = 35.0 / nyq, min(140.0 / nyq, 0.99)
    sos = butter(2, [lo, hi], btype="bandpass", output="sos")
    kick_sig = sosfilt(sos, y_mono).astype(np.float32)

    hop = 512
    onset_env = librosa.onset.onset_strength(y=kick_sig, sr=sr, hop_length=hop, aggregate=np.median)
    if float(np.max(onset_env)) < 1e-6:
        # Fallback: percussive layer if band-limited env is unusable
        _harm, perc = librosa.effects.hpss(y_mono)
        onset_env = librosa.onset.onset_strength(y=perc, sr=sr, hop_length=hop, aggregate=np.median)
        kick_sig = sosfilt(sos, perc).astype(np.float32)

    wait = max(1, int((60.0 / min_bpm) * 0.42 * sr / hop))
    frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop,
        units="frames",
        backtrack=True,
        delta=0.07,
        wait=wait,
        pre_max=2,
        post_max=2,
    )
    if frames.size == 0:
        empty = np.asarray([], dtype=np.float64)
        return empty, empty, kick_sig

    rough_times = librosa.frames_to_time(frames, sr=sr, hop_length=hop).astype(np.float64)
    # Strength from local onset_env peak near each frame — backtrack lands on
    # troughs, so indexing onset_env[frames] often yields ~0 and breaks ranking.
    strengths = np.empty(len(frames), dtype=np.float64)
    for i, fr in enumerate(frames):
        lo_f = max(0, int(fr) - 3)
        hi_f = min(len(onset_env), int(fr) + 4)
        strengths[i] = float(np.max(onset_env[lo_f:hi_f])) if hi_f > lo_f else 0.0
    times = np.asarray(
        [_refine_kick_time_sec(kick_sig, sr, float(t)) for t in rough_times],
        dtype=np.float64,
    )

    # Deduplicate near hits — keep the stronger one (use refined times)
    min_gap = 60.0 / min_bpm * 0.4
    order = np.argsort(times)
    times = times[order]
    strengths = strengths[order]
    keep_t: list[float] = [float(times[0])]
    keep_s: list[float] = [float(strengths[0])]
    for t, s in zip(times[1:], strengths[1:]):
        if t - keep_t[-1] < min_gap:
            if s > keep_s[-1]:
                keep_t[-1] = float(t)
                keep_s[-1] = float(s)
            continue
        keep_t.append(float(t))
        keep_s.append(float(s))
    return np.asarray(keep_t), np.asarray(keep_s), kick_sig


def _local_kick_energy_peak(
    kick_sig: np.ndarray, sr: int, center_sec: float, radius_sec: float = 0.20
) -> float:
    """Sample-accurate |kick-band| peak around a user hint (does not jump far away)."""
    center = float(center_sec)
    lo = max(1, int(round((center - radius_sec) * sr)))
    hi = min(len(kick_sig) - 2, int(round((center + radius_sec) * sr)))
    if hi <= lo + 2:
        return _refine_kick_time_sec(kick_sig, sr, center, window_ms=radius_sec * 1000)
    env = np.abs(kick_sig[lo : hi + 1])
    peak_i = int(np.argmax(env))
    peak_i = int(np.clip(peak_i, 1, len(env) - 2))
    abs_i = lo + peak_i
    off = _parabolic_peak_offset(
        float(np.abs(kick_sig[abs_i - 1])),
        float(np.abs(kick_sig[abs_i])),
        float(np.abs(kick_sig[abs_i + 1])),
    )
    return float(np.clip((abs_i + off) / sr, 0.0, (len(kick_sig) - 1) / sr))


def find_precise_anchor_kick(
    times: np.ndarray,
    strengths: np.ndarray,
    kick_sig: np.ndarray,
    sr: int,
    hint_sec: float | None = 14.6,
    search_radius_sec: float = 0.25,
) -> float:
    """
    Pick the true first-grid kick near a user hint.

    Important: do NOT roam ±3s picking an earlier false onset. Stay in a tight
    window around the hint and use kick-band energy peak (Ableton-like).
    """
    if hint_sec is None or hint_sec <= 0:
        if times.size == 0:
            return 0.0
        strength_floor = max(float(np.percentile(strengths, 55)), float(np.max(strengths) * 0.25))
        for t, s in zip(times, strengths):
            if t > 5.0 and s >= strength_floor:
                return _local_kick_energy_peak(kick_sig, sr, float(t), radius_sec=0.12)
        return _local_kick_energy_peak(kick_sig, sr, float(times[0]), radius_sec=0.12)

    hint = float(hint_sec)
    # Primary: energy peak in a tight neighborhood of the hint
    peak = _local_kick_energy_peak(kick_sig, sr, hint, radius_sec=max(0.12, search_radius_sec))

    # Optional: if an onset exists very near the peak, snap refine to it
    if times.size:
        near = np.abs(times - peak) <= max(0.08, search_radius_sec)
        if np.any(near):
            cand_t = times[near]
            cand_s = strengths[near]
            # strongest onset within ~80ms of energy peak
            t_on = float(cand_t[int(np.argmax(cand_s))])
            if abs(t_on - peak) <= 0.08:
                peak = _refine_kick_time_sec(kick_sig, sr, t_on, window_ms=35.0)
    return float(peak)


def _estimate_kick_grid_bpm(
    anchor: float,
    times: np.ndarray,
    strengths: np.ndarray,
    strength_floor: float,
    prefer_bpm: float | None = None,
    window_sec: float = 160.0,
) -> float:
    """
    Fit a constant BPM so strong kicks stay near the grid from `anchor`.
    Median gap alone often lands ~1 BPM flat and drifts a whole bar by track end.
    """
    mask = (times >= anchor - 1e-4) & (times <= anchor + window_sec) & (strengths >= strength_floor)
    strong = times[mask]
    if strong.size < 6:
        gaps = np.diff(times[times >= anchor - 1e-4][:40])
        gaps = gaps[(gaps > 0.2) & (gaps < 1.0)]
        if gaps.size:
            return float(60.0 / np.median(gaps))
        return float(prefer_bpm) if prefer_bpm and prefer_bpm > 0 else 130.0

    center = float(prefer_bpm) if prefer_bpm and prefer_bpm > 0 else float(
        60.0 / max(1e-6, np.median(np.diff(strong)[(np.diff(strong) > 0.2) & (np.diff(strong) < 1.0)]))
        if strong.size >= 2
        else 130.0
    )
    # Search ±2.5 BPM around preference / rough estimate
    lo = max(80.0, center - 2.5)
    hi = min(200.0, center + 2.5)
    best_bpm = center
    best_score = 1e18
    for bpm in np.arange(lo, hi + 1e-9, 0.05):
        period = 60.0 / float(bpm)
        n = np.round((strong - anchor) / period)
        err = strong - (anchor + n * period)
        ok = np.abs(err) <= 0.22 * period
        if int(ok.sum()) < max(8, strong.size // 5):
            continue
        rms = float(np.sqrt(np.mean(err[ok] ** 2)))
        # Prefer more on-beat hits, then lower RMS; slight pull toward prefer_bpm
        prefer_pen = 0.0
        if prefer_bpm and prefer_bpm > 0:
            prefer_pen = 0.002 * abs(float(bpm) - float(prefer_bpm))
        score = rms - 0.00015 * int(ok.sum()) + prefer_pen
        if score < best_score:
            best_score = score
            best_bpm = float(bpm)
    return float(best_bpm)


def _select_strong_onbeat_kicks(
    times: np.ndarray,
    strengths: np.ndarray,
    anchor: float,
    period: float,
    strength_floor: float,
    phase_tol: float = 0.16,
) -> dict[int, float]:
    """
    Keep only strong kicks that sit near a downbeat of the constant grid.
    Weak / syncopated hits are ignored — grid keeps running at BPM.
    """
    assigned: dict[int, tuple[float, float]] = {0: (anchor, 1e9)}  # time, strength
    for t, s in zip(times, strengths):
        if t < anchor - 1e-4:
            continue
        if s < strength_floor:
            continue  # weak kick
        n = int(round((t - anchor) / period))
        if n < 0:
            continue
        ideal = anchor + n * period
        phase_err = abs(t - ideal) / period
        if phase_err > phase_tol:
            continue  # syncopation / off-beat — ignore
        if n == 0:
            continue
        prev = assigned.get(n)
        # Prefer stronger kick; tie-break by closer to ideal
        if prev is None or s > prev[1] or (s == prev[1] and abs(t - ideal) < abs(prev[0] - ideal)):
            assigned[n] = (float(t), float(s))
    return {n: pair[0] for n, pair in assigned.items()}


def stabilize_by_kick_grid(
    y: np.ndarray,
    sr: int,
    target_bpm: float | None = None,
    anchor_sec: float = 14.6,
    max_ratio_dev: float = 0.10,
    crossfade_ms: float = 6.0,
) -> StabilizeResult:
    """
    Strong-kick anchors only:
    - Establish BPM from strong early kicks
    - No-kick / weak-kick regions: advance at that BPM (multi-beat stretch)
    - Strong on-beat kicks: correct onto the grid
    - Weak kicks & syncopation: ignored
    """
    audio, mono = _prepare_channels(y)
    analysis = audio[:, 0] if not mono else audio
    duration = len(analysis) / float(sr)

    times, strengths, kick_sig = detect_kicks_with_strength(analysis, sr)
    if times.size < 4:
        return StabilizeResult(
            audio=analysis if mono else audio.T,
            sample_rate=sr,
            source_bpm=0.0,
            target_bpm=target_bpm or 0.0,
            drift_pct=0.0,
            stretch_applied=False,
            message="底鼓检测太少，无法建立网格。可微调「第一拍底鼓时间」。",
            beat_count=int(times.size),
            mean_stretch_ratio=1.0,
            max_stretch_ratio=1.0,
        )

    # Hint = forward seconds. Reverse cue "还有 3:44.8" on a ~239.56s track
    # is abs 14.76s; energy peak of that kick lands ~14.692s.
    # Stay tight (±0.25s): previous ±3s roam locked onto a false 14.45s onset.
    hint = float(anchor_sec) if anchor_sec and anchor_sec > 0 else 14.76
    hint = float(np.clip(hint, 0.0, max(0.0, duration - 0.05)))
    anchor = find_precise_anchor_kick(
        times, strengths, kick_sig, sr, hint_sec=hint, search_radius_sec=0.25
    )

    # Strength floor from the groove AFTER anchor (ignore near-zero troughs)
    groove_mask = (times >= anchor - 0.05) & (times <= anchor + 45.0)
    groove_s = strengths[groove_mask] if np.any(groove_mask) else strengths
    groove_pos = groove_s[groove_s > 1e-6]
    if groove_pos.size == 0:
        groove_pos = strengths[strengths > 1e-6]
    if groove_pos.size == 0:
        groove_pos = groove_s if groove_s.size else strengths
    strength_floor = float(np.percentile(groove_pos, 50))
    strength_floor = max(strength_floor, float(np.median(groove_pos) * 0.85))
    strong_mask = strengths >= strength_floor
    # Always keep onsets very near the energy-peak anchor
    strong_mask = strong_mask | (np.abs(times - anchor) < 0.08)
    strong_times = times[strong_mask]
    strong_strengths = strengths[strong_mask]
    if strong_times.size < 3:
        order = np.argsort(strengths)[::-1]
        take = max(3, len(order) // 2)
        pick = np.sort(order[:take])
        strong_times = times[pick]
        strong_strengths = strengths[pick]
        strength_floor = float(np.min(strong_strengths)) if strong_strengths.size else 0.0

    strong_times = np.asarray(
        [_refine_kick_time_sec(kick_sig, sr, float(t)) for t in strong_times],
        dtype=np.float64,
    )
    order = np.argsort(strong_times)
    strong_times = strong_times[order]
    strong_strengths = strong_strengths[order]

    # Keep the kick-band energy peak as beat 0. Only adopt a nearby onset if it
    # is within 80ms — never jump ~240ms to a weaker false onset (was 14.45).
    if strong_times.size:
        nearest_i = int(np.argmin(np.abs(strong_times - anchor)))
        if abs(float(strong_times[nearest_i]) - anchor) <= 0.08:
            anchor = _refine_kick_time_sec(
                kick_sig, sr, float(strong_times[nearest_i]), window_ms=30.0
            )
        # else: keep energy-peak anchor as-is
    # Ensure beat-0 exists in the strong list even if onset detector missed it
    if strong_times.size == 0 or float(np.min(np.abs(strong_times - anchor))) > 0.05:
        strong_times = np.insert(strong_times, 0, anchor)
        peak_s = float(np.max(strong_strengths)) if strong_strengths.size else 1.0
        strong_strengths = np.insert(strong_strengths, 0, peak_s)
        order = np.argsort(strong_times)
        strong_times = strong_times[order]
        strong_strengths = strong_strengths[order]

    # Fit BPM from strong kicks (median-gap alone sat ~129 and drifted vs user's 130.65)
    prefer = float(target_bpm) if target_bpm and target_bpm > 0 else None
    auto_bpm = _estimate_kick_grid_bpm(
        anchor,
        strong_times,
        strong_strengths,
        strength_floor=strength_floor,
        prefer_bpm=prefer,
        window_sec=160.0,
    )
    # User-specified target wins exactly — wrong BPM is what made the grid walk away
    if prefer is not None:
        tgt = prefer
        bpm = auto_bpm
    else:
        bpm = auto_bpm
        tgt = float(round(auto_bpm * 20) / 20)  # 0.05 BPM steps

    period = 60.0 / tgt
    groove = strong_times[(strong_times >= anchor - 1e-4) & (strong_times <= anchor + 40.0)]
    gaps = np.diff(groove) if groove.size >= 2 else np.diff(strong_times)
    gaps = gaps[(gaps > 0.18) & (gaps < 1.05)] if gaps.size else gaps
    drift_pct = float(np.std(gaps) / np.median(gaps) * 100.0) if gaps.size else 0.0

    # Only strong + on-beat kicks become correction anchors
    after_mask = strong_times >= anchor - 1e-4
    assigned = _select_strong_onbeat_kicks(
        strong_times[after_mask],
        strong_strengths[after_mask],
        anchor=anchor,
        period=period,
        strength_floor=strength_floor,
        phase_tol=0.16,
    )
    assigned[0] = anchor
    # Drop anchors that would require insane stretch from previous (false hits)
    beat_ns = sorted(assigned.keys())
    kept: list[int] = [beat_ns[0]]
    for n in beat_ns[1:]:
        prev = kept[-1]
        src_len = assigned[n] - assigned[prev]
        dst_len = (n - prev) * period
        if dst_len <= 1e-9:
            continue
        rate = src_len / dst_len
        # Skip this correction if it'd pump harder than ~±18% — keep grid free-running
        if rate < 1.0 - 0.18 or rate > 1.0 + 0.18:
            continue
        kept.append(n)
    beat_ns = kept

    # Exact Ableton-style warp: destination stays on the mathematical grid.
    # Do NOT soft-cap into a walking timeline — that was "后面越来越远".
    src_times = [assigned[n] for n in beat_ns]
    dst_times = [anchor + n * period for n in beat_ns]

    # Tail after last strong kick: continue at constant BPM
    src_times.append(duration)
    tail_src = max(0.0, duration - src_times[-2])
    tail_beats = max(1.0, tail_src / period)
    dst_times.append(dst_times[-1] + tail_beats * period)

    # Optional mild soften only for extreme multi-bar gaps (rare); never rewrite grid phase
    soft_dst = [dst_times[0]]
    for i in range(len(src_times) - 1):
        src_len = src_times[i + 1] - src_times[i]
        ideal_len = dst_times[i + 1] - dst_times[i]
        if src_len <= 1e-6 or ideal_len <= 1e-6:
            soft_dst.append(soft_dst[-1] + max(ideal_len, period))
            continue
        rate = src_len / ideal_len
        # Hard snaps stay exact; only clamp pathological segments
        if abs(rate - 1.0) <= max(max_ratio_dev, 0.12):
            soft_dst.append(dst_times[i + 1])
        else:
            rate_c = float(np.clip(rate, 1.0 - 0.20, 1.0 + 0.20))
            soft_dst.append(soft_dst[-1] + src_len / rate_c)
    # Re-pin every destination that landed on an assigned kick index to exact grid
    # (soft_dst may have drifted only on pathological segments)
    for i, n in enumerate(beat_ns):
        soft_dst[i] = anchor + n * period
    soft_dst[-1] = soft_dst[-2] + max(1.0, (duration - src_times[-2]) / period) * period
    dst_times = soft_dst

    anchor_sample = int(round(anchor * sr))
    fade = max(1, int(sr * crossfade_ms / 1000.0))
    pieces: list[np.ndarray] = []
    used_ratios: list[float] = []

    if anchor_sample > 0:
        pieces.append((audio[:anchor_sample] if mono else audio[:anchor_sample, :]).astype(np.float32))

    for i in range(len(src_times) - 1):
        s0 = int(round(src_times[i] * sr))
        s1 = int(round(src_times[i + 1] * sr))
        if s1 <= s0:
            continue
        s0 = max(s0, 0)
        s1 = min(s1, len(analysis))
        seg = audio[s0:s1] if mono else audio[s0:s1, :]
        src_len = s1 - s0
        desired = max(1, int(round((dst_times[i + 1] - dst_times[i]) * sr)))
        used_ratios.append(src_len / float(desired))
        stretched = _stretch_to_length(seg, sr, desired)

        if pieces and fade > 1 and len(pieces) > (1 if anchor_sample > 0 else 0):
            prev = pieces[-1]
            overlap = min(fade, len(prev), len(stretched))
            if overlap > 1:
                ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
                if mono:
                    prev[-overlap:] = prev[-overlap:] * (1 - ramp) + stretched[:overlap] * ramp
                    stretched = stretched[overlap:]
                else:
                    r = ramp[:, None]
                    prev[-overlap:] = prev[-overlap:] * (1 - r) + stretched[:overlap] * r
                    stretched = stretched[overlap:]
        pieces.append(stretched.astype(np.float32))

    if mono:
        rendered = np.concatenate(pieces) if pieces else analysis
    else:
        rendered = np.concatenate(pieces, axis=0).T if pieces else audio.T

    peak = np.max(np.abs(rendered)) if rendered.size else 1.0
    if peak > 1.0:
        rendered = rendered / peak * 0.99

    ratios = np.asarray(used_ratios, dtype=np.float64)
    mean_r = float(np.mean(ratios)) if ratios.size else 1.0
    max_r = float(np.max(np.abs(ratios - 1.0)) + 1.0) if ratios.size else 1.0
    ignored = int(np.sum(strong_mask == False)) if times.size else 0  # noqa: E712

    return StabilizeResult(
        audio=rendered,
        sample_rate=sr,
        source_bpm=float(bpm),
        target_bpm=float(tgt),
        drift_pct=drift_pct,
        stretch_applied=True,
        message=(
            f"「强底鼓网格」第 1 拍底鼓 @ {anchor:.4f}s（提示约 {hint:.2f}s），"
            f"目标 BPM {tgt:.2f}（检测约 {bpm:.2f}）；强拍锚点 {len(beat_ns)} 个。"
            f"Rekordbox：Normal 分析，手动输入 BPM {tgt:.2f} 检查网格。"
        ),
        beat_count=len(beat_ns),
        mean_stretch_ratio=mean_r,
        max_stretch_ratio=max_r,
        anchor_sec=float(anchor),
    )


def _match_length_no_resample(segment: np.ndarray, target_len: int) -> np.ndarray:
    """Trim or append silence so the buffer is ``target_len`` samples.

    Resampling here would put the pitch back on the clock. A few samples of
    silence only happen when the stretcher is already off by a hair.
    """
    src_len = len(segment) if segment.ndim == 1 else segment.shape[0]
    if src_len == target_len:
        return segment
    if target_len <= 0:
        return segment[:0] if segment.ndim == 1 else segment[:0, :]
    if src_len > target_len:
        return segment[:target_len] if segment.ndim == 1 else segment[:target_len, :]
    pad_n = target_len - src_len
    if segment.ndim == 1:
        pad = np.zeros(pad_n, dtype=np.float32)
        return np.concatenate([segment.astype(np.float32), pad])
    pad = np.zeros((pad_n, segment.shape[1]), dtype=np.float32)
    return np.concatenate([segment.astype(np.float32), pad], axis=0)


def _drain_rubberband(lib, state, n_ch: int) -> np.ndarray | None:
    chunks: list[np.ndarray] = []
    ptr = ctypes.POINTER(ctypes.c_float)
    for _ in range(100000):
        avail = int(lib.rubberband_available(state))
        if avail <= 0:
            break
        out = np.zeros((n_ch, avail), dtype=np.float32)
        out_ptrs = (ptr * n_ch)(
            *(out[c].ctypes.data_as(ptr) for c in range(n_ch))
        )
        got = int(lib.rubberband_retrieve(state, out_ptrs, avail))
        if got <= 0:
            break
        chunks.append(out[:, :got].copy())
    if not chunks:
        return None
    return np.concatenate(chunks, axis=1)


def _time_stretch_pitch_locked(segment: np.ndarray, sr: int, target_len: int) -> np.ndarray:
    """Time-stretch to ``target_len`` with pitch scale held at 1.

    Constant-ratio Rubber Band R3. Not a key-frame map (R3 drops the
    duration) and not R2 (a pure tone comes back sharp). Not a linear
    resample: that is the v12 pitch drift.

    One ``process`` call longer than the library limit (524288 samples,
    11.89 s at 44.1 kHz) is not rejected. R3 reads only that prefix, marks
    the call final, and the rest of the span never arrives. Padding the
    short buffer out to the target then makes the tail silence. A merged
    body that starts on the first kick keeps about twelve seconds of the
    groove and drops the rest, so the public first-drum detector can lock
    onto the last loud hit in that prefix (~21 s) while the surviving hits
    are still on the grid.
    """
    src_len = len(segment) if segment.ndim == 1 else segment.shape[0]
    if src_len <= 0 or target_len <= 0:
        return _match_length_no_resample(segment, max(target_len, 0))
    if src_len == target_len:
        return np.array(segment, dtype=np.float32, copy=True)
    ratio = float(target_len) / float(src_len)
    lib = _rb_lib()
    stretched: np.ndarray | None = None
    if lib is not None and src_len >= 8 and 0.25 <= ratio <= 4.0:
        ch_major, mono = _channel_major(segment)
        n_ch, n = ch_major.shape
        if 1 <= n_ch <= 8:
            opt = _RB_THREADING_NEVER | _RB_CHANNELS_TOGETHER | _RB_ENGINE_FINER
            state = lib.rubberband_new(int(sr), int(n_ch), ctypes.c_int(opt).value, ratio, 1.0)
            if state and int(lib.rubberband_get_engine_version(state)) == 3:
                try:
                    lib.rubberband_set_time_ratio(state, ratio)
                    lib.rubberband_set_pitch_scale(state, 1.0)
                    limit = 524288
                    if hasattr(lib, "rubberband_get_process_size_limit"):
                        got = int(lib.rubberband_get_process_size_limit(state))
                        if got > 0:
                            limit = got
                    lib.rubberband_set_max_process_size(state, int(min(n, limit)))
                    lib.rubberband_set_expected_input_duration(state, int(n))
                    ptr = ctypes.POINTER(ctypes.c_float)
                    full_ptrs = (ptr * n_ch)(
                        *(ch_major[c].ctypes.data_as(ptr) for c in range(n_ch))
                    )
                    # study only counts samples. It does not read the buffer.
                    lib.rubberband_study(state, full_ptrs, int(n), 1)
                    lib.rubberband_calculate_stretch(state)
                    pieces: list[np.ndarray] = []
                    offset = 0
                    while offset < n:
                        take = min(limit, n - offset)
                        final = offset + take >= n
                        views = [
                            np.ascontiguousarray(ch_major[c, offset : offset + take])
                            for c in range(n_ch)
                        ]
                        in_ptrs = (ptr * n_ch)(
                            *(view.ctypes.data_as(ptr) for view in views)
                        )
                        lib.rubberband_process(
                            state, in_ptrs, int(take), 1 if final else 0
                        )
                        piece = _drain_rubberband(lib, state, n_ch)
                        if piece is not None and piece.size:
                            pieces.append(piece)
                        offset += take
                    merged = np.concatenate(pieces, axis=1) if pieces else None
                    if merged is not None and merged.size:
                        stretched = _from_channel_major(merged, mono)
                finally:
                    lib.rubberband_delete(state)
            elif state:
                lib.rubberband_delete(state)
    if stretched is None or stretched.size == 0:
        rate = src_len / float(target_len)
        stretched = _librosa_time_stretch(np.asarray(segment, dtype=np.float32), rate)
    return _match_length_no_resample(np.asarray(stretched, dtype=np.float32), target_len)


def _merge_similar_spans(
    spans: list[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Join adjacent spans whose stretch ratios agree within 0.2%.

    One Rubber Band call then covers a steady section. A beat that really
    departs stays its own call, so it still lands on the grid.
    """
    if not spans:
        return []
    merged: list[tuple[int, int, int]] = []
    cs0, cs1, cd = spans[0]
    for s0, s1, dlen in spans[1:]:
        src_n = max(1, cs1 - cs0)
        ratio = cd / float(src_n)
        piece = dlen / float(max(1, s1 - s0))
        together = (cd + dlen) / float(max(1, s1 - cs0))
        if (
            s0 == cs1
            and abs(ratio - together) <= COPY_RATE_EPS
            and abs(piece - together) <= COPY_RATE_EPS
        ):
            cs1, cd = s1, cd + dlen
            continue
        merged.append((cs0, cs1, cd))
        cs0, cs1, cd = s0, s1, dlen
    merged.append((cs0, cs1, cd))
    return merged


def _n_samples(audio: np.ndarray) -> int:
    return int(len(audio) if audio.ndim == 1 else audio.shape[0])


def _concat_audio(parts: list[np.ndarray]) -> np.ndarray:
    parts = [p for p in parts if _n_samples(p) > 0]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    if parts[0].ndim == 1:
        return np.concatenate(parts)
    return np.concatenate(parts, axis=0)


def _set_tail(buf: np.ndarray, mix: np.ndarray) -> None:
    n = _n_samples(mix)
    if buf.ndim == 1:
        buf[-n:] = mix
    else:
        buf[-n:, :] = mix


def _xfade_eq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = min(_n_samples(a), _n_samples(b))
    a = _take(a, 0, n)
    b = _take(b, 0, n)
    w_out, w_in = _equal_power_weights(n)
    if a.ndim == 1:
        return (a * w_out + b * w_in).astype(np.float32)
    return (a * w_out[:, None] + b * w_in[:, None]).astype(np.float32)


def _delete_preserve_ends(chunk: np.ndarray, n_del: int, fade: int) -> np.ndarray:
    """Drop ``n_del`` samples from the middle. Both ends stay put."""
    n = _n_samples(chunk)
    fade = int(min(fade, max(0, (n - n_del) // 4), n // 8))
    if n_del <= 0:
        return np.array(chunk, dtype=np.float32, copy=True)
    if fade < 4 or n_del + fade >= n - 2:
        cut = max(0, (n - n_del) // 2)
        return _concat_audio([_take(chunk, 0, cut), _take(chunk, cut + n_del, n - cut - n_del)])
    cut = max(0, (n - n_del - fade) // 2)
    if cut + n_del + fade > n:
        cut = max(0, n - n_del - fade)
    mix = _xfade_eq(_take(chunk, cut, fade), _take(chunk, cut + n_del, fade))
    return _concat_audio(
        [
            _take(chunk, 0, cut),
            mix,
            _take(chunk, cut + n_del + fade, n - (cut + n_del + fade)),
        ]
    )


def _insert_hold_middle(chunk: np.ndarray, n_add: int) -> np.ndarray:
    """Repeat one middle sample. Used only when a loop cannot land the length."""
    n = _n_samples(chunk)
    if n_add <= 0:
        return np.array(chunk, dtype=np.float32, copy=True)
    cut = max(1, n // 2)
    mid = _take(chunk, cut - 1, 1)
    pad = np.repeat(mid, n_add, axis=0).astype(np.float32)
    return _concat_audio([_take(chunk, 0, cut), pad, _take(chunk, cut, n - cut)])


def _insert_preserve_ends(chunk: np.ndarray, n_add: int, fade: int) -> np.ndarray:
    """Repeat a short middle piece so the buffer grows by ``n_add``. Ends stay put."""
    n = _n_samples(chunk)
    if n_add <= 0:
        return np.array(chunk, dtype=np.float32, copy=True)
    fade = int(min(fade, n // 8))
    cut = n // 2
    loop = int(min(n // 3, max(fade * 2, min(n_add + fade, cut))))
    loop = max(loop, fade + 4)
    if fade < 4 or loop >= cut or cut + fade > n:
        # Not enough room to hide a loop. Hold the middle sample.
        return _insert_hold_middle(chunk, n_add)
    seg = np.array(_take(chunk, cut - loop, loop), dtype=np.float32, copy=True)
    buf = np.array(_take(chunk, 0, cut), dtype=np.float32, copy=True)
    remain = int(n_add + fade)
    guard = 0
    while remain > 0 and guard < 64:
        guard += 1
        span = min(fade, _n_samples(buf) // 4, loop // 3)
        if span < 4:
            break
        _set_tail(buf, _xfade_eq(_take(buf, _n_samples(buf) - span, span), _take(seg, 0, span)))
        add = min(remain, loop - span)
        buf = _concat_audio([buf, np.array(_take(seg, span, add), dtype=np.float32, copy=True)])
        remain -= add
    if remain > 0:
        extra = np.repeat(_take(buf, _n_samples(buf) - 1, 1), remain, axis=0)
        buf = _concat_audio([buf, extra.astype(np.float32)])
    right = np.array(_take(chunk, cut, n - cut), dtype=np.float32, copy=True)
    span = min(fade, _n_samples(buf) // 4, _n_samples(right) // 3)
    if span >= 4:
        _set_tail(buf, _xfade_eq(_take(buf, _n_samples(buf) - span, span), _take(right, 0, span)))
        buf = _concat_audio([buf, _take(right, span, _n_samples(right) - span)])
    else:
        buf = _concat_audio([buf, right])
    got = _n_samples(buf)
    want = n + n_add
    if got == want:
        return buf.astype(np.float32)
    if got > want:
        return _delete_preserve_ends(buf, got - want, min(fade, max(4, got // 8)))
    # A shortfall is filled in the middle so the original last sample stays.
    return _insert_hold_middle(buf, want - got)


def _retim_preserve_ends(chunk: np.ndarray, target: int, fade: int) -> np.ndarray:
    """Change a buffer's length without resampling. The first and last samples stay."""
    n = _n_samples(chunk)
    target = int(target)
    if n == target:
        return np.array(chunk, dtype=np.float32, copy=True)
    if target < n:
        return _delete_preserve_ends(chunk, n - target, fade).astype(np.float32)
    return _insert_preserve_ends(chunk, target - n, fade).astype(np.float32)


def _mono_view(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return np.asarray(audio, dtype=np.float64)
    return np.mean(audio, axis=1, dtype=np.float64)


def _aligned_shift(mono: np.ndarray, left: int, right: int, fade: int, search: int) -> int:
    """Slide a cut earlier until the two fade windows are in phase."""
    search = int(min(max(search, 0), left))
    if search <= 0 or fade < 8 or right + fade > len(mono):
        return 0
    best = 0
    best_c = -1e300
    for shift in range(0, search + 1, 2):
        a = mono[left - shift : left - shift + fade]
        b = mono[right - shift : right - shift + fade]
        if a.size < fade or b.size < fade:
            break
        a = a - a.mean()
        b = b - b.mean()
        corr = float(np.dot(a, b))
        if corr > best_c:
            best_c = corr
            best = shift
    return best


def _delete_tail(body: np.ndarray, n_del: int, fade: int) -> np.ndarray:
    """Drop ``n_del`` samples just before the end. The start and the last sample stay."""
    n = _n_samples(body)
    if n_del <= 0:
        return np.array(body, dtype=np.float32, copy=True)
    keep = int(min(max(8, fade // 2), n // 8))
    fade = int(min(fade, max(0, (n - n_del - keep) // 2)))
    if fade < 4 or n_del + fade + keep >= n:
        return _delete_preserve_ends(body, n_del, max(fade, 8))
    right_start = n - keep - fade
    left_start = right_start - n_del
    if left_start < 0:
        return _delete_preserve_ends(body, n_del, fade)
    shift = _aligned_shift(_mono_view(body), left_start, right_start, fade, min(left_start, fade))
    left_start -= shift
    right_start -= shift
    mix = _xfade_eq(_take(body, left_start, fade), _take(body, right_start, fade))
    return _concat_audio([_take(body, 0, left_start), mix, _take(body, right_start + fade, n - (right_start + fade))])


def _insert_tail(body: np.ndarray, n_add: int, fade: int) -> np.ndarray:
    """Repeat the late part of ``body`` so it grows by ``n_add``. Ends stay put."""
    n = _n_samples(body)
    if n_add <= 0:
        return np.array(body, dtype=np.float32, copy=True)
    keep = int(min(max(8, fade // 2), n // 8))
    fade = int(min(fade, max(0, (n - keep) // 6)))
    if fade < 4 or n <= keep + fade * 2:
        return _insert_preserve_ends(body, n_add, max(fade, 8))
    seg_end = n - keep
    loop = int(min(seg_end // 2, max(fade * 2, min(n_add + fade, seg_end // 3))))
    loop = max(loop, fade + 4)
    if loop >= seg_end:
        return _insert_preserve_ends(body, n_add, fade)
    mono = _mono_view(body)
    search = min(fade, max(0, seg_end - loop - fade))
    best_loop = loop
    best_c = -1e300
    for extra in range(0, search + 1, 2):
        cand = loop + extra
        a = mono[seg_end - cand : seg_end - cand + fade]
        b = mono[seg_end - fade : seg_end]
        if a.size < fade or b.size < fade:
            break
        a = a - a.mean()
        b = b - b.mean()
        corr = float(np.dot(a, b))
        if corr > best_c:
            best_c = corr
            best_loop = cand
    loop = best_loop
    seg = np.array(_take(body, seg_end - loop, loop), dtype=np.float32, copy=True)
    buf = np.array(_take(body, 0, seg_end), dtype=np.float32, copy=True)
    remain = int(n_add + fade)
    guard = 0
    while remain > 0 and guard < 64:
        guard += 1
        span = min(fade, _n_samples(buf) // 4, loop // 3)
        if span < 4:
            break
        _set_tail(buf, _xfade_eq(_take(buf, _n_samples(buf) - span, span), _take(seg, 0, span)))
        add = min(remain, loop - span)
        buf = _concat_audio([buf, np.array(_take(seg, span, add), dtype=np.float32, copy=True)])
        remain -= add
    if remain > 0:
        extra = np.repeat(_take(buf, _n_samples(buf) - 1, 1), remain, axis=0)
        buf = _concat_audio([buf, extra.astype(np.float32)])
    right = np.array(_take(body, seg_end, keep), dtype=np.float32, copy=True)
    span = min(fade, _n_samples(buf) // 4, _n_samples(right) // 2)
    if span >= 4:
        _set_tail(buf, _xfade_eq(_take(buf, _n_samples(buf) - span, span), _take(right, 0, span)))
        buf = _concat_audio([buf, _take(right, span, _n_samples(right) - span)])
    else:
        buf = _concat_audio([buf, right])
    got = _n_samples(buf)
    want = n + n_add
    if got == want:
        return buf.astype(np.float32)
    if got > want:
        return _delete_preserve_ends(buf, got - want, min(fade, max(4, got // 8)))
    return _insert_hold_middle(buf, want - got)


def _retim_tail(chunk: np.ndarray, target: int, fade: int) -> np.ndarray:
    """Lengthen or shorten near the end. The start of the buffer is not moved.

    The last few samples stay, so the following attack can be the original
    waveform. The crossfade sits in the decay just before that.
    """
    n = _n_samples(chunk)
    target = int(target)
    if n == target:
        return np.array(chunk, dtype=np.float32, copy=True)
    edge = int(min(max(8, fade // 2), n // 6, max(8, target // 6)))
    if n <= edge + 16 or target <= edge + 16:
        return _retim_preserve_ends(chunk, target, fade)
    body = _take(chunk, 0, n - edge)
    if target < n:
        fitted = _delete_tail(body, n - target, fade)
    else:
        fitted = _insert_tail(body, target - n, fade)
    out = _concat_audio([fitted, _take(chunk, n - edge, edge)])
    if _n_samples(out) != target:
        out = _retim_preserve_ends(out, target, fade)
    return out.astype(np.float32)


def _render_relocated_beats(
    audio: np.ndarray,
    mono: bool,
    sr: int,
    src_times: np.ndarray,
    dest_times: np.ndarray,
    head_sec: float = 0.080,
    tail_sec: float = 0.020,
    fade_sec: float = 0.020,
) -> np.ndarray:
    """Put each measured beat on the grid by moving the waveform, not stretching it.

    The samples around every grid line are copied unchanged, so the attack is
    the original recording and the join on the line is the original join.
    Time that has to be added or removed is taken from the middle of the beat
    and crossfaded there.
    """
    _ = mono
    src = np.asarray(src_times, dtype=np.float64)
    dst = np.asarray(dest_times, dtype=np.float64)
    n = _n_samples(audio)
    if n < 2 or src.size < 2 or dst.size != src.size:
        return np.array(audio, dtype=np.float32, copy=True)
    src_i = np.clip(np.round(src * sr).astype(np.int64), 0, n - 1)
    dst_i = np.round(dst * sr).astype(np.int64)
    for i in range(1, src_i.size):
        if src_i[i] <= src_i[i - 1]:
            src_i[i] = min(n - 1, src_i[i - 1] + 1)
        if dst_i[i] <= dst_i[i - 1]:
            dst_i[i] = dst_i[i - 1] + 1
    # Intro and the tail after the last marker are part of the same move.
    if src_i[0] > 0 or dst_i[0] > 0:
        src_i = np.concatenate([np.array([0], dtype=np.int64), src_i])
        dst_i = np.concatenate([np.array([0], dtype=np.int64), dst_i])
    # End marker is exclusive so the final sample is copied with the last beat.
    tail = n - int(src_i[-1])
    if tail > 0:
        src_i = np.concatenate([src_i, np.array([n], dtype=np.int64)])
        dst_i = np.concatenate([dst_i, np.array([int(dst_i[-1]) + tail], dtype=np.int64)])
    out_len = int(dst_i[-1])
    if audio.ndim == 1:
        out = np.zeros(out_len, dtype=np.float32)
    else:
        out = np.zeros((out_len, audio.shape[1]), dtype=np.float32)
    fade = max(8, int(fade_sec * sr))
    head_nom = max(fade, int(head_sec * sr))
    tail_nom = max(fade // 2, int(tail_sec * sr))
    for i in range(src_i.size - 1):
        s0 = int(src_i[i])
        s1 = int(src_i[i + 1])
        d0 = int(dst_i[i])
        d1 = int(dst_i[i + 1])
        src_len = s1 - s0
        slot = d1 - d0
        if src_len < 4 or slot < 4 or d0 < 0 or d1 > out_len:
            continue
        move = abs(slot - src_len)
        beat_fade = int(min(max(fade, move), int(0.045 * sr)))
        head = min(head_nom, src_len // 5, slot // 5)
        tail = min(tail_nom, src_len // 5, slot // 5)
        if head + tail >= src_len - 4 or head + tail >= slot - 4:
            copied = _retim_tail(_take(audio, s0, src_len), slot, beat_fade)
            if _n_samples(copied) != slot:
                raise RuntimeError(f"relocated beat length {_n_samples(copied)} != {slot}")
            if copied.ndim == 1:
                out[d0:d1] = copied
            else:
                out[d0:d1, :] = copied
            continue
        if audio.ndim == 1:
            out[d0 : d0 + head] = audio[s0 : s0 + head]
            out[d1 - tail : d1] = audio[s1 - tail : s1]
        else:
            out[d0 : d0 + head, :] = audio[s0 : s0 + head]
            out[d1 - tail : d1, :] = audio[s1 - tail : s1]
        mid_len = slot - head - tail
        mid = _retim_tail(
            _take(audio, s0 + head, src_len - head - tail),
            mid_len,
            beat_fade,
        )
        if _n_samples(mid) != mid_len:
            raise RuntimeError(f"relocated beat length { _n_samples(mid) } != { mid_len }")
        if audio.ndim == 1:
            out[d0 + head : d1 - tail] = mid
        else:
            out[d0 + head : d1 - tail, :] = mid
    return out


def _stretch_planned_span(job: tuple[np.ndarray, int, int]) -> np.ndarray:
    """One planned span. Own buffer, own Rubber Band state."""
    seg, sr, dlen = job
    return _time_stretch_pitch_locked(seg, sr, dlen)


def _stretch_padded_span(
    job: tuple[np.ndarray, int, int, int, int, int],
) -> np.ndarray:
    """Stretch one slot. ``left_out`` and the tail sit outside the grid slot.

    Rubber Band fades the block it was given. That fade used to land on the
    grid line, which is the click. The samples that belong to the slot start
    at ``left_out`` and run for ``dlen``. The tail after that is only there
    so the next slot can line its phase up.
    """
    seg, sr, target, left_out, dlen, pad = job
    full = _time_stretch_pitch_locked(seg, int(sr), int(target))
    core = _take(full, int(left_out), int(dlen) + int(pad))
    return _match_length_no_resample(np.asarray(core, dtype=np.float32), int(dlen) + int(pad))


# A beat at 84 BPM is about 710 ms. One cycle of a male voice is about
# 5–8 ms, so a 6 ms fade cannot cover a mismatched phase and the equal-power
# sum cancels into a click. 12 ms is about two cycles. The search is one
# cycle, long enough to line the two sides up. The slot length stays exact.
_JOIN_FADE_SEC = 0.012
_JOIN_SEARCH_SEC = 0.008


def _join_grid_slots(cores: list[np.ndarray], dlens: list[int], sr: int) -> np.ndarray:
    """Join slots with an equal-power crossfade. Each slot stays ``dlen`` long.

    A fresh Rubber Band call does not continue the previous phase. The fade
    uses the overlap past the cut, then the next slot continues at the first
    sample after that fade. Going back into the middle of the fade is a
    second click on the beat.
    """
    fade = int(_JOIN_FADE_SEC * sr)
    search = int(_JOIN_SEARCH_SEC * sr)
    if fade % 2:
        fade -= 1
    pieces: list[np.ndarray] = []
    for core, dlen in zip(cores, dlens):
        dlen = int(dlen)
        n_core = len(core) if core.ndim == 1 else int(core.shape[0])
        if not pieces:
            pieces.append(_match_length_no_resample(_take(core, 0, dlen), dlen))
            continue
        prev = pieces[-1]
        n_prev = len(prev) if prev.ndim == 1 else int(prev.shape[0])
        avail = max(0, n_core - dlen)
        fade_i = min(fade, dlen // 4, n_prev // 4, n_core // 4)
        if fade_i % 2:
            fade_i -= 1
        if fade_i < 8:
            pieces.append(_match_length_no_resample(_take(core, 0, dlen), dlen))
            continue
        search_i = min(search, avail)
        offset = _best_overlap_offset(prev, core, fade_i, search_i) if search_i else 0
        offset = int(min(max(0, offset), avail))
        right = _take(core, offset, fade_i)
        if (len(right) if right.ndim == 1 else int(right.shape[0])) < fade_i:
            pieces.append(_match_length_no_resample(_take(core, 0, dlen), dlen))
            continue
        left = _take(prev, n_prev - fade_i, fade_i)
        w_out, w_in = _equal_power_weights(fade_i)
        if left.ndim == 1:
            mix = left * w_out + right * w_in
            prev[-fade_i // 2 :] = mix[: fade_i // 2]
        else:
            mix = left * w_out[:, None] + right * w_in[:, None]
            prev[-fade_i // 2 :, :] = mix[: fade_i // 2, :]
        half = fade_i // 2
        # mix ends on core[offset + fade - 1]. The next sample is the one
        # after the fade, not a sample from the middle of it.
        rest = _take(core, offset + fade_i, dlen - half)
        if rest.ndim == 1:
            piece = np.concatenate([mix[half:], rest])
        else:
            piece = np.concatenate([mix[half:], rest], axis=0)
        pieces.append(_match_length_no_resample(np.asarray(piece, dtype=np.float32), dlen))
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    if pieces[0].ndim == 1:
        return np.concatenate(pieces)
    return np.concatenate(pieces, axis=0)


def _render_monotonic_take(
    audio: np.ndarray,
    mono: bool,
    sr: int,
    src_times: np.ndarray,
    dest_times: np.ndarray,
) -> np.ndarray:
    """Place the planned beats on the grid without changing pitch.

    The map is still one continuous plan: head and tail stay at rate 1, and
    a half-beat pair is never a 2× slot. Each span is a constant-ratio
    Rubber Band R3 stretch (pitch scale 1), or a straight copy when the
    length already matches. Linear interpolation is not used: reading the
    file faster or slower is what dragged the pitch in v12.

    Spans overlap the grid line by a few milliseconds and crossfade there.
    The slot length stays the planned hop, so the grid does not move.
    """
    src = np.asarray(src_times, dtype=np.float64)
    dst = np.asarray(dest_times, dtype=np.float64)
    n = len(audio) if mono else int(audio.shape[0])
    if n < 2 or src.size < 2 or dst.size != src.size:
        return np.array(audio, dtype=np.float32, copy=True)

    pairs: list[tuple[float, float]] = []

    def add(d: float, s: float) -> None:
        s = float(np.clip(s, 0.0, (n - 1) / float(sr)))
        d = float(d)
        if d < -1e-3:
            return
        if pairs and d <= pairs[-1][0] + 1e-4:
            return
        if pairs and s < pairs[-1][1]:
            s = pairs[-1][1]
        pairs.append((d, s))

    d0 = float(dst[0])
    s0 = float(src[0])
    # Rate 1 up to the first beat. Source s0 is heard at dest d0.
    if d0 <= 1e-4:
        add(0.0, s0)
    elif s0 >= d0:
        add(0.0, s0 - d0)
        add(d0, s0)
    else:
        add(d0 - s0, 0.0)
        add(d0, s0)
    for d, s in zip(dst[1:], src[1:]):
        add(float(d), float(s))
    src_end = (n - 1) / float(sr)
    if pairs and src_end > pairs[-1][1] + 1e-4:
        add(pairs[-1][0] + (src_end - pairs[-1][1]), src_end)
    if len(pairs) < 2:
        return np.array(audio, dtype=np.float32, copy=True)

    dest_k = np.asarray([p[0] for p in pairs], dtype=np.float64)
    src_k = np.asarray([p[1] for p in pairs], dtype=np.float64)
    lead = float(dest_k[0]) if dest_k[0] > 1e-6 else 0.0
    lead_n = int(round(lead * sr))
    src_i = np.clip(np.round(src_k * sr).astype(np.int64), 0, n - 1)
    for i in range(1, src_i.size):
        if src_i[i] <= src_i[i - 1]:
            src_i[i] = min(n - 1, src_i[i - 1] + 1)
    dest_i = np.round((dest_k - dest_k[0]) * sr).astype(np.int64)
    for i in range(1, dest_i.size):
        if dest_i[i] <= dest_i[i - 1]:
            dest_i[i] = dest_i[i - 1] + 1
    spans = [
        (int(src_i[i]), int(src_i[i + 1]), int(dest_i[i + 1] - dest_i[i]))
        for i in range(src_i.size - 1)
        if src_i[i + 1] > src_i[i] and dest_i[i + 1] > dest_i[i]
    ]
    spans = _merge_similar_spans(spans)
    if not spans:
        return np.array(audio, dtype=np.float32, copy=True)
    # Overlap past each cut so the stretcher's own fade is not the grid line.
    fade = int(_JOIN_FADE_SEC * sr)
    search = int(_JOIN_SEARCH_SEC * sr)
    pad = fade + search
    n_audio = len(audio) if mono else int(audio.shape[0])
    jobs: list[tuple[np.ndarray, int, int, int, int, int]] = []
    dlens: list[int] = []
    for s0, s1, dlen in spans:
        src_n = max(1, int(s1) - int(s0))
        ratio = int(dlen) / float(src_n)
        extra = int(round(pad / ratio)) if ratio > 1e-8 else 0
        left = min(extra, max(0, int(s0)))
        right = min(extra, max(0, n_audio - int(s1)))
        if mono:
            seg = np.array(audio[int(s0) - left : int(s1) + right], dtype=np.float32, copy=True)
        else:
            seg = np.array(audio[int(s0) - left : int(s1) + right, :], dtype=np.float32, copy=True)
        left_out = int(round(left * ratio))
        right_out = int(round(right * ratio))
        target = int(dlen) + left_out + right_out
        jobs.append((seg, int(sr), int(target), int(left_out), int(dlen), int(pad)))
        dlens.append(int(dlen))
    # Init the library once. The first concurrent call must not race argtypes.
    _rb_lib()
    if len(jobs) >= 8:
        workers = max(1, min(STRETCH_WORKERS, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            cores = list(pool.map(_stretch_padded_span, jobs, chunksize=1))
    else:
        cores = [_stretch_padded_span(job) for job in jobs]
    body = _join_grid_slots(cores, dlens, sr)
    if lead_n <= 0:
        return body
    if mono:
        pad = np.zeros(lead_n, dtype=np.float32)
        return np.concatenate([pad, body])
    pad = np.zeros((lead_n, audio.shape[1]), dtype=np.float32)
    return np.concatenate([pad, body], axis=0)


def stabilize_by_beatlock(
    y: np.ndarray,
    sr: int,
    target_bpm: float | None = None,
    anchor_sec: float = 14.76,
    crossfade_ms: float = 4.0,
) -> StabilizeResult:
    """
    BeatLock v10 — HP window acceptance:

      1) first_drum = grid start; analyze BPM from 测算拍子
      2) Source markers = measured beats from first_drum (through track;
         breakdown after 3:02 free-runs on last tempo, not scored)
      3) Dest = rigid t_n = first_drum + n·60/BPM  (every grid line ↔ 测算拍)
      4) Send gate: scripts/check_ingrid.py window [first_drum, 3:02]
         测算拍子 in-grid ≥90% + pump P95 ≤10%
    """
    from .analyze import (
        ALLOWED_ANCHOR_KINDS,
        BANNED_ANCHOR_SOURCES,
        EVAL_END_SEC,
        EVAL_METRIC_VERSION,
        EVAL_PUMP_GATE,
        analyze_track,
        beat_markers_for_lock,
        plan_beat_sources,
        planning_anchor,
        sparsify_to_full_beat,
        bpm_lock_cell,
        local_stretch_hurts,
        lock_matches_full_track,
        measured_beats,
        prelock_decision,
        residual_report,
    )

    audio, mono = _prepare_channels(y)
    analysis = audio[:, 0] if not mono else audio
    info = analyze_track(analysis, sr, anchor_hint_sec=anchor_sec)

    measured = float(info.measured_bpm)
    if measured <= 0:
        tgt = float(target_bpm) if target_bpm and target_bpm > 0 else 0.0
        bpm_note = "测不出 BPM"
    elif target_bpm and target_bpm > 0 and abs(float(target_bpm) - measured) <= 0.15:
        tgt = float(target_bpm)
        bpm_note = f"目标 {tgt:.2f}=实测"
    else:
        tgt = float(round(measured * 20) / 20)  # 0.05 grid
        if target_bpm and target_bpm > 0:
            bpm_note = (
                f"忽略目标 {float(target_bpm):.2f}（≠实测 {measured:.2f}）；选定 {tgt:.2f}"
            )
        else:
            bpm_note = f"选定实测 {tgt:.2f}"

    first = float(info.first_kick_sec or info.anchor_sec)
    anchor = float(first)  # grid origin = first drum
    kind = info.anchor_kind if info.anchor_kind in ALLOWED_ANCHOR_KINDS else "kick"
    duration = len(analysis) / float(sr)
    # Gate on the BPM we would actually lock, not on a pre-rounding neighbor.
    pre_marks = info.measured_beats
    if tgt > 0 and pre_marks.size >= 4:
        resid = residual_report(
            pre_marks, anchor, tgt, t_start=first, t_end=min(EVAL_END_SEC, duration)
        )
    else:
        resid = info.residual
    pre_on = float(resid.onbeat_pct) if resid is not None else 0.0
    pre_slope = float(resid.residual_slope_ms_per_min) if resid is not None else 9e3
    gate_ok, gate_reason = prelock_decision(pre_on, pre_slope)
    full_bpm = float(getattr(info, "full_track_bpm", 0.0) or 0.0)
    if gate_ok and tgt > 0 and full_bpm > 0 and not lock_matches_full_track(tgt, full_bpm):
        gate_ok = False
        gate_reason = (
            f"全曲恒定拍 {full_bpm:.2f} 与锁 {bpm_lock_cell(tgt):.2f} 不在同一 0.05 格"
        )
    original = analysis if mono else audio.T
    if not gate_ok or tgt <= 0:
        return StabilizeResult(
            audio=original,
            sample_rate=sr,
            source_bpm=measured,
            target_bpm=tgt if tgt > 0 else measured,
            drift_pct=0.0,
            stretch_applied=False,
            message=(
                f"拒绝拉伸，不送检。{gate_reason}。"
                f"选定 BPM {tgt if tgt > 0 else measured:.2f}（{bpm_note}），"
                f"全曲恒定拍 {full_bpm:.2f}。"
                f"源曲未橡胶筋。成品入格不能当作放行条件。"
            ),
            beat_count=int(pre_marks.size),
            mean_stretch_ratio=1.0,
            max_stretch_ratio=1.0,
            anchor_sec=anchor,
            anchor_kind=kind,
            ready_for_check=False,
            pre_lock_onbeat=pre_on,
            pre_lock_slope=pre_slope,
        )

    period_t = 60.0 / tgt

    # Raw tracker hits, not the kick-snapped copy. A constant half-beat
    # phase has to be planned as a shift, or one doubled slot trips the
    # 25% gate and the file is returned unchanged. Hits that fall inside
    # one beat are removed first: stretching a ~360 ms kick pair out to a
    # full beat is the 15.9 s freeze, and it must not buy an in-grid number.
    beats = measured_beats(analysis, sr, start_bpm=tgt, align=False)
    beats = sparsify_to_full_beat(beats, period_t, anchor)
    proposed = planning_anchor(anchor, beats, period_t)
    if abs(proposed - anchor) >= 0.30 * period_t:
        resid2 = residual_report(
            pre_marks,
            proposed,
            tgt,
            t_start=min(first, proposed),
            t_end=min(EVAL_END_SEC, duration),
        )
        ok2, _reason2 = prelock_decision(
            float(resid2.onbeat_pct), float(resid2.residual_slope_ms_per_min)
        )
        if ok2:
            anchor = float(proposed)
            first = float(proposed)
            pre_on = float(resid2.onbeat_pct)
            pre_slope = float(resid2.residual_slope_ms_per_min)
    src_times_arr = plan_beat_sources(beats, anchor, period_t, duration)
    src_times_arr = sparsify_to_full_beat(src_times_arr, period_t, anchor)
    if src_times_arr.size < 4:
        src_times_arr = beat_markers_for_lock(beats, first, duration)
    if src_times_arr.size < 4:
        return StabilizeResult(
            audio=original,
            sample_rate=sr,
            source_bpm=measured,
            target_bpm=tgt,
            drift_pct=0.0,
            stretch_applied=False,
            message=f"测算拍子不足，拒绝拉伸。{info.notes}",
            beat_count=0,
            mean_stretch_ratio=1.0,
            max_stretch_ratio=1.0,
            anchor_sec=anchor,
            anchor_kind=kind,
            ready_for_check=False,
            pre_lock_onbeat=pre_on,
            pre_lock_slope=pre_slope,
        )

    n_beats = int(src_times_arr.size) - 1
    # The source beat nearest the detected onset lands on that onset.
    # Every other line is one locked period away, so a constant phase
    # does not shrink the first slot.
    nearest = int(np.argmin(np.abs(src_times_arr - anchor)))
    grid0 = float(anchor) - nearest * period_t
    dest_tgt = grid0 + np.arange(src_times_arr.size, dtype=np.float64) * period_t

    used_ratios: list[float] = []
    for n in range(n_beats):
        src_hop = float(src_times_arr[n + 1] - src_times_arr[n])
        dest_hop = float(dest_tgt[n + 1] - dest_tgt[n])
        # A half-beat gap mapped onto a full beat is a 2× expansion.
        # Refuse it here even if a later sample rounding would hide it.
        if dest_hop <= 1e-6 or src_hop < 0.72 * period_t:
            used_ratios.append(0.5)
            continue
        used_ratios.append(src_hop / dest_hop)

    hurts, worst_pct = local_stretch_hurts(np.asarray(used_ratios, dtype=np.float64))
    if hurts:
        return StabilizeResult(
            audio=original,
            sample_rate=sr,
            source_bpm=measured,
            target_bpm=tgt,
            drift_pct=float(worst_pct),
            stretch_applied=False,
            message=(
                f"拒绝拉伸，不送检。局部一拍偏离 {worst_pct:.1f}%，"
                f"拉完会比不拉伸更卡、更赶。选定 BPM {tgt:.2f}（{bpm_note}），"
                f"源曲未橡胶筋。听感优先于泵和入格数字。"
            ),
            beat_count=int(src_times_arr.size),
            mean_stretch_ratio=1.0,
            max_stretch_ratio=1.0 + worst_pct / 100.0,
            anchor_sec=anchor,
            anchor_kind=kind,
            ready_for_check=False,
            pre_lock_onbeat=pre_on,
            pre_lock_slope=pre_slope,
        )

    # Continuous plan, pitch-locked render. Half-beat pairs are already
    # gone, so this is not the 2× grain that froze 15.9 s. Each span is
    # Rubber Band R3 at pitch scale 1, not a resampling read.
    body = _render_monotonic_take(audio, mono, sr, src_times_arr, dest_tgt)
    body, _filled = repair_splice_ticks(body, sr)
    peak = np.max(np.abs(body)) if body.size else 1.0
    if peak > 1.0:
        body = body / peak * 0.99
    rendered = body if mono else body.T

    ratios = np.asarray(used_ratios, dtype=np.float64)
    # Pump scored on eval window only (first_drum → 3:02)
    mid = 0.5 * (src_times_arr[:-1] + src_times_arr[1:])
    in_win = (mid >= first) & (mid <= EVAL_END_SEC)
    win_ratios = ratios[in_win] if in_win.any() else ratios
    mean_r = float(np.mean(win_ratios)) if win_ratios.size else 1.0
    max_r = float(np.max(np.abs(win_ratios - 1.0)) + 1.0) if win_ratios.size else 1.0
    pump_p95 = (
        float(np.percentile(np.abs(win_ratios - 1.0) * 100.0, 95)) if win_ratios.size else 0.0
    )
    banned = ", ".join(BANNED_ANCHOR_SOURCES)
    phase_note = getattr(info, "phase_relation", "")[:180]
    # Listening gate. In-grid does not excuse a breakdown full of splice ticks.
    click_src = rendered if rendered.ndim == 1 else rendered
    splice_ticks = count_splice_ticks(click_src, sr)
    freeze_glitches = count_freeze_glitches(click_src, sr)
    click_ok = splice_ticks == 0 and freeze_glitches == 0
    ready = bool(pump_p95 <= EVAL_PUMP_GATE and click_ok)
    if freeze_glitches:
        ready_note = f"听感有冻帧/近静音（{freeze_glitches} 处），不送检"
    elif not click_ok:
        ready_note = f"听感有拼接 click（{splice_ticks} 处），不送检"
    elif pump_p95 <= EVAL_PUMP_GATE:
        ready_note = "可送检"
    else:
        ready_note = f"泵 P95 {pump_p95:.2f}%>{EVAL_PUMP_GATE:.0f}%，不送检"

    return StabilizeResult(
        audio=rendered,
        sample_rate=sr,
        source_bpm=measured,
        target_bpm=float(tgt),
        drift_pct=float(pump_p95),
        stretch_applied=True,
        message=(
            f"「BeatLock v10 考核窗」metric={EVAL_METRIC_VERSION}；"
            f"第一鼓/网格起点={anchor:.4f}s；考核到 3:02={EVAL_END_SEC:.1f}s；"
            f"锁前入格 {pre_on:.1f}% 斜率 {pre_slope:.1f} ms/min；{ready_note}；"
            f"BPM {measured:.2f}→锁 {tgt:.2f}；{bpm_note}；"
            f"源=测算拍子→刚性 t_n；忽快忽慢P95(窗内)={pump_p95:.2f}%；"
            f"{phase_note}；未用旋律/低音（禁：{banned}）。"
            f"Rekordbox：Normal，BPM {tgt:.2f}。复现：scripts/check_ingrid.py。"
        ),
        beat_count=int(n_beats),
        mean_stretch_ratio=mean_r,
        max_stretch_ratio=max_r,
        anchor_sec=anchor,
        anchor_kind=kind,
        ready_for_check=ready,
        pre_lock_onbeat=pre_on,
        pre_lock_slope=pre_slope,
        splice_ticks=int(splice_ticks),
        freeze_glitches=int(freeze_glitches),
    )


def stabilize_to_constant_bpm(
    y: np.ndarray,
    sr: int,
    target_bpm: float | None = None,
    max_ratio_dev: float = 0.03,
    skip_drift_pct: float = 1.5,
    smooth_kernel: int = 5,
    crossfade_ms: float = 4.0,
    lock_mode: str = "gentle",
    anchor_sec: float = 14.6,
) -> StabilizeResult:
    """
    Stretch beat-to-beat so intervals match a constant BPM.

    lock_mode:
      - beatlock/stable/default: analysis-first (recommended)
      - kick: legacy strong-kick grid
      - hard/hybrid: 折中硬锁 — cleaned beat track + ±10% (v3 style)
      - gentle: general beat track + soft cap
    """
    mode = lock_mode.lower().strip()
    if mode in {"beatlock", "stable", "default", "齐了么", "bl"}:
        return stabilize_by_beatlock(
            y,
            sr,
            target_bpm=target_bpm,
            anchor_sec=anchor_sec if anchor_sec and anchor_sec > 0 else 14.76,
            crossfade_ms=max(crossfade_ms, 6.0),
        )
    # kick_vN path retired for production — redirect to rigid BeatLock
    if mode in {"kick", "grid", "rekordbox", "底鼓", "齐"}:
        return stabilize_by_beatlock(
            y,
            sr,
            target_bpm=target_bpm,
            anchor_sec=anchor_sec if anchor_sec and anchor_sec > 0 else 14.76,
            crossfade_ms=max(crossfade_ms, 4.0),
        )

    hard = mode in {"hard", "hybrid", "折中", "折中硬锁"}
    audio, mono = _prepare_channels(y)
    analysis = audio[:, 0] if not mono else audio

    # Drop leading silence before first useful energy so grids start cleaner
    if hard:
        rms = librosa.feature.rms(y=analysis, frame_length=2048, hop_length=512)[0]
        thr = float(np.max(rms) * 0.02)
        active = np.where(rms > thr)[0]
        if active.size:
            start_sample = int(librosa.frames_to_samples(active[0], hop_length=512))
            start_sample = max(0, start_sample - int(0.01 * sr))
            if mono:
                audio = audio[start_sample:]
            else:
                audio = audio[start_sample:, :]
            analysis = audio[:, 0] if not mono else audio

    beat_samples, source_bpm = detect_beats(analysis, sr)
    if beat_samples.size < 3:
        return StabilizeResult(
            audio=analysis if mono else audio.T,
            sample_rate=sr,
            source_bpm=source_bpm or 0.0,
            target_bpm=target_bpm or source_bpm or 0.0,
            drift_pct=0.0,
            stretch_applied=False,
            message="拍点太少，已原样返回。可尝试更长、鼓点更清晰的片段。",
            beat_count=int(beat_samples.size),
            mean_stretch_ratio=1.0,
            max_stretch_ratio=1.0,
        )

    # Start rendering from first detected beat (drop pre-roll silence for cleaner grids)
    if hard and beat_samples[0] > 0:
        cut = int(beat_samples[0])
        if mono:
            audio = audio[cut:]
        else:
            audio = audio[cut:, :]
        analysis = audio[:, 0] if not mono else audio
        beat_samples = beat_samples - cut
        beat_samples[0] = 0

    intervals = np.diff(beat_samples).astype(np.float64)
    intervals_sec = intervals / sr
    med = float(np.median(intervals_sec))
    if med <= 0:
        raise ValueError("无法估计节拍间隔")

    drift_pct = float(np.std(intervals_sec) / med * 100.0)
    auto_bpm = 60.0 / med
    if source_bpm > 0 and abs(source_bpm - auto_bpm) / auto_bpm < 0.08:
        base_bpm = source_bpm
    else:
        base_bpm = auto_bpm

    bpm = base_bpm
    tgt = float(target_bpm) if target_bpm and target_bpm > 0 else float(round(bpm))
    if target_bpm and target_bpm > 0:
        for factor in (0.5, 2.0, 1.0):
            candidate = bpm * factor
            if abs(candidate - tgt) / tgt < 0.06:
                bpm = candidate
                break

    effective_skip = 0.0 if hard else skip_drift_pct
    if drift_pct < effective_skip:
        out = analysis if mono else audio.T
        return StabilizeResult(
            audio=out,
            sample_rate=sr,
            source_bpm=float(bpm),
            target_bpm=tgt,
            drift_pct=drift_pct,
            stretch_applied=False,
            message=(
                f"速度已经很稳（漂移约 {drift_pct:.2f}% < {effective_skip}%），"
                "跳过拉伸以免人为抽搐。可改用「硬锁定网格」或调低跳过阈值。"
            ),
            beat_count=int(beat_samples.size) - 1,
            mean_stretch_ratio=1.0,
            max_stretch_ratio=1.0,
        )

    target_interval = 60.0 / tgt
    target_len = max(1, int(round(target_interval * sr)))

    if hard:
        # Hybrid hard lock: clean beats + light smooth + ±10% cap + crossfade
        work_intervals = _smooth_intervals(intervals_sec, kernel=3)
        ratio_cap = 0.10
        mode_label = "折中硬锁"
    else:
        work_intervals = _smooth_intervals(intervals_sec, kernel=smooth_kernel)
        ratio_cap = max_ratio_dev
        mode_label = "柔和防抽搐"

    raw_ratios = work_intervals / target_interval
    capped = _cap_ratios(raw_ratios, max_ratio_dev=ratio_cap)

    fade = max(1, int(sr * (6.0 if hard else crossfade_ms) / 1000.0))
    pieces: list[np.ndarray] = []
    used_ratios: list[float] = []

    for i, (start, end) in enumerate(zip(beat_samples[:-1], beat_samples[1:])):
        if end <= start:
            continue
        seg = audio[start:end] if mono else audio[start:end, :]
        src_len = int(len(seg) if seg.ndim == 1 else seg.shape[0])
        if src_len <= 0:
            continue

        if hard:
            # Move toward equal beat length, but never more than ±10%
            ideal_rate = src_len / float(target_len)
            rate = float(np.clip(ideal_rate, 1.0 - ratio_cap, 1.0 + ratio_cap))
            desired = max(1, int(round(src_len / rate)))
            # Prefer landing on target_len when within cap
            if abs(ideal_rate - 1.0) <= ratio_cap:
                desired = target_len
                rate = src_len / float(desired)
            stretched = _stretch_to_length(seg, sr, desired)
            used_ratios.append(rate)
        else:
            rate = float(capped[i])
            used_ratios.append(rate)
            stretched = _rubberband_stretch(seg, sr, rate)

        if pieces and fade > 1:
            prev = pieces[-1]
            overlap = min(fade, len(prev), len(stretched))
            if overlap > 1:
                ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
                if mono:
                    prev[-overlap:] = prev[-overlap:] * (1 - ramp) + stretched[:overlap] * ramp
                    stretched = stretched[overlap:]
                else:
                    r = ramp[:, None]
                    prev[-overlap:] = prev[-overlap:] * (1 - r) + stretched[:overlap] * r
                    stretched = stretched[overlap:]
        pieces.append(stretched.astype(np.float32))

    if not pieces:
        out = analysis if mono else audio.T
        return StabilizeResult(
            audio=out,
            sample_rate=sr,
            source_bpm=float(bpm),
            target_bpm=tgt,
            drift_pct=drift_pct,
            stretch_applied=False,
            message="未能生成拉伸片段。",
            beat_count=0,
            mean_stretch_ratio=1.0,
            max_stretch_ratio=1.0,
        )

    if mono:
        rendered = np.concatenate(pieces)
    else:
        rendered = np.concatenate(pieces, axis=0).T

    peak = np.max(np.abs(rendered)) if rendered.size else 1.0
    if peak > 1.0:
        rendered = rendered / peak * 0.99

    ratios = np.asarray(used_ratios, dtype=np.float64)
    mean_r = float(np.mean(ratios)) if ratios.size else 1.0
    max_r = float(np.max(np.abs(ratios - 1.0)) + 1.0) if ratios.size else 1.0

    return StabilizeResult(
        audio=rendered,
        sample_rate=sr,
        source_bpm=float(bpm),
        target_bpm=tgt,
        drift_pct=drift_pct,
        stretch_applied=True,
        message=(
            f"「{mode_label}」已按 {len(used_ratios)} 拍朝 {tgt:.2f} BPM 对齐"
            + (f"（限幅 ±{ratio_cap * 100:.0f}%）。" if hard else f"。柔和限幅 ±{ratio_cap * 100:.1f}%。")
            + f"Rekordbox：Normal 分析，手动输入 BPM {tgt:.2f} 检查网格。"
        ),
        beat_count=len(used_ratios),
        mean_stretch_ratio=mean_r,
        max_stretch_ratio=max_r,
    )


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(str(path), sr=None, mono=False)
    return y, int(sr)


def export_audio(
    audio: np.ndarray,
    sr: int,
    destination: Path,
    source_suffix: str,
) -> Path:
    """Write audio; keep container when possible (wav/flac), else re-encode via ffmpeg."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = source_suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        suffix = ".wav"

    # Normalize layout to (samples,) or (samples, channels)
    if audio.ndim == 2 and audio.shape[0] <= 8 and audio.shape[0] < audio.shape[1]:
        to_write = audio.T
    else:
        to_write = audio

    # Path.with_suffix would clobber names like "track.locked.abc" → use string concat
    def with_ext(path: Path, ext: str) -> Path:
        return path.parent / f"{path.name}{ext}"

    if suffix in {".wav", ".flac", ".ogg"}:
        out = with_ext(destination, suffix)
        sf.write(out, to_write, sr)
        return out

    # mp3 / m4a / aiff via ffmpeg from temp wav
    wav_tmp = with_ext(destination, ".tmp.wav")
    sf.write(wav_tmp, to_write, sr)
    out = with_ext(destination, ".aiff" if suffix == ".aif" else suffix)
    if suffix in {".mp3"}:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_tmp),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(out),
        ]
    elif suffix in {".m4a"}:
        cmd = ["ffmpeg", "-y", "-i", str(wav_tmp), "-codec:a", "aac", "-b:a", "256k", str(out)]
    else:  # aiff
        cmd = ["ffmpeg", "-y", "-i", str(wav_tmp), str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    wav_tmp.unlink(missing_ok=True)
    return out
