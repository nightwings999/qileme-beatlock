"""Analysis — percussion grid, constant BPM (HP acceptance window).

BPM is chosen from percussive tempogram peaks plus an interval regression,
with half/double folding. It is not a ±1.5 walk around a gap median, and
not a hardcoded 129 / 130.65 pair.

Stretch is allowed only when the unstretched window already clears
in-grid ≥90% and the residual slope is not a wrong period. Post-stretch
in-grid is not a pass.

Acceptance (overrides full-track veto):
  • Grid from **first drum**; intro before it is not scored.
  • Grid hard-scored until **3:02** (182.0s absolute); synth breakdown after
    that is not scored.
  • In [first_drum, 182]: 测算拍子 (and/or kick) in-grid ≥ **90%** vs rigid
    grid t_n = t0 + n·60/BPM; 忽快忽慢 P95 ≤ 10% (target ≤ 5%).
  • bot_ only when window gates pass.

Official in-grid hits = **measured beats** (librosa beat_track on HPSS
percussive, soft-snapped to kick peak within 40 ms when present). Dense
kick-band peaks include syncopation and are diagnostic only — not the gate.

Skeleton constants for optional kick diagnostics remain frozen (strict_v10).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy.signal import butter, find_peaks, sosfilt

ALLOWED_ANCHOR_KINDS = frozenset({"kick", "hihat", "rim"})
BANNED_ANCHOR_SOURCES = (
    "pad",
    "lead",
    "guitar",
    "bass",
    "sub-bass",
    "melody",
)

# --- Official eval window (HP) ---
EVAL_METRIC_VERSION = "eval_window_v1"
EVAL_END_SEC = 182.0  # 3:02 absolute
EVAL_ONBEAT_TOL = 0.16  # beats
EVAL_INGRID_GATE = 90.0  # percent
EVAL_PUMP_GATE = 10.0  # percent P95
EVAL_PUMP_TARGET = 5.0
# One beat this far from the locked slot is a stall or a rush. Do not
# rubberband it. The unstretched take is the listening baseline.
LISTENING_LOCAL_MAX_PCT = 25.0
BEAT_SNAP_TO_KICK_SEC = 0.040

# 4/4 dance band. Half/double folding stays inside it. Non-4/4 is out of scope.
BPM_SELECT_MIN = 80.0
BPM_SELECT_MAX = 180.0
# Local refine must stay far inside the ~1.55 BPM walk that turned 143.5 into 145.1.
BPM_REFINE_RADIUS = 0.55
BPM_REFINE_STEP = 0.01
# |unwrapped residual slope| above this means the candidate period is wrong.
SLOPE_BPM_WRONG = 35.0  # ms per minute of track time

# --- Diagnostic strict kick peaks (not the send gate) ---
STRICT_METRIC_VERSION = "strict_v10_diag"
STRICT_REFRACTORY_SEC = 0.46
# 0.46s hides the downbeat kick when a snare follows inside one 163 BPM beat.
# Peak picking for the grid uses this shorter gap; the old constant stays put.
KICK_PHASE_REFRACTORY_SEC = 0.28
# Kick on 1 and 3 at the bottom of the 80 BPM band is 1.5s apart.
# A wider hole is a break, not the next beat of the same train.
GROOVE_MAX_GAP_SEC = 1.55
# This many forward gaps have to agree. Three weak intro hits can look
# locally even and still be the wrong origin once the verse tightens.
GROOVE_RUN_GAPS = 6
GROOVE_GAP_SLACK = 0.45
KICK_OVER_SNARE = 1.5
STRICT_HEIGHT_RATIO = 0.12
STRICT_PROMINENCE_RATIO = 0.05
STRICT_HOP = 256
STRICT_REFINE_MS = 20.0
# Boom can peak ~15–30ms after the stick. The attack search has to reach it.
KICK_ATTACK_REFINE_MS = 36.0
STRICT_ONBEAT_TOL = 0.16
STRICT_BAND_HZ = (50.0, 120.0)
STRICT_HPSS_MARGIN = 2.0


@dataclass
class ResidualReport:
    bpm: float
    onbeat_pct: float
    rms_ms: float
    early_rms_ms: float
    late_rms_ms: float
    residual_slope_ms_per_min: float
    verdict: str
    notes: str
    n_hits: int = 0
    best_phase_pct: float = 0.0
    best_phase_offset_beats: float = 0.0
    metric: str = EVAL_METRIC_VERSION
    t_start: float = 0.0
    t_end: float = EVAL_END_SEC


@dataclass
class TrackAnalysis:
    anchor_sec: float
    anchor_kind: str
    measured_bpm: float
    bpm_confidence: float
    duration_sec: float
    candidate_bpms: list[tuple[float, float]] = field(default_factory=list)
    half_double_decision: str = ""
    residual: ResidualReport | None = None
    skeleton_times: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=np.float64))
    measured_beats: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=np.float64))
    first_kick_sec: float = 0.0
    verse_kick_sec: float = 0.0
    first_kick_grid_err_ms: float = 0.0
    eval_end_sec: float = EVAL_END_SEC
    phase_relation: str = ""
    notes: str = ""
    full_track_bpm: float = 0.0


def pulse_view(y_mono: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """44.1 kHz and 48 kHz each resample on their own path.

    The pulse detector never sends both rates through one filter. 44.1 kHz
    is integer-decimated. 48 kHz is resampled to 24 kHz by itself. Other
    rates, including the 22050 Hz synthetics, stay as they are.
    """
    y = np.asarray(y_mono, dtype=np.float32)
    if int(sr) == 44100:
        return np.ascontiguousarray(y[::2]), 22050
    if int(sr) == 48000:
        return (
            librosa.resample(np.ascontiguousarray(y), orig_sr=48000, target_sr=24000).astype(
                np.float32
            ),
            24000,
        )
    return y, int(sr)


def bpm_lock_cell(bpm: float) -> float:
    """0.05 BPM grid. 129.66 and 129.64 share 129.65; 143.55 stays 143.55."""
    if bpm <= 0:
        return 0.0
    return float(round(float(bpm) * 20.0) / 20.0)


def full_track_constant_bpm(
    marks: np.ndarray,
    kicks: np.ndarray,
) -> float:
    """Constant pulse of the whole take, then half/double, then the 0.05 cell.

    The eval window stops at 3:02. This estimate does not. Octave choice
    happens after the pulse is measured.
    """
    pulse = robust_interval_bpm(marks)
    if pulse <= 0:
        return 0.0
    lifted = resolve_half_time(pulse, kicks, marks)
    return bpm_lock_cell(lifted)


def lock_matches_full_track(lock_bpm: float, full_bpm: float) -> bool:
    """True when both tempos land on the same 0.05 cell."""
    if lock_bpm <= 0 or full_bpm <= 0:
        return False
    return abs(bpm_lock_cell(lock_bpm) - bpm_lock_cell(full_bpm)) < 1e-6


def _parabolic_offset(ym1: float, y0: float, yp1: float) -> float:
    denom = ym1 - 2.0 * y0 + yp1
    if abs(denom) < 1e-12:
        return 0.0
    return float(0.5 * (ym1 - yp1) / denom)


def _bandpass(y: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    nyq = sr * 0.5
    lo = max(lo_hz / nyq, 1e-5)
    hi = min(hi_hz / nyq, 0.99)
    if hi <= lo:
        return y.astype(np.float32)
    sos = butter(2, [lo, hi], btype="bandpass", output="sos")
    return sosfilt(sos, y).astype(np.float32)


def kick_band(y_mono: np.ndarray, sr: int) -> np.ndarray:
    return _bandpass(y_mono, sr, STRICT_BAND_HZ[0], STRICT_BAND_HZ[1])


def hat_band(y_mono: np.ndarray, sr: int) -> np.ndarray:
    return _bandpass(y_mono, sr, 7000.0, min(14000.0, sr * 0.45))


def rim_band(y_mono: np.ndarray, sr: int) -> np.ndarray:
    return _bandpass(y_mono, sr, 1500.0, 5500.0)


def _energy_peak_near(
    sig: np.ndarray, sr: int, hint_sec: float, radius_sec: float
) -> tuple[float, float]:
    center = int(round(hint_sec * sr))
    radius = int(round(radius_sec * sr))
    lo = max(1, center - radius)
    hi = min(len(sig) - 2, center + radius)
    env = np.abs(sig[lo : hi + 1])
    peak_i = int(np.clip(int(np.argmax(env)), 1, len(env) - 2))
    abs_i = lo + peak_i
    off = _parabolic_offset(
        float(np.abs(sig[abs_i - 1])),
        float(np.abs(sig[abs_i])),
        float(np.abs(sig[abs_i + 1])),
    )
    return float((abs_i + off) / sr), float(np.abs(sig[abs_i]))


def _refine_times(sig: np.ndarray, sr: int, times: np.ndarray, window_ms: float) -> np.ndarray:
    half = max(1, int(sr * window_ms / 1000.0))
    out = np.empty(len(times), dtype=np.float64)
    for i, t in enumerate(times):
        c = int(round(float(t) * sr))
        lo = max(1, c - half)
        hi = min(len(sig) - 2, c + half)
        env = np.abs(sig[lo : hi + 1])
        peak = int(np.clip(int(np.argmax(env)), 1, len(env) - 2))
        # The bandpassed boom sits after the stick. Walk back to the foot of
        # the rise so the grid is the attack, not the late body.
        p = peak
        thr = float(env[peak]) * 0.30
        while p > 1 and float(env[p - 1]) >= thr and float(env[p - 1]) <= float(env[p]) * 1.15:
            p -= 1
        abs_i = lo + p
        off = _parabolic_offset(
            float(np.abs(sig[abs_i - 1])),
            float(np.abs(sig[abs_i])),
            float(np.abs(sig[abs_i + 1])),
        )
        out[i] = (abs_i + off) / sr
    return out


def kick_signal(
    y_mono: np.ndarray, sr: int, perc: np.ndarray | None = None
) -> np.ndarray:
    if perc is None:
        perc = librosa.effects.percussive(y_mono, margin=STRICT_HPSS_MARGIN)
    return kick_band(perc, sr)


def _window_rms(sig: np.ndarray, sr: int, t: float, pre_ms: float = 8.0, post_ms: float = 40.0) -> float:
    if sig.size == 0:
        return 0.0
    c = int(round(float(t) * sr))
    lo = max(0, c - int(pre_ms / 1000.0 * sr))
    hi = min(len(sig), c + int(post_ms / 1000.0 * sr))
    sl = sig[lo:hi]
    if sl.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(sl))))


def strict_kick_skeleton(
    y_mono: np.ndarray, sr: int, perc: np.ndarray | None = None
) -> np.ndarray:
    """Kick downbeats, attack-aligned. Snares are not the grid.

    A 0.46s refractory keeps the louder snare and drops the kick when both
    sit inside one fast 4/4 beat. The grid then starts on the backbeat and
    the kick reads late. Peaks are taken close enough to separate them, then
    a kick-band / snare-band ratio keeps the downbeat.
    """
    if perc is None:
        perc = librosa.effects.percussive(y_mono, margin=STRICT_HPSS_MARGIN)
    sig = kick_band(perc, sr)
    if float(np.max(np.abs(sig))) < 1e-8:
        return np.asarray([], dtype=np.float64)
    oenv = librosa.onset.onset_strength(
        y=sig, sr=sr, hop_length=STRICT_HOP, aggregate=np.mean
    )
    if float(np.max(oenv)) < 1e-8:
        return np.asarray([], dtype=np.float64)
    dist = max(1, int(KICK_PHASE_REFRACTORY_SEC * sr / STRICT_HOP))
    pk, _ = find_peaks(
        oenv,
        distance=dist,
        height=float(np.max(oenv)) * STRICT_HEIGHT_RATIO,
        prominence=float(np.max(oenv)) * STRICT_PROMINENCE_RATIO,
    )
    if pk.size == 0:
        return np.asarray([], dtype=np.float64)
    rough = librosa.frames_to_time(pk, sr=sr, hop_length=STRICT_HOP)
    snare = _bandpass(perc, sr, 140.0, min(450.0, sr * 0.45))
    ratios = np.asarray(
        [
            _window_rms(sig, sr, float(t)) / (_window_rms(snare, sr, float(t)) + 1e-8)
            for t in rough
        ],
        dtype=np.float64,
    )
    keep = ratios >= KICK_OVER_SNARE
    if int(keep.sum()) >= 4:
        rough = rough[keep]
    # Narrow kick band lags the stick. Refine on the beater click when it exists.
    attack = _bandpass(perc, sr, 1500.0, min(6000.0, sr * 0.45))
    refine_sig = attack if float(np.max(np.abs(attack))) > 1e-4 else sig
    return _refine_times(refine_sig, sr, rough, KICK_ATTACK_REFINE_MS)


def _gap_run_is_groove(gaps: np.ndarray) -> bool:
    """True when these successive kick gaps are one steady train."""
    if gaps.size < 3:
        return False
    if float(np.max(gaps)) > GROOVE_MAX_GAP_SEC or float(np.min(gaps)) < 0.18:
        return False
    med = float(np.median(gaps))
    if med <= 1e-6:
        return False
    return float(np.max(np.abs(gaps - med)) / med) <= GROOVE_GAP_SLACK


def groove_onset(skel: np.ndarray, win: float = 3.5) -> float | None:
    """Earliest kick that starts a sustained train, not an intro spike.

    A louder low-band hit several seconds before the verse can sit on the
    same eventual grid and still be the wrong origin. Density in a 3.5s
    window is not enough: a few weak peaks between that hit and the verse
    make both windows look full, and the loud early peak wins. The origin
    is the first kick whose next gaps stay inside one beat-or-half-bar and
    agree with each other. ``win`` is unused; the run length is in gaps.
    """
    _ = win
    skel = np.asarray(skel, dtype=np.float64)
    skel = skel[np.isfinite(skel)]
    if skel.size == 0:
        return None
    skel = np.unique(np.round(skel, 5))
    if skel.size < 4:
        return float(skel[0])
    gaps = np.diff(skel)
    if gaps.size < 3:
        return float(skel[0])
    # Full run first. A 3-gap intro that happens to be even must not open
    # the grid when a longer steady train starts later.
    if gaps.size >= GROOVE_RUN_GAPS:
        for i in range(0, int(gaps.size) - GROOVE_RUN_GAPS + 1):
            if _gap_run_is_groove(gaps[i : i + GROOVE_RUN_GAPS]):
                return float(skel[i])
    for i in range(0, int(gaps.size) - 2):
        if _gap_run_is_groove(gaps[i:]):
            return float(skel[i])
    return None


def backbeat_groove(
    perc: np.ndarray, sr: int, skel: np.ndarray
) -> float | None:
    """First kick of the sustained backbeat, not a louder kick-only intro.

    A regular kick train can start on a loud intro hit and still be the
    wrong grid origin: the kit (snare on the backbeat) comes in later, and
    that later entrance is what stays in the window. Tracks with no snare
    return None so the kick-train rule can keep a four-on-the-floor downbeat.
    """
    skel = np.asarray(skel, dtype=np.float64)
    skel = skel[np.isfinite(skel)]
    if skel.size < 8:
        return None
    gaps = np.diff(skel)
    lo = int(gaps.size * 0.2)
    hi = max(lo + 1, int(gaps.size * 0.8))
    body = gaps[lo:hi]
    body = body[(body >= 0.18) & (body <= GROOVE_MAX_GAP_SEC)]
    if body.size < 4:
        return None
    period = float(np.median(body))
    snare = _bandpass(perc, sr, 140.0, min(450.0, sr * 0.45))
    kick = kick_band(perc, sr)
    bb = np.asarray(
        [
            _window_rms(snare, sr, float(t) + 0.5 * period, pre_ms=12.0, post_ms=36.0)
            for t in skel
        ],
        dtype=np.float64,
    )
    kk = np.asarray(
        [_window_rms(kick, sr, float(t)) for t in skel],
        dtype=np.float64,
    )
    tail_bb = bb[len(bb) // 3 :]
    tail_kk = kk[len(kk) // 3 :]
    ref = float(np.median(tail_bb)) if tail_bb.size else 0.0
    kick_ref = float(np.median(tail_kk)) + 1e-8 if tail_kk.size else 1e-8
    # Kick bleed into the snare band is not a backbeat.
    if ref < 0.22 * kick_ref:
        return None
    flag = bb >= (0.45 * ref)
    need = 6
    for i in range(0, int(flag.size) - need + 1):
        # The entrance itself has to carry the backbeat. One quiet kick
        # before a run of snares is still the intro.
        if not bool(flag[i]):
            continue
        if float(np.mean(flag[i : i + need])) < 0.8:
            continue
        if i < gaps.size and float(gaps[i]) > GROOVE_MAX_GAP_SEC:
            continue
        return float(skel[i])
    return None


def _quarter_period(gaps: np.ndarray) -> float | None:
    """Median of the short kick gaps when they are a real cluster.

    A skipped beat pulls the median of every gap off the quarter. The
    quarter is the pile of gaps near one beat, not half of that median:
    half of a 0.53 s median is 0.27 s and misses a 0.35 s beat.
    """
    gaps = np.asarray(gaps, dtype=np.float64)
    gaps = gaps[np.isfinite(gaps) & (gaps > 0)]
    short = gaps[(gaps >= 0.30) & (gaps <= 0.42)]
    if short.size < 8 or short.size < 0.12 * gaps.size:
        return None
    return float(np.median(short))


def on_grid_entrance(skel: np.ndarray) -> float | None:
    """Earliest kick on the quarter grid that already has a neighbour.

    A single hit many beats before the verse stays out: the next on-grid
    kick has to arrive within four beats. Gaps of two or three quarters
    still count, so a kick that skips a beat can open the grid.
    """
    skel = np.asarray(skel, dtype=np.float64)
    skel = skel[np.isfinite(skel)]
    if skel.size < 8:
        return None
    skel = np.unique(np.round(skel, 5))
    gaps = np.diff(skel)
    period = _quarter_period(gaps)
    if period is None or period <= 1e-3:
        return None
    phase = np.mod(skel / period, 1.0)
    bins = 24
    hist, edges = np.histogram(phase, bins=bins, range=(0.0, 1.0))
    peak = int(np.argmax(hist))
    center = 0.5 * (float(edges[peak]) + float(edges[peak + 1]))
    delta = np.mod(phase - center + 0.5, 1.0) - 0.5
    on = np.abs(delta) <= 0.12
    if int(on.sum()) < 8 or float(on.mean()) < 0.45:
        return None
    idxs = np.flatnonzero(on)
    for n, i in enumerate(idxs[:-1]):
        step = float(skel[idxs[n + 1]] - skel[i])
        if step <= 4.0 * period:
            return float(skel[i])
    return None


def _on_grid_between(skel: np.ndarray, start: float, end: float, period: float) -> int:
    skel = np.asarray(skel, dtype=np.float64)
    body = skel[(skel > start + 1e-3) & (skel < end - 0.5)]
    if body.size == 0 or period <= 1e-3:
        return 0
    phase0 = np.mod(float(start) / period, 1.0)
    delta = np.mod(body / period - phase0 + 0.5, 1.0) - 0.5
    return int(np.sum(np.abs(delta) <= 0.12))


def clean_pocket_onset(
    perc: np.ndarray, sr: int, skel: np.ndarray
) -> float | None:
    """First kick of the clean downbeat run, not a louder messy intro.

    Kick-band over the snare-band halfway to the next kick. A loud early hit
    can already be on the later grid while that pocket is still full of
    bleed. The origin is the first three kicks, one period apart, that match
    the cleanest part of the take. If the opening is already that clean,
    return None so the backbeat rule can place the snare entrance instead.
    """
    skel = np.asarray(skel, dtype=np.float64)
    skel = skel[np.isfinite(skel)]
    if skel.size < 8:
        return None
    skel = np.unique(np.round(skel, 5))
    gaps = np.diff(skel)
    usable = gaps[(gaps >= 0.18) & (gaps <= GROOVE_MAX_GAP_SEC)]
    if usable.size < 4:
        return None
    period = float(np.median(usable))
    if period <= 1e-3:
        return None
    kick = kick_band(perc, sr)
    snare = _bandpass(perc, sr, 140.0, min(450.0, sr * 0.45))
    kk = np.asarray(
        [_window_rms(kick, sr, float(t)) for t in skel], dtype=np.float64
    )
    ss = np.asarray(
        [
            _window_rms(snare, sr, float(t) + 0.5 * period, pre_ms=12.0, post_ms=36.0)
            for t in skel
        ],
        dtype=np.float64,
    )
    score = kk / (ss + 1e-4)
    if score.size < 8:
        return None
    p25 = float(np.percentile(score, 25))
    p75 = float(np.percentile(score, 75))
    # Four-on-the-floor has one ratio everywhere. Do not invent an entrance.
    if p25 <= 1e-6 or p75 < 1.35 * max(p25, 1e-6):
        return None
    head_n = max(4, int(skel.size) // 5)
    if float(np.median(score[:head_n])) >= p75:
        return None
    k_floor = 0.45 * float(np.median(kk))
    lo = 0.55 * period
    hi = 1.45 * period
    for i in range(0, int(skel.size) - 2):
        if not (lo <= float(gaps[i]) <= hi and lo <= float(gaps[i + 1]) <= hi):
            continue
        if float(np.min(score[i : i + 3])) < p75:
            continue
        if float(np.min(kk[i : i + 3])) < k_floor:
            continue
        return float(skel[i])
    return None


def _drop_pre_groove(skel: np.ndarray, onset: float) -> np.ndarray:
    """Drop kick peaks that only exist before the groove starts."""
    kept = skel[skel >= float(onset) - 0.04]
    if kept.size >= 4:
        return kept
    return skel


def _pulse_period(skel: np.ndarray, anchor: float) -> float | None:
    sk = np.asarray(skel, dtype=np.float64)
    sk = sk[sk >= float(anchor) - 0.04]
    if sk.size < 5:
        return None
    gaps = np.diff(sk)
    gaps = gaps[(gaps >= 0.18) & (gaps <= GROOVE_MAX_GAP_SEC)]
    if gaps.size < 4:
        return None
    return float(np.median(gaps))


def prefer_kick_downbeat(
    anchor: float,
    skel: np.ndarray,
    perc: np.ndarray,
    sr: int,
) -> float:
    """Move the grid one beat when 2/4 is the kick and 1/3 is the snare.

    Pulse and downbeat are separate. The anchor stays on an attack from the
    same kick train; only the phase of beat 1 changes.
    """
    period = _pulse_period(skel, anchor)
    if period is None or perc.size == 0:
        return float(anchor)
    kick = kick_band(perc, sr)
    snare = _bandpass(perc, sr, 140.0, min(450.0, sr * 0.45))
    dur = len(perc) / float(sr)

    def _med(times: list[float], sig: np.ndarray) -> float:
        vals = [
            _window_rms(sig, sr, t)
            for t in times
            if 0.05 < t < dur - 0.05
        ]
        if not vals:
            return 0.0
        return float(np.median(np.asarray(vals, dtype=np.float64)))

    on = [float(anchor) + 2 * i * period for i in range(8)]
    off = [float(anchor) + (2 * i + 1) * period for i in range(8)]
    kick_on, snare_on = _med(on, kick), _med(on, snare)
    kick_off, snare_off = _med(off, kick), _med(off, snare)
    # 1 and 3 are the snare, 2 and 4 are the kick.
    if not (snare_on > kick_on * 1.25 and kick_off > snare_off * 1.25):
        return float(anchor)
    shifted = float(anchor) + period
    sk = np.asarray(skel, dtype=np.float64)
    if sk.size:
        j = int(np.argmin(np.abs(sk - shifted)))
        if abs(float(sk[j]) - shifted) <= max(0.06, 0.35 * period):
            return float(sk[j])
    attack = _bandpass(perc, sr, 1500.0, min(6000.0, sr * 0.45))
    refine_sig = attack if float(np.max(np.abs(attack))) > 1e-4 else kick
    return float(_refine_times(refine_sig, sr, np.asarray([shifted]), KICK_ATTACK_REFINE_MS)[0])


def detect_first_drum(
    y_mono: np.ndarray,
    sr: int,
    hint: float | None = None,
    skeleton: np.ndarray | None = None,
    perc: np.ndarray | None = None,
) -> float:
    """Grid origin = first kick of the sustained groove.

    ``hint`` is not a search center. The same onset comes back for
    ``None``, 6.491, 6.57, or a claimed anchor. Callers that only pass
    the waveform use this path.
    """
    # Drop the caller's hint before any peak search. A ±0.2 s energy
    # peak around 6.491 is the old Jump default, and it is not the origin.
    hint = None
    _ = hint
    if perc is None:
        # Same resample the lock uses, so a check that only passes audio
        # does not see a different pulse than the export.
        y_mono, sr = pulse_view(y_mono, sr)
        perc = librosa.effects.percussive(y_mono, margin=STRICT_HPSS_MARGIN)
    skel = strict_kick_skeleton(y_mono, sr, perc=perc) if skeleton is None else skeleton
    pocket = clean_pocket_onset(perc, sr, skel)
    entrance = on_grid_entrance(skel)
    # A late "clean" pocket is the same grid heard again. Keep the early
    # kick when the bars between them are already full of on-grid hits.
    # One intro spike has nothing in that span, so the pocket still wins.
    if pocket is not None and entrance is not None and entrance < float(pocket) - 0.5:
        gaps = np.diff(np.asarray(skel, dtype=np.float64))
        period = _quarter_period(gaps)
        spanned = (
            _on_grid_between(skel, float(entrance), float(pocket), float(period))
            if period is not None
            else 0
        )
        if spanned >= 8:
            onset = float(entrance)
        else:
            onset = float(pocket)
    elif pocket is not None:
        onset = float(pocket)
    else:
        backed = backbeat_groove(perc, sr, skel)
        if backed is not None:
            onset = float(backed)
        else:
            onset = groove_onset(skel)
        if onset is None and skel.size:
            if skel.size >= 2:
                gaps = np.diff(np.asarray(skel, dtype=np.float64))
                close = np.where(gaps <= GROOVE_MAX_GAP_SEC)[0]
                onset = float(skel[int(close[0])]) if close.size else float(skel[0])
            else:
                onset = float(skel[0])
        elif onset is None:
            return 0.0
        else:
            onset = float(onset)
    return prefer_kick_downbeat(float(onset), skel, perc, sr)


def measured_beats(
    y_mono: np.ndarray,
    sr: int,
    start_bpm: float | None = None,
    perc: np.ndarray | None = None,
    align: bool = True,
) -> np.ndarray:
    """
    测算拍子: beat_track on percussive layer, soft-snapped to kick within 40ms.

    Percussion-only path — never pad/lead/guitar/bass/melody.
    ``start_bpm`` is only a tracker prior. The lock BPM is chosen later from
    tempogram peaks and the interval regression, not from this prior.
    """
    prior = float(start_bpm) if start_bpm and start_bpm > 0 else 120.0
    if perc is None:
        perc = librosa.effects.percussive(y_mono, margin=STRICT_HPSS_MARGIN)
    _tempo, frames = librosa.beat.beat_track(
        y=perc,
        sr=sr,
        start_bpm=prior,
        units="frames",
        tightness=100,
        trim=False,
    )
    times = librosa.frames_to_time(frames, sr=sr, hop_length=512)
    if times.size == 0:
        return np.asarray([], dtype=np.float64)
    skel = strict_kick_skeleton(y_mono, sr, perc=perc)
    out = []
    for t in times:
        tt = float(t)
        if skel.size:
            j = int(np.argmin(np.abs(skel - tt)))
            if abs(float(skel[j]) - tt) <= BEAT_SNAP_TO_KICK_SEC:
                tt = float(skel[j])
        out.append(tt)
    marks = np.unique(np.asarray(out, dtype=np.float64))
    if not align:
        return marks
    return align_tracker_to_kick_downbeat(marks, skel)


def residual_report(
    times: np.ndarray,
    anchor: float,
    bpm: float,
    tol: float = EVAL_ONBEAT_TOL,
    t_start: float | None = None,
    t_end: float | None = None,
    metric: str = EVAL_METRIC_VERSION,
) -> ResidualReport:
    t0 = float(anchor)
    lo = float(t_start) if t_start is not None else t0
    hi = float(t_end) if t_end is not None else 1e9
    t = times[(times >= lo - 1e-4) & (times <= hi + 1e-4)]
    if t.size < 4 or bpm <= 0:
        return ResidualReport(
            bpm, 0.0, 9e3, 9e3, 9e3, 9e3, "weak", "too few hits", 0,
            metric=metric, t_start=lo, t_end=hi,
        )
    period = 60.0 / bpm
    n = np.round((t - t0) / period)
    err = t - (t0 + n * period)
    ok = np.abs(err) <= tol * period
    onbeat_pct = float(ok.mean() * 100)

    best_pct = 0.0
    best_off = 0.0
    for off in np.linspace(-0.5, 0.5, 201, endpoint=False):
        a2 = t0 + off * period
        n2 = np.round((t - a2) / period)
        e2 = t - (a2 + n2 * period)
        pct = float((np.abs(e2) <= tol * period).mean() * 100)
        if pct > best_pct:
            best_pct, best_off = pct, float(off)

    e = err[ok] if ok.any() else err
    tt = t[ok] if ok.any() else t
    rms = float(np.sqrt(np.mean(e**2))) if e.size else 9e3
    mid_t = float(np.median(tt)) if tt.size else lo
    early = e[tt <= mid_t] if tt.size else e
    late = e[tt > mid_t] if tt.size else e
    early_rms = float(np.sqrt(np.mean(early**2))) if early.size else rms
    late_rms = float(np.sqrt(np.mean(late**2))) if late.size else rms
    # Unwrapped: round(error) sawtooths after ~0.5 beat, so a 1% tempo
    # error looks flat over a 3-minute window. Fit time against beat index.
    slope = residual_slope_ms_per_min(t, period)
    med = float(np.median(err))

    if abs(slope) > 35.0:
        verdict = "bpm_drift"
        notes = f"slope={slope:.1f}ms/min"
    elif abs(med) > 0.04 * period and abs(slope) < 20.0:
        verdict = "phase_offset"
        notes = f"offset med={med*1000:.1f}ms"
    elif onbeat_pct < EVAL_INGRID_GATE:
        verdict = "weak"
        notes = f"window onbeat={onbeat_pct:.1f}% (need ≥{EVAL_INGRID_GATE:.0f}%)"
    else:
        verdict = "ok"
        notes = (
            f"window onbeat={onbeat_pct:.1f}% n={t.size} "
            f"[{lo:.3f},{hi:.3f}] slope={slope:.1f}ms/min"
        )

    return ResidualReport(
        bpm=float(bpm),
        onbeat_pct=onbeat_pct,
        rms_ms=float(rms * 1000),
        early_rms_ms=float(early_rms * 1000),
        late_rms_ms=float(late_rms * 1000),
        residual_slope_ms_per_min=slope,
        verdict=verdict,
        notes=notes,
        n_hits=int(t.size),
        best_phase_pct=best_pct,
        best_phase_offset_beats=best_off,
        metric=metric,
        t_start=lo,
        t_end=hi,
    )


def grid_error_ms(t_kick: float, anchor: float, bpm: float) -> float:
    period = 60.0 / bpm
    n = round((t_kick - anchor) / period)
    return float((t_kick - (anchor + n * period)) * 1000.0)


def _cluster_ioi(gaps: np.ndarray) -> float:
    """Median gap of the main kick cluster, skipping dropped-beat gaps."""
    gaps = np.asarray(gaps, dtype=np.float64)
    gaps = gaps[(gaps > 0.28) & (gaps < 2.0)]
    if gaps.size < 6:
        return 0.0
    med = float(np.median(gaps))
    if med <= 1e-3:
        return 0.0
    close = gaps[np.abs(gaps - med) / med <= 0.18]
    if close.size >= 6:
        med = float(np.median(close))
    half = med * 0.5
    if half > 0.28:
        lower = gaps[np.abs(gaps - half) / half <= 0.18]
        if lower.size >= 6 and lower.size > close.size:
            med = float(np.median(lower))
    return float(med)


def felt_kick_bpm(kicks: np.ndarray) -> float:
    """BPM of the sustained kick train.

    A skipped kick (about twice the gap) does not slow the estimate.
    When the later half of the train disagrees with the opening, follow
    the later half: that is the span a constant grid can still sit on.
    """
    kicks = np.asarray(kicks, dtype=np.float64)
    kicks = kicks[np.isfinite(kicks)]
    if kicks.size < 8:
        return 0.0
    ioi = _cluster_ioi(np.diff(kicks))
    if ioi <= 0:
        return 0.0
    mid = float(np.median(kicks))
    late_ioi = _cluster_ioi(np.diff(kicks[kicks >= mid]))
    if late_ioi > 0:
        late = 60.0 / late_ioi
        whole = 60.0 / ioi
        if abs(late - whole) / whole > 0.008:
            ioi = late_ioi
    return 60.0 / ioi


def _rel(a: float, b: float) -> float:
    if b <= 1e-6:
        return 99.0
    return abs(float(a) - float(b)) / float(b)


def resolve_half_time(
    bpm: float,
    kicks: np.ndarray,
    marks: np.ndarray,
) -> float:
    """Lock the kick train when that tempo sits inside 80–180.

    Hats running twice as fast are a subdivision. Stretching each of them
    onto its own grid line is the wobble. A kick slower than 80 (1-and-3
    at a quarter near 140) stays on the measured quarter. Four-on-the-floor
    whose kicks already match the measured pulse is left on that pulse.
    """
    _ = marks
    if bpm <= 0:
        return float(bpm)
    felt = felt_kick_bpm(kicks)
    if felt <= 0:
        return float(bpm)
    in_band = BPM_SELECT_MIN <= felt <= BPM_SELECT_MAX
    # Measured pulse is the hat rate; the kick is the felt beat.
    if in_band and _rel(bpm, 2.0 * felt) <= 0.12 and _rel(bpm, felt) > 0.25:
        return float(felt)
    # Measurement came back at half time, but the kicks are on the quarter.
    if (
        in_band
        and bpm * 2.0 <= BPM_SELECT_MAX
        and _rel(felt, bpm * 2.0) <= 0.12
        and _rel(felt, bpm) > 0.25
    ):
        return float(felt)
    return float(bpm)


def align_tracker_to_kick_downbeat(
    times: np.ndarray, kicks: np.ndarray
) -> np.ndarray:
    """Pulse and 'which beat is 1' are separate.

    A slow-tempo tracker often sits on the backbeat. Those hits are half
    a kick apart from the downbeat, so scoring them against the kick anchor
    reads empty. Keep the hits that already land on a kick, or move a
    backbeat-only track onto the kick train. Kicks slower than 80 are not
    the felt beat (the quarter still is), so this leaves them alone.
    """
    times = np.asarray(times, dtype=np.float64)
    kicks = np.asarray(kicks, dtype=np.float64)
    kicks = kicks[np.isfinite(kicks)]
    felt = felt_kick_bpm(kicks)
    if times.size < 4 or not (BPM_SELECT_MIN <= felt <= BPM_SELECT_MAX):
        return times
    period = 60.0 / felt
    dist = np.empty(times.size, dtype=np.float64)
    for i, t in enumerate(times):
        j = int(np.argmin(np.abs(kicks - float(t))))
        dist[i] = float(kicks[j]) - float(t)
    on = np.abs(dist) <= 0.22 * period
    half = np.abs(np.abs(dist) - 0.5 * period) <= 0.20 * period
    if int(on.sum()) >= 6 and float(on.mean()) >= 0.35 and (
        float(half.mean()) >= 0.25 or float(on.mean()) < 0.85
    ):
        return np.unique(times[on])
    if float(half.mean()) >= 0.6 and int(half.sum()) >= 6:
        med = float(np.median(dist[half]))
        shifted: list[float] = []
        for t, is_half in zip(times, half):
            if not bool(is_half):
                continue
            target = float(t) + med
            j = int(np.argmin(np.abs(kicks - target)))
            if abs(float(kicks[j]) - target) <= 0.22 * period:
                shifted.append(float(kicks[j]))
        if len(shifted) >= 6:
            return np.unique(np.asarray(shifted, dtype=np.float64))
    return times


def coherent_grid_times(
    marks: np.ndarray,
    anchor: float,
    period: float,
    end_sec: float,
) -> np.ndarray:
    """One source time per locked beat.

    A tracker hit halfway between beats is not its own slot: stretching that
    short slice to a full beat is the audible stall, and the following long
    gap is the sudden rush. Missing beats are filled from the neighboring
    tempo instead of squeezing two beats into one slot.
    """
    anchor = float(anchor)
    period = float(period)
    end = float(end_sec)
    if period <= 1e-4 or end <= anchor:
        return np.asarray([anchor], dtype=np.float64)
    n_last = int(np.floor((end - anchor) / period + 1e-6))
    n_last = max(n_last, 1)
    chosen: dict[int, float] = {}
    for t in np.asarray(marks, dtype=np.float64):
        i = int(np.round((float(t) - anchor) / period))
        if i < 0 or i > n_last:
            continue
        ideal = anchor + i * period
        prev = chosen.get(i)
        if prev is None or abs(float(t) - ideal) < abs(prev - ideal):
            chosen[i] = float(t)
    chosen[0] = anchor
    keys = sorted(chosen)
    times = np.empty(n_last + 1, dtype=np.float64)
    for i in range(n_last + 1):
        if i in chosen:
            times[i] = chosen[i]
            continue
        prev_keys = [k for k in keys if k < i]
        next_keys = [k for k in keys if k > i]
        prev_i = prev_keys[-1] if prev_keys else None
        next_i = next_keys[0] if next_keys else None
        if prev_i is None and next_i is not None:
            times[i] = chosen[next_i] - (next_i - i) * period
        elif next_i is None and prev_i is not None:
            step = period
            if len(prev_keys) >= 2:
                a, b = prev_keys[-2], prev_keys[-1]
                step = (chosen[b] - chosen[a]) / max(1, b - a)
            times[i] = chosen[prev_i] + (i - prev_i) * step
        elif prev_i is not None and next_i is not None:
            frac = (i - prev_i) / float(next_i - prev_i)
            times[i] = chosen[prev_i] + frac * (chosen[next_i] - chosen[prev_i])
        else:
            times[i] = anchor + i * period
    times = np.clip(times, 0.0, end)
    for i in range(1, times.size):
        if times[i] <= times[i - 1] + 1e-4:
            times[i] = min(end, times[i - 1] + 1e-4)
    return times


def plan_beat_sources(
    marks: np.ndarray,
    anchor: float,
    period: float,
    end_sec: float,
) -> np.ndarray:
    """One source time per locked beat, after removing a constant phase.

    Rounding a train that sits half a beat off the anchor folds every other
    hit onto the same line and leaves a double-length slot. That slot is a
    ~100% plan deviation, the 25% gate refuses the whole take, and the file
    comes back identical to the source. The phase is a shift of the bar,
    not a beat that is half as long.
    """
    marks = np.asarray(marks, dtype=np.float64)
    marks = marks[np.isfinite(marks)]
    if marks.size:
        marks = np.unique(np.round(marks, 5))
    anchor = float(anchor)
    period = float(period)
    end = float(end_sec)
    if period <= 1e-4 or marks.size < 4 or end <= anchor:
        return coherent_grid_times(marks, anchor, period, end)
    rel = (marks - anchor) / period
    phase = np.mod(rel, 1.0)
    ang = phase * (2.0 * np.pi)
    off = float(np.arctan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang)))))
    off = (off / (2.0 * np.pi)) % 1.0
    idx = np.round(rel - off).astype(int)
    chosen: dict[int, float] = {}
    for t, i in zip(marks, idx):
        i = int(i)
        ideal = anchor + (i + off) * period
        prev = chosen.get(i)
        if prev is None or abs(float(t) - ideal) < abs(prev - ideal):
            chosen[i] = float(t)
    keys = sorted(k for k, t in chosen.items() if t <= end + period)
    if len(keys) < 2:
        return coherent_grid_times(marks, anchor, period, end)
    i0, i1 = keys[0], keys[-1]
    times = np.empty(i1 - i0 + 1, dtype=np.float64)
    for i in range(i0, i1 + 1):
        if i in chosen:
            times[i - i0] = chosen[i]
            continue
        prev_keys = [k for k in keys if k < i]
        next_keys = [k for k in keys if k > i]
        pk, nk = prev_keys[-1], next_keys[0]
        frac = (i - pk) / float(nk - pk)
        times[i - i0] = chosen[pk] + frac * (chosen[nk] - chosen[pk])
    for i in range(1, times.size):
        if times[i] < times[i - 1] + 0.45 * period:
            times[i] = times[i - 1] + period
    return np.clip(times, 0.0, max(end, float(times[-1])))


def sparsify_to_full_beat(
    marks: np.ndarray,
    period: float,
    anchor: float | None = None,
) -> np.ndarray:
    """Drop onsets that sit inside one locked beat.

    A kick and the hit a half beat later are one slot. Stretching that
    360 ms gap out to a full 81 BPM beat is the freeze: the stretcher holds
    a near-silent frame, then jumps. Swing, whose short gap plus the next
    gap spans about two beats, is left alone.
    """
    period = float(period)
    t = np.asarray(marks, dtype=np.float64)
    t = t[np.isfinite(t)]
    if t.size == 0 or period <= 1e-4:
        return t
    t = np.unique(np.round(np.sort(t), 5))
    if t.size < 3:
        return t

    def _phase_dist(tt: float) -> float:
        if anchor is None:
            return 0.0
        p = ((float(tt) - float(anchor)) / period) % 1.0
        return float(min(p, 1.0 - p))

    guard = 0
    while t.size >= 3 and guard < t.size + 2:
        guard += 1
        gaps = np.diff(t)
        short = np.where(gaps < 0.72 * period)[0]
        if short.size == 0:
            break
        dropped = False
        for i in short:
            i = int(i)
            if i + 2 >= t.size:
                prev = float(t[i] - t[i - 1]) if i > 0 else period
                if 0.72 * period <= prev <= 1.25 * period:
                    t = np.delete(t, i + 1)
                    dropped = True
                break
            # Two onsets inside a single beat, not a swung pair of beats.
            if float(t[i + 2] - t[i]) > 1.25 * period:
                continue
            drop = i + 1
            if anchor is not None and _phase_dist(float(t[i])) > _phase_dist(
                float(t[i + 1])
            ):
                drop = i
            t = np.delete(t, drop)
            dropped = True
            break
        if not dropped:
            break
    return t


def planning_anchor(anchor: float, marks: np.ndarray, period: float) -> float:
    """Move a claim that sits half a beat off the train onto the train.

    Planning at 12.435 while the full-beat hits sit near 12.05 pulls every
    kick across a half beat. That is the wrong phase, not a tempo fix.
    A claim already on the train is returned unchanged.
    """
    anchor = float(anchor)
    period = float(period)
    marks = np.asarray(marks, dtype=np.float64)
    marks = marks[np.isfinite(marks)]
    if marks.size < 4 or period <= 1e-4:
        return anchor
    rel = np.mod((marks - anchor) / period, 1.0)
    ang = rel * (2.0 * np.pi)
    off = float(np.arctan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang)))))
    off = off / (2.0 * np.pi)
    if off > 0.5:
        off -= 1.0
    if abs(off) < 0.30:
        return anchor
    proposed = anchor + off * period
    j = int(np.argmin(np.abs(marks - proposed)))
    if abs(float(marks[j]) - proposed) <= 0.22 * period:
        return float(marks[j])
    return float(proposed)


def beat_markers_for_lock(
    beats: np.ndarray,
    first_drum: float,
    end_sec: float,
) -> np.ndarray:
    """Monotonic measured-beat markers covering [first_drum, end_sec]."""
    if beats.size == 0:
        return np.asarray([first_drum], dtype=np.float64)
    marks = beats[(beats >= first_drum - 1e-4) & (beats <= end_sec + 1.0)]
    if marks.size == 0 or abs(float(marks[0]) - first_drum) > 0.05:
        marks = np.sort(np.concatenate([np.asarray([first_drum]), marks]))
    else:
        marks = marks.copy()
        marks[0] = first_drum
    # de-dup nearly identical
    keep = [float(marks[0])]
    for t in marks[1:]:
        if float(t) - keep[-1] > 0.12:
            keep.append(float(t))
    return np.asarray(keep, dtype=np.float64)


def residual_slope_ms_per_min(times: np.ndarray, period: float) -> float:
    """Milliseconds of grid drift per minute of music.

    Beat index comes from rounding each gap to a whole number of candidate
    periods, so a pre-trigger a few milliseconds early does not count as its
    own beat, and a wrapped ``round(t/period)`` error cannot hide a slow drift.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.size < 8 or period <= 0:
        return 0.0
    gaps = np.diff(t)
    steps = np.round(gaps / period)
    steps = np.where(steps < 1.0, 0.0, steps)
    if float(np.sum(steps)) < 4.0:
        return 0.0
    n = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(steps)])
    coef = _robust_period(n, t, period)
    if coef <= 1e-6:
        return 0.0
    rate = (coef - period) / coef
    return float(rate * 1000.0 * 60.0)


def _robust_period(n: np.ndarray, t: np.ndarray, period: float) -> float:
    """Seconds per beat index, with a single short gap dropped.

    One pre-trigger must not look like a drifting tempo. A real 1% period
    error stays in every point, so the refit still sees it.
    """
    slope, intercept = np.polyfit(n, t, 1)
    resid = t - (slope * n + intercept)
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med))) + 1e-6
    keep = np.abs(resid - med) <= max(0.025, 6.0 * mad)
    if int(keep.sum()) >= 8 and int(keep.sum()) < t.size:
        slope = float(np.polyfit(n[keep], t[keep], 1)[0])
    else:
        slope = float(slope)
    _ = period
    return slope


def robust_interval_bpm(marks: np.ndarray) -> float:
    """BPM from beat-index regression, not a gap median.

    A plain median (and the old 0.30–0.70 s filter) shifts about 1% when
    hihat pre-triggers or alternating offbeat gaps dominate the sample.
    Adjacent gaps are indexed in candidate periods first, then time is fit
    against that index. No ±1.5 BPM walk.
    """
    t = np.asarray(marks, dtype=np.float64)
    if t.size < 4:
        return 0.0
    gaps = np.diff(t)
    lo = 60.0 / BPM_SELECT_MAX
    hi = 60.0 / BPM_SELECT_MIN
    # Also keep two-beat spans; a single offbeat gap is outside the band.
    pair = (gaps[:-1] + gaps[1:]) * 0.5 if gaps.size >= 2 else gaps
    band = pair[(pair >= lo) & (pair <= hi)]
    if band.size < 3:
        band = gaps[(gaps >= lo) & (gaps <= hi)]
    if band.size < 3:
        return 0.0
    period0 = float(np.median(band))
    steps = np.round(gaps / period0)
    steps = np.where(steps < 1.0, 0.0, steps)
    if float(np.sum(steps)) < 4.0:
        return float(60.0 / period0)
    n = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(steps)])
    coef = float(np.polyfit(n, t, 1)[0])
    if coef <= 1e-4:
        return 0.0
    bpm = 60.0 / coef
    if bpm < BPM_SELECT_MIN or bpm > BPM_SELECT_MAX:
        return float(60.0 / period0)
    return float(bpm)


def measure_bpm_from_beats(marks: np.ndarray) -> float:
    """Interval BPM used by the lock. Does not polish ±1.5 around the median."""
    return robust_interval_bpm(marks)


def _local_max_peaks(strength: np.ndarray, freqs: np.ndarray) -> list[tuple[float, float]]:
    peaks: list[tuple[float, float]] = []
    for i in range(1, len(strength) - 1):
        height = float(strength[i])
        if height <= 0.0 or not np.isfinite(freqs[i]):
            continue
        if height >= float(strength[i - 1]) and height > float(strength[i + 1]):
            peaks.append((float(freqs[i]), height))
    peaks.sort(key=lambda item: item[1], reverse=True)
    return peaks


def tempogram_bpm_peaks(
    y_mono: np.ndarray,
    sr: int,
    n_peaks: int = 4,
    perc: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Percussive tempogram peaks from half-tempo through double-tempo.

    ``perc`` must already be the percussive layer of this ``y_mono`` at
    ``sr``. Callers that omit it run that separation themselves.
    """
    if y_mono.size < int(sr):
        return []
    if perc is None:
        perc = librosa.effects.percussive(y_mono, margin=STRICT_HPSS_MARGIN)
    hop = 512
    oenv = librosa.onset.onset_strength(y=perc, sr=sr, hop_length=hop)
    if oenv.size == 0 or float(np.max(oenv)) < 1e-8:
        return []
    tg = librosa.feature.tempogram(onset_envelope=oenv, sr=sr, hop_length=hop)
    ac = np.mean(tg, axis=1)
    freqs = librosa.tempo_frequencies(len(ac), hop_length=hop, sr=sr)
    wide = (
        np.isfinite(freqs)
        & (freqs >= BPM_SELECT_MIN * 0.5)
        & (freqs <= BPM_SELECT_MAX * 2.0)
    )
    strength = np.where(wide, ac, 0.0)
    return _local_max_peaks(strength, freqs)[: max(n_peaks * 3, n_peaks)]


def fold_half_double(bpm: float, reference_bpm: float) -> float:
    """Pick bpm, bpm/2, or 2·bpm.

    Octave switch happens only when the folded value sits near ``reference``.
    A ~1% neighbor is left alone, so a biased interval cannot swallow a
    tempogram peak (143.5 must not be rewritten as 145.1).
    """
    if bpm <= 0.0 or reference_bpm <= 0.0:
        return float(bpm)
    options = [float(bpm)]
    for factor in (0.5, 2.0):
        cand = float(bpm) * factor
        if BPM_SELECT_MIN <= cand <= BPM_SELECT_MAX:
            options.append(cand)
    best = min(options, key=lambda c: abs(float(np.log(c / reference_bpm))))
    if abs(best - reference_bpm) / reference_bpm <= 0.08:
        return float(best)
    if BPM_SELECT_MIN <= float(bpm) <= BPM_SELECT_MAX:
        return float(bpm)
    return float(best)


def _dedupe_bpms(values: list[float], tol: float = 0.08) -> list[float]:
    kept: list[float] = []
    for value in sorted(float(v) for v in values if v and v > 0):
        if all(abs(value - prev) > tol for prev in kept):
            kept.append(value)
    return kept


def _agreement(rep: ResidualReport) -> float:
    """Phase-invariant hit rate, minus drift. Wrong period loses on slope."""
    hit = max(float(rep.onbeat_pct), float(rep.best_phase_pct))
    return hit - 0.12 * abs(float(rep.residual_slope_ms_per_min))


def select_bpm_from_marks(
    marks: np.ndarray,
    anchor: float,
    t_start: float,
    t_end: float,
    extra_candidates: list[float] | None = None,
    kick_times: np.ndarray | None = None,
) -> tuple[float, ResidualReport, list[tuple[float, float]]]:
    """Choose one constant BPM from the interval regression and extra peaks.

    Each candidate is refined by at most ``BPM_REFINE_RADIUS`` (not ±1.5).
    Kick onsets outweigh beat marks when they agree with a period, because
    cumbia hihats pull ``beat_track`` without moving the kick.
    """
    interval = robust_interval_bpm(marks)
    raw: list[float] = []
    if interval > 0:
        raw.append(interval)
    if extra_candidates:
        raw.extend(float(v) for v in extra_candidates if v and v > 0)
    reference = interval if interval > 0 else (raw[0] if raw else 0.0)
    folded: list[float] = []
    for bpm in raw:
        folded.append(fold_half_double(bpm, reference if reference > 0 else bpm))
        if BPM_SELECT_MIN <= bpm <= BPM_SELECT_MAX:
            folded.append(bpm)
    centers = _dedupe_bpms(folded)
    if not centers:
        empty = residual_report(marks, anchor, 1.0, t_start=t_start, t_end=t_end)
        return 0.0, empty, []

    kicks = (
        np.asarray(kick_times, dtype=np.float64)
        if kick_times is not None
        else np.asarray([], dtype=np.float64)
    )
    use_kicks = bool(kicks.size >= 8)

    def score_at(bpm: float) -> tuple[float, ResidualReport]:
        beat_rep = residual_report(
            marks, anchor, bpm, t_start=t_start, t_end=t_end
        )
        beat_s = _agreement(beat_rep)
        if not use_kicks:
            return beat_s, beat_rep
        kick_rep = residual_report(
            kicks, anchor, bpm, t_start=t_start, t_end=t_end
        )
        # Low kick agreement means this period missed the kick, not that
        # kicks are unusable. Dropping them here let a hihat-biased 145 win.
        return 0.7 * _agreement(kick_rep) + 0.3 * beat_s, beat_rep

    ranked: list[tuple[float, float]] = []
    best_key = (-1e18, centers[0])
    for center in centers:
        lo = max(BPM_SELECT_MIN, center - BPM_REFINE_RADIUS)
        hi = min(BPM_SELECT_MAX, center + BPM_REFINE_RADIUS)
        local_best = (-1e18, center)
        grid = np.arange(lo, hi + BPM_REFINE_STEP * 0.5, BPM_REFINE_STEP)
        for bpm in grid:
            score, _rep = score_at(float(bpm))
            if score > local_best[0]:
                local_best = (score, float(bpm))
        ranked.append(local_best)
        if local_best[0] > best_key[0]:
            best_key = local_best
    ranked.sort(key=lambda item: item[0], reverse=True)
    chosen = float(round(best_key[1] * 100.0) / 100.0)
    official = residual_report(
        marks, anchor, chosen, t_start=t_start, t_end=t_end
    )
    table = [(round(bpm, 2), round(score, 2)) for score, bpm in ranked[:6]]
    return chosen, official, table


def local_stretch_hurts(ratios: np.ndarray) -> tuple[bool, float]:
    """Whether any locked beat would move enough to sound worse than no stretch.

    P95 can hide one stall. A single half-slot or a doubled gap is the
    v3 complaint, and it loses to the unstretched take.
    """
    r = np.asarray(ratios, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return False, 0.0
    worst = float(np.max(np.abs(r - 1.0)) * 100.0)
    return worst > LISTENING_LOCAL_MAX_PCT, worst


def prelock_decision(onbeat_pct: float, slope_ms_per_min: float) -> tuple[bool, str]:
    """Hard gate on the unstretched source. Stretch is not evidence."""
    reasons: list[str] = []
    if float(onbeat_pct) < EVAL_INGRID_GATE:
        reasons.append(
            f"锁前入格 {float(onbeat_pct):.1f}% < {EVAL_INGRID_GATE:.0f}%"
        )
    if abs(float(slope_ms_per_min)) > SLOPE_BPM_WRONG:
        reasons.append(
            f"残差斜率 {float(slope_ms_per_min):.1f} ms/min 显示 BPM 不对"
        )
    if reasons:
        return False, "；".join(reasons)
    return True, "锁前入格与斜率通过"


def bot_rename_allowed(
    pre_lock_onbeat: float | None,
    post_pump_p95: float | None,
    pre_lock_slope: float | None = None,
) -> bool:
    """``bot_`` only after the source passed the lock, and the render pumps ≤10%.

    Post-stretch in-grid is not an input. A wrong BPM rubberbanded onto its
    own grid used to read 100% here.
    """
    if pre_lock_onbeat is None or post_pump_p95 is None or pre_lock_slope is None:
        return False
    ok, _reason = prelock_decision(float(pre_lock_onbeat), float(pre_lock_slope))
    return bool(ok and float(post_pump_p95) <= EVAL_PUMP_GATE)


def choose_anchor_and_bpm(
    y_mono: np.ndarray,
    sr: int,
    kick_hint_sec: float | None = 14.76,
    window_sec: float = 200.0,
) -> TrackAnalysis:
    _ = window_sec
    y_mono, sr = pulse_view(y_mono, sr)
    duration = len(y_mono) / float(sr)
    hint = float(kick_hint_sec) if kick_hint_sec and kick_hint_sec > 0 else 14.76
    hint = float(np.clip(hint, 0.05, max(0.05, duration - 0.05)))
    ban = ",".join(BANNED_ANCHOR_SOURCES)

    perc = librosa.effects.percussive(y_mono, margin=STRICT_HPSS_MARGIN)
    skel = strict_kick_skeleton(y_mono, sr, perc=perc)
    # Hint stays discarded, and the skeleton is rebuilt inside the detector.
    # perc is the separation just made on this pulse view, so this call does
    # not run HPSS again. The checker still passes audio only.
    first = float(detect_first_drum(y_mono, sr, perc=perc))
    if groove_onset(skel) is not None:
        skel = _drop_pre_groove(skel, first)
    verse, _ = _energy_peak_near(kick_band(perc, sr), sr, hint, 0.28)
    peaks = tempogram_bpm_peaks(y_mono, sr, perc=perc)
    prior = peaks[0][0] if peaks else 120.0
    if prior > BPM_SELECT_MAX:
        prior *= 0.5
    elif prior < BPM_SELECT_MIN:
        prior *= 2.0
    beats = measured_beats(y_mono, sr, start_bpm=prior, perc=perc)
    marks = beat_markers_for_lock(beats, first, EVAL_END_SEC)
    # Phase origin = first drum (grid starts at first drum per HP)
    t0 = float(first)
    bpm, res, table = select_bpm_from_marks(
        marks,
        t0,
        first,
        EVAL_END_SEC,
        extra_candidates=[p[0] for p in peaks],
        kick_times=skel,
    )
    if bpm > 0 and abs(prior - bpm) > 0.4:
        beats = measured_beats(y_mono, sr, start_bpm=bpm, perc=perc)
        retraced = beat_markers_for_lock(beats, first, EVAL_END_SEC)
        if retraced.size >= 4:
            marks = retraced
            res = residual_report(marks, t0, bpm, t_start=first, t_end=EVAL_END_SEC)
    if bpm <= 0:
        bpm = robust_interval_bpm(marks)
        res = residual_report(marks, t0, bpm if bpm > 0 else 1.0, t_start=first, t_end=EVAL_END_SEC)
    # Half/double is after the pulse is chosen, not inside the detector.
    lifted = resolve_half_time(bpm, skel, marks)
    if bpm > 0 and abs(lifted - bpm) > 0.4:
        bpm = float(lifted)
        beats = measured_beats(y_mono, sr, start_bpm=bpm, perc=perc)
        retraced = beat_markers_for_lock(beats, first, EVAL_END_SEC)
        if retraced.size >= 4:
            marks = retraced
        res = residual_report(marks, t0, bpm, t_start=first, t_end=EVAL_END_SEC)

    # Same selector as the lock, over every beat after the first drum.
    # The scored window above still stops at 3:02. Half/double stays after.
    full_beats = measured_beats(y_mono, sr, start_bpm=bpm if bpm > 0 else prior, perc=perc)
    full_marks = beat_markers_for_lock(full_beats, first, duration)
    full_pulse, _, _ = select_bpm_from_marks(
        full_marks,
        t0,
        first,
        duration,
        extra_candidates=[p[0] for p in peaks],
        kick_times=skel,
    )
    if full_pulse <= 0:
        full_pulse = robust_interval_bpm(full_marks)
    full_pulse = resolve_half_time(full_pulse, skel, full_marks)
    whole_bpm = bpm_lock_cell(full_pulse)

    err6 = grid_error_ms(first, t0, bpm if bpm > 0 else 1.0)
    err14 = grid_error_ms(verse, t0, bpm if bpm > 0 else 1.0)
    beats_apart = (verse - first) * (bpm if bpm > 0 else 1.0) / 60.0
    phase_relation = (
        f"first_drum={first:.4f}s (grid start); verse_kick={verse:.4f}s; "
        f"eval_end={EVAL_END_SEC:.1f}s (3:02); Δverse-first≈{beats_apart:.3f} beats @{bpm:.2f}; "
        f"grid_err first={err6:.1f}ms verse={err14:.1f}ms; "
        f"same 4/4 grid — intro before first_drum / breakdown after 3:02 not scored."
    )
    interval = robust_interval_bpm(marks)
    gate_ok, gate_reason = prelock_decision(
        res.onbeat_pct, res.residual_slope_ms_per_min
    )
    hd = (
        f"BPM={bpm:.2f} interval={interval:.2f} candidates={table} "
        f"t0=first_drum@{t0:.4f} window_onbeat={res.onbeat_pct:.1f}% "
        f"slope={res.residual_slope_ms_per_min:.1f}ms/min n={res.n_hits} "
        f"prelock={'pass' if gate_ok else 'reject'} ({gate_reason})"
    )
    # Predicted pump from marker gaps. Not a substitute for the pre-lock gate.
    gaps = np.diff(marks)
    period = 60.0 / bpm if bpm > 0 else 1.0
    pump_pred = (
        float(np.percentile(np.abs(gaps / period - 1.0) * 100.0, 95))
        if gaps.size and bpm > 0
        else 0.0
    )
    conf = float(np.clip(res.onbeat_pct / 100.0, 0, 1))
    notes = (
        f"metric={EVAL_METRIC_VERSION} gate=window[{first:.3f},{EVAL_END_SEC:.1f}] "
        f"测算拍子 in-grid≥{EVAL_INGRID_GATE:.0f}% | BPM={bpm:.2f} | "
        f"pre_window_onbeat={res.onbeat_pct:.1f}% "
        f"pre_lock_slope={res.residual_slope_ms_per_min:.1f} "
        f"full_track_bpm={whole_bpm:.2f} "
        f"pump_pred={pump_pred:.2f}% | "
        f"{hd} | {phase_relation} | banned_unused=[{ban}]"
    )
    return TrackAnalysis(
        anchor_sec=float(t0),
        anchor_kind="kick",
        measured_bpm=float(bpm),
        bpm_confidence=float(conf),
        duration_sec=float(duration),
        candidate_bpms=table or ([(bpm, conf)] if bpm > 0 else []),
        half_double_decision=hd,
        residual=res,
        skeleton_times=skel,
        measured_beats=marks,
        first_kick_sec=float(first),
        verse_kick_sec=float(verse),
        first_kick_grid_err_ms=float(err6),
        eval_end_sec=float(EVAL_END_SEC),
        phase_relation=phase_relation,
        notes=notes,
        full_track_bpm=float(whole_bpm),
    )


def mono_channel(audio: np.ndarray) -> np.ndarray:
    """First channel. Layout may be (samples,) or (channels, samples)."""
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 1:
        return y
    if y.shape[0] <= 8 and y.shape[0] < y.shape[1]:
        return np.ascontiguousarray(y[0])
    return np.ascontiguousarray(y[:, 0])


def rendered_first_drum(audio: np.ndarray, sr: int) -> float:
    """First drum heard on the file we actually hand back.

    The grid anchor used to build the stretch is a different time. Writing
    that anchor into ``first_drum_sec`` is how a finished take claimed
    12.435 while a fresh detect on the same samples returned 12.054.
    """
    return float(detect_first_drum(mono_channel(audio), int(sr)))


def analyze_track(
    y_mono: np.ndarray,
    sr: int,
    anchor_hint_sec: float | None = 14.76,
) -> TrackAnalysis:
    return choose_anchor_and_bpm(y_mono, sr, kick_hint_sec=anchor_hint_sec)


def self_check_rigid_grid(
    y_mono: np.ndarray,
    sr: int,
    anchor_sec: float,
    bpm: float,
    anchor_kind: str = "kick",
    t_start: float | None = None,
    t_end: float | None = None,
) -> ResidualReport:
    _ = anchor_kind
    beats = measured_beats(y_mono, sr, start_bpm=bpm)
    first = float(t_start) if t_start is not None else float(anchor_sec)
    end = float(t_end) if t_end is not None else EVAL_END_SEC
    marks = beat_markers_for_lock(beats, first, end)
    return residual_report(marks, anchor_sec, bpm, t_start=first, t_end=end)


# Back-compat
def build_downbeat_skeleton(
    y_mono: np.ndarray, sr: int, anchor: float, kind: str = "kick"
) -> np.ndarray:
    _ = anchor, kind
    return measured_beats(y_mono, sr)
