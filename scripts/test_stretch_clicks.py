#!/usr/bin/env python3
"""Splice clicks vs Jump lock. Listening holes are the gate, not in-grid."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.analyze import (  # noqa: E402
    prelock_decision,
    residual_slope_ms_per_min,
)
from app.engine import (  # noqa: E402
    _lock_stretch_beats,
    _render_monotonic_take,
    _render_relocated_beats,
    _retim_preserve_ends,
    _stretch_to_length,
    _time_stretch_pitch_locked,
    count_freeze_glitches,
    count_splice_ticks,
    plan_lock_groups,
    repair_splice_ticks,
    stabilize_by_beatlock,
)


def _old_linear_splice(y: np.ndarray, sr: int, bounds: np.ndarray, period: float) -> np.ndarray:
    """The previous beat join: 6 ms linear fade, then a hard trim or zero pad."""
    fade = int(0.006 * sr)
    desired = int(round(period * sr))
    pieces: list[np.ndarray] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = y[int(a) : int(b)]
        if len(seg) < 32:
            continue
        stretch_len = desired + (fade if pieces else 0)
        st = _stretch_to_length(seg, sr, stretch_len)
        if pieces and fade > 1:
            prev = pieces[-1]
            ov = min(fade, len(prev), len(st))
            ramp = np.linspace(0.0, 1.0, ov, dtype=np.float32)
            prev[-ov:] = prev[-ov:] * (1 - ramp) + st[:ov] * ramp
            st = st[ov:]
            if len(st) > desired:
                st = st[:desired]
            elif len(st) < desired:
                st = np.pad(st, (0, desired - len(st)))
        pieces.append(st.astype(np.float32))
    return np.concatenate(pieces)


def test_phase_ticks_are_rejected_and_new_join_is_quiet() -> None:
    sr = 22050
    period = 60.0 / 140.0
    n_beats = 10
    dur = period * n_beats
    n = int(dur * sr)
    tt = np.arange(n) / sr
    # Sustained tone: opposite-phase grains tick if the fade is a hard 6 ms join.
    y = (0.22 * np.sin(2 * np.pi * 220.0 * tt)).astype(np.float32)
    bounds = np.arange(0, n_beats + 1) * period * sr
    bounds[-1] = n
    # Jitter the source cuts the way a real beat tracker does.
    jitter = np.array([0, 40, -30, 55, -20, 35, -45, 25, -15, 10, 0])
    bounds = np.clip(bounds + jitter, 0, n - 1)
    bounds[0] = 0
    bounds[-1] = n
    old = _old_linear_splice(y, sr, bounds, period)
    old_ticks = count_splice_ticks(old, sr)
    src = bounds / sr
    dest = np.arange(n_beats + 1) * period
    new = _lock_stretch_beats(y, True, sr, src, dest)
    new_ticks = count_splice_ticks(new, sr)
    assert old_ticks > 0, old_ticks
    assert new_ticks == 0, new_ticks
    assert new_ticks < old_ticks


def test_low_energy_section_stays_tick_free() -> None:
    """Loud kicks plus a quiet pad. The pad used to be one cut per beat."""
    sr = 22050
    bpm = 129.66
    period = 60.0 / bpm
    n_beats = 16
    n = int(period * n_beats * sr)
    y = np.zeros(n, dtype=np.float32)
    for i in range(n_beats):
        t0 = int(i * period * sr)
        if i < 8:
            length = int(0.04 * sr)
            tt = np.arange(length) / sr
            y[t0 : t0 + length] += (0.8 * np.sin(2 * np.pi * 70 * tt) * np.exp(-tt / 0.012)).astype(
                np.float32
            )
        else:
            length = int(period * sr)
            tt = np.arange(min(length, n - t0)) / sr
            y[t0 : t0 + len(tt)] += (0.05 * np.sin(2 * np.pi * 196 * tt)).astype(np.float32)
    src = np.arange(n_beats + 1) * period
    src[-1] = min(src[-1], (n - 1) / sr)
    new = _lock_stretch_beats(y, True, sr, src, src.copy())
    assert count_splice_ticks(new, sr) == 0


def test_energy_drop_plucks_do_not_click() -> None:
    """Guitar-like breakdown: crest stays high, level drops to about half.

    That is still loud enough to miss a 30% median gate, and a per-beat
    6 ms join clicks. The drop has to be stretched in longer grains.
    """
    sr = 22050
    period = 60.0 / 140.0
    n_loud, n_quiet = 8, 12
    n_beats = n_loud + n_quiet
    length = int((n_beats + 0.25) * period * sr)
    y = np.zeros(length, dtype=np.float32)
    rng = np.random.default_rng(4)
    for i in range(n_beats):
        t0 = int(i * period * sr)
        if i < n_loud:
            span = int(0.04 * sr)
            tt = np.arange(span) / sr
            y[t0 : t0 + span] += (
                0.95 * np.sin(2 * np.pi * 70.0 * tt) * np.exp(-tt / 0.01)
            ).astype(np.float32)
        else:
            span = int(0.11 * sr)
            tt = np.arange(span) / sr
            y[t0 : t0 + span] += (
                0.42 * np.sin(2 * np.pi * (180.0 + 3 * i) * tt) * np.exp(-tt / 0.035)
            ).astype(np.float32)
    src = np.arange(n_beats + 1, dtype=np.float64) * period
    src[1:-1] += rng.normal(0.0, 0.003, n_beats - 1)
    src = np.maximum.accumulate(src)
    src[-1] = min(float(src[-1]), (length - 2) / sr)
    dest = np.arange(n_beats + 1, dtype=np.float64) * period
    new = _lock_stretch_beats(y, True, sr, src, dest)
    new, _filled = repair_splice_ticks(new, sr)
    assert count_splice_ticks(new, sr) == 0


def test_quiet_kicks_stay_on_their_own_beat() -> None:
    """A quieter verse kick is still a kick. Do not fold it into a long grain.

    The kick-free drop after it still merges, and the join stays tick-free.
    Output kick spacing in that verse stays inside the unstretched wobble.
    """
    sr = 22050
    period = 60.0 / 163.05
    n_loud, n_quiet, n_pluck = 24, 8, 10
    n_beats = n_loud + n_quiet + n_pluck
    length = int((n_beats + 0.4) * period * sr)
    y = np.zeros(length, dtype=np.float32)
    kicks: list[float] = []
    for i in range(n_beats):
        t0 = int(round(i * period * sr))
        if i < n_loud + n_quiet:
            amp = 0.95 if i < n_loud else 0.28
            span = int(0.045 * sr)
            tt = np.arange(span) / sr
            y[t0 : t0 + span] += (
                amp * np.sin(2 * np.pi * 70.0 * tt) * np.exp(-tt / 0.012)
            ).astype(np.float32)
            kicks.append(i * period)
        else:
            span = int(0.10 * sr)
            tt = np.arange(span) / sr
            y[t0 : t0 + span] += (
                0.22 * np.sin(2 * np.pi * (190.0 + 2 * i) * tt) * np.exp(-tt / 0.03)
            ).astype(np.float32)
    src = np.arange(n_beats + 1, dtype=np.float64) * period
    src[-1] = min(float(src[-1]), (length - 2) / sr)
    kick_times = np.asarray(kicks, dtype=np.float64)
    merged, low = plan_lock_groups(y, True, sr, src, kick_times=None)
    quiet = range(n_loud, n_loud + n_quiet)
    assert any(low[i] for i in quiet), [round(float(v), 3) for v in low]
    assert any(b - a >= 3 for a, b in merged if a >= n_loud), merged
    groups, _low = plan_lock_groups(y, True, sr, src, kick_times=kick_times)
    for i in quiet:
        assert any(a == i and b == i + 1 for a, b in groups), (i, groups)
    pluck_groups = [(a, b) for a, b in groups if a >= n_loud + n_quiet]
    assert any(b - a >= 4 for a, b in pluck_groups), pluck_groups
    dest = np.arange(n_beats + 1, dtype=np.float64) * period
    out = _lock_stretch_beats(y, True, sr, src, dest, kick_times=kick_times)
    out, _filled = repair_splice_ticks(out, sr)
    assert count_splice_ticks(out, sr) == 0
    step = int(round(period * sr))
    i0 = int(round(n_loud * period * sr))
    head = int(0.04 * sr)
    peaks: list[float] = []
    for k in range(n_quiet):
        sl = np.abs(out[i0 + k * step : i0 + k * step + head])
        if sl.size < 8:
            continue
        peaks.append((i0 + k * step + int(np.argmax(sl))) / sr)
    dev = np.abs(np.diff(peaks) / period - 1.0) * 100.0
    assert dev.size >= 4
    assert float(np.max(dev)) < 9.0, float(np.max(dev))


def test_swung_kicks_land_on_one_grid() -> None:
    """Source gaps of ~315 ms and ~416 ms must come out on one period.

    Leaving those kicks at source length is what dropped post-lock in-grid
    to the teens and made the 21 s jump worse. The rigid hop is the output.
    """
    sr = 22050
    period = 60.0 / 163.05
    n_kick, n_pluck = 16, 8
    n_beats = n_kick + n_pluck
    src_list = [0.0]
    for i in range(n_beats):
        hop = period * (0.86 if i % 2 == 0 else 1.14)
        src_list.append(src_list[-1] + hop)
    src = np.asarray(src_list, dtype=np.float64)
    length = int((src[-1] + 0.2) * sr)
    y = np.zeros(length, dtype=np.float32)
    kicks: list[float] = []
    for i in range(n_beats):
        t0 = int(round(float(src[i]) * sr))
        if i < n_kick:
            span = int(0.04 * sr)
            tt = np.arange(span) / sr
            if t0 < 1 or t0 + span >= length - 1:
                continue
            y[t0 : t0 + span] += (
                0.8 * np.sin(2 * np.pi * 70.0 * tt) * np.exp(-tt / 0.012)
            ).astype(np.float32)
            kicks.append(float(src[i]))
        else:
            span = int(0.09 * sr)
            tt = np.arange(span) / sr
            if t0 < 1 or t0 + span >= length - 1:
                continue
            y[t0 : t0 + span] += (
                0.2 * np.sin(2 * np.pi * 220.0 * tt) * np.exp(-tt / 0.03)
            ).astype(np.float32)
    src[-1] = min(float(src[-1]), (length - 2) / sr)
    dest = np.arange(n_beats + 1, dtype=np.float64) * period
    kick_times = np.asarray(kicks, dtype=np.float64)
    groups, _low = plan_lock_groups(y, True, sr, src, kick_times=kick_times)
    assert all(b - a == 1 for a, b in groups if a < n_kick), groups
    assert any(b - a >= 4 for a, b in groups if a >= n_kick), groups
    out = _lock_stretch_beats(y, True, sr, src, dest, kick_times=kick_times)
    out, _filled = repair_splice_ticks(out, sr)
    assert count_splice_ticks(out, sr) == 0
    step = int(round(period * sr))
    head = int(0.04 * sr)
    peaks: list[float] = []
    for k in range(1, n_kick - 1):
        i0 = k * step
        sl = np.abs(out[i0 : i0 + head])
        if sl.size < 8:
            continue
        peaks.append((i0 + int(np.argmax(sl))) / sr)
    dev = np.abs(np.diff(peaks) / period - 1.0) * 100.0
    assert dev.size >= 8
    assert float(np.max(dev)) < 9.0, (float(np.max(dev)), peaks[:6])


def test_breakdown_length_stays_on_the_grid() -> None:
    """Kick-free audio still ends on the sum of the dest hops."""
    sr = 22050
    period = 0.5
    n_beats = 8
    n = int((n_beats + 0.2) * period * sr)
    tt = np.arange(n) / sr
    y = (0.2 * np.sin(2 * np.pi * 220.0 * tt)).astype(np.float32)
    src = np.arange(n_beats + 1, dtype=np.float64) * period
    dest = [0.0]
    for i in range(n_beats):
        dest.append(dest[-1] + period * (0.8 if i % 2 == 0 else 1.25))
    dest_arr = np.asarray(dest, dtype=np.float64)
    out = _lock_stretch_beats(y, True, sr, src, dest_arr, kick_times=None)
    out, _filled = repair_splice_ticks(out, sr)
    assert count_splice_ticks(out, sr) == 0
    want = int(round(float(dest_arr[-1]) * sr))
    assert abs(len(out) - want) < int(0.05 * sr), (len(out), want)


def test_one_short_gap_does_not_fail_jump_slope() -> None:
    t0 = 6.3873
    period = 60.0 / 129.66
    marks = t0 + np.arange(0, 80) * period
    marks = marks.copy()
    marks[20] = marks[19] + period * 0.82
    slope = residual_slope_ms_per_min(marks, 60.0 / 129.65)
    assert abs(slope) <= 35.0, slope
    # A real 1% fast grid still fails the slope gate.
    fast = t0 + np.arange(0, 80) * (60.0 / 145.10)
    bad = residual_slope_ms_per_min(fast, 60.0 / 143.55)
    assert abs(bad) > 35.0, bad


def _jump_clicks(sr: int = 22050, dur: float = 22.0, bpm: float = 129.66, t0: float = 6.40) -> np.ndarray:
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    period = 60.0 / bpm
    t = t0
    while t < dur - 0.2:
        i0 = int(round(t * sr))
        length = int(0.05 * sr)
        if i0 < 1 or i0 + length >= n - 1:
            break
        tt = np.arange(length) / sr
        y[i0 : i0 + length] += (
            np.sin(2 * np.pi * 70 * tt) * np.exp(-tt / 0.02)
        ).astype(np.float32)
        t += period
    return y


def test_stereo_grains_stay_quiet_and_fast() -> None:
    """Stereo is one stretch per grain, and a short run is not a librosa walk."""
    import time

    sr = 44100
    bpm = 163.0
    period = 60.0 / bpm
    n_beats = 24
    n = int((n_beats + 0.5) * period * sr)
    y = np.zeros((n, 2), dtype=np.float32)
    for i in range(n_beats):
        i0 = int(i * period * sr)
        length = int(0.04 * sr)
        tt = np.arange(length) / sr
        kick = (0.8 * np.sin(2 * np.pi * 70 * tt) * np.exp(-tt / 0.015)).astype(np.float32)
        y[i0 : i0 + length, 0] += kick
        y[i0 : i0 + length, 1] += 0.65 * kick
        y[i0 : i0 + length, 1] += (0.08 * np.sin(2 * np.pi * 880 * tt)).astype(np.float32)
    src = np.arange(n_beats + 1, dtype=np.float64) * period
    # A steady 0.4% grid move still has to stretch; a 0.05% move may copy.
    dest = src * (1.0 / 1.004)
    t0 = time.perf_counter()
    out = _lock_stretch_beats(y, False, sr, src, dest)
    elapsed = time.perf_counter() - t0
    assert out.ndim == 2 and out.shape[1] == 2, out.shape
    assert count_splice_ticks(out, sr) == 0
    assert float(np.max(np.abs(out[:, 0] - out[:, 1]))) > 1e-4
    # Librosa on 24 stereo beats is many seconds. In-process rubberband is not.
    assert elapsed < 3.0, elapsed


def _peak_hz(y: np.ndarray, sr: int) -> float:
    seg = np.asarray(y, dtype=np.float64)
    if seg.size < sr // 5:
        return 0.0
    a = seg.size // 8
    b = seg.size - a
    seg = seg[a:b]
    seg = seg - seg.mean()
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    k = int(np.argmax(spec[1:])) + 1
    a1, b1, c1 = spec[k - 1], spec[k], spec[k + 1]
    denom = a1 - 2.0 * b1 + c1
    delta = 0.5 * (a1 - c1) / denom if abs(denom) > 1e-12 else 0.0
    return float((k + delta) * sr / seg.size)


def test_time_stretch_keeps_pitch() -> None:
    """A slower read must not drop the tone. Pitch scale stays 1."""
    sr = 22050
    dur = 2.0
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = (0.4 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    src = np.array([0.0, dur], dtype=np.float64)
    dest = np.array([0.0, dur * 1.06], dtype=np.float64)
    out = _render_monotonic_take(y, True, sr, src, dest)
    want = int(round(dur * 1.06 * sr))
    assert abs(len(out) - want) <= 2, (len(out), want)
    hz = _peak_hz(out, sr)
    cents = 1200.0 * np.log2(hz / 440.0)
    assert abs(cents) < 8.0, (hz, cents)
    # A local 6% then a flat beat: both stay on 440, and the length matches.
    src2 = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    dest2 = np.array([0.0, 1.06, 2.06], dtype=np.float64)
    out2 = _render_monotonic_take(y, True, sr, src2, dest2)
    early = _peak_hz(out2[: int(1.06 * sr)], sr)
    late = _peak_hz(out2[int(1.06 * sr) :], sr)
    assert abs(1200.0 * np.log2(early / 440.0)) < 8.0, early
    assert abs(1200.0 * np.log2(late / 440.0)) < 8.0, late
    assert abs(len(out2) - int(round(2.06 * sr))) <= 2


def test_long_r3_span_keeps_the_tail() -> None:
    """A span longer than 524288 samples still has its last kicks.

    At 44.1 kHz that limit is 11.89 s. One process() call used to stretch
    only the prefix and leave the rest silent. In-grid can still pass on
    the hits that remain, and the public first-drum detector then locks
    onto a late hit inside the prefix.
    """
    from app.analyze import detect_first_drum

    sr = 44100
    dur = 36.0
    period = 60.0 / 81.55
    n = int(dur * sr)
    assert n > 524288
    y = np.zeros(n, dtype=np.float32)
    kicks: list[float] = []
    t = 0.50
    while t < dur - 0.3:
        i0 = int(round(t * sr))
        span = int(0.03 * sr)
        tt = np.arange(span) / sr
        y[i0 : i0 + span] += (
            np.sin(2 * np.pi * 60.0 * tt) * np.exp(-tt / 0.012)
        ).astype(np.float32)
        kicks.append(t)
        t += period
    ratio = 1.02
    out = _time_stretch_pitch_locked(y, sr, int(round(n * ratio)))
    tail = out[int(30.0 * sr) : int(34.0 * sr)]
    assert float(np.sqrt(np.mean(np.square(tail)))) > 0.02, float(
        np.sqrt(np.mean(np.square(tail)))
    )
    expect = kicks[-1] * ratio
    c = int(round(expect * sr))
    half = int(0.06 * sr)
    window = out[max(0, c - half) : c + half]
    assert float(np.max(np.abs(window))) > 0.2, float(np.max(np.abs(window)))
    first = detect_first_drum(out, sr)
    assert abs(first - kicks[0] * ratio) < 0.08, first


def test_freeze_glitch_gate_catches_a_held_frame() -> None:
    """The 15.9 s hole is a held near-silent frame, not a 12 ms splice tick."""
    sr = 22050
    n = int(2.0 * sr)
    y = (0.2 * np.sin(2 * np.pi * 180.0 * np.arange(n) / sr)).astype(np.float32)
    hold = np.array([0.004, -0.003, 0.002, -0.004], dtype=np.float32)
    i0 = int(0.90 * sr)
    i1 = i0 + int(0.030 * sr)
    for k in range(i0, i1, len(hold)):
        sl = min(len(hold), i1 - k)
        y[k : k + sl] = hold[:sl]
    assert count_freeze_glitches(y, sr) >= 1
    assert count_splice_ticks(y, sr) == 0
    assert count_freeze_glitches(_jump_clicks(), sr) == 0


def test_half_beat_pair_does_not_tear_a_hole() -> None:
    """Two kicks ~360 ms apart stay one beat. The render must not go silent."""
    sr = 22050
    bpm = 81.55
    period = 60.0 / bpm
    dur = 18.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    t = 2.05
    extra = None
    while t < dur - 0.45:
        i0 = int(round(t * sr))
        length = int(0.04 * sr)
        if i0 > 0 and i0 + length < n:
            tt = np.arange(length) / sr
            y[i0 : i0 + length] += (
                np.sin(2 * np.pi * 70 * tt) * np.exp(-tt / 0.015)
            ).astype(np.float32)
        if extra is None and t >= 8.0:
            extra = t + 0.49 * period
            j = int(round(extra * sr))
            if 0 < j and j + length < n:
                tt = np.arange(length) / sr
                y[j : j + length] += (
                    0.9 * np.sin(2 * np.pi * 70 * tt) * np.exp(-tt / 0.015)
                ).astype(np.float32)
        t += period
    result = stabilize_by_beatlock(y, sr)
    out = result.audio[:, 0] if result.audio.ndim == 2 else result.audio
    assert count_splice_ticks(out, sr) == 0
    assert count_freeze_glitches(out, sr) == 0, count_freeze_glitches(out, sr)
    assert result.freeze_glitches == 0
    assert result.pre_lock_onbeat is not None and result.pre_lock_onbeat >= 90.0, result.pre_lock_onbeat
    # That beat still has the kick. A torn grain drops it to ~0.004.
    def _peak(sig: np.ndarray, t0: float, t1: float) -> float:
        a = max(0, int(t0 * sr))
        b = min(len(sig), int(t1 * sr))
        if b <= a:
            return 0.0
        return float(np.max(np.abs(sig[a:b])))

    assert _peak(out, 7.0, 10.0) > 0.2 * _peak(y, 7.0, 10.0)
    # The half-beat pair is still a half beat. Expanding it to a full beat
    # would erase that short gap and leave a stall.
    env_hop = int(0.01 * sr)
    peaks: list[float] = []
    for i in range(env_hop, len(out) - env_hop, env_hop):
        sl = np.abs(out[i : i + int(0.03 * sr)])
        if sl.size < 8 or float(np.max(sl)) < 0.2:
            continue
        at = (i + int(np.argmax(sl))) / sr
        if peaks and at - peaks[-1] < 0.2:
            continue
        peaks.append(at)
    gaps = np.diff(np.asarray(peaks, dtype=np.float64))
    assert gaps.size >= 8
    assert float(np.min(gaps)) < 0.75 * period, gaps
    assert float(np.max(gaps)) < 1.35 * period, gaps


def test_grid_join_is_quieter_than_a_hard_cut() -> None:
    """Two different ratios meet at the grid line without a step.

    Each Rubber Band call used to end on the line. The cut is a click even
    when the slot length is already right. The overlap stays inside the
    slot length, so the join sample is still the planned hop.
    """
    sr = 44100
    dur = 1.2
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = (0.25 * np.sin(2 * np.pi * 220.0 * t) * (0.4 + 0.6 * np.sin(2 * np.pi * 2.0 * t))).astype(
        np.float32
    )
    src = np.array([0.0, 0.55, 1.15], dtype=np.float64)
    dest = np.array([0.0, 0.57, 1.16], dtype=np.float64)
    out = _render_monotonic_take(y, True, sr, src, dest)
    # Tail after the last marker stays at rate 1: 1.20 - 1.15 seconds.
    want = int(round((1.16 + (dur - 1.15)) * sr))
    assert abs(len(out) - want) <= 2, (len(out), want)
    join = int(round(0.57 * sr))
    step = abs(float(out[join] - out[join - 1]))
    neigh = np.abs(np.diff(out[join - 200 : join - 20]))
    assert step < float(np.percentile(neigh, 95)) * 3.0 + 0.01, (step, float(np.median(neigh)))
    assert count_splice_ticks(out, sr) == 0


def test_relocated_beats_keep_the_original_attack() -> None:
    """Moving a beat onto the grid must not rewrite the waveform on the line.

    The attack and the samples just before it are copied. Any time added or
    removed sits in the middle of the beat, so the step on the grid line is
    the step that was already in the recording.
    """
    sr = 44100
    period = 60.0 / 84.55
    n_beats = 8
    src = np.zeros(n_beats, dtype=np.float64)
    cursor = 0.35
    rng = np.random.default_rng(4)
    for i, jit in enumerate(rng.uniform(-0.030, 0.028, size=n_beats)):
        src[i] = cursor
        cursor += period + float(jit)
    dur = float(src[-1] + period)
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = (0.2 * np.sin(2 * np.pi * 196.0 * t)).astype(np.float32)
    # A sharp attack on each source beat, the thing a click would hide.
    for at_sec in src:
        at = int(round(float(at_sec) * sr))
        y[at : at + 80] += np.linspace(0.7, 0.0, 80, dtype=np.float32)
    dest = 0.40 + np.arange(n_beats, dtype=np.float64) * period
    out = _render_relocated_beats(y, True, sr, src, dest)
    assert count_splice_ticks(out, sr) == 0
    for s, d in zip(src, dest):
        s_i = int(round(float(s) * sr))
        d_i = int(round(float(d) * sr))
        # 15 ms before the attack through 40 ms after it is the original recording.
        before, after = int(0.015 * sr), int(0.040 * sr)
        assert np.array_equal(out[d_i - before : d_i + after], y[s_i - before : s_i + after])
        step = abs(float(out[d_i] - out[d_i - 1]))
        original = abs(float(y[s_i] - y[s_i - 1]))
        assert abs(step - original) < 1e-6
        # The body is slid, not stretched. The edit is only in the decay.
        keep = int(0.20 * sr)
        assert np.array_equal(out[d_i : d_i + keep], y[s_i : s_i + keep])
    # Length edits keep both ends, including a stereo buffer.
    stereo = np.stack([y, y * 0.5], axis=1)
    chunk = stereo[1000:5000]
    shorter = _retim_preserve_ends(chunk, 3000, int(0.020 * sr))
    longer = _retim_preserve_ends(chunk, 5200, int(0.020 * sr))
    assert shorter.shape == (3000, 2)
    assert longer.shape == (5200, 2)
    assert np.allclose(shorter[0], chunk[0]) and np.allclose(shorter[-1], chunk[-1])
    assert np.allclose(longer[0], chunk[0]) and np.allclose(longer[-1], chunk[-1])
    moved = _render_relocated_beats(stereo, False, sr, src, dest)
    assert moved.ndim == 2 and moved.shape[1] == 2
    assert count_splice_ticks(moved[:, 0], sr) == 0


def test_jump_lock_still_passes_without_new_ticks() -> None:
    sr = 22050
    y = _jump_clicks()
    result = stabilize_by_beatlock(y, sr, anchor_sec=14.0)
    assert abs(result.target_bpm - 129.65) <= 0.2, result.target_bpm
    assert result.pre_lock_onbeat is not None and result.pre_lock_onbeat >= 90.0, result.pre_lock_onbeat
    ok, reason = prelock_decision(result.pre_lock_onbeat, result.pre_lock_slope or 0.0)
    assert ok, reason
    assert result.stretch_applied, result.message
    assert result.drift_pct <= 10.0, result.drift_pct
    assert result.splice_ticks == 0, result.splice_ticks
    assert result.ready_for_check, result.message


def main() -> None:
    test_one_short_gap_does_not_fail_jump_slope()
    test_phase_ticks_are_rejected_and_new_join_is_quiet()
    test_low_energy_section_stays_tick_free()
    test_energy_drop_plucks_do_not_click()
    test_quiet_kicks_stay_on_their_own_beat()
    test_swung_kicks_land_on_one_grid()
    test_breakdown_length_stays_on_the_grid()
    test_stereo_grains_stay_quiet_and_fast()
    print("splice gates ok")
    test_time_stretch_keeps_pitch()
    test_grid_join_is_quieter_than_a_hard_cut()
    test_relocated_beats_keep_the_original_attack()
    test_long_r3_span_keeps_the_tail()
    print("pitch lock ok")
    test_freeze_glitch_gate_catches_a_held_frame()
    test_half_beat_pair_does_not_tear_a_hole()
    print("freeze gate ok")
    test_jump_lock_still_passes_without_new_ticks()
    print("jump lock ok")


if __name__ == "__main__":
    main()
