#!/usr/bin/env python3
"""BPM selector and pre-lock gate. No song names, no stretch-then-check.

Run:
  python3 scripts/test_bpm_select.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.analyze import (  # noqa: E402
    detect_first_drum,
    measured_beats,
    bot_rename_allowed,
    choose_anchor_and_bpm,
    coherent_grid_times,
    plan_beat_sources,
    planning_anchor,
    sparsify_to_full_beat,
    bpm_lock_cell,
    full_track_constant_bpm,
    groove_onset,
    local_stretch_hurts,
    lock_matches_full_track,
    prefer_kick_downbeat,
    prelock_decision,
    residual_report,
    rendered_first_drum,
    residual_slope_ms_per_min,
    resolve_half_time,
    select_bpm_from_marks,
)


def _grid(bpm: float, t0: float, end: float, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    period = 60.0 / bpm
    times = np.arange(t0, end, period)
    if jitter > 0:
        rng = np.random.default_rng(seed)
        times = times + rng.normal(0.0, jitter, size=times.shape)
        times.sort()
    return times.astype(np.float64)


def test_kick_train_locks_the_half_not_the_hat() -> None:
    """A kick every ~0.737s is the felt beat. 2× that rate is the hat grid.

    The 0.05 cell follows the kick measurement. 81.41 lands on 81.40.
    Jump kicks already on the quarter stay there. A 1-and-3 kick slower
    than 80 stays on the measured quarter.
    """
    slow = 60.0 / 81.41
    kicks = 12.44 + np.arange(0, 40) * slow
    hats = 12.44 + np.arange(0, 80) * (slow * 0.5)
    locked = resolve_half_time(162.82, kicks, hats)
    assert abs(locked - 81.41) < 0.05, locked
    assert bpm_lock_cell(locked) == 81.40
    jump_k = 6.387 + np.arange(0, 40) * (60.0 / 129.66)
    jump = resolve_half_time(129.66, jump_k, jump_k)
    assert abs(jump - 129.66) < 0.01, jump
    cumbia_k = 6.4 + np.arange(0, 24) * (2.0 * 60.0 / 143.55)
    cumbia = resolve_half_time(143.55, cumbia_k, 6.4 + np.arange(0, 48) * (60.0 / 143.55))
    assert abs(cumbia - 143.55) < 0.01, cumbia


def test_marks_stay_on_143_5() -> None:
    """Clean and swung 143.5 marks must not be polished out to 145.1."""
    t0 = 6.40
    for jitter, swing in ((0.0, 0.0), (0.004, 0.0), (0.0, 0.012)):
        marks = _grid(143.5, t0, 182.0, jitter=jitter, seed=3)
        if swing:
            period = 60.0 / 143.5
            alt = np.where(np.arange(marks.size) % 2 == 0, -swing, swing)
            # Keep the first mark on the downbeat; swing the later hits.
            alt[0] = 0.0
            marks = marks + alt * 0.5
        bpm, rep, _table = select_bpm_from_marks(
            marks,
            t0,
            t0,
            182.0,
            extra_candidates=[145.10, 129.0, 130.65, 287.0],
        )
        assert abs(bpm - 143.5) <= 0.5, (bpm, jitter, swing)
        assert abs(bpm - 145.1) > 0.5, bpm
        assert abs(rep.residual_slope_ms_per_min) <= 35.0, rep.residual_slope_ms_per_min


def test_kick_overrides_fast_marks() -> None:
    """Beat marks stuck on 145.1; kicks stay on 143.55. Selector follows kicks."""
    t0 = 6.40
    marks = _grid(145.10, t0, 182.0)
    kicks = _grid(143.55, t0, 182.0)
    bpm, _rep, _table = select_bpm_from_marks(
        marks,
        t0,
        t0,
        182.0,
        extra_candidates=[143.55, 145.10],
        kick_times=kicks,
    )
    assert abs(bpm - 143.55) <= 0.5, bpm
    assert abs(bpm - 145.10) > 0.5, bpm


def test_unwrapped_slope_sees_one_percent() -> None:
    t0 = 6.40
    marks = _grid(145.10, t0, 182.0)
    period = 60.0 / 143.55
    slope = residual_slope_ms_per_min(marks, period)
    assert abs(slope) > 35.0, slope
    ok, _reason = prelock_decision(84.6, slope)
    assert ok is False
    flat = residual_slope_ms_per_min(marks, 60.0 / 145.10)
    assert abs(flat) < 5.0, flat


def test_jump_marks_stay_near_129_65() -> None:
    t0 = 6.3873
    marks = _grid(129.66, t0, 182.0, jitter=0.003, seed=7)
    kicks = _grid(129.66, t0, 182.0)
    bpm, rep, _table = select_bpm_from_marks(
        marks,
        t0,
        t0,
        182.0,
        extra_candidates=[129.2, 130.65, 259.3],
        kick_times=kicks,
    )
    assert abs(bpm - 129.65) <= 0.15, bpm
    assert rep.onbeat_pct >= 90.0, rep.onbeat_pct
    ok, reason = prelock_decision(rep.onbeat_pct, rep.residual_slope_ms_per_min)
    assert ok, reason
    assert bot_rename_allowed(rep.onbeat_pct, 7.1, rep.residual_slope_ms_per_min)
    assert not bot_rename_allowed(84.6, 0.0, 1.0)
    assert not bot_rename_allowed(100.0, 12.0, 1.0)
    assert not bot_rename_allowed(100.0, 4.0, None)
    assert not bot_rename_allowed(None, 4.0, 1.0)


def _click_track(bpm: float, style: str, sr: int = 22050, dur: float = 48.0, t0: float = 6.40) -> np.ndarray:
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    period = 60.0 / bpm

    def blip(t: float, freq: float, amp: float, decay: float) -> None:
        i0 = int(round(t * sr))
        length = int(0.05 * sr)
        if i0 < 1 or i0 + length >= n - 1:
            return
        tt = np.arange(length) / sr
        y[i0 : i0 + length] += (
            amp * np.sin(2 * np.pi * freq * tt) * np.exp(-tt / decay)
        ).astype(np.float32)

    t = t0
    i = 0
    while t < dur - 0.3:
        if style == "four":
            blip(t, 70.0, 1.0, 0.025)
            blip(t, 4500.0, 0.12, 0.004)
        else:
            if i % 2 == 0:
                blip(t, 55.0, 1.0, 0.03)
            blip(t + period * 0.5, 2000.0, 0.45, 0.01)
            blip(t + period * 0.5 - 0.01, 9000.0, 0.35, 0.003)
        t += period
        i += 1
    return y


def test_cumbia_stabilize_locks_or_refuses() -> None:
    """Offbeat-heavy 4/4 must not lock ~145.10 and stretch a weak window.

    Acceptance: the lock lands near 143.5, or stretch is refused and the
    pre-lock onbeat/slope are exposed. Below 90% never stretches.
    """
    from app.engine import stabilize_by_beatlock

    sr = 22050
    y = _click_track(143.55, "half", sr=sr, dur=36.0)
    result = stabilize_by_beatlock(y, sr, anchor_sec=14.0)
    assert result.pre_lock_onbeat is not None, result.message
    assert result.pre_lock_slope is not None, result.message
    assert abs(result.target_bpm - 145.10) > 0.4, result.target_bpm
    near = abs(result.target_bpm - 143.5) <= 0.5
    refused = result.stretch_applied is False and result.ready_for_check is False
    assert near or refused, (result.target_bpm, result.stretch_applied, result.message)
    if result.pre_lock_onbeat < 90.0:
        assert result.stretch_applied is False, result.message
        assert result.ready_for_check is False, result.message
        assert "拒绝拉伸" in result.message
        assert "锁前入格" in result.message
    else:
        assert near, result.target_bpm
        ok, reason = prelock_decision(result.pre_lock_onbeat, result.pre_lock_slope)
        assert ok, reason


def test_first_drum_does_not_search_a_jump_time() -> None:
    """A groove that starts at 2s must stay there. No 6.491 search window."""
    from app.analyze import detect_first_drum

    sr = 22050
    y = _click_track(129.66, "four", sr=sr, dur=24.0, t0=2.0)
    info = choose_anchor_and_bpm(y, sr, kick_hint_sec=14.0)
    assert abs(info.first_kick_sec - 2.0) < 0.05, info.first_kick_sec
    assert info.residual is not None and info.residual.onbeat_pct >= 90.0, info.residual
    # Jump's own downbeat sits near 6.387. The old default hint must not move it.
    jump = _click_track(129.66, "four", sr=sr, dur=20.0, t0=6.387)
    found = [detect_first_drum(jump, sr, h) for h in (None, 6.491, 6.57, 5.0, 8.0)]
    assert max(found) - min(found) < 1e-6, found
    assert abs(found[0] - 6.387) < 0.05, found[0]


def test_kick_marker_leads_the_boom() -> None:
    """Beater click is the grid point. The low boom a few milliseconds later is not."""
    from app.analyze import strict_kick_skeleton

    sr = 22050
    n = int(8.0 * sr)
    y = np.zeros(n, dtype=np.float32)
    period = 60.0 / 120.0
    click_at = []
    t = 1.0
    while t < 7.0:
        i0 = int(round(t * sr))
        click = int(0.004 * sr)
        tt = np.arange(click) / sr
        y[i0 : i0 + click] += (
            0.7 * np.sin(2 * np.pi * 2500 * tt) * np.exp(-tt / 0.0015)
        ).astype(np.float32)
        boom = int(0.05 * sr)
        b0 = i0 + int(0.012 * sr)
        tb = np.arange(boom) / sr
        y[b0 : b0 + boom] += (np.sin(2 * np.pi * 70 * tb) * np.exp(-tb / 0.02)).astype(np.float32)
        click_at.append(t)
        t += period
    skel = strict_kick_skeleton(y, sr)
    assert skel.size >= 4, skel.size
    err = float(skel[0] - click_at[0])
    assert abs(err) < 0.008, (skel[0], click_at[0], err)
    assert skel[0] < click_at[0] + 0.012 - 0.004


def test_half_time_slots_do_not_stall_and_rush() -> None:
    """An extra quarter and a missing beat must not become a 2x local stretch.

    That is the Little Bitty half-tempo lock: one short slice stretched to
    a full 81.55 slot stalls, and the next long gap rushes.
    """
    anchor = 12.45
    slow = 60.0 / 81.55
    times = [anchor]
    t = anchor
    while t < 40.0:
        t += slow
        times.append(t)
    marks = np.asarray(times, dtype=np.float64)
    marks = np.sort(np.append(marks, 22.0))
    drop = int(np.argmin(np.abs(marks - 27.0)))
    marks = np.delete(marks, drop)
    naive = np.abs(np.diff(marks) / slow - 1.0) * 100.0
    grid = coherent_grid_times(marks, anchor, slow, 40.0)
    ratios = np.abs(np.diff(grid) / slow - 1.0) * 100.0
    # One bad slot is enough to hear. P95 can hide a single stall.
    assert float(np.max(naive)) > 40.0, float(np.max(naive))
    assert float(np.max(ratios)) < 15.0, float(np.max(ratios))
    kicks = anchor + np.arange(0, 30) * slow
    quarters = anchor + np.arange(0, 60) * (60.0 / 163.1)
    # Hats at twice the kick rate must not become the lock.
    lifted = resolve_half_time(81.55, kicks, quarters)
    assert abs(lifted - 81.55) < 0.5, lifted
    from_hats = resolve_half_time(163.1, kicks, quarters)
    assert abs(from_hats - 81.55) < 0.5, from_hats
    # Four-on-the-floor read at half time still rises to the kick.
    risen = resolve_half_time(81.55, quarters, quarters)
    assert abs(risen - 163.1) < 1.0, risen
    # Jump-speed marks are already the quarter. Do not halve them.
    jump = resolve_half_time(129.65, kicks[:0], quarters)
    assert abs(jump - 129.65) < 0.01
    # A constant half-beat phase must not become a doubled slot.
    period = 60.0 / 81.55
    origin = 12.435
    half = origin + (np.arange(0, 48) + 0.5) * period
    phased = plan_beat_sources(half, origin, period, float(half[-1] + 1.0))
    phase_ratios = np.diff(phased) / period
    phase_hurts, phase_worst = local_stretch_hurts(phase_ratios)
    assert phase_hurts is False, phase_worst
    assert phase_worst < 10.0, phase_worst
    early = origin + np.arange(0, 48) * period - 0.305
    early = early[early > 0.2]
    phased_early = plan_beat_sources(early, origin, period, float(early[-1] + 1.0))
    early_hurts, early_worst = local_stretch_hurts(np.diff(phased_early) / period)
    assert early_hurts is False, early_worst
    hurts, worst = local_stretch_hurts(np.asarray([1.0, 0.50, 1.02]))
    assert hurts and worst > 40.0
    calm, _ = local_stretch_hurts(np.asarray([1.02, 0.97, 1.08]))
    assert calm is False


def test_country_downbeat_is_the_kick() -> None:
    """4/4 country: kick on 1 and 3, snare on 2 and 4, intro hit ~16 beats early.

    The snare must not become the grid. Lock stays near the kick attack,
    pre-lock stays at or above 90, and the render may stretch.
    """
    from app.engine import stabilize_by_beatlock

    sr = 22050
    bpm = 163.05
    period = 60.0 / bpm
    groove = 12.448
    dur = 32.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    attacks: list[float] = []

    def tone(t: float, freq: float, amp: float, decay: float, length: float) -> None:
        i0 = int(round(t * sr))
        span = int(length * sr)
        if i0 < 1 or i0 + span >= n - 1:
            return
        tt = np.arange(span) / sr
        y[i0 : i0 + span] += (
            amp * np.sin(2 * np.pi * freq * tt) * np.exp(-tt / decay)
        ).astype(np.float32)

    intro = groove - 16.0 * period
    tone(intro, 60.0, 1.5, 0.02, 0.06)
    tone(intro, 2400.0, 0.4, 0.002, 0.008)
    t = groove
    i = 0
    while t < dur - 0.3:
        if i % 2 == 0:
            attacks.append(t)
            tone(t, 2800.0, 0.55, 0.0015, 0.006)
            tone(t + 0.014, 58.0, 1.0, 0.025, 0.06)
        else:
            tone(t, 180.0, 0.55, 0.02, 0.04)
            tone(t, 3200.0, 0.35, 0.004, 0.012)
        tone(t + period * 0.5, 8000.0, 0.08, 0.003, 0.01)
        t += period
        i += 1

    info = choose_anchor_and_bpm(y, sr, kick_hint_sec=18.0)
    assert info.residual is not None
    assert abs(info.first_kick_sec - groove) < 0.04, info.first_kick_sec
    assert abs(info.first_kick_sec - (groove + period)) > 0.15, info.first_kick_sec
    # Kick every other hat: the lock is the kick spacing, not 163.
    assert abs(info.measured_bpm - (bpm / 2.0)) <= 0.5, info.measured_bpm
    assert abs(info.measured_bpm - bpm) > 20.0, info.measured_bpm
    assert info.residual.onbeat_pct >= 90.0, info.residual.onbeat_pct
    skel = info.skeleton_times
    errs = []
    for a in attacks:
        j = int(np.argmin(np.abs(skel - a)))
        if abs(float(skel[j]) - a) < 0.05:
            errs.append((float(skel[j]) - a) * 1000.0)
    assert len(errs) >= 8, len(errs)
    assert abs(float(np.median(errs))) <= 12.0, float(np.median(errs))

    result = stabilize_by_beatlock(y, sr, anchor_sec=18.0)
    assert result.pre_lock_onbeat is not None and result.pre_lock_onbeat >= 90.0
    assert result.stretch_applied, result.message
    assert abs(result.anchor_sec - groove) < 0.04, result.anchor_sec


def test_intro_spike_is_not_the_first_drum() -> None:
    """A loud kick-band hit ~16 beats before the groove is not the grid origin.

    Little Bitty moved from ~12.45s / ~93% to ~6.57s / ~87% when the intro
    peak won. The gate stays 90. This 163 BPM 4/4 must clear it again.
    """
    sr = 22050
    bpm = 163.05
    period = 60.0 / bpm
    groove = 12.448
    dur = 40.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)

    def blip(t: float, freq: float, amp: float, decay: float) -> None:
        i0 = int(round(t * sr))
        length = int(0.06 * sr)
        if i0 < 1 or i0 + length >= n - 1:
            return
        tt = np.arange(length) / sr
        y[i0 : i0 + length] += (
            amp * np.sin(2 * np.pi * freq * tt) * np.exp(-tt / decay)
        ).astype(np.float32)

    intro = groove - 16.0 * period
    blip(intro, 58.0, 1.5, 0.018)
    blip(intro + 0.22, 90.0, 0.85, 0.012)
    t = groove
    while t < dur - 0.25:
        blip(t, 52.0, 1.0, 0.022)
        blip(t + period * 0.5, 7000.0, 0.05, 0.003)
        t += period

    info = choose_anchor_and_bpm(y, sr, kick_hint_sec=20.0)
    assert info.residual is not None
    assert abs(info.first_kick_sec - groove) < 0.08, info.first_kick_sec
    assert info.first_kick_sec > 10.0, info.first_kick_sec
    assert abs(info.measured_bpm - bpm) <= 0.5, info.measured_bpm
    assert info.residual.onbeat_pct >= 90.0, info.residual.onbeat_pct
    ok, reason = prelock_decision(
        info.residual.onbeat_pct, info.residual.residual_slope_ms_per_min
    )
    assert ok, reason
    assert info.skeleton_times.size == 0 or float(info.skeleton_times[0]) > 10.0


def test_sparse_intro_peaks_do_not_open_the_grid() -> None:
    """A louder hit at ~6.57s plus a few weak peaks is not the verse at ~12.45s.

    The old 3.5s density windows treated those weak peaks as a train and
    kept the early hit because it was first. The verse kick IOI is the train.
    """
    from app.analyze import detect_first_drum, strict_kick_skeleton

    period = 60.0 / 163.05
    groove = 12.448
    intro = 6.572
    weak = np.asarray([8.05, 9.72, 11.18], dtype=np.float64)
    train = groove + np.arange(0, 36) * period
    skel = np.sort(np.concatenate([np.asarray([intro], dtype=np.float64), weak, train]))
    onset = groove_onset(skel)
    assert onset is not None
    assert abs(float(onset) - groove) < 0.05, onset
    assert abs(float(skel[0]) - intro) < 1e-3

    sr = 22050
    dur = 28.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)

    def blip(t: float, freq: float, amp: float, decay: float, length: float = 0.05) -> None:
        i0 = int(round(t * sr))
        span = int(length * sr)
        if i0 < 1 or i0 + span >= n - 1:
            return
        tt = np.arange(span) / sr
        y[i0 : i0 + span] += (
            amp * np.sin(2 * np.pi * freq * tt) * np.exp(-tt / decay)
        ).astype(np.float32)

    blip(intro, 55.0, 1.8, 0.02, 0.07)
    blip(intro, 2200.0, 0.55, 0.002, 0.008)
    for t in weak:
        blip(float(t), 60.0, 0.55, 0.016, 0.05)
        blip(float(t), 1800.0, 0.18, 0.002, 0.006)
    t = groove
    while t < dur - 0.3:
        blip(t, 58.0, 0.85, 0.02, 0.05)
        blip(t, 2400.0, 0.28, 0.0015, 0.005)
        t += period
    sk = strict_kick_skeleton(y, sr)
    assert sk.size >= 8, sk.size
    assert float(np.min(np.abs(sk - intro))) < 0.08, sk[:6]
    first = detect_first_drum(y, sr, skeleton=sk)
    assert abs(first - groove) < 0.08, (first, sk[:8])


def test_loud_on_grid_intro_loses_to_the_backbeat() -> None:
    """Kicks already in time from ~6.57s, but the snare enters at ~12.45s.

    Gap regularity keeps the louder intro. The public detector has to
    follow the backbeat instead, including a call that only receives audio.
    """
    from app.analyze import detect_first_drum, strict_kick_skeleton

    sr = 22050
    bpm = 163.05
    beat = 60.0 / bpm
    # Kicks on 1 and 3 so the snare a beat later is outside the kick refractory.
    period = beat * 2.0
    intro = 6.572
    groove = 12.448
    dur = 28.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)

    def blip(t: float, freq: float, amp: float, decay: float, length: float) -> None:
        i0 = int(round(t * sr))
        span = int(length * sr)
        if i0 < 1 or i0 + span >= n - 1:
            return
        tt = np.arange(span) / sr
        y[i0 : i0 + span] += (
            amp * np.sin(2 * np.pi * freq * tt) * np.exp(-tt / decay)
        ).astype(np.float32)

    t = intro
    while t < dur - 0.3:
        amp = 1.7 if abs(t - intro) < 0.02 else 0.8
        blip(t, 58.0, amp, 0.022, 0.055)
        blip(t, 2400.0, 0.4 if amp > 1 else 0.25, 0.0015, 0.005)
        if t >= groove - 0.02:
            blip(t + beat, 180.0, 0.65, 0.018, 0.04)
            blip(t + beat, 3200.0, 0.3, 0.004, 0.012)
        t += period

    sk = strict_kick_skeleton(y, sr)
    assert sk.size >= 10, sk.size
    gaps_only = groove_onset(sk)
    assert gaps_only is not None and abs(float(gaps_only) - intro) < 0.08, gaps_only
    first = detect_first_drum(y, sr)
    assert abs(first - groove) < 0.08, (first, sk[:6])
    assert abs(first - intro) > 0.5


def test_synthetic_audio_selectors() -> None:
    sr = 22050
    jump = choose_anchor_and_bpm(_click_track(129.66, "four"), sr, kick_hint_sec=14.0)
    assert abs(jump.measured_bpm - 129.65) <= 0.2, jump.measured_bpm
    assert jump.residual is not None
    assert jump.residual.onbeat_pct >= 90.0, jump.residual.onbeat_pct
    ok, reason = prelock_decision(
        jump.residual.onbeat_pct, jump.residual.residual_slope_ms_per_min
    )
    assert ok, (reason, jump.half_double_decision)

    cumbia = choose_anchor_and_bpm(_click_track(143.55, "half"), sr, kick_hint_sec=14.0)
    assert abs(cumbia.measured_bpm - 143.55) <= 0.5, cumbia.measured_bpm
    assert abs(cumbia.measured_bpm - 145.10) > 0.5, cumbia.measured_bpm
    # Locked period must agree with the kick anchor, whatever the hats did.
    kicks = cumbia.skeleton_times
    kick_rep = residual_report(
        kicks,
        cumbia.anchor_sec,
        cumbia.measured_bpm,
        t_start=cumbia.first_kick_sec,
        t_end=min(48.0, cumbia.eval_end_sec),
    )
    assert kick_rep.onbeat_pct >= 90.0, (kick_rep.onbeat_pct, cumbia.half_double_decision)


def test_full_track_bpm_shares_the_lock_cell() -> None:
    """The whole take, past 3:02, has to sit on the same 0.05 cell as the lock."""
    assert lock_matches_full_track(129.66, 129.64)
    assert bpm_lock_cell(129.66) == bpm_lock_cell(129.64) == 129.65
    assert lock_matches_full_track(143.55, 143.55)
    assert not lock_matches_full_track(143.55, 145.10)
    period = 60.0 / 143.55
    # Longer than the 182 s score window. The estimate must use the tail.
    marks = 6.4 + np.arange(0, 560) * period
    whole = full_track_constant_bpm(marks, marks[::2])
    assert lock_matches_full_track(143.55, whole), whole
    head_n = int(182.0 / period)
    head = 6.4 + np.arange(0, head_n) * period
    tail = head[-1] + np.arange(1, 90) * (60.0 / 160.0)
    mixed = np.concatenate([head, tail])
    drifted = full_track_constant_bpm(mixed, mixed[::2])
    assert not lock_matches_full_track(143.55, drifted), drifted


def test_snare_on_one_shifts_the_grid_one_beat() -> None:
    """Beat 1 is a snare and beat 2 is a kick: move the grid onto the kick."""
    sr = 22050
    beat = 0.5
    snare_t = 1.0
    dur = 10.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)

    def blip(t: float, freq: float, amp: float, decay: float) -> None:
        i0 = int(round(t * sr))
        span = int(0.04 * sr)
        if i0 < 1 or i0 + span >= n - 1:
            return
        tt = np.arange(span) / sr
        y[i0 : i0 + span] += (
            amp * np.sin(2 * np.pi * freq * tt) * np.exp(-tt / decay)
        ).astype(np.float32)

    kicks = []
    t = snare_t
    while t < dur - 0.6:
        blip(t, 180.0, 0.7, 0.02)
        blip(t, 2400.0, 0.25, 0.004)
        blip(t + beat, 58.0, 0.9, 0.02)
        blip(t + beat, 2400.0, 0.3, 0.0015)
        kicks.append(t + beat)
        t += 2 * beat
    skel = np.asarray(sorted([snare_t + 2 * i * beat for i in range(8)] + kicks), dtype=np.float64)
    moved = prefer_kick_downbeat(snare_t, skel, y, sr)
    assert abs(moved - (snare_t + beat)) < 0.06, moved
    stayed = prefer_kick_downbeat(snare_t + beat, skel, y, sr)
    assert abs(stayed - (snare_t + beat)) < 0.06, stayed


def test_on_grid_entrance_opens_before_a_late_pocket() -> None:
    """A kick on the quarter grid, with a neighbour a few beats later, is the origin.

    Skipped beats must not push the downbeat to a later spotless pocket.
    A lone hit many beats earlier still does not qualify.
    """
    from app.analyze import on_grid_entrance

    period = 60.0 / 170.0
    start = 2.20
    times = [start, start + 3 * period]
    t = start + 8 * period
    while t < start + 80 * period:
        times.append(t)
        t += period
    # A single on-grid spike well before the entrance.
    spike = start - 16 * period
    skel = np.sort(np.concatenate([np.asarray([spike]), np.asarray(times)]))
    found = on_grid_entrance(skel)
    assert found is not None
    assert abs(float(found) - start) < 0.04, found
    assert abs(float(found) - spike) > period


def test_messy_intro_loses_to_the_clean_pocket() -> None:
    """Loud early kicks with a dirty pocket are not the downbeat.

    A hint near 6.491 must not move the result either.
    """
    from app.analyze import detect_first_drum

    sr = 22050
    period = 0.736
    intro = 1.40
    groove = 9.0
    dur = 22.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)

    def blip(t: float, freq: float, amp: float, decay: float) -> None:
        i0 = int(round(t * sr))
        span = int(0.05 * sr)
        if i0 < 1 or i0 + span >= n - 1:
            return
        tt = np.arange(span) / sr
        y[i0 : i0 + span] += (
            amp * np.sin(2 * np.pi * freq * tt) * np.exp(-tt / decay)
        ).astype(np.float32)

    t = intro
    while t < groove - period * 0.5:
        blip(t, 58.0, 1.3, 0.02)
        blip(t, 2400.0, 0.35, 0.002)
        blip(t + 0.5 * period, 220.0, 0.55, 0.02)
        t += period
    t = groove
    while t < dur - 0.4:
        blip(t, 58.0, 1.1, 0.02)
        blip(t, 2400.0, 0.3, 0.002)
        t += period
    # Louder low-band decoys sitting where a ±0.2 s hint search would land.
    for decoy in (5.149, 6.573, 8.009):
        blip(decoy, 55.0, 2.4, 0.03)
        blip(decoy, 2400.0, 0.5, 0.002)
    hints = (None, 6.491, 6.57, 5.0, 8.0, groove)
    found = [detect_first_drum(y, sr, h) for h in hints]
    assert max(found) - min(found) < 1e-6, list(zip(hints, found))
    assert abs(found[0] - groove) < 0.12, found[0]
    for decoy, value in zip((5.149, 6.573, 8.009), found):
        assert abs(value - decoy) > 0.3, (decoy, value)


def test_half_beat_ioi_is_not_a_full_slot() -> None:
    """A ~360 ms pair must be one beat before anyone stretches it.

    Expanding that pair onto an 81 BPM slot is the freeze at 15.9 s.
    """
    period = 60.0 / 81.55
    anchor = 12.05
    train = anchor + np.arange(0, 24) * period
    extra = anchor + 4 * period + 0.49 * period
    marks = np.sort(np.append(train, extra))
    thin = sparsify_to_full_beat(marks, period, anchor)
    assert abs(float(np.min(np.diff(thin))) - period) / period < 0.08, np.diff(thin)[:8]
    assert np.min(np.abs(thin - extra)) > 0.2 * period
    planned = plan_beat_sources(thin, anchor, period, float(thin[-1] + 1.0))
    ratios = np.diff(planned) / period
    hurts, worst = local_stretch_hurts(ratios)
    assert hurts is False and worst < 15.0, worst
    # Claim half a beat off the train is not the origin we pull kicks onto.
    claim = anchor + 0.5 * period
    origin = planning_anchor(claim, thin, period)
    err = ((origin - anchor) / period + 0.5) % 1.0 - 0.5
    assert abs(err) < 0.08, (origin, anchor, err)
    assert abs(planning_anchor(anchor, thin, period) - anchor) < 1e-6


def test_claimed_first_is_the_rendered_detect() -> None:
    """The stretch anchor must not be written as the finished file's first drum."""
    sr = 22050
    dur = 8.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    onset = 3.20
    span = int(0.04 * sr)
    tt = np.arange(span) / sr
    i0 = int(onset * sr)
    y[i0 : i0 + span] += (np.sin(2 * np.pi * 60 * tt) * np.exp(-tt / 0.012)).astype(
        np.float32
    )
    # A later copy so the detector has a train, still opening at `onset`.
    period = 0.74
    t = onset
    while t < dur - 0.3:
        j = int(round(t * sr))
        if j + span < n:
            y[j : j + span] += (0.8 * np.sin(2 * np.pi * 60 * tt) * np.exp(-tt / 0.012)).astype(
                np.float32
            )
        t += period
    heard = rendered_first_drum(y, sr)
    grid = onset + 0.5 * period
    assert abs(heard - onset) < 0.05, heard
    assert abs(heard - grid) > 0.2, (heard, grid)
    # Same keys the sidecar writes.
    claimed_first = round(heard, 6)
    grid_anchor = round(grid, 6)
    assert claimed_first != grid_anchor


def test_half_beat_phase_is_stretched() -> None:
    """A train half a bar off an early thump must be rendered, not copied.

    The old planner turned that phase into a doubled slot, the 25% gate
    refused the take, and the file matched the source sample for sample.
    """
    from app.engine import stabilize_by_beatlock

    sr = 22050
    bpm = 81.55
    period = 60.0 / bpm
    dur = 22.0
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    thump = 2.0
    span = int(0.05 * sr)
    tt = np.arange(span) / sr
    i0 = int(thump * sr)
    y[i0 : i0 + span] += (1.4 * np.sin(2 * np.pi * 55 * tt) * np.exp(-tt / 0.02)).astype(
        np.float32
    )
    t = thump + 0.42 * period
    while t < dur - 0.3:
        i1 = int(round(t * sr))
        w = int(0.02 * sr)
        if i1 + w >= n:
            break
        z = np.arange(w) / sr
        y[i1 : i1 + w] += (0.8 * np.sin(2 * np.pi * 90 * z) * np.exp(-z / 0.01)).astype(
            np.float32
        )
        t += period
    result = stabilize_by_beatlock(y, sr)
    assert result.stretch_applied, result.message
    assert abs(result.target_bpm - bpm) <= 0.5, result.target_bpm
    assert result.pre_lock_onbeat is not None and result.pre_lock_onbeat >= 90.0
    out = result.audio[:, 0] if result.audio.ndim == 2 else result.audio
    m = min(out.size, y.size)
    assert float(np.max(np.abs(out[:m] - y[:m]))) > 1e-3
    beats = measured_beats(out.astype(np.float32), sr, start_bpm=result.target_bpm, align=False)
    rep = residual_report(
        beats, result.anchor_sec, result.target_bpm, t_start=result.anchor_sec, t_end=18.0
    )
    assert rep.onbeat_pct >= 90.0, (rep.onbeat_pct, rep.notes)
    again = detect_first_drum(out.astype(np.float32), sr)
    assert abs(again - result.anchor_sec) < 0.05, (again, result.anchor_sec)


def main() -> None:
    test_kick_train_locks_the_half_not_the_hat()
    print("kick-train octave ok")
    test_unwrapped_slope_sees_one_percent()
    test_marks_stay_on_143_5()
    test_kick_overrides_fast_marks()
    test_jump_marks_stay_near_129_65()
    print("mark selectors ok")
    test_full_track_bpm_shares_the_lock_cell()
    print("full-track cell ok")
    test_snare_on_one_shifts_the_grid_one_beat()
    print("downbeat phase ok")
    test_first_drum_does_not_search_a_jump_time()
    test_kick_marker_leads_the_boom()
    test_half_time_slots_do_not_stall_and_rush()
    print("half-time map ok")
    test_half_beat_ioi_is_not_a_full_slot()
    print("half-beat slot dropped")
    test_claimed_first_is_the_rendered_detect()
    print("rendered first drum ok")
    test_half_beat_phase_is_stretched()
    print("phase shift stretched")
    test_country_downbeat_is_the_kick()
    print("country downbeat ok")
    test_intro_spike_is_not_the_first_drum()
    print("intro spike skipped")
    test_sparse_intro_peaks_do_not_open_the_grid()
    print("sparse intro skipped")
    test_loud_on_grid_intro_loses_to_the_backbeat()
    print("backbeat groove ok")
    test_on_grid_entrance_opens_before_a_late_pocket()
    print("on-grid entrance ok")
    test_messy_intro_loses_to_the_clean_pocket()
    print("clean pocket ok")
    test_synthetic_audio_selectors()
    print("audio selectors ok")
    test_cumbia_stabilize_locks_or_refuses()
    print("cumbia lock-or-refuse ok")


if __name__ == "__main__":
    main()
