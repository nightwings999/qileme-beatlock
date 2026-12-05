#!/usr/bin/env python3
"""
BeatLock eval-window check — shared by producer and checker (HP acceptance).

Usage:
  backend/.venv/bin/python scripts/check_ingrid.py \\
      --audio output/check_inbox/Jump_beatlock_v10_XXXbpm.mp3

  # Or override:
  backend/.venv/bin/python scripts/check_ingrid.py \\
      --audio ... --bpm 129.2 --anchor 6.3873 --first-drum 6.3873 --eval-end 182

Metric eval_window_v1
---------------------
Hits = 测算拍子: librosa beat_track on HPSS percussive, soft-snapped to kick
       peak within 40 ms when present. (Not dense kick-band syncopation peaks.)

Window = [first_drum, eval_end] with eval_end default **182.0 s = 3:02**.
  • Intro before first_drum: not scored
  • Breakdown after 3:02: not scored

onbeat_pct = fraction of window hits with
  |t − (anchor + round((t−anchor)/P)·P)| ≤ 0.16·P , P=60/BPM

Post-stretch onbeat is reported for consistency only. It is not a pass.
A wrong BPM, once rubberbanded onto its own grid, used to read 100% here.

bot_rename_allowed / exit 0 only when the sibling .check.json says:
  pre_lock_onbeat ≥ 90
  |pre_lock_slope| ≤ 35 ms/min   (BPM is not drifting on the source)
  pump_p95_pct ≤ 10                 (finished render, or --pump-p95)

Missing pre-lock fields fail closed. Do not recompute them from the
stretched file.

Exit 0 = bot rename allowed, 1 = fail, 2 = usage/error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.analyze import (  # noqa: E402
    EVAL_END_SEC,
    EVAL_INGRID_GATE,
    EVAL_METRIC_VERSION,
    EVAL_PUMP_GATE,
    SLOPE_BPM_WRONG,
    beat_markers_for_lock,
    bot_rename_allowed,
    detect_first_drum,
    grid_error_ms,
    measured_beats,
    residual_report,
)
from app.engine import _prepare_channels, load_audio  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Eval-window in-grid check (shared)")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--bpm", type=float, default=None)
    ap.add_argument("--anchor", type=float, default=None, help="Grid origin (first drum)")
    ap.add_argument("--first-drum", type=float, default=None)
    ap.add_argument("--eval-end", type=float, default=None, help="Default 182 = 3:02")
    ap.add_argument("--pump-p95", type=float, default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.is_file():
        print(f"ERROR: missing audio {audio_path}", file=sys.stderr)
        return 2

    bpm = args.bpm
    anchor = args.anchor
    first = args.first_drum
    eval_end = args.eval_end
    pump = args.pump_p95
    meta_path = audio_path.with_suffix(".check.json")
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if bpm is None:
            bpm = float(meta.get("lock_bpm") or meta.get("rekordbox_bpm"))
        if anchor is None:
            if meta.get("grid_anchor_sec") is not None:
                anchor = float(meta["grid_anchor_sec"])
            elif meta.get("anchor_sec") is not None:
                anchor = float(meta["anchor_sec"])
        if first is None:
            if meta.get("first_drum_sec") is not None:
                first = float(meta["first_drum_sec"])
            elif meta.get("first_kick_sec") is not None:
                first = float(meta["first_kick_sec"])
        if eval_end is None and meta.get("eval_end_sec") is not None:
            eval_end = float(meta["eval_end_sec"])
        if pump is None and meta.get("pump_p95_pct") is not None:
            pump = float(meta["pump_p95_pct"])

    if eval_end is None:
        eval_end = EVAL_END_SEC

    y, sr = load_audio(str(audio_path))
    a, mono = _prepare_channels(y)
    mono_x = a[:, 0] if not mono else a

    if first is None:
        first = detect_first_drum(mono_x, sr)
    if anchor is None:
        anchor = float(first)
    if bpm is None:
        print("ERROR: need --bpm or sibling .check.json", file=sys.stderr)
        return 2

    beats = measured_beats(mono_x, sr, start_bpm=float(bpm))
    marks = beat_markers_for_lock(beats, float(first), float(eval_end))
    rep = residual_report(
        marks,
        float(anchor),
        float(bpm),
        t_start=float(first),
        t_end=float(eval_end),
        metric=EVAL_METRIC_VERSION,
    )

    # Verse kick diagnostic (~14.7)
    verse = None
    near_verse = marks[(marks >= 14.4) & (marks <= 15.1)]
    if near_verse.size:
        verse = float(near_verse[0])
    err_first = grid_error_ms(float(first), float(anchor), float(bpm))
    err_verse = (
        grid_error_ms(verse, float(anchor), float(bpm)) if verse is not None else None
    )

    gate_ingrid = rep.onbeat_pct >= EVAL_INGRID_GATE
    gate_pump = pump is not None and pump <= EVAL_PUMP_GATE
    pre_on = meta.get("pre_lock_onbeat")
    if pre_on is None:
        pre_on = meta.get("pre_window_onbeat")
    pre_slope = meta.get("pre_lock_slope")
    pre_on_f = None if pre_on is None else float(pre_on)
    pre_slope_f = None if pre_slope is None else float(pre_slope)
    gate_pre = pre_on_f is not None and pre_on_f >= EVAL_INGRID_GATE
    gate_slope = pre_slope_f is not None and abs(pre_slope_f) <= SLOPE_BPM_WRONG
    passed = bot_rename_allowed(pre_on_f, None if pump is None else float(pump), pre_slope_f)
    # Listening wins. A file that already clicked cannot be renamed bot_.
    freeze_n = meta.get("freeze_glitches")
    if meta.get("click_gate_pass") is False or (
        meta.get("splice_ticks") not in (None, 0) and int(meta.get("splice_ticks") or 0) > 0
    ) or (freeze_n not in (None, 0) and int(freeze_n or 0) > 0):
        passed = False

    out = {
        "metric": EVAL_METRIC_VERSION,
        "metric_def": {
            "hits": "测算拍子 = beat_track(percussive) soft-snap to kick ≤40ms",
            "window": "[first_drum, eval_end]; intro/breakdown not scored",
            "eval_end_sec": float(eval_end),
            "eval_end_label": "3:02" if abs(eval_end - 182.0) < 0.05 else str(eval_end),
            "onbeat_tol_beats": 0.16,
            "ingrid_gate": EVAL_INGRID_GATE,
            "pump_gate": EVAL_PUMP_GATE,
            "slope_gate_ms_per_min": SLOPE_BPM_WRONG,
            "note": "bot_ uses pre_lock_onbeat + pre_lock_slope + post pump; post onbeat is consistency only",
        },
        "audio": str(audio_path.resolve()),
        "bpm": float(bpm),
        "anchor_sec": float(anchor),
        "first_drum_sec": float(first),
        "eval_end_sec": float(eval_end),
        "n_hits": rep.n_hits,
        "onbeat_pct": round(rep.onbeat_pct, 3),
        "post_onbeat_pct": round(rep.onbeat_pct, 3),
        "pre_lock_onbeat": None if pre_on_f is None else round(pre_on_f, 3),
        "pre_window_onbeat": None if pre_on_f is None else round(pre_on_f, 3),
        "pre_lock_slope": None if pre_slope_f is None else round(pre_slope_f, 3),
        "click_gate_pass": meta.get("click_gate_pass"),
        "splice_ticks": meta.get("splice_ticks"),
        "freeze_glitches": meta.get("freeze_glitches"),
        "best_phase_pct": round(rep.best_phase_pct, 3),
        "rms_ms": round(rep.rms_ms, 3),
        "residual_slope_ms_per_min": round(rep.residual_slope_ms_per_min, 3),
        "first_kick_grid_err_ms": round(err_first, 2),
        "verse_kick_sec": verse,
        "verse_kick_grid_err_ms": None if err_verse is None else round(err_verse, 2),
        "pump_p95_pct": pump,
        "gates": {
            "post_window_ingrid_ge_90": gate_ingrid,
            "pre_lock_onbeat_ge_90": gate_pre,
            "pre_lock_slope_ok": gate_slope,
            "pump_p95_le_10": gate_pump,
            "click_gate_pass": (
                meta.get("click_gate_pass") is not False
                and int(meta.get("splice_ticks") or 0) == 0
                and int(meta.get("freeze_glitches") or 0) == 0
            ),
        },
        "pass": passed,
        "verdict": rep.verdict,
        "notes": rep.notes,
        "bot_rename_allowed": passed,
    }

    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
