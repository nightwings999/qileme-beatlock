"""Local FastAPI server for 齐了么."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from starlette.requests import ClientDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .analyze import EVAL_END_SEC, rendered_first_drum
from .engine import SUPPORTED_SUFFIXES, export_audio, load_audio, stabilize_to_constant_bpm

ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = ROOT / "output" / "uploads"
RESULT_DIR = ROOT / "output" / "results"
INBOX_DIR = ROOT / "qileme-inbox"
FRONTEND_DIST = ROOT / "frontend" / "dist"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
INBOX_DIR.mkdir(parents=True, exist_ok=True)

# Readable download names, e.g. Jump_beatlock_v7_130.65bpm.mp3
_MODE_FILE_TAG = {
    "beatlock": "beatlock_v10",
    "stable": "beatlock_v10",
    "default": "beatlock_v10",
    "齐了么": "beatlock_v10",
    "bl": "beatlock_v10",
    "kick": "kick_v6",
    "grid": "kick_v6",
    "rekordbox": "kick_v6",
    "底鼓": "kick_v6",
    "齐": "kick_v6",
    "hard": "hybrid_v3",
    "hybrid": "hybrid_v3",
    "折中": "hybrid_v3",
    "折中硬锁": "hybrid_v3",
    "gentle": "gentle",
}


def _short_track_title(stem: str) -> str:
    """Van_Halen_-_Jump / Van Halen - Jump → Jump; else keep a clean stem."""
    cleaned = re.sub(r"[\\/]+", " ", stem).strip()
    if "_-_" in cleaned:
        cleaned = cleaned.split("_-_")[-1]
    elif re.search(r"\s+[-–—]\s+", cleaned):
        cleaned = re.split(r"\s+[-–—]\s+", cleaned)[-1]
    title = re.sub(r"[^\w.+-]+", "_", cleaned, flags=re.UNICODE).strip("._")
    return title or "track"


def _friendly_export_name(stem: str, mode: str, bpm: float, suffix: str) -> str:
    bpm_tag = f"{float(bpm):.2f}".rstrip("0").rstrip(".")
    mode_tag = _MODE_FILE_TAG.get(mode, re.sub(r"[^\w]+", "", mode)[:16] or "lock")
    return f"{_short_track_title(stem)}_{mode_tag}_{bpm_tag}bpm{suffix}"

app = FastAPI(title="齐了么", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "name": "齐了么"}


def _inbox_name(raw: str) -> str:
    name = Path(raw or "upload.bin").name
    if not name or name in {".", ".."}:
        return "upload.bin"
    return name


def _part_path(safe: str, upload_id: str) -> Path:
    token = "".join(ch for ch in upload_id if ch.isalnum())[:24] or "part"
    return INBOX_DIR / f".{safe}.{token}.part"


@app.get("/api/inbox/status")
def inbox_status(name: str = "", upload_id: str = "") -> dict:
    """Bytes already on disk for this upload. The progress bar reads this."""
    safe = _inbox_name(name)
    part = _part_path(safe, upload_id)
    final = INBOX_DIR / safe
    if part.exists():
        return {"name": safe, "bytes": part.stat().st_size, "done": False}
    if final.exists() and not upload_id:
        return {"name": safe, "bytes": final.stat().st_size, "done": True}
    return {"name": safe, "bytes": 0, "done": False}


@app.post("/api/inbox")
async def receive_inbox(request: Request, name: str = "", upload_id: str = "") -> dict:
    """Save a whole track. No size cap; the body is written in 1 MB pieces.

    The homepage posts the file bytes with ``?name=``. Chat attachments stop
    around 10 MB; this route does not. ``upload_id`` names a partial file so
    the status route can report received bytes before the request finishes.
    A dropped connection deletes that partial and does not pretend the track
    arrived.
    """
    safe = _inbox_name(name or request.headers.get("x-filename") or "")
    dest = INBOX_DIR / safe
    part = _part_path(safe, upload_id)
    expected = request.headers.get("content-length")
    size = 0
    try:
        with part.open("wb") as out:
            async for chunk in request.stream():
                if not chunk:
                    continue
                out.write(chunk)
                size += len(chunk)
                out.flush()
    except ClientDisconnect:
        part.unlink(missing_ok=True)
        raise HTTPException(400, "连接中断，服务器没收全") from None
    if size <= 0:
        part.unlink(missing_ok=True)
        raise HTTPException(400, "空文件")
    if expected and expected.isdigit() and int(expected) != size:
        part.unlink(missing_ok=True)
        raise HTTPException(400, f"没收全：收到 {size} 字节，声明 {expected} 字节")
    part.replace(dest)
    return {"ok": True, "name": safe, "bytes": size, "path": str(dest)}


@app.post("/api/stabilize")
async def stabilize(
    file: UploadFile = File(...),
    target_bpm: float | None = Form(default=None),
    max_ratio_dev: float = Form(default=0.03),
    skip_drift_pct: float = Form(default=1.5),
    force: bool = Form(default=False),
    lock_mode: str = Form(default="beatlock"),
    anchor_sec: float | None = Form(default=14.76),
) -> dict:
    suffix = Path(file.filename or "track.wav").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(400, f"不支持的格式：{suffix or '(无)'}")

    job_id = uuid.uuid4().hex[:12]
    raw_path = UPLOAD_DIR / f"{job_id}{suffix}"
    content = await file.read()
    if not content:
        raise HTTPException(400, "空文件")
    raw_path.write_bytes(content)

    try:
        y, sr = load_audio(raw_path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"无法读取音频：{exc}") from exc

    mode = (lock_mode or "beatlock").strip().lower()
    if force and mode == "gentle":
        skip = 0.0
    elif mode in {
        "beatlock",
        "stable",
        "default",
        "bl",
        "齐了么",
        "hard",
        "grid",
        "rekordbox",
        "kick",
        "底鼓",
    }:
        skip = 0.0
    else:
        skip = float(skip_drift_pct)

    try:
        result = stabilize_to_constant_bpm(
            y,
            sr,
            target_bpm=target_bpm if target_bpm and target_bpm > 0 else None,
            max_ratio_dev=float(max_ratio_dev),
            skip_drift_pct=skip,
            lock_mode=mode,
            anchor_sec=float(anchor_sec) if anchor_sec and anchor_sec > 0 else 14.76,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"处理失败：{exc}") from exc

    stem = Path(file.filename or "track").stem
    # Jump_kick_v6_130.65bpm.mp3 — no random job-id in the download name
    friendly = _friendly_export_name(stem, mode, float(result.target_bpm), suffix)
    out_base = RESULT_DIR / Path(friendly).stem
    try:
        out_path = export_audio(result.audio, result.sample_rate, out_base, suffix)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"导出失败：{exc}") from exc

    # Keep a job-side copy for debugging; download always uses the friendly name.
    job_copy = RESULT_DIR / f"_job_{job_id}_{out_path.name}"
    try:
        if not job_copy.exists():
            job_copy.write_bytes(out_path.read_bytes())
    except OSError:
        pass

    ready = result.ready_for_check
    if ready is None:
        ready = bool(result.stretch_applied)
    # Stretch grid and the drum heard on the finished file are not the same field.
    grid_anchor = round(float(getattr(result, "anchor_sec", 0.0) or 0.0), 6)
    heard = round(rendered_first_drum(result.audio, int(result.sample_rate)), 6)
    anchor = grid_anchor
    pre_on = getattr(result, "pre_lock_onbeat", None)
    pre_slope = getattr(result, "pre_lock_slope", None)
    meta = {
        "job_id": job_id,
        "filename": out_path.name,
        "download_url": f"/api/download/{out_path.name}",
        "source_bpm": round(result.source_bpm, 3),
        "target_bpm": round(result.target_bpm, 3),
        "drift_pct": round(result.drift_pct, 3),
        "stretch_applied": result.stretch_applied,
        "ready_for_check": bool(ready),
        "pre_lock_onbeat": None if pre_on is None else round(float(pre_on), 3),
        "pre_window_onbeat": None if pre_on is None else round(float(pre_on), 3),
        "pre_lock_slope": None if pre_slope is None else round(float(pre_slope), 3),
        "splice_ticks": getattr(result, "splice_ticks", None),
        "freeze_glitches": getattr(result, "freeze_glitches", None),
        "click_gate_pass": (
            getattr(result, "splice_ticks", None) in (None, 0)
            and getattr(result, "freeze_glitches", None) in (None, 0)
        ),
        "message": result.message.replace(
            f"第一鼓/网格起点={grid_anchor:.4f}s",
            f"第一鼓={heard:.4f}s；网格锚点={grid_anchor:.4f}s",
        ),
        "beat_count": result.beat_count,
        "mean_stretch_ratio": round(result.mean_stretch_ratio, 4),
        "max_stretch_ratio": round(result.max_stretch_ratio, 4),
        "original_name": file.filename,
        "lock_mode": mode,
        "anchor_sec": grid_anchor,
        "grid_anchor_sec": grid_anchor,
        "first_drum_sec": heard,
        "first_kick_sec": heard,
        "anchor_kind": getattr(result, "anchor_kind", "") or "",
        "rekordbox_bpm": round(result.target_bpm, 2),
        "suggested_bot_name": f"bot_{out_path.name}" if ready else "",
        "check_status": "ready_for_check" if ready else "rejected_prelock",
    }
    (RESULT_DIR / f"{job_id}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    # Sibling of the render. check_ingrid reads this; it must not invent
    # pre-lock numbers by measuring the stretched file.
    sidecar = {
        "lock_bpm": round(result.target_bpm, 2),
        "rekordbox_bpm": round(result.target_bpm, 2),
        "anchor_sec": grid_anchor,
        "grid_anchor_sec": grid_anchor,
        "first_drum_sec": heard,
        "first_kick_sec": heard,
        "eval_end_sec": EVAL_END_SEC,
        "pre_lock_onbeat": meta["pre_lock_onbeat"],
        "pre_window_onbeat": meta["pre_window_onbeat"],
        "pre_lock_slope": meta["pre_lock_slope"],
        "ready_for_check": bool(ready),
        "splice_ticks": meta["splice_ticks"],
        "freeze_glitches": meta["freeze_glitches"],
        "click_gate_pass": meta["click_gate_pass"],
        "stretch_applied": bool(result.stretch_applied),
    }
    if result.stretch_applied:
        sidecar["pump_p95_pct"] = round(result.drift_pct, 3)
    out_path.with_suffix(".check.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


@app.api_route("/api/download/{filename}", methods=["GET", "HEAD"])
def download(filename: str) -> FileResponse:
    safe = Path(filename).name
    path = RESULT_DIR / safe
    if not path.exists() or not path.is_file():
        raise HTTPException(404, "文件不存在或已清理")
    # Force save-as even when the browser would rather play audio inline.
    # FileResponse writes filename*=utf-8'' when the name is not latin-1.
    # A hand-built Content-Disposition header is encoded as latin-1 and
    # 500s on names such as 叶启田.
    return FileResponse(
        path,
        filename=safe,
        media_type="application/octet-stream",
        content_disposition_type="attachment",
        headers={"Cache-Control": "no-store"},
    )


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
