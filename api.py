#!/usr/bin/env python3
"""
HTTP API for make_short.py (designed for Railway / any Docker host).

Endpoints:
  GET  /health              - health check
  POST /process             - upload a video, start a job, get job_id
  GET  /status/{job_id}     - poll status + recent log lines
  GET  /download/{job_id}   - download the finished MP4
  GET  /                    - simple upload form for manual testing

Set these env vars on Railway:
  AI_API_KEY       - Groq (or OpenRouter/etc.) API key
  AI_BASE_URL      - https://api.groq.com/openai/v1
  AI_ASR_MODE      - api        (critical: avoids slow local Whisper)
  AI_ASR_MODEL     - whisper-large-v3-turbo
Run with --no-llm (the API default) so no second model is needed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

APP_DIR = Path(__file__).resolve().parent
JOBS_DIR = Path(os.getenv("JOBS_DIR", "/tmp/shorts-jobs"))
JOBS_DIR.mkdir(parents=True, exist_ok=True)
MAX_CONCURRENT_JOBS = max(1, int(os.getenv("API_MAX_JOBS", "2")))
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", str(6 * 60 * 60)))

executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_JOBS)
jobs: dict[str, dict] = {}
lock = threading.Lock()

app = FastAPI(title="Viral Short Generator", version="1.0")


# ----------------------------- helpers -----------------------------
def _job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def _append_log(job_id: str, line: str) -> None:
    path = _job_dir(job_id) / "log.txt"
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _tail_log(job_id: str, lines: int = 20) -> list[str]:
    path = _job_dir(job_id) / "log.txt"
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def _run_job(job_id: str, cmd: list[str]) -> None:
    """Run make_short.py as a subprocess so each job is isolated."""
    try:
        with lock:
            jobs[job_id]["status"] = "running"
            jobs[job_id]["started_at"] = time.time()
        _append_log(job_id, "$ " + " ".join(cmd))

        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUTF8"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=str(APP_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            _append_log(job_id, line.rstrip())
        code = proc.wait()

        output = _job_dir(job_id) / "output.mp4"
        with lock:
            if code == 0 and output.exists() and output.stat().st_size > 0:
                jobs[job_id].update(
                    status="done",
                    output=str(output),
                    size_bytes=output.stat().st_size,
                )
            else:
                jobs[job_id].update(
                    status="error",
                    error=f"make_short.py exited with code {code}",
                )
    except Exception as exc:  # noqa: BLE001
        with lock:
            jobs[job_id].update(status="error", error=str(exc))
        _append_log(job_id, f"ERROR: {exc}")


def _cleanup_old_jobs() -> None:
    """Remove finished job folders older than JOB_TTL_SECONDS."""
    now = time.time()
    with lock:
        stale = [
            jid for jid, info in jobs.items()
            if info.get("finished_at") and now - info["finished_at"] > JOB_TTL_SECONDS
        ]
        for jid in stale:
            del jobs[jid]
    for jid in stale:
        folder = _job_dir(jid)
        if folder.exists():
            import shutil
            shutil.rmtree(folder, ignore_errors=True)


def _cleanup_loop() -> None:
    while True:
        time.sleep(600)
        try:
            _cleanup_old_jobs()
        except Exception:
            pass


threading.Thread(target=_cleanup_loop, daemon=True).start()


# ----------------------------- endpoints -----------------------------
@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "max_concurrent_jobs": MAX_CONCURRENT_JOBS,
        "active_jobs": sum(1 for j in jobs.values() if j["status"] in ("queued", "running")),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """
    <!doctype html><html><head><title>Viral Short Generator</title></head>
    <body style="font-family:sans-serif;max-width:640px;margin:40px auto">
      <h1>Viral Short Generator</h1>
      <form action="/process" method="post" enctype="multipart/form-data">
        <p>Video: <input type="file" name="video" accept="video/*" required></p>
        <p>Logo (optional): <input type="file" name="logo" accept="image/*"></p>
        <p>Duration (20-58): <input type="number" name="duration" value="45"></p>
        <p><label><input type="checkbox" name="no_captions" value="true" checked> No captions (faster)</label></p>
        <p><label><input type="checkbox" name="no_hook" value="true" checked> No hook</label></p>
        <p><label><input type="checkbox" name="no_llm" value="true" checked> No LLM</label></p>
        <p><label><input type="checkbox" name="multi_clip" value="true" checked> Multi-clip</label></p>
        <p><button type="submit">Start</button></p>
      </form>
      <p>Check status with <code>/status/&lt;job_id&gt;</code>, download with <code>/download/&lt;job_id&gt;</code>.</p>
    </body></html>
    """


@app.post("/process")
async def process(
    video: UploadFile = File(...),
    logo: UploadFile | None = File(None),
    duration: int = Form(45),
    no_captions: bool = Form(True),
    no_hook: bool = Form(True),
    no_llm: bool = Form(True),
    no_zoom: bool = Form(True),
    keep_dimensions: bool = Form(True),
    multi_clip: bool = Form(True),
    no_enhance: bool = Form(False),
    workers: int = Form(0),
) -> JSONResponse:
    duration = max(20, min(58, duration))
    job_id = uuid.uuid4().hex[:12]
    folder = _job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)

    video_name = Path(video.filename or "input.mp4").name
    video_path = folder / ("input_" + video_name)
    with video_path.open("wb") as f:
        f.write(await video.read())

    logo_path = None
    if logo and logo.filename:
        logo_path = folder / ("logo_" + Path(logo.filename).name)
        with logo_path.open("wb") as f:
            f.write(await logo.read())

    output_path = folder / "output.mp4"
    cmd = [
        sys.executable, str(APP_DIR / "make_short.py"),
        "--input", str(video_path),
        "--output", str(output_path),
        "--duration", str(duration),
    ]
    for flag, enabled in (
        ("--no-captions", no_captions),
        ("--no-hook", no_hook),
        ("--no-llm", no_llm),
        ("--no-zoom", no_zoom),
        ("--keep-dimensions", keep_dimensions),
        ("--multi-clip", multi_clip),
        ("--no-enhance", no_enhance),
    ):
        if enabled:
            cmd.append(flag)
    if logo_path:
        cmd += ["--logo", str(logo_path)]
    if workers and workers > 0:
        cmd += ["--workers", str(workers)]

    with lock:
        jobs[job_id] = {"status": "queued", "created_at": time.time()}
    executor.submit(_run_job, job_id, cmd)

    return JSONResponse({
        "job_id": job_id,
        "status_url": f"/status/{job_id}",
        "download_url": f"/download/{job_id}",
    })


@app.get("/status/{job_id}")
def status(job_id: str) -> JSONResponse:
    with lock:
        info = jobs.get(job_id)
        if not info:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        data = dict(info)
    data["log"] = _tail_log(job_id)
    return JSONResponse(data)


@app.get("/download/{job_id}")
def download(job_id: str) -> FileResponse:
    with lock:
        info = jobs.get(job_id)
    if not info:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    if info.get("status") != "done":
        raise HTTPException(status_code=409, detail=f"Job is {info.get('status')}, not done")
    output = Path(info["output"])
    if not output.exists():
        raise HTTPException(status_code=404, detail="Output file missing")
    return FileResponse(output, media_type="video/mp4", filename="short.mp4")
