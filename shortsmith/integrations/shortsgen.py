"""Adapter for Anil-matcha/AI-Youtube-Shorts-Generator (MIT).

That project does the expensive editorial work on long footage: Whisper
transcript, LLM virality ranking, hook sentences and face-tracked 9:16 crops.
We consume its `--output-json` and turn the chosen highlights into a shortsmith
timeline, then add our captions, loudness pass and cover.

Repo: https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import shorts_gen_dir


def repo_path(explicit: str | None = None) -> Path | None:
    return shorts_gen_dir(explicit)


def run(
    repo: str | Path,
    video: str | Path,
    json_out: str | Path,
    num_clips: int = 3,
    aspect: str = "9:16",
    mode: str = "local",
    format_: str = "1080",
    language: str | None = None,
) -> dict:
    root = Path(repo)
    out = Path(json_out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(root / "main.py"),
        str(Path(video).resolve()),
        "--mode",
        mode,
        "--num-clips",
        str(num_clips),
        "--aspect-ratio",
        aspect,
        "--format",
        format_,
        "--output-json",
        str(out),
    ]
    if language:
        cmd += ["--language", language]
    print(f"  running {root.name}/main.py --mode {mode} --num-clips {num_clips}")
    proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, errors="replace")
    if proc.returncode != 0 or not out.exists():
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-15:])
        raise RuntimeError(
            "AI-Youtube-Shorts-Generator failed.\n"
            f"  repo : {root}\n"
            f"  hint : local mode needs an LLM key in {root / '.env'} "
            "(OPENAI_API_KEY or GEMINI_API_KEY), ffmpeg and faster-whisper.\n"
            f"  tail :\n{tail}"
        )
    return json.loads(out.read_text(encoding="utf-8"))


def _num(value, fallback=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def normalise(data: dict | list) -> dict:
    """Accept this repo's schema or any list of {start,end,...} clips."""
    if isinstance(data, list):
        raw = data
        transcript = {}
    else:
        transcript = data.get("transcript") or {}
        raw = data.get("shorts") or data.get("clips") or data.get("highlights") or data.get("moments") or []

    clips = []
    for item in raw:
        start = _num(item.get("start_time", item.get("start", item.get("startTime"))), -1)
        end = _num(item.get("end_time", item.get("end", item.get("endTime"))), -1)
        if start < 0 or end <= start:
            continue
        clips.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "title": (item.get("title") or item.get("name") or "").strip(),
                "hook": (item.get("hook_sentence") or item.get("hook") or "").strip(),
                "score": _num(item.get("score", item.get("viral_score")), 0),
                "reason": (item.get("virality_reason") or item.get("reason") or "").strip(),
            }
        )
    clips.sort(key=lambda c: c["start"])

    segments = []
    for seg in transcript.get("segments") or []:
        start = _num(seg.get("start"), -1)
        end = _num(seg.get("end"), -1)
        text = (seg.get("text") or "").strip()
        if start >= 0 and end > start and text:
            segments.append({"start": round(start, 3), "end": round(end, 3), "text": text})

    return {"clips": clips, "segments": segments, "source": (data.get("source_video_url") if isinstance(data, dict) else "")}


def words_from_segments(segments: list[dict]) -> list[dict]:
    """Turn segment-level subtitles into pseudo word timings for our captions."""
    words: list[dict] = []
    for seg in segments:
        tokens = seg["text"].split()
        if not tokens:
            continue
        weights = [max(2, len(token)) for token in tokens]
        scale = max(0.05, (seg["end"] - seg["start"]) / max(1, sum(weights)))
        cursor = seg["start"]
        for token, weight in zip(tokens, weights):
            span = max(0.08, weight * scale)
            words.append({"w": token, "start": round(cursor, 3), "end": round(cursor + span, 3)})
            cursor += span
    return words
