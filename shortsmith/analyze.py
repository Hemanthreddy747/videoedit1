"""Stage 1 - discover footage and measure it.

Engines (auto-detected, ffmpeg always available as the floor):
  * shots   - PySceneDetect if installed, else ffmpeg scdet
  * speech  - Whisper (faster-whisper) if installed, else skipped
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import ffmpeg
from .integrations import scenes as scenes_tool
from .integrations import whisper as stt
from .plan import Plan

VIDEO_EXT = ffmpeg.VIDEO_EXT


def discover(raw_dir: str | Path) -> list[Path]:
    root = Path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"raw footage folder not found: {root}")
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in VIDEO_EXT and not p.name.startswith(".")
    ]


def fingerprint(path: Path) -> str:
    stat = path.stat()
    blob = f"{path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def analyze_source(path: Path, plan: Plan, with_transcript: bool = False) -> dict:
    info = ffmpeg.probe(path)
    entry = {
        "path": str(path),
        "fingerprint": fingerprint(path),
        "duration": info.duration,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "orientation": info.orientation,
        "has_video": info.has_video,
        "has_audio": info.has_audio,
        "silences": [],
        "scenes": [],
        "loudness": {},
        "transcript": {},
    }
    if info.has_audio:
        entry["silences"] = ffmpeg.detect_silence(
            path, plan.setting("silence_db"), plan.setting("silence_min")
        )
        entry["loudness"] = ffmpeg.measure_loudness(
            path, plan.setting("target_lufs"), plan.setting("true_peak")
        )
    if info.has_video:
        engine = str(plan.setting("scenes_engine", "auto"))
        if engine != "ffmpeg" and scenes_tool.available():
            entry["scenes"] = scenes_tool.detect(path, info.fps, out_dir=plan.dir("prep", "scenes"))
            entry["scene_engine"] = "pyscenedetect"
        if not entry["scenes"]:
            entry["scenes"] = ffmpeg.detect_scenes(path, plan.setting("scene_threshold"))
            entry["scene_engine"] = "ffmpeg-scdet"
    if with_transcript and info.has_audio:
        entry["transcript"] = stt.transcribe(
            path, str(plan.setting("stt_model", "base.en")), str(plan.setting("stt_device", "auto"))
        )
    return entry


def add_source(plan: Plan, path: str | Path, with_transcript: bool = False) -> dict:
    """Analyse one file and register it (used by the clip-import flow)."""
    entry = analyze_source(Path(path), plan, with_transcript=with_transcript)
    plan.data["sources"] = [s for s in plan.sources if s["path"] != entry["path"]] + [entry]
    plan.save()
    return entry


def run(plan: Plan, with_transcript: bool = False, force: bool = False, quiet: bool = False) -> Plan:
    raw = Path(plan.data["raw_dir"])
    files = discover(raw)
    if not files:
        raise FileNotFoundError(f"no video files under {raw}")

    known = {s["path"]: s for s in plan.sources}
    entries = []
    for idx, file in enumerate(files, 1):
        cached = known.get(str(file))
        if cached and not force and cached.get("fingerprint") == fingerprint(file):
            entries.append(cached)
            if not quiet:
                print(f"  [{idx}/{len(files)}] cached  {file.name}")
            continue
        if not quiet:
            print(f"  [{idx}/{len(files)}] probing {file.name} ...")
        entries.append(analyze_source(file, plan, with_transcript=with_transcript))
        if not quiet:
            item = entries[-1]
            print(
                f"            {item['duration']:.2f}s  {item['width']}x{item['height']}  "
                f"{len(item['silences'])} silent  {len(item['scenes'])} shots  "
                f"[{item.get('scene_engine', '-')}]"
            )
            if item.get("transcript"):
                print(f"            transcript: {len(item['transcript'].get('words') or [])} words")

    plan.data["sources"] = entries
    plan.log_stage("analyze", f"{len(entries)} source(s)")
    plan.mark_stage("analyze")
    plan.save()
    return plan


def transcript_text(plan: Plan) -> str:
    parts = []
    for src in plan.sources:
        text = (src.get("transcript") or {}).get("text") or ""
        if text:
            parts.append(text)
    return " ".join(parts).strip()


def load_transcript(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if "words" in data:
        return data
    if "segments" in data:
        from .integrations.shortsgen import words_from_segments

        return {"text": " ".join(s.get("text", "") for s in data["segments"]),
                "words": words_from_segments(data["segments"]), "segments": data["segments"]}
    return {}
