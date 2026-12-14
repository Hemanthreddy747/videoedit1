"""auto-editor adapter (https://github.com/WyattBlue/auto-editor, Unlicense).

We do not re-implement silence detection when this tool is available. Instead we
ask auto-editor for an EDL, parse the source in/out timecodes and feed those
ranges into our own timeline, so we keep control of pacing, captions and audio.

CLI used:
    auto-editor <file> --export edl --edit audio --margin 0.08s,0.15s -q ...
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from .. import ffmpeg

TIMECODE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[:;](\d{2})")
EVENT = re.compile(r"^\s*(\d{3,6})\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)")


def available() -> bool:
    return shutil.which("auto-editor") is not None


def _seconds(tc: str, fps: float) -> float:
    match = TIMECODE.search(tc)
    if not match:
        return 0.0
    hours, minutes, seconds, frames = (int(x) for x in match.groups())
    return hours * 3600 + minutes * 60 + seconds + frames / max(1.0, fps)


def parse_edl(path: str | Path, fps: float) -> list[list[float]]:
    """Parse a CMX 3600 EDL into [[src_in, src_out], ...] seconds."""
    ranges: list[list[float]] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = EVENT.match(line)
        if not match:
            continue
        src_in, src_out = match.group(5), match.group(6)
        if not TIMECODE.search(src_in):
            continue
        start, end = _seconds(src_in, fps), _seconds(src_out, fps)
        if end > start + 0.02:
            ranges.append([round(start, 3), round(end, 3)])
    return ranges


def cut_ranges(
    source: str | Path,
    out_dir: str | Path,
    fps: float = 30.0,
    edit: str = "audio",
    margin: str = "0.08s,0.15s",
    smooth: str = "0.15s,0.08s",
) -> list[list[float]]:
    """Ask auto-editor for its cut list. Returns [] when it fails (caller falls back)."""
    if not available():
        return []
    src = Path(source)
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    edl = work / f"{src.stem}.edl"
    cmd = [
        "auto-editor",
        str(src),
        "--export",
        "edl",
        "--output",
        str(edl),
        "--edit",
        edit,
        "--margin",
        margin,
        "--smooth",
        smooth,
        "--time-base",
        f"{fps:g}",
        "--no-open",
        "--quiet",
    ]
    try:
        proc = ffmpeg.run(cmd, check=False)
    except ffmpeg.FFmpegError:
        return []
    if proc.returncode != 0 or not edl.exists():
        return []
    try:
        ranges = parse_edl(edl, fps)
    except OSError:
        return []
    return ranges
