"""Thin, dependency-free wrappers around ffmpeg/ffprobe.

Everything here shells out to the ffmpeg binaries. No re-encoding logic lives
in this module; it only probes, measures and runs filter graphs that callers
build.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi", ".mts", ".m2ts", ".mpg", ".mpeg"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg/ffprobe invocation fails."""


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    has_video: bool
    has_audio: bool
    video_codec: str = ""
    audio_codec: str = ""
    bitrate: int = 0
    rotation: int = 0
    sample_rate: int = 0

    @property
    def orientation(self) -> str:
        if not self.width or not self.height:
            return "unknown"
        ratio = self.width / self.height
        if ratio > 1.15:
            return "landscape"
        if ratio < 0.87:
            return "portrait"
        return "square"


def _which(name: str) -> str:
    found = shutil.which(name)
    return found or name


def run(args, cwd=None, check=True, timeout=None) -> subprocess.CompletedProcess:
    cmd = [str(a) for a in args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment problem
        raise FFmpegError(f"{cmd[0]} not found on PATH. Install ffmpeg and retry.") from exc
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-30:])
        raise FFmpegError("command failed: {}\n{}".format(" ".join(cmd[:8]), tail))
    return proc


def ffmpeg(*args, cwd=None, check=True, timeout=None) -> subprocess.CompletedProcess:
    return run([_which("ffmpeg"), "-hide_banner", "-nostdin", "-y", *args], cwd=cwd, check=check, timeout=timeout)


def ffprobe(*args, check=True) -> subprocess.CompletedProcess:
    return run([_which("ffprobe"), "-hide_banner", "-v", "error", *args], check=check)


def check_tools() -> dict:
    tools = {"ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe"))}
    filters = ""
    if tools["ffmpeg"]:
        filters = ffmpeg("-filters", check=False).stdout or ""
        filters += ffmpeg("-filters", check=False).stderr or ""
    tools["libass"] = " subtitles " in filters
    tools["drawtext"] = " drawtext " in filters
    tools["loudnorm"] = " loudnorm " in filters
    tools["sidechain"] = " sidechaincompress " in filters
    return tools


# --------------------------------------------------------------------------- probe

def _fps(raw: str) -> float:
    try:
        if "/" in raw:
            num, den = raw.split("/", 1)
            return float(num) / float(den) if float(den) else 0.0
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def probe(path: str | Path) -> MediaInfo:
    proc = ffprobe(
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    )
    data = json.loads(proc.stdout or "{}")
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(fmt.get("duration") or 0.0)
    if not duration and video:
        duration = float(video.get("duration") or 0.0)

    width = int((video or {}).get("width") or 0)
    height = int((video or {}).get("height") or 0)
    rotation = 0
    if video:
        for side in video.get("side_data_list", []) or []:
            if "rotation" in side:
                rotation = int(float(side["rotation"]))
        try:
            rotation = rotation or int(float((video.get("tags") or {}).get("rotate", 0)))
        except (TypeError, ValueError):
            rotation = rotation
    if abs(rotation) % 180 == 90:
        width, height = height, width

    fps = _fps((video or {}).get("avg_frame_rate", "0/1")) or _fps((video or {}).get("r_frame_rate", "0/1"))

    return MediaInfo(
        path=str(path),
        duration=round(duration, 4),
        width=width,
        height=height,
        fps=round(fps, 3),
        has_video=bool(video),
        has_audio=bool(audio),
        video_codec=(video or {}).get("codec_name", ""),
        audio_codec=(audio or {}).get("codec_name", ""),
        bitrate=int(float(fmt.get("bit_rate") or 0)),
        rotation=rotation,
        sample_rate=int((audio or {}).get("sample_rate") or 0),
    )


# --------------------------------------------------------------------------- analysis

def detect_silence(path: str | Path, noise_db: float = -32.0, min_dur: float = 0.28) -> list[list[float]]:
    """Return [[start, end], ...] silent ranges in seconds."""
    proc = ffmpeg(
        "-i",
        str(path),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_dur}",
        "-f",
        "null",
        "-",
        check=False,
    )
    log = (proc.stderr or "")
    starts = [float(m) for m in re.findall(r"silence_start:\s*(-?[\d.]+)", log)]
    ends = [float(m) for m in re.findall(r"silence_end:\s*(-?[\d.]+)", log)]
    spans = []
    for idx, start in enumerate(starts):
        end = ends[idx] if idx < len(ends) else None
        if end is None:
            end = float(re.findall(r"Duration:\s*(\d+):(\d+):([\d.]+)", log)[0][2]) if False else None
        if end is None:
            continue
        spans.append([max(0.0, round(start, 3)), round(end, 3)])
    return spans


def detect_scenes(path: str | Path, threshold: float = 0.32) -> list[float]:
    """Return timestamps (seconds) where the picture changes hard."""
    proc = ffmpeg(
        "-i",
        str(path),
        "-an",
        "-vf",
        f"scdet=threshold={max(1.0, threshold * 100):.1f},metadata=mode=print:file=-",
        "-f",
        "null",
        "-",
        check=False,
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    times = sorted({round(float(t), 3) for t in re.findall(r"lavfi\.scd\.time=([\d.]+)", text)})
    return times


def measure_loudness(path: str | Path, target: float = -14.0, peak: float = -1.5) -> dict:
    """EBU R128 measurement via loudnorm's JSON print."""
    proc = ffmpeg(
        "-i",
        str(path),
        "-vn",
        "-af",
        f"loudnorm=I={target}:TP={peak}:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
        check=False,
    )
    text = proc.stderr or ""
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", text, re.S)
    if not match:
        return {}
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    out = {}
    for src, dst in (
        ("input_i", "input_i"),
        ("input_tp", "input_tp"),
        ("input_lra", "input_lra"),
        ("input_thresh", "input_thresh"),
        ("target_offset", "target_offset"),
    ):
        try:
            out[dst] = float(raw.get(src, "nan"))
        except (TypeError, ValueError):
            out[dst] = float("nan")
    return out


def detect_black(path: str | Path, min_dur: float = 0.25, pix_th: float = 0.12) -> list[tuple[float, float]]:
    proc = ffmpeg(
        "-i",
        str(path),
        "-an",
        "-vf",
        f"blackdetect=d={min_dur}:pix_th={pix_th}",
        "-f",
        "null",
        "-",
        check=False,
    )
    log = proc.stderr or ""
    starts = [float(x) for x in re.findall(r"black_start:([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"black_end:([\d.]+)", log)]
    return list(zip(starts, ends + [starts[-1] + min_dur] * (len(starts) - len(ends)))) if starts else []


# --------------------------------------------------------------------------- helpers

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

_font_cache: dict = {}


def default_font() -> str | None:
    """Absolute path to a bold TTF, or None. drawtext needs this on Windows."""
    if "path" in _font_cache:
        return _font_cache["path"]
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            _font_cache["path"] = candidate
            return candidate
    _font_cache["path"] = None
    return None


def drawtext_font() -> str:
    """The `fontfile=...` fragment for drawtext, escaped for a filtergraph."""
    font = default_font()
    if not font:
        return ""
    return f"fontfile='{Path(font).as_posix().replace(':', chr(92) + ':')}'"


def extract_frame(video: str | Path, at: float, out: str | Path) -> None:
    ffmpeg(
        "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-frames:v", "1",
        "-update", "1", "-q:v", "2", str(out),
    )


def concat(demuxer_file: str | Path, out: str | Path, cwd=None, copy: bool = True) -> None:
    """Concatenate clips listed in a concat demuxer file."""
    args = ["-f", "concat", "-safe", "0", "-i", str(demuxer_file)]
    if copy:
        args += ["-c", "copy", "-movflags", "+faststart"]
    else:
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", "-b:a", "256k"]
    ffmpeg(*args, str(out), cwd=cwd)


def atempo_chain(factor: float) -> str:
    """atempo accepts 0.5..100 in modern builds, but 0.5..2 stages are safer."""
    factor = max(0.5, min(4.0, float(factor)))
    parts = []
    while factor > 2.0:
        parts.append("atempo=2.0")
        factor /= 2.0
    while factor < 0.5:
        parts.append("atempo=0.5")
        factor /= 0.5
    parts.append(f"atempo={factor:.5f}")
    return ",".join(parts)


def escape_drawtext(text: str) -> str:
    """Escape a string for use inside a drawtext text=' ' clause."""
    out = text.replace("\\", r"\\\\")
    out = out.replace(":", r"\:")
    out = out.replace("'", r"\\'")
    out = out.replace("%", r"\%")
    out = out.replace(",", r"\,")
    out = out.replace("[", r"\[").replace("]", r"\]")
    out = out.replace("\n", r"\n")
    return out


def filter_path(path: str | Path) -> str:
    """Quote/escape a filesystem path for use as a filter argument."""
    p = Path(path).resolve().as_posix()
    p = p.replace(":", r"\:")
    return f"'{p}'"


def wrap_text(text: str, width: int = 16) -> str:
    words, lines, line = text.split(), [], ""
    for word in words:
        candidate = f"{line} {word}".strip()
        if len(candidate) <= width or not line:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return "\n".join(lines)
