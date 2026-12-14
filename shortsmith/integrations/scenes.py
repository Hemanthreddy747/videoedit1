"""Shot detection: PySceneDetect when present, ffmpeg's scdet otherwise."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

from .. import ffmpeg


def available() -> bool:
    return shutil.which("scenedetect") is not None


def detect(path: str | Path, fps: float = 30.0, threshold: float = 27.0, out_dir: str | Path | None = None) -> list[float]:
    if available():
        scenes = _pyscenedetect(path, out_dir or Path(path).parent, threshold)
        if scenes:
            return scenes
    return ffmpeg.detect_scenes(path, threshold=0.32)


def _pyscenedetect(path: str | Path, out_dir: str | Path, threshold: float) -> list[float]:
    work = Path(out_dir) / "scenes"
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        "scenedetect",
        "-i",
        str(path),
        "-o",
        str(work),
        "-q",
        "detect-adaptive",
        "--threshold",
        f"{threshold:g}",
        "list-scenes",
        "--filename",
        f"{Path(path).stem}-scenes.csv",
        "-f",
        "csv",
    ]
    proc = ffmpeg.run(cmd, check=False)
    if proc.returncode != 0:
        return []
    csv_path = work / f"{Path(path).stem}-scenes.csv"
    if not csv_path.exists():
        return []
    times: list[float] = []
    try:
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            rows = list(csv.reader(fh))
    except OSError:
        return []
    if not rows:
        return []
    header = [cell.strip().lower() for cell in rows[0]]
    column = next((i for i, cell in enumerate(header) if "start time" in cell), None)
    if column is None:
        column = 3 if len(rows[0]) > 3 else 1
    for row in rows[1:]:
        if column < len(row):
            try:
                times.append(round(float(row[column]), 3))
            except ValueError:
                continue
    return sorted(set(t for t in times if t > 0))
