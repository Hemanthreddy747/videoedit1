"""Audio plumbing: WAV inspection and sample-accurate track assembly.

Used by the voice stage (to place narration lines on the timeline) and by the
mixer. Kept dependency-free; numpy is used only when it is already installed.
"""
from __future__ import annotations

import array
import math
import wave
from pathlib import Path

from . import ffmpeg

SR = 48000


def wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as fh:
        rate = fh.getframerate() or SR
        return fh.getnframes() / float(rate)


def to_pcm(src: str | Path, dst: str | Path, sr: int = SR, channels: int = 1) -> None:
    """Decode/resample anything ffmpeg understands into PCM s16 WAV."""
    ffmpeg.ffmpeg(
        "-i",
        str(src),
        "-vn",
        "-ar",
        str(sr),
        "-ac",
        str(channels),
        "-c:a",
        "pcm_s16le",
        str(dst),
    )


def _read_s16(path: str | Path):
    with wave.open(str(path), "rb") as fh:
        channels = fh.getnchannels()
        rate = fh.getframerate()
        raw = fh.readframes(fh.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    if channels > 1:
        samples = array.array("h", samples[::channels])
    return samples, rate


def build_track(placements: list[dict], total: float, out: str | Path, sr: int = SR) -> Path:
    """Lay mono WAVs onto one silent track at their start offsets."""
    frames = max(1, int(math.ceil(total * sr)) + int(sr * 0.05))
    try:
        import numpy as np  # type: ignore

        buffer = np.zeros(frames, dtype=np.float32)
        for item in placements:
            samples, rate = _read_s16(item["path"])
            if rate != sr:
                raise ValueError(f"{item['path']} must be {sr} Hz (got {rate})")
            data = np.frombuffer(samples.tobytes(), dtype=np.int16).astype(np.float32) / 32768.0
            gain = 10 ** (float(item.get("gain_db", 0.0)) / 20.0)
            start = int(round(float(item["start"]) * sr))
            end = min(frames, start + len(data))
            if start >= frames:
                continue
            buffer[start:end] += data[: end - start] * gain
        peak = float(np.max(np.abs(buffer))) if frames else 0.0
        if peak > 1.0:
            buffer *= 0.999 / peak
        pcm = (buffer * 32767.0).clip(-32768, 32767).astype("<i2")
        payload = pcm.tobytes()
    except ImportError:  # pragma: no cover - pure python fallback
        buffer = array.array("d", [0.0]) * 0
        buffer = array.array("d", bytes(8 * frames))
        for item in placements:
            samples, rate = _read_s16(item["path"])
            start = int(round(float(item["start"]) * sr))
            gain = 10 ** (float(item.get("gain_db", 0.0)) / 20.0)
            for idx, sample in enumerate(samples):
                pos = start + idx
                if pos >= frames:
                    break
                buffer[pos] += (sample / 32768.0) * gain
        pcm_out = array.array("h", [0]) * 0
        pcm_out = array.array("h", bytes(2 * frames))
        for idx, value in enumerate(buffer):
            pcm_out[idx] = max(-32768, min(32767, int(value * 32767)))
        payload = pcm_out.tobytes()

    dst = Path(out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(payload)
    return dst
