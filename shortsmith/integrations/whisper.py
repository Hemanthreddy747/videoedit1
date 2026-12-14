"""Speech-to-text: faster-whisper (MIT) with an openai-whisper fallback.

Used for captions in "original audio" mode and to seed the script from what was
actually said. Returns word-level timestamps so captions stay frame-accurate.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path


def available() -> str:
    if importlib.util.find_spec("faster_whisper") is not None:
        return "faster-whisper"
    if importlib.util.find_spec("whisper") is not None:
        return "openai-whisper"
    return ""


def transcribe(path: str | Path, model_size: str = "base.en", device: str = "auto") -> dict:
    engine = available()
    if not engine:
        return {}
    if engine == "faster-whisper":
        return _faster(path, model_size, device)
    return _openai(path, model_size)


def _faster(path: str | Path, model_size: str, device: str) -> dict:
    from faster_whisper import WhisperModel  # type: ignore

    if device in ("", "auto", None):
        device = "cuda" if _has_cuda() else "cpu"
    compute = "float16" if device == "cuda" else "int8"
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute)
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
    audio = _audio_array(path)
    segments, info = model.transcribe(audio if audio is not None else str(path), word_timestamps=True, vad_filter=True)
    words, chunks = [], []
    for seg in segments:
        chunks.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "text": seg.text.strip()})
        for word in seg.words or []:
            words.append({"w": word.word.strip(), "start": round(word.start, 3), "end": round(word.end, 3)})
    return {
        "text": " ".join(chunk["text"] for chunk in chunks).strip(),
        "words": words,
        "segments": chunks,
        "engine": f"faster-whisper:{model_size}:{info.language}",
    }


def _openai(path: str | Path, model_size: str) -> dict:
    import whisper  # type: ignore

    model = whisper.load_model(model_size.replace(".en", ""))
    result = model.transcribe(str(path), word_timestamps=True)
    words, chunks = [], []
    for seg in result.get("segments", []):
        chunks.append(
            {"start": round(float(seg["start"]), 3), "end": round(float(seg["end"]), 3), "text": seg["text"].strip()}
        )
        for word in seg.get("words", []) or []:
            words.append(
                {
                    "w": str(word["word"]).strip(),
                    "start": round(float(word["start"]), 3),
                    "end": round(float(word["end"]), 3),
                }
            )
    return {
        "text": result.get("text", "").strip(),
        "words": words,
        "segments": chunks,
        "engine": f"openai-whisper:{model_size}",
    }


def _has_cuda() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        try:
            import ctranslate2  # type: ignore

            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False


def _audio_array(path: str | Path):
    """Decode to 16 kHz mono float32 with ffmpeg.

    faster-whisper's bundled PyAV decoder breaks on some av releases; ffmpeg is
    already a hard dependency here, so decode through it and pass an array.
    Returns None when numpy is unavailable (caller falls back to the path).
    """
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None
    import subprocess

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-v", "error",
            "-i", str(path), "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-",
        ],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("ffmpeg could not decode audio for transcription")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
