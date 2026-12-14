"""Stage 4 - voice fill: synthesize narration and fit it to the cut.

Backends (first available wins when `tts = auto`):
  * edge  - `pip install edge-tts`, best quality, needs network, free.
  * sapi  - Windows System.Speech, offline, zero install (default on Windows).
  * say   - macOS built-in.

Every line is cached by (backend, voice, rate, text), so re-running the stage is
fast and deterministic. Long lines are sped up (atempo) before anything is cut.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import audio, ffmpeg
from .plan import Plan

EDGE_VOICE = "en-US-ChristopherNeural"
SAPI_VOICE = "Microsoft Zira Desktop"
MAX_SPEED = 1.45


def detect_backend(preference: str = "auto") -> str:
    pref = (preference or "auto").lower()
    if pref != "auto":
        return pref
    if shutil.which("edge-tts"):
        return "edge"
    if sys.platform.startswith("win"):
        return "sapi"
    if sys.platform == "darwin" and shutil.which("say"):
        return "say"
    return "none"


def _cache_key(backend: str, voice: str, rate: int, text: str) -> str:
    blob = f"{backend}|{voice}|{rate}|{text}".encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:20]


def _synthesize_sapi(text: str, out: Path, voice: str, rate: int) -> None:
    txt = out.with_suffix(".txt")
    txt.write_text(text, encoding="utf-8")
    voice_safe = voice.replace("'", "''")
    script = (
        "$ErrorActionPreference='Stop';"
        "Add-Type -AssemblyName System.Speech;"
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"try{{$s.SelectVoice('{voice_safe}')}}catch{{}};"
        f"$s.Rate={max(-10, min(10, int(rate)))};"
        f"$s.SetOutputToWaveFile('{out}');"
        f"$text=Get-Content -Raw -Encoding UTF8 '{txt}';"
        "$s.Speak($text);"
        "$s.Dispose();"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    txt.unlink(missing_ok=True)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"SAPI TTS failed: {(proc.stderr or '').strip()[:400]}")


def _synthesize_edge(text: str, out: Path, voice: str, rate: int) -> None:
    txt = out.with_suffix(".txt")
    txt.write_text(text, encoding="utf-8")
    proc = subprocess.run(
        [
            "edge-tts",
            "--file",
            str(txt),
            "--voice",
            voice or EDGE_VOICE,
            f"--rate={int(rate):+d}%",
            "--write-media",
            str(out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    txt.unlink(missing_ok=True)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"edge-tts failed: {(proc.stderr or '').strip()[:400]}")


def _synthesize_say(text: str, out: Path, voice: str, rate: int) -> None:
    txt = out.with_suffix(".txt")
    txt.write_text(text, encoding="utf-8")
    cmd = ["say", "-f", str(txt), "-o", str(out), "--file-format=WAVE", "--data-format=LEI16@48000"]
    if voice:
        cmd += ["-v", voice]
    if rate:
        cmd += ["-r", str(180 + int(rate) * 8)]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=180)
    txt.unlink(missing_ok=True)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"say failed: {(proc.stderr or '').strip()[:400]}")


def synthesize(text: str, out: Path, backend: str, voice: str, rate: int) -> None:
    if backend == "sapi":
        _synthesize_sapi(text, out, voice, rate)
    elif backend == "edge":
        _synthesize_edge(text, out, voice, rate)
    elif backend == "say":
        _synthesize_say(text, out, voice, rate)
    else:
        raise RuntimeError("no TTS backend available; install edge-tts or run on Windows/macOS")


def fit_line(src: Path, target: float, dst: Path) -> dict:
    """Make a narration line occupy `target` seconds without cutting mid-word."""
    duration = audio.wav_duration(src)
    target = max(0.5, float(target))
    info = {"source_duration": round(duration, 3), "target": round(target, 3), "speed": 1.0, "status": "ok"}

    if duration <= target - 0.02:
        shutil.copyfile(src, dst)
        info["status"] = "padded" if duration < target - 0.25 else "ok"
        return info

    speed = duration / max(0.4, target - 0.06)
    info["speed"] = round(speed, 3)
    chain = []
    if speed > 1.005:
        chain.append(ffmpeg.atempo_chain(min(speed, MAX_SPEED)))
    if speed > MAX_SPEED:
        info["status"] = "rushed-trimmed"
    chain += [f"atrim=0:{target:.3f}", "afade=t=out:st={:.3f}:d=0.10".format(max(0.0, target - 0.12))]
    ffmpeg.ffmpeg("-i", str(src), "-af", ",".join(chain), "-ar", str(audio.SR), "-ac", "1", str(dst))
    return info


def run(plan: Plan, backend: str | None = None, force: bool = False) -> Plan:
    mode = plan.data.get("mode", "narrated")
    if mode == "original":
        plan.data["voice"] = {"backend": "none", "lines": {}, "total": 0.0, "coverage": 0.0}
        plan.log_stage("voice", "skipped (original audio mode)")
        plan.mark_stage("voice")
        plan.save()
        return plan

    chosen = detect_backend(backend or plan.setting("tts"))
    if chosen == "none":
        raise RuntimeError(
            "no TTS backend found. Install one:  pip install edge-tts   (or run on Windows for SAPI)"
        )
    voice = plan.setting("tts_voice") or (SAPI_VOICE if chosen == "sapi" else EDGE_VOICE)
    rate = int(plan.setting("tts_rate") or 0)

    cache = plan.dir("voice", "cache")
    work = plan.dir("voice")
    lead = float(plan.setting("voice_lead"))
    placements = plan.voice_placements()
    if not placements:
        raise RuntimeError("no narration lines assigned; run the `script` stage first")

    lines: dict[str, dict] = {}
    total_voice = 0.0
    for idx, item in enumerate(placements, 1):
        text = (item["text"] or "").strip()
        if not text:
            continue
        target = max(0.6, float(item["duration"]) - lead - 0.05)
        key = _cache_key(chosen, voice, rate, text)
        raw = cache / f"{key}.wav"
        if force or not raw.exists():
            tmp = work / f"tmp_{key}{'.mp3' if chosen == 'edge' else '.wav'}"
            synthesize(text, tmp, chosen, voice, rate)
            audio.to_pcm(tmp, raw, audio.SR, 1)
            tmp.unlink(missing_ok=True)
        fitted = work / f"line_{idx:02d}.wav"
        info = fit_line(raw, target, fitted)
        info.update(
            {
                "text": text,
                "file": str(fitted),
                "start": round(float(item["start"]) + lead, 4),
                "slot": round(float(item["duration"]), 3),
            }
        )
        lines[item["id"]] = info
        total_voice += audio.wav_duration(fitted)
        print(
            f"  line {idx:02d}  {info['source_duration']:5.2f}s -> {info['target']:5.2f}s  "
            f"x{info['speed']:.2f}  {info['status']}"
        )

    coverage = total_voice / max(0.1, plan.total_duration())
    plan.data["voice"] = {
        "backend": chosen,
        "voice": voice,
        "rate": rate,
        "lines": lines,
        "total": round(total_voice, 3),
        "coverage": round(coverage, 3),
    }
    plan.log_stage("voice", f"{len(lines)} lines via {chosen}")
    plan.mark_stage("voice")
    plan.save()
    return plan


def build_track(plan: Plan, out: str | Path | None = None) -> Path | None:
    lines = (plan.data.get("voice") or {}).get("lines") or {}
    if not lines:
        return None
    placements = [
        {"path": info["file"], "start": info["start"], "gain_db": 0.0}
        for info in lines.values()
        if Path(info["file"]).exists()
    ]
    if not placements:
        return None
    total = plan.total_duration() + 0.3
    dst = Path(out) if out else plan.build / "voice" / "voice-track.wav"
    audio.build_track(placements, total, dst, audio.SR)
    _normalise_track(dst, float(plan.setting("voice_lufs", -16.0)))
    return dst


def _normalise_track(path: Path, target: float) -> None:
    """Bring the narration bed to a known loudness so the final mix is predictable."""
    measured = ffmpeg.measure_loudness(path, target, -1.5)
    gain = target - float(measured.get("input_i", target))
    if abs(gain) < 0.4:
        return
    chain = f"volume={gain:.2f}dB"
    if gain > 0:
        chain += ",alimiter=limit=0.79:attack=5:release=50:level=false"
    tmp = path.with_name(path.stem + "-norm.wav")
    ffmpeg.ffmpeg(
        "-i", str(path), "-af", chain, "-ar", str(audio.SR), "-ac", "1",
        "-c:a", "pcm_s16le", str(tmp),
    )
    tmp.replace(path)


def ensure_backend_hint() -> str:
    backend = detect_backend("auto")
    if backend == "sapi":
        return f"offline Windows SAPI ({SAPI_VOICE})"
    if backend == "edge":
        return f"edge-tts ({EDGE_VOICE})"
    return backend
