"""Integration registry.

shortsmith is deliberately thin: the hard parts are delegated to maintained
open-source projects, and every adapter degrades gracefully to a built-in
ffmpeg path when the upstream tool is missing.

| stage            | upstream project                                   | license    |
| ---------------- | -------------------------------------------------- | ---------- |
| dead-air cuts    | WyattBlue/auto-editor                              | Unlicense  |
| shot detection   | Breakthrough/PySceneDetect                         | BSD-3      |
| transcript       | SYSTRAN/faster-whisper                             | MIT        |
| voice            | rany2/edge-tts  (SAPI fallback)                    | GPL-3.0    |
| highlight clips  | Anil-matcha/AI-Youtube-Shorts-Generator             | MIT        |
| stitch/mix/burn  | FFmpeg (libx264, libass, loudnorm, sidechain)       | LGPL/GPL   |
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

SHORTS_GEN_REPO = "https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator"

UPSTREAM = {
    "auto-editor": {
        "repo": "https://github.com/WyattBlue/auto-editor",
        "license": "Unlicense",
        "install": "pip install auto-editor",
        "purpose": "dead-air / silence removal with EDL export",
    },
    "edge-tts": {
        "repo": "https://github.com/rany2/edge-tts",
        "license": "GPL-3.0",
        "install": "pip install edge-tts",
        "purpose": "natural neural voices for the narration",
    },
    "faster-whisper": {
        "repo": "https://github.com/SYSTRAN/faster-whisper",
        "license": "MIT",
        "install": "pip install faster-whisper",
        "purpose": "word-level transcripts and captions",
    },
    "scenedetect": {
        "repo": "https://github.com/Breakthrough/PySceneDetect",
        "license": "BSD-3-Clause",
        "install": "pip install scenedetect[opencv]",
        "purpose": "shot boundaries for pacing",
    },
    "shorts-generator": {
        "repo": SHORTS_GEN_REPO,
        "license": "MIT",
        "install": f"git clone {SHORTS_GEN_REPO}.git && pip install -r requirements-local.txt",
        "purpose": "LLM highlight ranking + face-tracked vertical clips",
    },
}


def _module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def shorts_gen_dir(explicit: str | None = None) -> Path | None:
    candidates = [explicit, os.environ.get("SHORTS_GEN_DIR")]
    candidates += [
        Path.cwd() / "AI-Youtube-Shorts-Generator",
        Path.cwd().parent / "AI-Youtube-Shorts-Generator",
        Path.home() / "AI-Youtube-Shorts-Generator",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if (path / "main.py").exists() and (path / "shorts_generator").is_dir():
            return path.resolve()
    return None


def status() -> dict[str, dict]:
    auto_editor = shutil.which("auto-editor")
    edge = shutil.which("edge-tts")
    scene = shutil.which("scenedetect")
    repo = shorts_gen_dir()
    items = {
        "auto-editor": {
            "available": bool(auto_editor),
            "version": _version(["auto-editor", "--version"]) if auto_editor else "",
            "detail": auto_editor or "not on PATH",
        },
        "edge-tts": {
            "available": bool(edge),
            "version": _version(["edge-tts", "--version"]) if edge else "",
            "detail": edge or "not on PATH",
        },
        "faster-whisper": {
            "available": _module("faster_whisper"),
            "version": "",
            "detail": "python module" if _module("faster_whisper") else "not installed",
        },
        "scenedetect": {
            "available": bool(scene),
            "version": _version(["scenedetect", "--version"]) if scene else "",
            "detail": scene or "not on PATH",
        },
        "shorts-generator": {
            "available": bool(repo),
            "version": "",
            "detail": str(repo) if repo else "clone the repo or set SHORTS_GEN_DIR",
        },
    }
    for key, item in items.items():
        item.update(UPSTREAM[key])
        item["name"] = key
    return items


def _version(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=20)
        text = (proc.stdout or proc.stderr or "").strip().splitlines()
        return text[0][:60] if text else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def install_hint(names: list[str] | None = None) -> str:
    keys = names or list(UPSTREAM)
    lines = []
    for key in keys:
        if key in UPSTREAM:
            lines.append(f"  {key:<16} {UPSTREAM[key]['install']}")
    return "\n".join(lines)


def install(names: list[str]) -> int:
    """pip-install the Python-shipped tools (not the shorts-generator repo)."""
    pkgs = {"auto-editor": "auto-editor", "edge-tts": "edge-tts",
            "faster-whisper": "faster-whisper", "scenedetect": "scenedetect[opencv]"}
    targets = [pkgs[n] for n in (names or pkgs) if n in pkgs]
    if not targets:
        print("nothing to install")
        return 0
    print("pip install " + " ".join(targets))
    return subprocess.call([sys.executable, "-m", "pip", "install", *targets])
