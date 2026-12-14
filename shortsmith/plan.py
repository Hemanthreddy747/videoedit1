"""Project/plan model.

A Short is described by one JSON file (`build/<name>/plan.json`) that an agent
or a human can hand-edit between stages. Every stage reads it, mutates it and
writes it back, so `plan.json` is the single source of truth (an EDL plus
editorial metadata).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

PLAN_VERSION = 1

DEFAULTS: dict = {
    "width": 1080,
    "height": 1920,
    "fps": 30,
    "video_bitrate": "12M",
    "crf": 18,
    "preset": "veryfast",
    "max_duration": 45.0,
    "hard_max_duration": 180.0,
    "target_lufs": -14.0,
    "true_peak": -1.5,
    "silence_db": -32.0,
    "silence_min": 0.28,
    "merge_gap": 0.18,
    "pad_start": 0.06,
    "pad_end": 0.10,
    "min_segment": 0.6,
    "max_shot": 8.0,
    "scene_threshold": 0.32,
    # engines: prefer upstream tools, fall back to ffmpeg
    "cut_engine": "auto",              # auto | auto-editor | ffmpeg
    "ae_edit": "audio",                # auto-editor edit method
    "ae_margin": "0.08s,0.15s",
    "ae_smooth": "0.15s,0.08s",
    "scenes_engine": "auto",           # auto | pyscenedetect | ffmpeg
    "stt_model": "base.en",            # faster-whisper model size
    "stt_device": "auto",
    # picture
    "fit": "crop",             # crop | blur
    "focus_x": 0.5,            # 0..1 horizontal crop focus
    "focus_y": 0.42,           # 0..1 vertical crop focus
    "look": "punch",           # none | clean | punch | warm
    "zoom": 1.0,
    # audio
    "tts": "auto",             # auto | sapi | edge | none
    "tts_voice": "",           # "" -> backend default
    "tts_rate": 0,             # SAPI -10..10, edge percent (-20..20)
    "voice_lead": 0.12,
    "voice_lufs": -16.0,       # narration bed loudness before the final mix
    "orig_under_voice_db": -15.0,
    "music": "",
    "music_db": -20.0,
    "music_duck": 6.0,
    "music_fade": 1.2,
    # captions
    "captions": True,
    "caption_font": "Arial Black",
    "caption_size": 78,
    "caption_max_words": 3,
    "caption_max_seconds": 1.8,
    "caption_primary": "&H00FFFFFF",
    "caption_highlight": "&H005CE4FF",
    "caption_outline": 6,
    "safe_bottom": 0.22,
    "uppercase": True,
    "karaoke": True,
    # cover + metadata
    "cover": True,
    "hashtags": ["#shorts", "#shortsfeed", "#viral"],
}

STAGE_ORDER = ["analyze", "cut", "script", "voice", "captions", "render", "qa"]


def slugify(text: str, fallback: str = "short") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (slug or fallback)[:48]


class Plan:
    def __init__(self, data: dict, path: Path | None = None):
        self.data = data
        self.path = Path(path) if path else None

    # ---------------------------------------------------------------- construct
    @classmethod
    def create(cls, name: str, raw_dir: Path, build_dir: Path, settings: dict | None = None) -> "Plan":
        data = {
            "version": PLAN_VERSION,
            "name": name,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "raw_dir": str(raw_dir),
            "build_dir": str(build_dir),
            "settings": {**DEFAULTS, **(settings or {})},
            "sources": [],
            "story": {
                "topic": "",
                "hook": "",
                "lines": [],
                "cta": "",
                "title": "",
                "description": "",
                "hashtags": list(DEFAULTS["hashtags"]),
                "alternates": [],
            },
            "timeline": [],
            "voice": {"backend": "", "lines": {}, "total": 0.0},
            "outputs": {},
            "qa": {},
            "log": [],
        }
        return cls(data, build_dir / "plan.json")

    @classmethod
    def load(cls, path: str | Path) -> "Plan":
        p = Path(path)
        if p.is_dir():
            p = p / "plan.json"
        if not p.exists():
            raise FileNotFoundError(f"no plan.json at {p}; run `shortsmith init` first")
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        merged = {**DEFAULTS, **data.get("settings", {})}
        data["settings"] = merged
        return cls(data, p)

    def save(self) -> None:
        assert self.path is not None, "plan has no path"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2)
        tmp.replace(self.path)

    # ------------------------------------------------------------------ access
    @property
    def build(self) -> Path:
        return Path(self.data["build_dir"])

    @property
    def out_dir(self) -> Path:
        return self.build / "out"

    @property
    def name(self) -> str:
        return self.data.get("name", "short")

    @property
    def sources(self) -> list[dict]:
        return self.data.setdefault("sources", [])

    @property
    def timeline(self) -> list[dict]:
        return self.data.setdefault("timeline", [])

    @property
    def story(self) -> dict:
        return self.data.setdefault("story", {})

    @property
    def settings(self) -> dict:
        return self.data["settings"]

    def setting(self, key: str, default=None):
        return self.data.get("settings", {}).get(key, DEFAULTS.get(key, default))

    def dir(self, *parts: str) -> Path:
        p = self.build.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def source_info(self, path: str) -> dict:
        for src in self.sources:
            if src["path"] == path:
                return src
        return {}

    def log_stage(self, stage: str, message: str = "") -> None:
        self.data.setdefault("log", []).append(
            {"stage": stage, "at": time.strftime("%H:%M:%S"), "message": message}
        )

    def mark_stage(self, stage: str) -> None:
        self.data.setdefault("stages", {})[stage] = time.strftime("%Y-%m-%dT%H:%M:%S")

    # ------------------------------------------------------------------- time
    def segment_offsets(self) -> list[float]:
        """Start time of every timeline segment on the rendered timeline."""
        offsets, total = [], 0.0
        for seg in self.timeline:
            offsets.append(round(total, 4))
            total += max(0.0, float(seg["end"]) - float(seg["start"]))
        return offsets

    def total_duration(self) -> float:
        return round(
            sum(max(0.0, float(s["end"]) - float(s["start"])) for s in self.timeline), 4
        )

    def voice_placements(self) -> list[dict]:
        """One placement per narration line (grouped segments)."""
        offsets = self.segment_offsets()
        groups: dict[str, dict] = {}
        for seg, offset in zip(self.timeline, offsets):
            gid = seg.get("group")
            if not gid:
                continue
            entry = groups.setdefault(
                gid,
                {"id": gid, "text": seg.get("line") or "", "start": offset, "duration": 0.0},
            )
            entry["duration"] += max(0.0, float(seg["end"]) - float(seg["start"]))
            if not entry["text"]:
                entry["text"] = seg.get("line") or ""
        return list(groups.values())


def describe(plan: Plan) -> str:
    lines = [
        f"project     : {plan.name}",
        f"plan        : {plan.path}",
        f"sources     : {len(plan.sources)}",
        f"timeline    : {len(plan.timeline)} segments / {plan.total_duration():.2f}s",
        f"hook        : {plan.story.get('hook','') or '(none yet)'}",
        f"lines       : {len(plan.story.get('lines') or [])}",
    ]
    return "\n".join(lines)
