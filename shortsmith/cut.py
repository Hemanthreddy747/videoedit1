"""Stage 2 - turn measured footage into a cut list (the EDL).

Dead-air removal is delegated to auto-editor when it is installed: we read its
EDL and keep the exact source ranges it chose. Without auto-editor we fall back
to ffmpeg's silencedetect. Either way the ranges are then padded, merged, split
into shots and capped to the target length here.

Rules:
  1. drop silence (auto-editor or silencedetect),
  2. pad each kept span so cuts do not clip consonants,
  3. merge spans separated by micro-gaps,
  4. split very long shots so the edit keeps moving,
  5. hard-cap the total length, trimming the tail rather than the hook.
"""
from __future__ import annotations

from pathlib import Path

from . import ffmpeg
from .integrations import autoeditor
from .plan import Plan


def speech_spans(silences: list[list[float]], duration: float) -> list[list[float]]:
    spans, cursor = [], 0.0
    for start, end in sorted(silences):
        if start > cursor:
            spans.append([cursor, start])
        cursor = max(cursor, end)
    if cursor < duration - 0.01:
        spans.append([cursor, duration])
    return spans


def merge_spans(spans: list[list[float]], gap: float) -> list[list[float]]:
    out: list[list[float]] = []
    for start, end in spans:
        if out and start - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def pad_spans(spans, pad_start: float, pad_end: float, duration: float):
    return [[max(0.0, start - pad_start), min(duration, end + pad_end)] for start, end in spans]


def split_long(spans, max_shot: float, scenes: list[float]) -> list[list[float]]:
    """Split spans longer than max_shot, preferring a nearby hard scene cut."""
    out = []
    for start, end in spans:
        while end - start > max_shot + 0.01:
            target = start + max_shot
            near = [s for s in scenes if start + max_shot * 0.45 <= s <= target + 0.6]
            cut = min(near, key=lambda s: abs(s - target)) if near else target
            cut = max(start + 1.0, min(cut, start + max_shot))
            out.append([start, cut])
            start = cut
        out.append([start, end])
    return out


def source_spans(plan: Plan, src: dict) -> tuple[list[list[float]], str]:
    """Ranges to keep for one source, plus the engine that produced them."""
    s = plan.settings
    duration = float(src["duration"])
    engine = str(s.get("cut_engine", "auto"))
    has_audio = bool(src.get("has_audio"))

    if has_audio and engine in ("auto", "auto-editor") and autoeditor.available():
        ranges = autoeditor.cut_ranges(
            src["path"],
            plan.dir("prep", "edl"),
            fps=float(src.get("fps") or s["fps"]),
            edit=str(s.get("ae_edit", "audio")),
            margin=str(s.get("ae_margin", "0.08s,0.15s")),
            smooth=str(s.get("ae_smooth", "0.15s,0.08s")),
        )
        if ranges:
            return ranges, "auto-editor"

    if has_audio:
        return speech_spans(src.get("silences") or [], duration), "ffmpeg-silencedetect"
    return [[0.0, duration]], "full-clip"


def build_timeline(plan: Plan, target: float | None = None) -> list[dict]:
    s = plan.settings
    limit = float(target if target is not None else s["max_duration"])
    segments: list[dict] = []
    engines: dict[str, str] = {}

    for src in plan.sources:
        if not src.get("has_video"):
            continue
        if float(src["duration"]) <= 0.2:
            continue
        spans, engine = source_spans(plan, src)
        engines[Path(src["path"]).name] = engine

        # auto-editor already applies its own margins; ours stay gentle
        if engine == "auto-editor":
            spans = merge_spans(spans, float(s["merge_gap"]))
            spans = pad_spans(spans, 0.02, 0.04, float(src["duration"]))
        else:
            spans = merge_spans(spans, float(s["merge_gap"]))
            spans = pad_spans(spans, float(s["pad_start"]), float(s["pad_end"]), float(src["duration"]))
        spans = merge_spans(spans, 0.01)
        spans = split_long(spans, float(s["max_shot"]), src.get("scenes") or [])
        spans = [[a, b] for a, b in spans if b - a >= float(s["min_segment"])]

        for start, end in spans:
            segments.append(
                {
                    "source": src["path"],
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "role": "body",
                    "line": "",
                    "group": None,
                    "zoom": 1.0,
                    "focus_x": float(s["focus_x"]),
                    "focus_y": float(s["focus_y"]),
                }
            )

    if not segments:
        raise ValueError("no usable segments found (check silence threshold / min_segment)")

    kept, total = [], 0.0
    for seg in segments:
        dur = seg["end"] - seg["start"]
        remaining = limit - total
        if remaining <= float(s["min_segment"]):
            break
        if dur > remaining:
            seg["end"] = round(seg["start"] + remaining, 3)
            dur = remaining
            seg["trimmed"] = True
        kept.append(seg)
        total += dur

    for idx, seg in enumerate(kept):
        seg["id"] = f"s{idx + 1:02d}"
        if idx == 0:
            seg["role"] = "hook"
        elif idx == len(kept) - 1:
            seg["role"] = "payoff"
        if idx % 3 == 2:
            seg["zoom"] = round(float(s["zoom"]) * 1.05, 3)

    plan.data["cut_engines"] = engines
    return kept


def run(plan: Plan, target: float | None = None) -> Plan:
    timeline = build_timeline(plan, target)
    plan.data["timeline"] = timeline
    plan.data["cut"] = {
        "segments": len(timeline),
        "duration": plan.total_duration(),
        "max_duration": float(target if target is not None else plan.setting("max_duration")),
        "engines": plan.data.get("cut_engines", {}),
    }
    plan.log_stage("cut", f"{len(timeline)} segments, {plan.total_duration():.2f}s")
    plan.mark_stage("cut")
    plan.save()
    write_report(plan)
    return plan


def write_report(plan: Plan) -> None:
    total_raw = sum(float(s["duration"]) for s in plan.sources)
    kept = plan.total_duration()
    removed = max(0.0, total_raw - kept)
    engines = plan.data.get("cut_engines") or {}
    rows = []
    for seg in plan.timeline:
        rows.append(
            f"| {seg['id']} | {Path(seg['source']).name} | {seg['start']:.2f} - {seg['end']:.2f} | "
            f"{seg['end'] - seg['start']:.2f}s | {seg['role']} |"
        )
    engine_lines = [f"- {name}: {engine}" for name, engine in engines.items()] or ["- n/a"]
    md = "\n".join(
        [
            "# Cut report",
            "",
            f"- raw footage: **{total_raw:.1f}s** across {len(plan.sources)} source(s)",
            f"- final cut: **{kept:.2f}s** in {len(plan.timeline)} segments",
            f"- removed: **{removed:.1f}s** ({removed / total_raw * 100 if total_raw else 0:.0f}%)",
            "",
            "## Cut engines",
            *engine_lines,
            "",
            "| id | source | in - out | length | role |",
            "| --- | --- | --- | --- | --- |",
            *rows,
            "",
        ]
    )
    (plan.build / "cut-report.md").write_text(md, encoding="utf-8")
