"""Stage 5 - captions.

Builds word-timed cues from the narration (narrated mode) or from the source
transcript mapped onto the cut (original mode), then writes burned-in ASS with
a karaoke sweep plus an SRT for the upload.
"""
from __future__ import annotations

import re
from pathlib import Path

from .plan import Plan

PAUSE_CHARS = ".!?;:"
HARD_BREAK = ".!?"


def _clean_word(word: str) -> str:
    return re.sub(r"[^\w'&\-]", "", word)


def word_timings(text: str, start: float, duration: float) -> list[dict]:
    words = [w for w in text.split() if w.strip()]
    if not words:
        return []
    weights = []
    for word in words:
        base = max(2.0, float(len(_clean_word(word)) or 2))
        if word.rstrip('"\')')[-1:] in PAUSE_CHARS:
            base += 2.5
        weights.append(base)
    total_weight = sum(weights) or 1.0
    scale = duration / total_weight
    out, cursor = [], start
    for word, weight in zip(words, weights):
        span = max(0.10, weight * scale)
        out.append({"w": word, "start": round(cursor, 3), "end": round(cursor + span, 3)})
        cursor += span
    return out


def _cues_from_words(words: list[dict], settings: dict) -> list[dict]:
    max_words = int(settings.get("caption_max_words", 3))
    max_seconds = float(settings.get("caption_max_seconds", 1.8))
    cues: list[dict] = []
    current: list[dict] = []

    def flush():
        if not current:
            return
        cues.append(
            {
                "words": list(current),
                "start": current[0]["start"],
                "end": max(current[-1]["end"], current[0]["start"] + 0.35),
            }
        )
        current.clear()

    for word in words:
        current.append(word)
        dur = word["end"] - current[0]["start"]
        ends_sentence = word["w"].rstrip('"\')')[-1:] in HARD_BREAK
        if len(current) >= max_words or dur >= max_seconds or ends_sentence:
            flush()
    flush()

    for idx in range(len(cues) - 1):
        if cues[idx]["end"] > cues[idx + 1]["start"]:
            cues[idx]["end"] = max(cues[idx]["start"] + 0.25, cues[idx + 1]["start"] - 0.01)
    return cues


def from_narration(plan: Plan) -> list[dict]:
    settings = plan.settings
    lead = float(settings.get("voice_lead", 0.12))
    voice_lines = (plan.data.get("voice") or {}).get("lines") or {}
    cues: list[dict] = []

    placements = plan.voice_placements()
    if not placements:
        return []

    for item in placements:
        text = (item["text"] or "").strip()
        if not text:
            continue
        info = voice_lines.get(item["id"]) or {}
        slot_start = float(item["start"]) + lead
        spoken = float(info.get("source_duration") or 0.0)
        if not spoken:
            spoken = max(0.6, float(item["duration"]) - lead)
        spoken = min(spoken, max(0.6, float(item["duration"]) - lead))
        words = word_timings(text, slot_start, spoken)
        cues.extend(_cues_from_words(words, settings))
    return cues


def from_transcript(plan: Plan) -> list[dict]:
    """Map source word timestamps onto the concatenated timeline."""
    settings = plan.settings
    offsets = plan.segment_offsets()
    cues: list[dict] = []
    for seg, offset in zip(plan.timeline, offsets):
        words = (plan.source_info(seg["source"]).get("transcript") or {}).get("words") or []
        if not words:
            continue
        seg_start, seg_end = float(seg["start"]), float(seg["end"])
        local = []
        for word in words:
            mid = (float(word["start"]) + float(word["end"])) / 2
            if seg_start - 0.05 <= mid <= seg_end + 0.05:
                start = offset + max(0.0, float(word["start"]) - seg_start)
                end = offset + min(seg_end - seg_start, float(word["end"]) - seg_start)
                if end > start:
                    local.append({"w": word["w"], "start": round(start, 3), "end": round(end, 3)})
        cues.extend(_cues_from_words(local, settings))
    return cues


def _ts_ass(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    return f"{int(hrs)}:{int(mins):02d}:{secs:05.2f}"


def _ts_srt(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    whole = int(secs)
    ms = int(round((secs - whole) * 1000))
    if ms == 1000:
        whole, ms = whole + 1, 0
    return f"{int(hrs):02d}:{int(mins):02d}:{whole:02d},{ms:03d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", r"\N")


def write_ass(cues: list[dict], settings: dict, path: str | Path) -> Path:
    width, height = int(settings["width"]), int(settings["height"])
    font = settings.get("caption_font", "Arial Black")
    size = int(settings.get("caption_size", 78))
    primary = settings.get("caption_primary", "&H00FFFFFF")
    secondary = settings.get("caption_highlight", "&H005CE4FF")
    outline = settings.get("caption_outline", 6)
    margin_v = int(height * float(settings.get("safe_bottom", 0.22)))
    uppercase = bool(settings.get("uppercase", True))
    karaoke = bool(settings.get("karaoke", True))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Short,{font},{size},{primary},{secondary},&H00101010,&H64000000,-1,0,0,0,100,100,1,0,1,{outline},3,2,80,80,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for cue in cues:
        words = cue["words"]
        start, end = cue["start"], cue["end"]
        total_cs = max(10, int(round((end - start) * 100)))
        per_word = []
        for word in words:
            span_cs = max(4, int(round((word["end"] - word["start"]) * 100)))
            per_word.append((word["w"], span_cs))
        drift = total_cs - sum(cs for _, cs in per_word)
        if per_word:
            per_word[-1] = (per_word[-1][0], max(4, per_word[-1][1] + drift))
        parts = []
        for text, cs in per_word:
            shown = _escape_ass(text.upper() if uppercase else text)
            parts.append(f"{{\\kf{cs}}}{shown}" if karaoke else shown)
        body = " ".join(parts)
        events.append(
            f"Dialogue: 0,{_ts_ass(start)},{_ts_ass(end)},Short,,0,0,0,,{{\\fad(40,30)}}{body}"
        )

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out


def write_srt(cues: list[dict], path: str | Path, uppercase: bool = False) -> Path:
    rows = []
    for idx, cue in enumerate(cues, 1):
        text = " ".join(word["w"] for word in cue["words"])
        if uppercase:
            text = text.upper()
        rows.append(f"{idx}\n{_ts_srt(cue['start'])} --> {_ts_srt(cue['end'])}\n{text}\n")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rows), encoding="utf-8")
    return out


def run(plan: Plan) -> Plan:
    mode = plan.data.get("mode", "narrated")
    if mode == "original":
        cues = from_transcript(plan)
        source = "source transcript"
    else:
        cues = from_narration(plan)
        source = "narration"
    if not cues:
        print("  ! no caption cues produced (no transcript and no narration?)")

    ass = write_ass(cues, plan.settings, plan.build / "captions.ass")
    srt = write_srt(cues, plan.build / "captions.srt", bool(plan.setting("uppercase")))
    plan.data["captions"] = {
        "cues": len(cues),
        "source": source,
        "ass": str(ass),
        "srt": str(srt),
        "words": sum(len(cue["words"]) for cue in cues),
        "last_end": round(cues[-1]["end"], 2) if cues else 0.0,
    }
    plan.log_stage("captions", f"{len(cues)} cues from {source}")
    plan.mark_stage("captions")
    plan.save()
    return plan
