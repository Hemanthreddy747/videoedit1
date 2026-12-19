#!/usr/bin/env python3
"""
make_short.py
-------------
Turn a raw MP4 into a viral-style YouTube Short (9:16) with:
  - dialogue transcription (Cloudflare Whisper large-v3-turbo by default; local Whisper supported)
  - AI-picked viral segment + hook (Cloudflare Workers AI by default)
  - burned-in captions
  - hook text overlay
  - logo overlay

Default:
  - LLM: Cloudflare Workers AI (OpenAI-compatible chat completions)
  - ASR: Cloudflare Whisper large-v3-turbo (accurate Telugu); set AI_ASR_MODE=local for offline Whisper

Usage:
  python make_short.py --input raw.mp4 --logo logo.png --output short.mp4

Requires:
  - ffmpeg installed and on PATH
  - CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN in .env (Workers AI → Use REST API)
  - AI_ASR_MODE=cloudflare (default) uses Cloudflare Whisper; local/other APIs are configurable
"""

from __future__ import annotations

import argparse
import base64
import functools
import json
import os
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

# MoviePy 1.x imports
from moviepy.editor import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
)

# -----------------------------
# Config (tweak to taste)
# -----------------------------
OUTPUT_W = 1080
OUTPUT_H = 1920  # 9:16 Shorts canvas
TARGET_DURATION = 45      # seconds, target viral short length
DURATION_TOLERANCE = 15   # +/- allowance; dialogue completeness matters more than exact length
MAX_DURATION = 60         # hard cap for YouTube Shorts
MIN_DURATION = 10         # absolute floor when a very short target is requested
ENDING_GAP_SECONDS = 2.0  # silent hold after the last spoken word before the video ends

# Layout: 9:16 canvas (YouTube Short). Full-width video in the middle,
# with a top gap for the title and a bottom gap for captions.
VIDEO_BOX_W = OUTPUT_W
VIDEO_BOX_H = 1600
VIDEO_BOX_X = 0
VIDEO_BOX_Y = 150  # top gap for title
CAPTION_AREA_TOP = VIDEO_BOX_Y + VIDEO_BOX_H  # bottom gap starts here (170px)
TITLE_Y = 24

FONT_CANDIDATES = [
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/ARIALBD.TTF",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]
# Fonts with Indic (Telugu etc.) glyph support. TTC entries use (path, index).
UNICODE_FONT_CANDIDATES = [
    ("C:/Windows/Fonts/Nirmala.ttc", 1),   # Nirmala UI Bold
    ("C:/Windows/Fonts/Nirmala.ttc", 0),   # Nirmala UI Regular
    ("C:/Windows/Fonts/Nirmala.ttc", 2),   # Nirmala UI Semilight
    ("C:/Windows/Fonts/NirmalaB.ttf", 0),
    ("C:/Windows/Fonts/NirmalaS.ttf", 0),
    ("C:/Windows/Fonts/Gautami.ttf", 0),
    ("C:/Windows/Fonts/GautamiB.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansTelugu-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansTeluguUI-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansTelugu-Bold.ttf", 0),
]

CAPTION_FONT_SIZE = 52
HOOK_FONT_SIZE = 72
CAPTION_Y = int(OUTPUT_H * 0.78)  # legacy (overridden by layout in build_short)
HOOK_Y = int(OUTPUT_H * 0.18)     # legacy (overridden by layout in build_short)
WORDS_PER_CAPTION = 4


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class SegmentPlan:
    start: float
    end: float
    hook: str
    title: str
    reason: str


# -----------------------------
# Utilities
# -----------------------------
def _needs_unicode_font(text: str) -> bool:
    """Return True when text contains non-Latin-1 chars (e.g. Telugu) that common Latin fonts won't render."""
    return any(ord(ch) > 255 for ch in (text or ""))


def clean_caption_text(text: str) -> str:
    """Drop ASR artifacts (U+FFFD, control chars) that no font can render cleanly."""
    # Keep ZWJ/ZWNJ (U+200C/U+200D): Indic conjunct shaping depends on them.
    cleaned = "".join(
        " " if ch == "\ufffd" or unicodedata.category(ch) == "Cc" else ch
        for ch in (text or "")
    )
    return " ".join(cleaned.split())


@functools.lru_cache(maxsize=128)
def _font_covers_chars(path: str, index: int, codepoints: tuple[int, ...]) -> bool:
    """Verify a font actually contains the glyphs we need (fontTools is optional)."""
    if not codepoints:
        return True
    try:
        from fontTools.ttLib import TTCollection, TTFont

        if path.lower().endswith(".ttc"):
            collection = TTCollection(path)
            font = collection.fonts[index] if index < len(collection.fonts) else None
        else:
            font = TTFont(path)
        if font is None:
            return False
        cmap = font.getBestCmap() or {}
        return all(cp in cmap for cp in codepoints)
    except Exception:
        # If verification is unavailable, allow the candidate and let PIL try it.
        return True


def load_font(size: int, text: str = "") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    codepoints = tuple(sorted({ord(ch) for ch in (text or "") if not ch.isspace()}))
    forced = (os.getenv("AI_CAPTION_FONT") or "").strip()
    if _needs_unicode_font(text):
        candidates = list(UNICODE_FONT_CANDIDATES) + [(p, 0) for p in FONT_CANDIDATES]
    else:
        candidates = [(p, 0) for p in FONT_CANDIDATES] + list(UNICODE_FONT_CANDIDATES)
    if forced:
        candidates = [(forced, 0)] + candidates

    fallback = None
    for p, index in candidates:
        if not p or not os.path.exists(p):
            continue
        try:
            font = ImageFont.truetype(p, size=size, index=index)
        except Exception:
            continue
        if fallback is None:
            fallback = font
        if _font_covers_chars(p, index, codepoints):
            return font
    return fallback or ImageFont.load_default()


def _grapheme_units(text: str) -> list[str]:
    """Keep Indic base letters attached to their vowel/marks (never split mid-glyph)."""
    units: list[str] = []
    for ch in text:
        category = unicodedata.category(ch)
        attached = (
            not units
            or unicodedata.combining(ch) > 0
            or category in {"Mn", "Mc", "Me"}
            or ch in {"\u200c", "\u200d"}
        )
        if attached and units:
            units[-1] += ch
        else:
            units.append(ch)
    return units


def wrap_text_for_width(
    text: str,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    """Word-aware, grapheme-safe wrapping measured in real pixels."""
    max_width = max(12, int(max_width))

    def text_width(value: str) -> float:
        bbox = draw.textbbox((0, 0), value, font=font, stroke_width=stroke_width)
        return float(bbox[2] - bbox[0])

    lines: list[str] = []
    current = ""
    for word in (text or "").split():
        candidate = f"{current} {word}" if current else word
        if text_width(candidate) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
            current = word
        if text_width(current) > max_width:
            # A single word is too wide: break only between grapheme clusters.
            buf = ""
            for unit in _grapheme_units(current):
                next_buf = buf + unit
                if buf and text_width(next_buf) > max_width:
                    lines.append(buf)
                    buf = unit
                else:
                    buf = next_buf
            current = buf
    if current:
        lines.append(current)
    return lines


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def duration_window(target_duration: float) -> tuple[float, float]:
    """Allowed clip length range: target +/- DURATION_TOLERANCE, capped for Shorts."""
    low = max(MIN_DURATION, float(target_duration) - DURATION_TOLERANCE)
    high = min(MAX_DURATION, float(target_duration) + DURATION_TOLERANCE)
    if low > high:
        low = high
    return low, high


def is_rate_limit_error(err: Exception) -> bool:
    """True when the API error means the model's free usage/quota limit was hit."""
    if getattr(err, "status_code", None) == 429:
        return True
    text = str(err).lower()
    return any(token in text for token in ("429", "rate limit", "usage limit", "free usage limit"))


def looks_repetitive(text: str) -> bool:
    """Detect nonsense like 'స్లులులులు...' from weak ASR/hallucinations."""
    raw = (text or "").strip()
    compact = "".join(raw.split())
    if len(compact) < 8:
        return False
    if len(set(compact)) <= 3:
        return True
    # Repeated tail pattern (e.g. lulululu...)
    for n in (1, 2, 3, 4):
        tail_len = n * 4
        if len(compact) >= tail_len and compact[-tail_len:] == compact[-n:] * 4:
            return True
    # High ratio of one character dominating
    most = max(compact.count(ch) for ch in set(compact))
    if len(compact) >= 12 and (most / len(compact)) > 0.55:
        return True
    # Too few unique chars for length
    if len(compact) >= 20 and len(set(compact)) <= 5:
        return True
    return False


def is_garbage_transcript(transcript: dict) -> bool:
    """True when transcript looks unusable (hallucinated/repetitive/empty)."""
    segments = transcript.get("segments", []) or []
    texts = [(s.get("text") or "").strip() for s in segments if (s.get("text") or "").strip()]
    if not texts:
        return True
    joined = " ".join(texts)
    compact = "".join(joined.split())
    if len(compact) < 10:
        return True
    if looks_repetitive(joined):
        return True
    bad = sum(1 for t in texts if looks_repetitive(t) or len("".join(t.split())) < 2)
    if texts and (bad / len(texts)) >= 0.5:
        return True
    # mostly punctuation/symbols
    letters = sum(ch.isalnum() for ch in compact)
    if len(compact) >= 20 and (letters / max(1, len(compact))) < 0.5:
        return True
    return False


def sanitize_english_text(text: str, fallback: str, max_len: int = 120) -> str:
    """Return clean single-line English-safe text or fallback (no garbage)."""
    candidate = " ".join((text or "").replace("\n", " ").split()).strip()
    candidate = candidate.strip("\"'` ")
    if not candidate or looks_repetitive(candidate):
        return fallback
    # Reject if it contains too many non-latin/non-common chars (likely wrong-script garbage)
    weird = 0
    for ch in candidate:
        o = ord(ch)
        if ch.isascii():
            continue
        if 0x00C0 <= o <= 0x024F:
            continue
        weird += 1
    if weird > 0 and (weird / max(1, len(candidate))) > 0.15:
        return fallback
    return candidate[:max_len].strip() or fallback


def default_hook(language: str = "") -> str:
    """Default on-screen hook. Always English for universal/non-language-specific output."""
    return "WATCH THIS"


def clean_hook(text: str, language: str = "") -> str:
    """Return a safe on-screen hook in clean English; reject repetitive/nonsense ASR output."""
    candidate = " ".join((text or "").split()).strip()
    if not candidate or looks_repetitive(candidate):
        return default_hook(language)
    if any(looks_repetitive(word) for word in candidate.split()):
        return default_hook(language)
    candidate = sanitize_english_text(candidate, default_hook(language), max_len=60)
    return candidate[:60]


def _is_sentence_end(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and t[-1] in ".?!।!?…"


def _word_items(words: list[dict]) -> list[dict]:
    items = []
    for w in words or []:
        txt = (w.get("word") or w.get("text") or "").strip()
        if not txt:
            continue
        try:
            ws = float(w.get("start", 0))
            we = float(w.get("end", ws))
        except Exception:
            continue
        if we < ws:
            ws, we = we, ws
        items.append({"start": ws, "end": we, "text": txt})
    items.sort(key=lambda x: (x["start"], x["end"]))
    return items


def _snap_to_segments(
    start: float,
    end: float,
    segments: list[dict],
    video_duration: float,
    words: list[dict] | None = None,
) -> tuple[float, float]:
    """Snap clip boundaries to natural speech boundaries (no mid-word/mid-dialogue cuts).

    Uses transcript segments plus word-level timestamps when available. For English/Telugu
    audio this prefers starting at a word/segment start and ending at a sentence/pause
    boundary so hooks and endings feel clean.
    """
    if not segments and not words:
        return start, end

    segs = []
    for seg in segments or []:
        txt = (seg.get("text") or "").strip()
        try:
            ss = float(seg.get("start", 0))
            se = float(seg.get("end", ss))
        except Exception:
            continue
        if se < ss:
            ss, se = se, ss
        if txt or (se - ss) > 0:
            segs.append({"start": ss, "end": se, "text": txt})
    segs.sort(key=lambda x: (x["start"], x["end"]))

    witems = _word_items(words or [])

    # --- Snap START ---
    best_s = start
    snapped_to_segment_start = False
    # Prefer a segment whose range contains start.
    containing = [s for s in segs if s["start"] - 0.25 <= start <= s["end"] + 0.25]
    if containing:
        # Start at that segment's beginning (don't cut into a sentence).
        containing.sort(key=lambda s: abs(s["start"] - start))
        best_s = containing[0]["start"]
        snapped_to_segment_start = True
    elif segs:
        # Pick nearest segment start; prefer one slightly before start.
        cand = []
        for s in segs:
            d = start - s["start"]  # positive => segment starts before chosen start
            if -1.5 <= d <= 2.0:
                cand.append((abs(d) + (0.0 if d >= 0 else 0.25), s["start"]))
        if cand:
            cand.sort()
            best_s = cand[0][1]
            snapped_to_segment_start = True

    # Refine start using words (avoid cutting mid-word; prefer natural pause).
    if witems:
        # If we already snapped to a segment/dialogue start, keep it unless it cuts mid-word.
        if snapped_to_segment_start:
            mid_word = [w for w in witems if w["start"] + 0.05 < best_s < w["end"] - 0.05]
            if mid_word:
                best_s = min(w["start"] for w in mid_word)
        else:
            # word containing start
            containing_w = [w for w in witems if w["start"] - 0.08 <= start <= w["end"] + 0.08]
            if containing_w:
                best_s = min(w["start"] for w in containing_w)
            else:
                # nearest word start around start
                near = []
                for w in witems:
                    d = abs(w["start"] - start)
                    if d <= 1.5:
                        near.append((d, w["start"]))
                if near:
                    near.sort()
                    best_s = near[0][1]
        # if there is a clear pause before chosen start word, include from after pause
        prev = [w for w in witems if w["end"] <= best_s + 0.05]
        if prev:
            gap = best_s - prev[-1]["end"]
            # keep a tiny lead-in when starting after a pause
            if gap >= 0.35:
                best_s = max(prev[-1]["end"] + min(0.12, gap / 2), best_s - 0.15)

    # --- Snap END ---
    best_e = end
    containing_end = None
    containing_seg = None
    for s in segs:
        if s["start"] - 0.25 <= end <= s["end"] + 0.25:
            if containing_end is None or s["end"] > containing_end:
                containing_end = s["end"]
                containing_seg = s
    if containing_end is not None:
        # If the containing segment ends with sentence punctuation, end there.
        if containing_seg and _is_sentence_end(containing_seg.get("text", "")):
            best_e = containing_end + 0.18
        else:
            # try to extend to the next sentence-ending segment if it's close
            extended = containing_end
            for s in segs:
                if s["start"] < containing_end - 0.1:
                    continue
                if s["end"] > end + 4.0:
                    break
                extended = max(extended, s["end"])
                if _is_sentence_end(s.get("text", "")):
                    extended = s["end"]
                    break
            best_e = extended + 0.18
    elif segs:
        candidates = []
        for s in segs:
            se = s["end"]
            d = se - end  # positive means after
            if -1.0 <= d <= 3.0:
                score = abs(d) + (0.0 if d >= 0 else 0.35)
                if _is_sentence_end(s.get("text", "")):
                    score -= 0.2
                candidates.append((score, se))
        if candidates:
            candidates.sort()
            best_e = candidates[0][1] + 0.18
        else:
            best_e = end

    # Refine end using word timestamps (never cut mid-word; prefer pause after sentence).
    if witems:
        # If end lands inside a word, extend to that word's end.
        inside = [w for w in witems if w["start"] - 0.05 <= end <= w["end"] + 0.05]
        if inside:
            best_e = max(best_e, max(w["end"] for w in inside) + 0.08)

        # Choose the last word that should be included around best_e.
        last_idx = None
        for i, w in enumerate(witems):
            if w["end"] <= best_e + 0.35:
                last_idx = i
            elif w["start"] > best_e + 1.0:
                break
        if last_idx is not None:
            # Prefer to end at a sentence-ending word or a natural pause gap.
            chosen = last_idx
            # Look ahead slightly for a sentence-ending word.
            for j in range(last_idx, min(len(witems), last_idx + 8)):
                w = witems[j]
                if w["end"] > end + 4.0:
                    break
                chosen = j
                if _is_sentence_end(w["text"]):
                    break
                nxt = witems[j + 1] if j + 1 < len(witems) else None
                if nxt and (nxt["start"] - w["end"]) >= 0.35 and w["end"] >= end - 0.5:
                    break
            end_word = witems[chosen]
            nxt = witems[chosen + 1] if chosen + 1 < len(witems) else None
            if nxt:
                gap = max(0.0, nxt["start"] - end_word["end"])
                # End in the pause between words (natural boundary), not mid-next-word.
                if gap >= 0.2:
                    best_e = end_word["end"] + min(0.18, gap / 2)
                else:
                    best_e = end_word["end"] + 0.08
            else:
                best_e = end_word["end"] + 0.12

    s = clamp(best_s, 0, video_duration)
    e = clamp(best_e, 0, video_duration)
    # Keep a small safety margin from exact EOF.
    if e > video_duration - 0.05:
        e = max(s, video_duration - 0.05)

    if e - s < 0.8:
        # fallback to original if snapping broke it
        s, e = clamp(start, 0, video_duration), clamp(end, 0, video_duration)
    return round(s, 3), round(e, 3)


def verify_and_fix_clips(clips: list[tuple[float, float]], transcript: dict, video_duration: float, target_duration: float = 45, preserve_first_as_hook: bool = True) -> list[tuple[float, float]]:
    """
    Verify/fix clips 4 times before finalizing:
      1) bounds + min duration
      2) snap to transcript segment boundaries (clean dialogue cuts)
      3) remove overlaps / merge tiny gaps
      4) ensure speech exists in each clip and total duration is sensible
    Keeps first clip as hook (can be from any part of video) when preserve_first_as_hook=True.
    """
    segments = transcript.get("segments", []) or []
    words = transcript.get("words", []) or []

    def has_speech(s: float, e: float) -> bool:
        for seg in segments:
            ss, se = float(seg.get("start", 0)), float(seg.get("end", 0))
            txt = (seg.get("text") or "").strip()
            if txt and se > s and ss < e:
                return True
        for w in words:
            ws, we = float(w.get("start", 0)), float(w.get("end", 0))
            if (w.get("word") or w.get("text") or "").strip() and we > s and ws < e:
                return True
        return False

    # Snap once up front. Re-snapping on every pass keeps extending the end and
    # drifts the clip well past the intended duration window.
    current = [(_snap_to_segments(s, e, segments, video_duration, words)) for s, e in clips]
    for pass_no in range(1, 5):
        fixed = []
        # Pass-specific adjustments
        for s, e in current:
            s = float(s); e = float(e)
            # (1) bounds
            s = clamp(s, 0, video_duration)
            e = clamp(e, 0, video_duration)
            if e <= s:
                continue
            # (2) boundaries are already snapped to dialogue once before the loop
            # minimum duration (avoid micro-clips)
            if e - s < 4.0:
                # try to extend to include nearby segments for a meaningful clip
                for seg in segments:
                    ss, se = float(seg.get("start", 0)), float(seg.get("end", 0))
                    if se >= s - 0.5 and ss <= e + 0.5:
                        s = min(s, ss)
                        e = max(e, se)
                        if e - s >= 6.0:
                            break
                s = clamp(s, 0, video_duration)
                e = clamp(e, 0, video_duration)
            if e - s >= 3.0:
                fixed.append((round(s, 3), round(e, 3)))

        # (3) keep hook first, sort/merge rest chronologically, remove overlaps
        hook_clip = fixed[0] if (preserve_first_as_hook and fixed) else None
        rest = fixed[1:] if (preserve_first_as_hook and fixed) else fixed
        rest.sort()
        merged_rest = []
        for s, e in rest:
            if merged_rest and s <= merged_rest[-1][1] + 0.4:
                merged_rest[-1] = (merged_rest[-1][0], round(max(merged_rest[-1][1], e), 3))
            else:
                merged_rest.append((s, e))

        merged = []
        if hook_clip:
            hs, he = hook_clip
            merged.append((hs, he))
            for s, e in merged_rest:
                # avoid overlap with hook or previous
                if s < merged[0][1] and e > merged[0][0]:
                    # overlaps hook - trim or skip
                    if e <= merged[0][1]:
                        continue
                    s = merged[0][1]
                if s < merged[-1][1]:
                    s = merged[-1][1]
                if e - s >= 3.0:
                    merged.append((round(s, 3), round(e, 3)))
        else:
            merged = merged_rest

        # (4) ensure speech exists; drop silent clips (but keep hook if possible)
        speech_ok = []
        for idx, (s, e) in enumerate(merged):
            if has_speech(s, e):
                speech_ok.append((s, e))
            else:
                s2, e2 = clamp(s - 0.5, 0, video_duration), clamp(e + 0.5, 0, video_duration)
                if has_speech(s2, e2):
                    speech_ok.append((round(s2, 3), round(e2, 3)))
                elif idx == 0 and preserve_first_as_hook:
                    speech_ok.append((s, e))  # keep hook position even if detection missed

        # Enforce a flexible duration window (target +/- tolerance), but prefer
        # finishing dialogue over hitting an exact second count.
        min_total, max_total = duration_window(target_duration)
        final = []
        total = 0.0
        for idx, (s, e) in enumerate(speech_ok):
            if final and total >= min_total:
                break
            remain = max_total - total
            if remain <= 0:
                break
            if e - s > remain + 0.3:
                cut = s + remain
                if idx == len(speech_ok) - 1:
                    # The last clip must finish the sentence, even if that runs a
                    # little past the duration window. Never cut on a spoken word.
                    cut = _snap_to_segments(s, cut, segments, video_duration, words)[1]
                else:
                    # Prefer the last dialogue boundary inside the allowance, otherwise
                    # the next boundary just after it so the sentence finishes cleanly.
                    best_cut = None
                    for seg in segments:
                        se = float(seg.get("end", 0)) + 0.25
                        if s + 1.0 <= se <= cut + 2.5:
                            if best_cut is None or se > best_cut:
                                best_cut = se
                    cut = best_cut if best_cut is not None else cut
                e = min(e, max(cut, s))
            if e - s >= 3.0 or (idx == 0 and preserve_first_as_hook and e - s >= 1.5):
                final.append((round(s, 3), round(e, 3)))
                total += e - s

        current = final if final else current
        print(f"      verify pass {pass_no}/4: {len(current)} clips, total {sum(e-s for s,e in current):.2f}s")

    if not current:
        current = [(0.0, min(video_duration, target_duration))]
    return current


def pick_viral_segment_heuristic(transcript: dict, video_duration: float, target_duration: float = 45) -> SegmentPlan:
    """
    No-LLM fallback: pick a dense, hooky segment using word timestamps/segments.
    Heuristic: skip dead intro, choose the window with highest speech density.
    """
    segments = transcript.get("segments", []) or []
    words = transcript.get("words", []) or []
    target = min(MAX_DURATION, max(MIN_DURATION, target_duration))
    low, high = duration_window(target)

    # Candidate start points: segment starts, but skip very first 2s of video if possible
    starts = []
    for s in segments:
        st = float(s.get("start", 0))
        if st <= max(0, video_duration - target):
            starts.append(st)
    if not starts:
        starts = [0.0]
    # also consider a few fixed points
    for st in [0.0, 2.0, 5.0, 10.0, 15.0]:
        if st <= max(0, video_duration - target):
            starts.append(st)
    starts = sorted(set(round(s, 2) for s in starts))

    def score_window(start: float) -> float:
        end = start + target
        score = 0.0
        # word density
        for w in words:
            ws = float(w.get("start", 0))
            we = float(w.get("end", ws))
            if we >= start and ws <= end:
                score += 1.0
        # segment text signals
        for s in segments:
            ss = float(s.get("start", 0))
            se = float(s.get("end", ss))
            if se < start or ss > end:
                continue
            text = (s.get("text") or "").strip()
            # prefer segments with punchy punctuation / questions
            score += text.count("!") * 1.5
            score += text.count("?") * 1.2
            score += min(len(text.split()), 20) * 0.1
        # slight penalty for starting at absolute 0 if there's a later good option (often dead air/intro)
        if start < 1.0 and video_duration > target + 5:
            score *= 0.9
        return score

    best_start = 0.0
    best_score = -1.0
    for st in starts:
        sc = score_window(st)
        if sc > best_score:
            best_score = sc
            best_start = st

    low = min(low, video_duration)
    high = min(high, video_duration)
    if high < low:
        low = high
    start = clamp(best_start, 0, max(0.0, video_duration - low))
    window_high = min(high, video_duration - start)
    window_low = min(low, window_high)
    end = clamp(start + target, start + window_low, start + window_high)

    # Build a simple hook from the first meaningful words in the window
    hook_words = []
    for w in words:
        ws = float(w.get("start", 0))
        if start <= ws <= start + 8:
            t = (w.get("word") or w.get("text") or "").strip()
            if t:
                hook_words.append(t)
        if len(hook_words) >= 6:
            break
    if not hook_words:
        # fallback from segments
        for s in segments:
            ss = float(s.get("start", 0))
            if ss >= start and ss <= end:
                hook_words = (s.get("text") or "").strip().split()[:6]
                if hook_words:
                    break
    hook = clean_hook(" ".join(hook_words).strip(), os.getenv("AI_ASR_LANGUAGE", ""))

    return SegmentPlan(
        start=start,
        end=end,
        hook=hook,
        title="Viral Short",
        reason="Heuristic pick (highest speech density, no-LLM).",
    )


def pick_best_clips_llm_multi(client, config: dict, transcript: dict, video_duration: float, target_duration: float = 45) -> tuple[list[tuple[float, float]], SegmentPlan]:
    """
    Try multiple LLM models in parallel and pick the best/consensus clip selection.
    """
    import concurrent.futures

    models = config.get("llm_models") or [config.get("llm_model")]
    # de-dupe while preserving order
    seen = set()
    models = [m for m in models if not (m in seen or seen.add(m))]
    if len(models) == 1:
        return pick_best_clips_llm(client, {**config, "llm_model": models[0]}, transcript, video_duration, target_duration)

    print(f"      Trying {len(models)} models in parallel: {', '.join(models)}")
    results = []

    def _run(model_name: str):
        return model_name, pick_best_clips_llm(client, {**config, "llm_model": model_name}, transcript, video_duration, target_duration)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(models))) as ex:
        futures = {ex.submit(_run, m): m for m in models}
        for fut in concurrent.futures.as_completed(futures):
            m = futures[fut]
            try:
                model_name, (clips, plan) = fut.result()
                total = sum(e - s for s, e in clips)
                results.append({"model": model_name, "clips": clips, "plan": plan, "total": total})
                print(f"      ✓ {model_name}: {len(clips)} clips, {total:.1f}s")
            except Exception as e:
                if is_rate_limit_error(e):
                    print(f"      ⊘ {m}: limit reached, switching to another model")
                else:
                    print(f"      ✗ {m}: {e}")

    if not results:
        raise RuntimeError("All LLM models failed")

    # Score by consensus: how much each result overlaps with others
    def overlap(a, b):
        o = 0.0
        for s1, e1 in a:
            for s2, e2 in b:
                o += max(0.0, min(e1, e2) - max(s1, s2))
        return o

    low, high = duration_window(target_duration)
    for r in results:
        consensus = sum(overlap(r["clips"], o["clips"]) for o in results if o is not r)
        # only penalize results outside the allowed duration window
        if r["total"] < low:
            dur_penalty = (low - r["total"]) * 0.2
        elif r["total"] > high:
            dur_penalty = (r["total"] - high) * 0.2
        else:
            dur_penalty = 0.0
        r["score"] = consensus - dur_penalty + len(r["clips"]) * 0.5

    results.sort(key=lambda x: x["score"], reverse=True)
    best = results[0]
    print(f"      Selected best result from: {best['model']} (score {best['score']:.2f})")
    return best["clips"], best["plan"]


def pick_best_clips_llm(client, config: dict, transcript: dict, video_duration: float, target_duration: float = 45) -> tuple[list[tuple[float, float]], SegmentPlan]:
    """
    Use LLM to pick multiple meaningful dialogue clips from different timings.
    Returns (clips, plan) where clips are (start,end) in source seconds.
    """
    low, high = duration_window(target_duration)
    segments = transcript.get("segments", []) or []
    lines = []
    for s in segments:
        start = float(s.get("start", 0))
        end = float(s.get("end", 0))
        text = (s.get("text") or "").strip()
        if text:
            lines.append(f"[{start:.2f}-{end:.2f}] {text}")
    transcript_text = "\n".join(lines) if lines else (transcript.get("text", "")[:6000])

    prompt = f"""You are a short-form video editor. Understand the FULL dialogue first, then cut only what is necessary.

From this transcript, pick a FEW meaningful clips (not many micro-clips) that together form one coherent, high-retention short video.

Rules:
- The audio may be English or Telugu. First understand the full dialogue/message from the transcript.
- Select only necessary parts that carry the message.
- Prefer FEWER, LONGER clips (each 6-20 seconds) that contain complete thoughts/sentences.
- Do NOT create micro-clips (avoid clips under 5 seconds unless absolutely needed).
- Total combined duration: {int(low)} to {int(high)} seconds (target ~{int(target_duration)}s, but finishing a complete thought is more important than hitting an exact length).
- The FIRST clip must be the strongest HOOK (a real video moment from the audio) that makes people stop scrolling and keep watching. It can come from anywhere in the video.
- Hook start MUST be a natural sentence/dialogue start with immediate context; no dead air, no greeting, no mid-word start.
- After the hook clip, place the remaining clips in chronological order so the story flows naturally and makes sense.
- Remove filler, greetings, repetition, dead air, and off-topic parts.
- Every clip start/end MUST be at a natural sentence/dialogue boundary (never cut mid-word or mid-sentence). End on a completed thought/pause.
- IMPORTANT: Write the hook, title, description, and all on-screen text in natural, clear English only, even if the audio/transcript is in another language.
- Return ONLY valid JSON.

Video duration: {video_duration:.2f}s

Return JSON:
{{
  "clips": [{{"start": <sec>, "end": <sec>, "reason": "<why this clip is meaningful / why it's the hook>"}}],
  "hook": "<short punchy hook text in English, max 8 words>",
  "title": "<viral English title>",
  "description": "<2-3 line English YouTube description with hashtags>"
}}

TRANSCRIPT:
{transcript_text}
"""
    completion = client.chat.completions.create(
        model=config["llm_model"],
        messages=[
            {"role": "system", "content": "You output only valid JSON. No markdown."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=700,
    )
    raw = completion.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(raw)
    except Exception:
        s = raw.find("{"); e = raw.rfind("}")
        data = json.loads(raw[s:e+1])

    clips = []
    for c in data.get("clips", []):
        s = clamp(float(c["start"]), 0, video_duration)
        e = clamp(float(c["end"]), 0, video_duration)
        # enforce meaningful length (avoid micro-clips)
        if e - s < 5.0:
            # try to expand to a meaningful length
            e = clamp(s + 6.0, 0, video_duration)
        if e - s >= 3.0:
            clips.append((round(s, 3), round(e, 3)))
    # clean overlaps/order: keep first clip as HOOK, sort the rest chronologically
    if clips:
        hook = clips[0]
        rest = sorted(clips[1:])
        ordered = [hook] + rest
    else:
        ordered = []
    cleaned = []
    for idx, (s, e) in enumerate(ordered):
        if cleaned:
            prev_s, prev_e = cleaned[-1]
            if idx == 0:
                pass
            elif s < prev_e:
                # don't trim the hook; trim later clips
                if prev_s == cleaned[0][0] and prev_e == cleaned[0][1] and len(cleaned) == 1:
                    s = max(s, prev_e)
                else:
                    s = max(s, prev_e)
        if e - s >= 0.5:
            cleaned.append((round(s, 3), round(e, 3)))
    # remove any non-hook clip that overlaps the hook
    if len(cleaned) > 1:
        hs, he = cleaned[0]
        fixed2 = [cleaned[0]]
        for s, e in cleaned[1:]:
            if s < he and e > hs:
                s = he
            if e - s >= 0.5:
                fixed2.append((round(s, 3), round(e, 3)))
        cleaned = fixed2
    clips = cleaned
    # enforce flexible duration, preferring a dialogue boundary over an exact cut
    final = []
    total = 0.0
    for s, e in clips:
        if final and total >= low:
            break
        remain = high - total
        if remain <= 0:
            break
        if e - s > remain + 0.3:
            cut = s + remain
            boundary = None
            for seg in segments:
                se = float(seg.get("end", 0)) + 0.25
                if s + 1.0 <= se <= cut + 2.5:
                    if boundary is None or se > boundary:
                        boundary = se
            e = min(e, boundary if boundary is not None else cut)
        if e - s >= 0.5:
            final.append((s, e))
            total += e - s
    if not final:
        final = [(0.0, min(video_duration, target_duration))]

    hook = str(data.get("hook", "WATCH THIS")).strip()[:60]
    title = str(data.get("title", "Viral Short")).strip()
    desc = str(data.get("description", "")).strip()
    plan = SegmentPlan(start=final[0][0], end=final[-1][1], hook=hook, title=title, reason=desc or "LLM multi-clip pick")
    # stash description on plan via reason field (used later) - also return desc separately by attaching
    plan.reason = desc or "LLM multi-clip pick"
    return final, plan


def pick_best_clips_heuristic(transcript: dict, video_duration: float, target_duration: float = 45) -> tuple[list[tuple[float, float]], SegmentPlan]:
    """
    Pick a FEW meaningful dialogue clips (not micro-clips) from different timings.
    Heuristic fallback: group transcript into meaningful blocks, score blocks, keep best.
    """
    low, high = duration_window(target_duration)
    segments = transcript.get("segments", []) or []
    if not segments:
        return [(0.0, min(video_duration, target_duration))], SegmentPlan(0, min(video_duration, target_duration), "WATCH THIS", "Viral Short", "No segments")

    # 1) Build meaningful blocks by merging nearby segments (complete thoughts, not micro-cuts)
    blocks = []
    cur = None
    for s in segments:
        start = float(s.get("start", 0))
        end = float(s.get("end", start))
        text = (s.get("text") or "").strip()
        dur = max(0.0, end - start)
        if not text or dur <= 0:
            continue
        item = {"start": start, "end": end, "text": text, "dur": dur}
        if cur is None:
            cur = item
            continue
        gap = start - cur["end"]
        # merge if close and block is still short (prefer meaningful 6-20s blocks)
        if gap <= 1.2 and (cur["end"] - cur["start"]) < 18:
            cur["end"] = end
            cur["text"] = (cur["text"] + " " + text).strip()
            cur["dur"] = cur["end"] - cur["start"]
        else:
            blocks.append(cur)
            cur = item
    if cur:
        blocks.append(cur)

    # 2) Score blocks (prefer meaningful length + content)
    scored = []
    for b in blocks:
        text = b["text"]
        dur = max(0.5, b["end"] - b["start"])
        word_count = len(text.split())
        score = 0.0
        score += min(word_count, 40) / 40.0 * 2.0      # has substance
        score += min(dur, 15.0) / 15.0 * 1.5            # meaningful length
        score += text.count("?") * 0.3
        score += text.count("!") * 0.3
        # penalize very short/micro blocks
        if dur < 4.0:
            score *= 0.35
        elif dur < 6.0:
            score *= 0.7
        # penalize likely filler intros
        lower = text.lower()
        if b["start"] < 2.0 and word_count < 5:
            score *= 0.4
        if any(x in lower for x in ["subscribe", "like and share", "welcome back"]):
            score *= 0.5
        scored.append({**b, "score": score})

    if not scored:
        return [(0.0, min(video_duration, target_duration))], SegmentPlan(0, min(video_duration, target_duration), "WATCH THIS", "Viral Short", "No scored segments")

    # 3) Pick a strong HOOK clip first (meaningful, attention-grabbing), then fill with best clips in chronological order
    def hook_bonus(b):
        bonus = 0.0
        txt = (b.get("text") or "")
        lower = txt.lower()
        bonus += txt.count("?") * 0.6
        bonus += txt.count("!") * 0.6
        # prefer strong opening words / direct statements
        if len(txt.split()) >= 6:
            bonus += 0.4
        # slight preference for clips not too late (but can be anywhere)
        if b["start"] < 60:
            bonus += 0.2
        # avoid greetings as hook
        if any(x in lower for x in ["welcome back", "hello everyone", "hey guys"]):
            bonus -= 1.0
        return bonus

    hook_ranked = sorted(scored, key=lambda x: x["score"] + hook_bonus(x), reverse=True)
    hook_item = None
    for item in hook_ranked:
        if (item["end"] - item["start"]) >= 4.0:
            hook_item = item
            break
    if hook_item is None:
        hook_item = hook_ranked[0]

    chosen = [hook_item]
    total = hook_item["end"] - hook_item["start"]

    # Fill remaining with best-scoring blocks (excluding overlap with hook), keep chronological
    rest_ranked = sorted(scored, key=lambda x: x["score"], reverse=True)
    rest = []
    for item in rest_ranked:
        if item is hook_item:
            continue
        if total >= low:
            break
        if any(not (item["end"] <= c["start"] or item["start"] >= c["end"]) for c in chosen + rest):
            continue
        if (item["end"] - item["start"]) < 3.5:
            continue
        rest.append(item)
        total += (item["end"] - item["start"])
        if len(rest) >= 3 and total >= low * 0.9:
            break

    rest.sort(key=lambda x: x["start"])
    chosen = [hook_item] + rest

    # 4) Merge nearby blocks for flow (but keep hook as first block)
    # Merge only non-hook blocks that are adjacent; keep hook separate at start unless it's same as next
    merged = []
    # add hook first
    hs = max(0.0, hook_item["start"] - 0.2)
    he = min(video_duration, hook_item["end"] + 0.2)
    merged.append((hs, he))
    for item in rest:
        s = max(0.0, item["start"] - 0.2)
        e = min(video_duration, item["end"] + 0.2)
        # don't merge into hook; merge among rest
        if len(merged) > 1 and s <= merged[-1][1] + 1.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            # avoid overlap with hook
            if s < merged[0][1] and e > merged[0][0]:
                # overlapping with hook, skip (hook already included)
                continue
            merged.append((s, e))

    # If hook ended up adjacent to next in original timeline, keep them separate (hook stays first)
    # 5) Trim to the allowed duration window but don't create tiny tail clips
    final = []
    total = 0.0
    for idx, (s, e) in enumerate(merged):
        if final and total >= low:
            break
        remain = high - total
        dur = e - s
        if remain <= 0:
            break
        if dur > remain + 0.3:
            cut = s + remain
            boundary = None
            for seg in segments:
                se = float(seg.get("end", 0)) + 0.25
                if s + 1.0 <= se <= cut + 2.5:
                    if boundary is None or se > boundary:
                        boundary = se
            e = min(e, boundary if boundary is not None else cut)
            dur = e - s
        if dur >= 4.0:
            final.append((round(s, 3), round(e, 3)))
            total += dur

    if not final:
        # fallback: one meaningful continuous window
        best = max(scored, key=lambda x: x["score"])
        s = clamp(best["start"] - 0.2, 0, video_duration)
        e = clamp(s + min(high, max(low, best["dur"])), 0, video_duration)
        final = [(round(s, 3), round(e, 3))]

    # Hook from selected hook clip (kept as first clip)
    first_text = (hook_item.get("text") or "").strip()
    hook = clean_hook(" ".join(first_text.split()[:7]), os.getenv("AI_ASR_LANGUAGE", ""))

    plan = SegmentPlan(
        start=final[0][0],
        end=final[-1][1],
        hook=hook,
        title="Viral Short",
        reason=f"Heuristic multi-clip pick ({len(final)} meaningful clips stitched).",
    )
    return final, plan


def get_ai_config() -> dict:
    load_dotenv()

    opencode_default = "https://opencode.ai/inference/openai/v1"
    account_id = (
        os.getenv("CLOUDFLARE_ACCOUNT_ID") or os.getenv("CF_ACCOUNT_ID") or ""
    ).strip()
    base_url = (os.getenv("AI_BASE_URL") or "").strip().rstrip("/")

    # If a Cloudflare account ID is present, switch the default OpenAI-compatible
    # endpoint over to Workers AI automatically.
    if account_id and (not base_url or base_url == opencode_default):
        base_url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"

    is_cloudflare = "api.cloudflare.com" in base_url.lower()
    if is_cloudflare and not account_id and "/accounts/" in base_url:
        account_id = base_url.split("/accounts/", 1)[1].split("/", 1)[0].strip()

    if is_cloudflare:
        api_key = (
            os.getenv("CLOUDFLARE_API_TOKEN")
            or os.getenv("CF_API_TOKEN")
            or os.getenv("AI_API_KEY")
            or ""
        ).strip()
        default_llm_model = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
        fallback_models = [
            "@cf/mistralai/mistral-small-3.1-24b-instruct",
            "@cf/meta/llama-4-scout-17b-16e-instruct",
            "@cf/qwen/qwen2.5-coder-32b-instruct",
        ]
    else:
        api_key = (
            os.getenv("AI_API_KEY")
            or os.getenv("OPENCODE_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("SILICONFLOW_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or ""
        ).strip()
        base_url = base_url or opencode_default
        default_llm_model = "big-pickle"
        fallback_models = [
            "deepseek-v4.1-flash-free",
            "flint-v1.1-free",
            "hy4-flash-free",
            "iceman-free",
            "jev-1.13-free",
            "mimo-v2.6-flash-free",
            "muse-ember-1.1-free",
            "nemotron-3.5-lightning-free",
            "nemotron-3.5-super-vl-free",
            "subq-savant-1.4-free",
            "tidepool-alpha-free",
        ]

    llm_model = (os.getenv("AI_LLM_MODEL") or default_llm_model).strip()
    llm_models_raw = (os.getenv("AI_LLM_MODELS") or "").strip()
    if llm_models_raw:
        llm_models = [m.strip() for m in llm_models_raw.split(",") if m.strip()]
    else:
        # If the first model is unavailable/rate-limited, try the next one.
        llm_models = [llm_model]
        for m in fallback_models:
            if m not in llm_models:
                llm_models.append(m)

    # Cloudflare accounts default to Cloudflare Whisper; local remains available.
    default_asr_mode = "cloudflare" if is_cloudflare else "local"
    asr_mode = (os.getenv("AI_ASR_MODE") or default_asr_mode).strip().lower()  # local/cloudflare/api
    default_asr_model = "@cf/openai/whisper-large-v3-turbo" if asr_mode == "cloudflare" else "small"
    asr_model = (os.getenv("AI_ASR_MODEL") or default_asr_model).strip()

    placeholders = {
        "your_cloudflare_api_token_here",
        "your_opencode_console_api_key_here",
        "your_openrouter_api_key_here",
        "your_siliconflow_api_key_here",
        "your_groq_api_key_here",
    }
    if not api_key or api_key in placeholders:
        if is_cloudflare:
            raise SystemExit(
                "Missing Cloudflare API token. Set CLOUDFLARE_API_TOKEN in .env "
                "(Workers AI → Use REST API → Create API Token)."
            )
        raise SystemExit(
            "Missing AI_API_KEY. Create an OpenCode Console API key at https://opencode.ai/console "
            "(Account -> Personal API keys) and set it in .env (see .env.example)."
        )
    if is_cloudflare and (not account_id or account_id.startswith("your_")):
        raise SystemExit(
            "Missing CLOUDFLARE_ACCOUNT_ID. Copy the Account ID from "
            "Cloudflare dashboard → Workers AI → Use REST API."
        )
    if asr_mode == "cloudflare" and not is_cloudflare:
        raise SystemExit(
            "AI_ASR_MODE=cloudflare requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in .env."
        )

    return {
        "provider": "cloudflare" if is_cloudflare else "openai-compatible",
        "account_id": account_id if is_cloudflare else "",
        "api_key": api_key,
        "base_url": base_url,
        "llm_model": llm_model,
        "llm_models": llm_models,
        "asr_mode": asr_mode,
        "asr_model": asr_model,
    }


def ensure_client(config: dict):
    from openai import OpenAI

    return OpenAI(api_key=config["api_key"], base_url=config["base_url"])


# -----------------------------
# 1) Transcription (ASR)
# -----------------------------
def transcribe_video(client, config: dict, video_path: str) -> dict:
    """
    Transcribe video audio.
    - AI_ASR_MODE=cloudflare: uses Cloudflare Whisper (best for Telugu).
    - AI_ASR_MODE=local: uses faster-whisper locally (free, no key).
    - AI_ASR_MODE=api: uses an OpenAI-compatible /audio/transcriptions endpoint.
    Returns a dict with 'text', 'segments', and optionally 'words'.
    """
    asr_mode = config.get("asr_mode", "local")
    asr_model = config.get("asr_model", "small")

    if asr_mode == "cloudflare":
        print(f"[1/5] Transcribing audio with Cloudflare Whisper ({asr_model})...")
        return _transcribe_cloudflare(video_path, config)
    if asr_mode == "local":
        print(f"[1/5] Transcribing audio locally with faster-whisper ({asr_model})...")
        return _transcribe_local(video_path, asr_model)

    print(f"[1/5] Transcribing audio via API ({asr_model})...")
    return _transcribe_api(client, config, video_path)


def _transcribe_local(video_path: str, model_size: str) -> dict:
    from faster_whisper import WhisperModel

    # cpu + int8 is the most universal; uses GPU automatically if available when compute_type is adjusted
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    asr_language = os.getenv("AI_ASR_LANGUAGE", "").strip() or None
    output_language = (os.getenv("AI_OUTPUT_LANGUAGE", "en") or "en").strip().lower()
    # Default: produce English text/captions from any-language audio.
    asr_task = (os.getenv("AI_ASR_TASK", "") or "").strip().lower()
    if not asr_task:
        asr_task = "translate" if output_language.startswith("en") else "transcribe"
    if asr_task not in {"transcribe", "translate"}:
        asr_task = "translate"
    if asr_language and asr_language.lower() in {"te", "telugu"} and model_size.lower() in {"tiny", "base"}:
        print("      Warning: tiny/base models are often inaccurate for Telugu. Use AI_ASR_MODEL=small or medium for better results.")

    def run_transcribe(vad_filter: bool):
        kwargs = dict(
            word_timestamps=True,
            vad_filter=vad_filter,
            beam_size=5 if model_size.lower() not in {"tiny"} else 2,
            best_of=1,
            condition_on_previous_text=True,
            temperature=0.0,
            task=asr_task,
        )
        if asr_language:
            kwargs["language"] = asr_language
            # Prompt helps Whisper lock onto the expected source language.
            # Only force native-script prompt when we are transcribing (not translating to English).
            if asr_task == "transcribe":
                if asr_language.lower() in {"te", "telugu"}:
                    kwargs["initial_prompt"] = "ఇది తెలుగు మాట్లాడే వీడియో. స్పష్టమైన తెలుగు మాటలు మాత్రమే."
                elif asr_language.lower() in {"hi", "hindi"}:
                    kwargs["initial_prompt"] = "यह हिंदी बोलने वाला वीडियो है।"
                elif asr_language.lower() in {"ta", "tamil"}:
                    kwargs["initial_prompt"] = "இது தமிழ் பேசும் வீடியோ."
        segments_iter, info = model.transcribe(video_path, **kwargs)
        segments = []
        words = []
        full_text_parts = []
        for seg in segments_iter:
            seg_text = (seg.text or "").strip()
            if not seg_text:
                continue
            segments.append({"start": float(seg.start), "end": float(seg.end), "text": seg_text})
            full_text_parts.append(seg_text)
            if seg.words:
                for w in seg.words:
                    wt = (w.word or "").strip()
                    if wt:
                        words.append({"word": wt, "start": float(w.start), "end": float(w.end)})
        return {"text": " ".join(full_text_parts).strip(), "segments": segments, "words": words}

    # Try with VAD first (cleaner), then without VAD (more permissive)
    data = run_transcribe(vad_filter=True)
    if not data["segments"] and not data["text"]:
        print("      No speech detected with VAD; retrying without VAD...")
        data = run_transcribe(vad_filter=False)

    if not data["segments"] and not data["text"]:
        raise RuntimeError(
            "Transcription returned no text. Is the video audible?\n"
            "Tips: set AI_ASR_MODEL=medium (better for Telugu), or set AI_ASR_LANGUAGE=te in .env, "
            "or use AI_ASR_MODE=api with a Whisper-compatible API."
        )
    print(f"      Transcribed {len(data['segments'])} segments, {len(data.get('words', []))} words.")
    return data


def _transcribe_cloudflare(video_path: str, config: dict) -> dict:
    """Transcribe via Cloudflare Whisper in small chunks (keeps request size low)."""
    account_id = (config.get("account_id") or "").strip()
    token = (config.get("api_key") or "").strip()
    model = (config.get("asr_model") or "@cf/openai/whisper-large-v3-turbo").strip()
    if not account_id or not token:
        raise RuntimeError("Cloudflare ASR needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.")

    asr_language = (os.getenv("AI_ASR_LANGUAGE", "") or "").strip() or None
    output_language = (os.getenv("AI_OUTPUT_LANGUAGE", "en") or "en").strip().lower()
    asr_task = (os.getenv("AI_ASR_TASK", "") or "").strip().lower()
    if not asr_task:
        asr_task = "translate" if output_language.startswith("en") else "transcribe"
    if asr_task not in {"transcribe", "translate"}:
        asr_task = "transcribe"

    # A forced prompt can bias Whisper toward wrong spellings; only send it if explicitly requested.
    initial_prompt = (os.getenv("AI_ASR_INITIAL_PROMPT") or "").strip()

    def _ffmpeg_bin() -> str:
        found = shutil.which("ffmpeg")
        if found:
            return found
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return "ffmpeg"

    try:
        chunk_seconds = max(10, min(300, int(os.getenv("AI_ASR_CHUNK_SECONDS", "60") or 60)))
    except ValueError:
        chunk_seconds = 60

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    audio_path = extract_audio(video_path)
    tmp_dir = tempfile.mkdtemp(prefix="cf_asr_")
    try:
        probe = VideoFileClip(video_path)
        duration = float(probe.duration or 0)
        probe.close()
        if duration <= 0:
            raise RuntimeError("Could not determine video duration for Cloudflare ASR chunking.")

        ffmpeg = _ffmpeg_bin()
        chunks: list[tuple[float, str]] = []
        start = 0.0
        idx = 0
        while start < duration:
            chunk_path = os.path.join(tmp_dir, f"chunk_{idx:04d}.mp3")
            cmd = [
                ffmpeg, "-y",
                "-ss", f"{start:.3f}",
                "-t", f"{chunk_seconds}",
                "-i", audio_path,
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k",
                chunk_path,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            chunks.append((start, chunk_path))
            start += chunk_seconds
            idx += 1
        if not chunks:
            raise RuntimeError("No audio chunks were produced for Cloudflare ASR.")

        segments_out: list[dict] = []
        words_out: list[dict] = []
        text_parts: list[str] = []

        for i, (offset, chunk_path) in enumerate(chunks, 1):
            end = min(duration, offset + chunk_seconds)
            print(f"      Cloudflare ASR {i}/{len(chunks)}: {offset:.0f}s-{end:.0f}s")
            with open(chunk_path, "rb") as f:
                payload = {
                    "audio": base64.b64encode(f.read()).decode("ascii"),
                    "task": asr_task,
                    "vad_filter": True,
                    "beam_size": 5,
                    "condition_on_previous_text": False,
                }
            if asr_language:
                payload["language"] = asr_language
            if initial_prompt:
                payload["initial_prompt"] = initial_prompt

            resp = requests.post(url, headers=headers, json=payload, timeout=300)
            if resp.status_code == 429 or resp.status_code >= 500:
                # One immediate retry for transient capacity/rate-limit errors.
                resp = requests.post(url, headers=headers, json=payload, timeout=300)
            if not resp.ok:
                raise RuntimeError(f"Cloudflare ASR failed ({resp.status_code}): {resp.text[:300]}")

            body = resp.json()
            result = body.get("result", body) if isinstance(body, dict) else body
            if isinstance(result, list):
                result = result[0] if result else {}
            if isinstance(result, str):
                result = {"text": result}
            if not isinstance(result, dict):
                result = {}

            chunk_text = (result.get("text") or "").strip()
            if chunk_text:
                text_parts.append(chunk_text)

            for seg in result.get("segments") or []:
                seg_text = (seg.get("text") or "").strip()
                seg_start = float(seg.get("start", 0)) + offset
                seg_end = float(seg.get("end", 0)) + offset
                if seg_text:
                    segments_out.append({"start": seg_start, "end": seg_end, "text": seg_text})
                for w in seg.get("words") or []:
                    word = (w.get("word") or "").strip()
                    if not word:
                        continue
                    words_out.append({
                        "word": word,
                        "start": float(w.get("start", 0)) + offset,
                        "end": float(w.get("end", 0)) + offset,
                    })

            if not (result.get("segments") or chunk_text):
                print(f"      Warning: chunk {i} returned no speech.")

        if not segments_out and not text_parts:
            raise RuntimeError("Cloudflare ASR returned no text. Check audio/language settings.")
        if not segments_out and text_parts:
            segments_out = [{"start": 0.0, "end": duration, "text": " ".join(text_parts)}]

        return {
            "text": " ".join(text_parts).strip(),
            "segments": segments_out,
            "words": words_out,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            os.unlink(audio_path)
        except Exception:
            pass


def _transcribe_api(client, config: dict, video_path: str) -> dict:
    audio_path = extract_audio(video_path)

    def _normalize(result) -> dict:
        if hasattr(result, "model_dump"):
            return result.model_dump()
        if isinstance(result, dict):
            return result
        return json.loads(str(result))

    data = None
    # Try with verbose_json + word timestamps (works on Whisper-compatible endpoints)
    try:
        with open(audio_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model=config["asr_model"],
                file=(os.path.basename(audio_path), f),
                response_format="verbose_json",
                timestamp_granularities=["word", "segment"],
            )
        data = _normalize(result)
    except Exception as e:
        print(f"      (word-timestamp request failed: {e}; retrying basic mode)")

    # Fallback: basic verbose_json without timestamp_granularities
    if data is None:
        try:
            with open(audio_path, "rb") as f:
                result = client.audio.transcriptions.create(
                    model=config["asr_model"],
                    file=(os.path.basename(audio_path), f),
                    response_format="verbose_json",
                )
            data = _normalize(result)
        except Exception as e:
            print(f"      (verbose_json failed: {e}; retrying plain mode)")

    # Fallback: plain text response
    if data is None:
        with open(audio_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model=config["asr_model"],
                file=(os.path.basename(audio_path), f),
            )
        data = _normalize(result)
        if "text" not in data and isinstance(data, str):
            data = {"text": data, "segments": [], "words": []}

    # Clean up temp audio
    if audio_path != video_path and os.path.exists(audio_path):
        try:
            os.remove(audio_path)
        except OSError:
            pass

    data.setdefault("text", "")
    data.setdefault("segments", [])
    data.setdefault("words", [])

    if not data.get("segments") and data.get("text"):
        data["segments"] = [{"start": 0.0, "end": 0.0, "text": data["text"]}]

    if not data.get("segments") and not data.get("text"):
        raise RuntimeError("Transcription returned no text. Is the video audible?")

    print(f"      Transcribed {len(data.get('segments', []))} segments.")
    return data


def extract_audio(video_path: str) -> str:
    """Extract mono 16k mp3 audio for transcription (smaller upload)."""
    print("      Extracting audio track...")
    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp.close()
    out = tmp.name
    # Use moviepy/ffmpeg under the hood
    clip = VideoFileClip(video_path)
    if clip.audio is None:
        clip.close()
        raise RuntimeError("Input video has no audio track.")
    clip.audio.write_audiofile(out, fps=16000, nbytes=2, codec="mp3", bitrate="64k", logger=None)
    clip.close()
    return out


# -----------------------------
# 2) Pick viral segment (LLM)
# -----------------------------
def pick_viral_segment(client, config: dict, transcript: dict, video_duration: float) -> SegmentPlan:
    """
    Ask the LLM to choose the most viral-worthy contiguous segment and produce a hook.
    Tries configured fallback models before giving up.
    """
    models = config.get("llm_models") or [config.get("llm_model")]
    # de-dupe while preserving order
    seen = set()
    models = [m for m in models if not (m in seen or seen.add(m))]
    print(f"[2/5] Picking viral segment and hook with LLM ({models[0]})...")
    segments = transcript.get("segments", [])
    # Build a compact transcript with timestamps for the LLM
    lines = []
    for s in segments:
        start = float(s.get("start", 0))
        end = float(s.get("end", 0))
        text = (s.get("text") or "").strip()
        if text:
            lines.append(f"[{start:.2f}-{end:.2f}] {text}")
    transcript_text = "\n".join(lines)
    if not transcript_text:
        transcript_text = transcript.get("text", "")

    target = min(TARGET_DURATION, max(MIN_DURATION, video_duration))
    low, high = duration_window(target)
    asr_lang = (os.getenv("AI_ASR_LANGUAGE", "") or "").strip().lower()
    output_lang = (os.getenv("AI_OUTPUT_LANGUAGE", "en") or "en").strip().lower()
    # Always produce on-screen text in natural English (user-facing output).
    lang_rule = "- IMPORTANT: Write hook, title, and reason in natural, clear English only, even if the transcript/audio is in another language.\n"
    prompt = f"""You are a short-form video editor optimizing for YouTube Shorts retention.

Given the transcript of a raw video (with timestamps in seconds), pick the SINGLE best contiguous
segment for a viral YouTube Short.

Rules:
- Segment length: {int(low)}-{int(high)} seconds (target ~{int(target)}s, but finish the sentence/idea naturally even if slightly shorter or longer).
- The audio may be English or Telugu; understand the dialogue meaning from the transcript and pick the moment with the clearest, strongest hook.
- Start at a moment that works as a HOOK (surprising, emotional, bold claim, curiosity gap). The first 1-2 seconds must grab attention.
- Start MUST be at a natural sentence/dialogue start (never mid-word/mid-sentence).
- End MUST be at a natural sentence/dialogue end or pause (never cut someone off mid-word).
- The segment must make sense on its own (no missing context).
- Prefer a segment with a clear payoff/punchline/insight.
- Hook text must be <= 8 words, punchy, no hashtags.
{lang_rule}- Do NOT start with greetings like "hey guys" or "welcome back".

Video duration: {video_duration:.2f}s

Return ONLY valid JSON with this exact schema:
{{
  "start": <number seconds>,
  "end": <number seconds>,
  "hook": "<short punchy English hook text shown on screen>",
  "title": "<suggested English youtube short title>",
  "reason": "<one English sentence why this segment will perform>"
}}

TRANSCRIPT:
{transcript_text}
"""

    last_err = None
    data = None
    for model in models:
        try:
            print(f"      Trying model: {model}")
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You output only valid JSON. No markdown, no commentary."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=400,
            )
            raw = completion.choices[0].message.content.strip()

            # Strip accidental code fences and parse JSON. A model that returns
            # invalid/broken JSON is treated as a failed model and the next one is tried.
            raw = raw.replace("```json", "").replace("```", "").strip()
            try:
                candidate = json.loads(raw)
            except json.JSONDecodeError:
                j_start = raw.find("{")
                j_end = raw.rfind("}")
                if j_start == -1 or j_end == -1:
                    raise ValueError("invalid JSON response")
                candidate = json.loads(raw[j_start : j_end + 1])

            # Basic validation before accepting this model's answer
            c_start = float(candidate["start"])
            c_end = float(candidate["end"])
            if c_end <= c_start:
                raise ValueError("invalid segment times")
            data = candidate
            print(f"      {model}: valid response")
            break
        except Exception as e:
            last_err = e
            if is_rate_limit_error(e):
                print(f"      Limit reached for {model}; switching to next model...")
            else:
                print(f"      Model failed/invalid ({model}): {e}")
    if data is None:
        raise RuntimeError(f"All LLM models failed. Last error: {last_err}")

    low = min(low, video_duration)
    high = min(high, video_duration)
    if high < low:
        low = high
    start = clamp(float(data["start"]), 0, max(0.0, video_duration - low))
    window_high = min(high, video_duration - start)
    window_low = min(low, window_high)
    end = clamp(float(data["end"]), start + window_low, start + window_high)

    plan = SegmentPlan(
        start=start,
        end=end,
        hook=str(data.get("hook", "WAIT FOR IT")).strip()[:60],
        title=str(data.get("title", "Viral Short")).strip(),
        reason=str(data.get("reason", "")).strip(),
    )
    print(f"      Selected {plan.start:.2f}s -> {plan.end:.2f}s ({plan.end - plan.start:.2f}s)")
    print(f"      Hook: {plan.hook}")
    print(f"      Title: {plan.title}")
    return plan
# -----------------------------
# 3) Build captions
# -----------------------------
def collect_words(transcript: dict, seg_start: float, seg_end: float) -> List[Word]:
    """Collect word-level timestamps within the selected segment, shifted to 0."""
    words: List[Word] = []
    raw_words = transcript.get("words") or []
    if raw_words:
        for w in raw_words:
            text = clean_caption_text(w.get("word") or w.get("text") or "")
            if not text:
                continue
            ws = float(w.get("start", 0))
            we = float(w.get("end", ws + 0.2))
            # keep words that overlap the segment
            if we < seg_start or ws > seg_end:
                continue
            words.append(Word(text=text, start=max(0.0, ws - seg_start), end=max(0.0, we - seg_start)))
        return words

    # Fallback: approximate from segment-level timestamps
    for s in transcript.get("segments", []):
        ss = float(s.get("start", 0))
        se = float(s.get("end", ss + 1))
        if se < seg_start or ss > seg_end:
            continue
        text = clean_caption_text(s.get("text") or "")
        if not text:
            continue
        tokens = text.split()
        if not tokens:
            continue
        duration = max(0.2, se - ss)
        step = duration / len(tokens)
        for i, tok in enumerate(tokens):
            ws = max(0.0, ss - seg_start) + i * step
            we = ws + step
            words.append(Word(text=tok, start=ws, end=we))
    return words


def group_words(words: List[Word], per: int = WORDS_PER_CAPTION) -> List[List[Word]]:
    groups: List[List[Word]] = []
    cur: List[Word] = []
    for w in words:
        cur.append(w)
        if len(cur) >= per:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


# -----------------------------
# 4) Rendering helpers
# -----------------------------
def detect_face_center(frame: np.ndarray) -> tuple[float, float]:
    """Return (cx, cy) center of the largest detected face, or frame center."""
    h, w = frame.shape[:2]
    cx, cy = w / 2, h / 2
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            # largest face
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            cx = x + fw / 2
            cy = y + fh / 2
    except Exception:
        pass
    return cx, cy


def make_vertical_crop(
    frame: np.ndarray,
    face_center: tuple[float, float],
    out_w: int = OUTPUT_W,
    out_h: int = OUTPUT_H,
) -> np.ndarray:
    """Crop/resize a frame to a 9:16 (or target aspect) box with face bias."""
    h, w = frame.shape[:2]
    target_aspect = out_w / out_h
    crop_h = h
    crop_w = int(crop_h * target_aspect)
    if crop_w > w:
        crop_w = w
        crop_h = int(crop_w / target_aspect)

    crop_w = max(2, crop_w)
    crop_h = max(2, crop_h)

    cx, cy = face_center
    # Bias x toward face center, keep y slightly above center for headroom
    x1 = int(cx - crop_w / 2)
    y1 = int(cy - crop_h * 0.42)
    x1 = int(clamp(x1, 0, w - crop_w))
    y1 = int(clamp(y1, 0, h - crop_h))
    x2 = x1 + crop_w
    y2 = y1 + crop_h

    cropped = frame[y1:y2, x1:x2]
    # Resize to output
    img = Image.fromarray(cropped).resize((out_w, out_h), Image.LANCZOS)
    return np.array(img)


def analyze_video_color(video_path: str, start: float = 0.0, duration: float = 0.0, samples: int = 12) -> dict:
    """
    Sample random frames from the clip and estimate color/brightness adjustments.

    Returns enhancement settings used by apply_color_enhancement():
      gamma, contrast, saturation, temperature (warm/cool), brightness
    """
    import random

    clip = VideoFileClip(video_path)
    try:
        clip_duration = min(clip.duration, start + duration) - start if duration > 0 else clip.duration
        clip_duration = max(clip_duration, 0.1)
        times = [start + random.uniform(0.05, 0.95) * clip_duration for _ in range(max(3, samples))]
        frames = []
        for t in times:
            try:
                frame = clip.get_frame(min(t, clip.duration - 0.05))
                # Small frame for fast analysis
                frame = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                frames.append(frame)
            except Exception:
                continue
    finally:
        clip.close()

    if not frames:
        return {"gamma": 1.0, "contrast": 1.0, "saturation": 1.0, "temperature": 0.0, "brightness": 0.0}

    stack = np.stack(frames).astype(np.float32) / 255.0
    overall_mean = float(np.mean(stack))
    # Per-frame luminance spread = dynamic contrast estimate
    luma = 0.299 * stack[:, :, :, 0] + 0.587 * stack[:, :, :, 1] + 0.114 * stack[:, :, :, 2]
    luma_std = float(np.mean(np.std(luma, axis=(1, 2))))

    # Gamma: brighten dark footage, gently darken overly bright footage
    gamma = 1.0
    if overall_mean < 0.32:
        gamma = 0.78
    elif overall_mean < 0.45:
        gamma = 0.88
    elif overall_mean > 0.72:
        gamma = 1.12
    elif overall_mean > 0.62:
        gamma = 1.06

    # Contrast: boost flat/low-contrast footage
    contrast = 1.0
    if luma_std < 0.08:
        contrast = 1.25
    elif luma_std < 0.13:
        contrast = 1.12
    elif luma_std > 0.26:
        contrast = 0.94

    # Saturation: mild boost, stronger for washed-out frames
    mean_rgb = stack.mean(axis=(0, 1, 2))
    channel_spread = float(np.max(mean_rgb) - np.min(mean_rgb))
    saturation = 1.0
    if channel_spread < 0.05:
        saturation = 1.22
    elif channel_spread < 0.10:
        saturation = 1.12

    # Temperature: positive = warmer, negative = cooler
    r, g, b = [float(v) for v in mean_rgb]
    temperature = clamp((r - b) * -0.8, -0.12, 0.12)  # compensate casts toward neutral

    # Brightness offset (small)
    brightness = clamp(0.52 - overall_mean, -0.05, 0.05) * 0.5

    settings = {
        "gamma": gamma,
        "contrast": contrast,
        "saturation": saturation,
        "temperature": temperature,
        "brightness": brightness,
    }
    print(f"      Color analysis: {len(frames)} samples, mean={overall_mean:.2f}, contrast={luma_std:.2f}")
    print(f"      Adjustments: gamma={gamma:.2f}, contrast={contrast:.2f}, saturation={saturation:.2f}, temp={temperature:+.2f}")
    return settings


def apply_color_enhancement(frame: np.ndarray, settings: dict) -> np.ndarray:
    """Apply gamma, contrast, temperature and saturation adjustments to one RGB frame."""
    if not settings:
        return frame

    img = frame.astype(np.float32) / 255.0

    # Gamma correction
    gamma = settings.get("gamma", 1.0)
    if gamma != 1.0:
        img = np.power(np.clip(img, 0, 1), gamma)

    # Contrast + brightness
    contrast = settings.get("contrast", 1.0)
    brightness = settings.get("brightness", 0.0)
    img = (img - 0.5) * contrast + 0.5 + brightness

    # Temperature adjustment (red vs blue)
    temperature = settings.get("temperature", 0.0)
    if temperature:
        img[:, :, 0] = img[:, :, 0] * (1.0 + temperature)
        img[:, :, 2] = img[:, :, 2] * (1.0 - temperature)

    img = np.clip(img, 0, 1)

    # Saturation (luma-preserving)
    saturation = settings.get("saturation", 1.0)
    if saturation != 1.0:
        luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        img = luma[:, :, None] + (img - luma[:, :, None]) * saturation
        img = np.clip(img, 0, 1)

    return (img * 255).astype(np.uint8)


def render_caption_image(
    text: str,
    width: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    highlight: Optional[str] = None,
) -> Image.Image:
    """Render a clean subtitle caption (small, no background box)."""
    text = clean_caption_text(text)
    stroke = 1 if _needs_unicode_font(text) else 2
    dummy = Image.new("RGBA", (width, 300), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    lines = wrap_text_for_width(text, draw, font, width - 24, stroke_width=stroke)
    if not lines:
        lines = [" "]

    line_sizes = []
    max_w = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke)
        lw = bbox[2] - bbox[0]
        lh = bbox[3] - bbox[1]
        line_sizes.append((lw, lh))
        max_w = max(max_w, lw)

    total_h = sum(h for _, h in line_sizes) + (len(lines) - 1) * 8 + 20
    img = Image.new("RGBA", (width, max(10, total_h)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    y = 8
    for i, line in enumerate(lines):
        lw, lh = line_sizes[i]
        x = (width - lw) // 2
        # Outline/shadow for readability (no background box)
        draw.text((x + 1, y + 1), line, font=font, fill=(0, 0, 0, 200))
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 220))
        y += lh + 8
    return img


def render_hook_image(text: str, width: int, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> Image.Image:
    """Render the hook as a bold banner near the top."""
    text = clean_caption_text(text)
    stroke = 3 if _needs_unicode_font(text) else 5
    dummy = Image.new("RGBA", (width, 500), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    lines = wrap_text_for_width(text.upper(), draw, font, width - 160, stroke_width=stroke)
    if not lines:
        lines = [""]

    line_sizes = []
    max_w = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke)
        lw, lh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        line_sizes.append((lw, lh))
        max_w = max(max_w, lw)

    pad_x, pad_y = 40, 28
    box_w = min(width - 80, max_w + pad_x * 2)
    total_h = sum(h for _, h in line_sizes) + (len(lines) - 1) * 10 + pad_y * 2
    img = Image.new("RGBA", (width, total_h + 20), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Semi-transparent banner
    box_x = (width - box_w) // 2
    box_y = 10
    draw.rounded_rectangle(
        [box_x, box_y, box_x + box_w, box_y + total_h],
        radius=18,
        fill=(0, 0, 0, 170),
    )

    y = box_y + pad_y
    for i, line in enumerate(lines):
        lw, lh = line_sizes[i]
        x = (width - lw) // 2
        # Accent color for hook (yellow) for punch
        draw.text((x, y), line, font=font, fill=(255, 230, 50, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        y += lh + 10
    return img


# -----------------------------
# 5) Build the final Short
# -----------------------------
def build_short(
    video_path: str,
    plan: SegmentPlan,
    words: List[Word],
    logo_path: Optional[str],
    output_path: str,
    keep_dimensions: bool = False,
    show_hook: bool = True,
    show_captions: bool = True,
    color_enhance: bool = True,
    end_image_path: Optional[str] = None,
    ending_gap: float = ENDING_GAP_SECONDS,
):
    src = VideoFileClip(video_path).subclip(plan.start, plan.end)
    duration = src.duration
    base = VideoFileClip(video_path).subclip(plan.start, plan.end)

    # Analyze random screenshots from this clip and auto-adjust color/temperature
    enhance_settings = None
    if color_enhance:
        print("[3/5] Analyzing random frames for color/temperature improvement...")
        enhance_settings = analyze_video_color(video_path, plan.start, duration)

    if keep_dimensions:
        print("[3/5] Building video (original dimensions)...")
        out_w, out_h = src.w, src.h
        video = src
        if enhance_settings:
            video = src.fl_image(lambda f: apply_color_enhancement(f, enhance_settings))
        layers = [video]
    else:
        out_w, out_h = OUTPUT_W, OUTPUT_H
        from moviepy.video.VideoClip import VideoClip, ColorClip
        bg_color = (12, 28, 68)  # dark blue gap fill

        is_landscape = src.w > src.h
        if is_landscape:
            print("[3/5] Building vertical short from landscape video (fit width, no crop)...")
            # Fit full-width, auto-height (preserve source ratio, no cropping)
            fit_w = OUTPUT_W
            fit_h = max(2, int(round(src.h * (fit_w / src.w))))
            # Center the video; keep title/captions in top/bottom gaps when possible
            video_y = (OUTPUT_H - fit_h) // 2
            top_gap = video_y
            bottom_gap = OUTPUT_H - (video_y + fit_h)

            def make_frame(t: float):
                frame = src.get_frame(t)
                if enhance_settings:
                    frame = apply_color_enhancement(frame, enhance_settings)
                img = Image.fromarray(frame).resize((fit_w, fit_h), Image.LANCZOS)
                return np.array(img)

            video = VideoClip(make_frame=make_frame, duration=duration)
            video = video.set_audio(base.audio)
            video = video.set_fps(base.fps or 30)
            video = video.set_position((0, video_y))
            bg = ColorClip(size=(out_w, out_h), color=bg_color).set_duration(duration)
            layers = [bg, video]
            # Store layout info for title/caption placement
            layout = {
                "top_gap": top_gap,
                "bottom_gap": bottom_gap,
                "video_y": video_y,
                "video_h": fit_h,
                "caption_width": OUTPUT_W - 120,
            }
        else:
            print("[3/5] Building 9:16 video...")
            # Detect face center from a representative frame (middle of clip)
            try:
                mid_frame = src.get_frame(min(duration / 2, duration - 0.1))
                if enhance_settings:
                    mid_frame = apply_color_enhancement(mid_frame, enhance_settings)
                face_center = detect_face_center(mid_frame)
            except Exception:
                face_center = (src.w / 2, src.h / 2)

            def make_frame(t: float):
                frame = src.get_frame(t)
                if enhance_settings:
                    frame = apply_color_enhancement(frame, enhance_settings)
                return make_vertical_crop(frame, face_center, out_w=VIDEO_BOX_W, out_h=VIDEO_BOX_H)

            video = VideoClip(make_frame=make_frame, duration=duration)
            video = video.set_audio(base.audio)
            video = video.set_fps(base.fps or 30)
            # Place the 9:16 video in the middle of the 9:16 canvas, leaving top/bottom gaps.
            video = video.set_position((VIDEO_BOX_X, VIDEO_BOX_Y))

            bg = ColorClip(size=(out_w, out_h), color=(0, 0, 0)).set_duration(duration)
            layers = [bg, video]
            layout = {
                "top_gap": VIDEO_BOX_Y,
                "bottom_gap": OUTPUT_H - CAPTION_AREA_TOP,
                "video_y": VIDEO_BOX_Y,
                "video_h": VIDEO_BOX_H,
                "caption_width": OUTPUT_W - 120,
            }

    # Title / hook in top gap, captions in bottom gap
    print("[4/5] Adding captions/logo...")
    title_text = (plan.title or plan.hook or "").strip()
    if show_hook and title_text:
        if keep_dimensions:
            hook_font = load_font(max(36, int(out_h * 0.045)), title_text)
            hook_img = render_hook_image(title_text, out_w, hook_font)
            hook_y = int(out_h * 0.12)
            hook_clip = (
                ImageClip(np.array(hook_img))
                .set_duration(min(2.5, duration))
                .set_position(("center", hook_y))
                .crossfadein(0.1)
                .crossfadeout(0.3)
            )
            layers.append(hook_clip)
        else:
            top_gap = layout["top_gap"]
            title_font = load_font(max(36, int(OUTPUT_H * 0.03)), title_text)
            title_img = render_hook_image(title_text, OUTPUT_W - 80, title_font)
            title_h = title_img.size[1]
            title_y = max(10, (top_gap - title_h) // 2) if top_gap >= title_h + 20 else 10
            title_clip = (
                ImageClip(np.array(title_img))
                .set_duration(duration)
                .set_position(("center", title_y))
            )
            layers.append(title_clip)

    # Caption overlays (word-group chunks) - in bottom gap for shorts layout
    if show_captions:
        caption_sample = " ".join(w.text for w in words[:50])
        if keep_dimensions:
            caption_font = load_font(max(22, int(out_h * 0.028)), caption_sample)
            caption_y = int(out_h * 0.82)
            caption_width = out_w - 120
        else:
            caption_font = load_font(max(26, int(OUTPUT_H * 0.028)), caption_sample)
            bottom_gap_h = layout["bottom_gap"]
            caption_area_top = layout["video_y"] + layout["video_h"]
            caption_width = layout.get("caption_width", OUTPUT_W - 120)
        groups = group_words(words, per=WORDS_PER_CAPTION)
        for grp in groups:
            text = " ".join(w.text for w in grp).strip()
            if not text:
                continue
            start = max(0, grp[0].start)
            end = min(duration, grp[-1].end + 0.15)
            if end - start < 0.15:
                end = min(duration, start + 0.4)
            cap_img = render_caption_image(text, caption_width, caption_font)
            if keep_dimensions:
                cap_y = caption_y
            else:
                # Center caption block within the bottom gap
                cap_h = cap_img.size[1]
                cap_y = caption_area_top + max(8, (bottom_gap_h - cap_h) // 2)
                cap_y = min(cap_y, OUTPUT_H - cap_h - 8)
            cap_clip = (
                ImageClip(np.array(cap_img))
                .set_start(start)
                .set_duration(end - start)
                .set_position(("center", cap_y))
            )
            layers.append(cap_clip)
    else:
        print("      Captions disabled.")

    # Logo overlay (top-right, subtle)
    if logo_path and os.path.exists(logo_path):
        try:
            logo = Image.open(logo_path).convert("RGBA")
            # Scale logo relative to output width
            ref_w = VIDEO_BOX_W if not keep_dimensions else out_w
            logo_w = max(90, int(ref_w * 0.12))
            ratio = logo_w / logo.size[0]
            logo = logo.resize((logo_w, int(logo.size[1] * ratio)), Image.LANCZOS)
            # Slight transparency
            alpha = logo.split()[-1].point(lambda a: int(a * 0.85))
            logo.putalpha(alpha)
            logo_np = np.array(logo)
            if keep_dimensions:
                logo_pos = (out_w - logo_w - 40, 40)
            else:
                logo_pos = (OUTPUT_W - logo_w - 24, layout["video_y"] + 16)
            logo_clip = (
                ImageClip(logo_np)
                .set_duration(duration)
                .set_position(logo_pos)
            )
            layers.append(logo_clip)
            print("      Logo added.")
        except Exception as e:
            print(f"      Warning: could not add logo: {e}")
    else:
        if logo_path:
            print(f"      Warning: logo not found at {logo_path}, skipping.")

    final = CompositeVideoClip(layers, size=(out_w, out_h)).set_duration(duration)
    # keep audio from base/video source
    final = final.set_audio(base.audio)

    # Optional end image (appended)
    end_clip = None

    if end_image_path and os.path.exists(end_image_path):
        try:
            from moviepy.editor import concatenate_videoclips
            from moviepy.audio.AudioClip import AudioClip
            end_img = Image.open(end_image_path).convert("RGB").resize((out_w, out_h), Image.LANCZOS)
            end_clip = ImageClip(np.array(end_img)).set_duration(1.5)
            # add silent audio so concatenation keeps audio track consistent
            end_clip = end_clip.set_audio(AudioClip(lambda t: [0, 0], duration=1.5, fps=44100))
            final = concatenate_videoclips([final, end_clip], method="compose")
            print("      End image appended (1.5s).")
        except Exception as e:
            print(f"      Warning: could not append end image: {e}")
    elif end_image_path:
        print(f"      Warning: end image not found at {end_image_path}, skipping.")

    # Export
    print("[5/5] Exporting video...")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_path = str(out)
    gap_tmp_path = None
    if ending_gap and ending_gap > 0:
        gap_tmp_path = str(out.with_suffix(".main_tmp.mp4"))
        export_path = gap_tmp_path
    final.write_videofile(
        export_path,
        fps=30,
        codec="libx264",
        audio_codec="aac",
        bitrate="8000k",
        audio_bitrate="192k",
        preset="medium",
        threads=os.cpu_count() or 4,
        ffmpeg_params=["-movflags", "+faststart", "-pix_fmt", "yuv420p"],
        logger="bar",
    )

    # Append an ending gap by freezing the last frame and padding silence.
    # Done via ffmpeg (not MoviePy concatenation) to avoid MoviePy audio-reader
    # issues and to guarantee no extra dialogue is pulled in after the cut.
    if gap_tmp_path:
        gap_sec = float(ending_gap)
        cmd = [
            "ffmpeg", "-y", "-i", gap_tmp_path,
            "-vf", f"tpad=stop_mode=clone:stop_duration={gap_sec}",
            "-af", f"apad=pad_dur={gap_sec}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-pix_fmt", "yuv420p",
            str(out),
        ]
        print(f"      Adding {gap_sec:.1f}s ending gap (freeze last frame + silence)...")
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError((res.stderr or res.stdout or "ffmpeg failed")[-1200:])
            try:
                os.remove(gap_tmp_path)
            except OSError:
                pass
            print(f"      Ending gap appended ({gap_sec:.1f}s).")
        except Exception as e:
            print(f"      Warning: could not append ending gap ({e}). Exported without gap.")
            try:
                if not out.exists() and os.path.exists(gap_tmp_path):
                    os.replace(gap_tmp_path, str(out))
            except OSError:
                pass

    # Cleanup
    src.close()
    base.close()
    try:
        video.close()
    except Exception:
        pass
    try:
        final.close()
    except Exception:
        pass
    if end_clip:
        try:
            end_clip.close()
        except Exception:
            pass
    print(f"\nDone! Short saved to: {out.resolve()}")
    print(f"Suggested title: {plan.title}")
    print(f"Why this clip: {plan.reason}")


# -----------------------------
# CLI
# -----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a viral YouTube Short from a raw MP4 using Cloudflare Workers AI + Cloudflare Whisper ASR by default.")
    p.add_argument("--input", "-i", default=None, help="Path to input video (optional). If omitted, auto-picks a video from input/")
    p.add_argument("--output", "-o", default="output/short.mp4", help="Output MP4 path")
    p.add_argument("--transcript", "-t", default=None, help="Reuse a saved transcript JSON instead of re-transcribing")
    p.add_argument("--logo", "-l", default=None, help="Path to logo image (PNG recommended, optional)")
    p.add_argument("--duration", "-d", type=int, default=TARGET_DURATION, help="Target short duration; actual clip may vary +/-15s to finish dialogue (default: 45, max: 60)")
    p.add_argument("--no-llm", action="store_true", help="Skip LLM; use heuristic segment selection")
    p.add_argument("--keep-dimensions", action="store_true", help="Keep original video dimensions (no 9:16 crop)")
    p.add_argument("--multi-clip", action="store_true", help="Pick and stitch multiple best dialogue clips from different timings")
    p.add_argument("--no-hook", action="store_true", help="Disable hook text overlay")
    p.add_argument("--no-captions", action="store_true", help="Disable burned-in captions/subtitles")
    p.add_argument("--no-enhance", action="store_true", help="Disable auto color/temperature enhancement")
    p.add_argument("--end-image", default=None, help="End image to append (default: input/endimg.png if present)")
    p.add_argument("--ending-gap", type=float, default=ENDING_GAP_SECONDS, help=f"Seconds of silence to hold after the last spoken word (default: {ENDING_GAP_SECONDS:g}; 0 disables)")
    return p.parse_args()


def find_input_video() -> str | None:
    exts = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
    candidates = []
    generated = []
    for folder in ["input", "."]:
        p = Path(folder)
        if not p.exists():
            continue
        for f in p.iterdir():
            if not (f.is_file() and f.suffix.lower() in exts):
                continue
            name = f.name.lower()
            # Ignore MoviePy/ffmpeg temp artifacts (e.g. *TEMP_MPY_wvf_snd.mp4)
            if "temp_mpy" in name or name.endswith(".tmp.mp4") or name.startswith("tmp"):
                continue
            looks_generated = (
                name in {"short.mp4", "output.mp4", "final.mp4"}
                or name.startswith(("short_", "output_", "final_"))
                or "_short" in f.stem.lower()
            )
            if looks_generated:
                generated.append(f)
            else:
                candidates.append(f)
    if not candidates and generated:
        print("      Warning: only generated-looking video found (e.g. short.mp4). Pass --input for the raw video.")
        candidates = generated
    if not candidates:
        return None
    # pick most recently modified
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return str(candidates[0])


def main():
    args = parse_args()
    input_path = args.input
    if not input_path:
        input_path = find_input_video()
        if not input_path:
            raise SystemExit("No input video found. Put a video in the input/ folder or pass --input.")
        print(f"Auto-detected input: {input_path}")
    if not os.path.exists(input_path):
        raise SystemExit(f"Input video not found: {input_path}")

    global TARGET_DURATION
    TARGET_DURATION = int(clamp(args.duration, MIN_DURATION, MAX_DURATION))

    config = get_ai_config()
    client = ensure_client(config)
    print(f"Using LLM API: {config['base_url']}")
    print(f"  Provider: {config['provider']}")
    print(f"  LLM: {config['llm_model']}")
    print(f"  Fallback models: {', '.join(config['llm_models'])}")
    print(f"  ASR: {config['asr_mode']} ({config['asr_model']})")

    # Probe duration
    probe = VideoFileClip(input_path)
    video_duration = probe.duration
    probe.close()
    print(f"Input: {input_path} ({video_duration:.1f}s)")

    # 1) Transcribe (or reuse a saved transcript to avoid re-uploading audio)
    if args.transcript:
        if not os.path.exists(args.transcript):
            raise SystemExit(f"Transcript not found: {args.transcript}")
        with open(args.transcript, encoding="utf-8") as f:
            transcript = json.load(f)
        print(f"Reusing transcript: {args.transcript}")
    else:
        transcript = transcribe_video(client, config, input_path)
    # Fix missing segment end timestamps (some ASR models don't return them)
    for seg in transcript.get("segments", []):
        if float(seg.get("end", 0)) <= float(seg.get("start", 0)):
            seg["end"] = video_duration
        if float(seg.get("start", 0)) < 0:
            seg["start"] = 0.0

    # Quality gate: never proceed with garbage transcript/captions.
    if is_garbage_transcript(transcript):
        recovered = None
        asr_mode = str(config.get("asr_mode", "local")).lower()
        if asr_mode == "local":
            current_task = (os.getenv("AI_ASR_TASK", "") or ("translate" if (os.getenv("AI_OUTPUT_LANGUAGE", "en").lower().startswith("en")) else "transcribe")).lower()
            alt_task = "transcribe" if current_task == "translate" else "translate"
            print(f"      Transcript looked unusable/garbage. Retrying once with AI_ASR_TASK={alt_task}...")
            os.environ["AI_ASR_TASK"] = alt_task
            try:
                recovered = _transcribe_local(input_path, config.get("asr_model", "small"))
            except Exception as _e:
                print(f"      Recovery transcription failed: {_e}")
        if recovered and not is_garbage_transcript(recovered):
            transcript = recovered
            for seg in transcript.get("segments", []):
                if float(seg.get("end", 0)) <= float(seg.get("start", 0)):
                    seg["end"] = video_duration
                if float(seg.get("start", 0)) < 0:
                    seg["start"] = 0.0
        else:
            debug_path = os.path.splitext(args.output)[0] + ".transcript.debug.json"
            try:
                with open(debug_path, "w", encoding="utf-8") as f:
                    json.dump(transcript, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
            raise RuntimeError(
                "Transcription quality check failed (empty/repetitive/garbage output). "
                "No captions were burned to avoid garbage. "
                "Try a better model (AI_ASR_MODEL=medium or large-v3), set AI_ASR_LANGUAGE correctly, "
                "or use AI_ASR_MODE=api with a reliable Whisper endpoint. "
                f"Debug transcript saved to: {debug_path}"
            )

    # Save transcript for debugging/reuse
    transcript_path = os.path.splitext(args.output)[0] + ".transcript.json"
    try:
        with open(transcript_path, "w", encoding="utf-8") as f:
            json.dump(transcript, f, ensure_ascii=False, indent=2)
        print(f"      Saved transcript: {transcript_path}")
    except Exception:
        pass

    # 2) Pick segment(s)
    stitched_input = input_path
    stitch_temp = None
    if args.multi_clip:
        if args.no_llm:
            clips, plan = pick_best_clips_heuristic(transcript, video_duration, target_duration=TARGET_DURATION)
            print(f"[2/5] Multi-clip heuristic (no LLM): {len(clips)} clips")
        else:
            try:
                clips, plan = pick_best_clips_llm_multi(client, config, transcript, video_duration, target_duration=TARGET_DURATION)
                print(f"[2/5] Multi-clip AI pick (best of models): {len(clips)} clips")
            except Exception as e:
                print(f"      LLM pick failed ({e}); falling back to heuristic multi-clip.")
                clips, plan = pick_best_clips_heuristic(transcript, video_duration, target_duration=TARGET_DURATION)
                print(f"[2/5] Multi-clip heuristic fallback: {len(clips)} clips")
        for i, (s, e) in enumerate(clips, 1):
            print(f"      clip {i}: {s:.2f}s -> {e:.2f}s ({e-s:.2f}s)")
        print("      Verifying clip cuts/alignment (4 passes)...")
        clips = verify_and_fix_clips(clips, transcript, video_duration, target_duration=TARGET_DURATION)
        for i, (s, e) in enumerate(clips, 1):
            print(f"      final clip {i}: {s:.2f}s -> {e:.2f}s ({e-s:.2f}s)")
        print(f"      Hook: {plan.hook}")

        # Stitch selected clips into a temp source video, and remap words
        from moviepy.editor import concatenate_videoclips
        src_full = VideoFileClip(input_path)
        subclips = [src_full.subclip(s, e) for s, e in clips]
        stitched = concatenate_videoclips(subclips, method="compose")
        stitch_temp = os.path.join(tempfile.gettempdir(), f"stitched_{os.getpid()}.mp4")
        stitched.write_videofile(stitch_temp, codec="libx264", audio_codec="aac", fps=src_full.fps or 30, logger=None)
        stitched_duration = stitched.duration
        # remap words to stitched timeline
        remapped = []
        offset = 0.0
        for (s, e) in clips:
            for w in collect_words(transcript, s, e):
                remapped.append(Word(text=w.text, start=w.start + offset, end=w.end + offset))
            offset += (e - s)
        words = remapped
        # cleanup source clips
        for c in subclips:
            c.close()
        stitched.close()
        src_full.close()
        stitched_input = stitch_temp
        plan = SegmentPlan(start=0, end=stitched_duration, hook=plan.hook, title=plan.title, reason=plan.reason)
    else:
        if args.no_llm:
            plan = pick_viral_segment_heuristic(transcript, video_duration, target_duration=TARGET_DURATION)
            print(f"[2/5] Heuristic segment (no LLM): {plan.start:.2f}s -> {plan.end:.2f}s")
            print(f"      Hook: {plan.hook}")
        else:
            try:
                plan = pick_viral_segment(client, config, transcript, video_duration)
            except Exception as e:
                print(f"      LLM pick failed ({e}); falling back to heuristic segment selection.")
                plan = pick_viral_segment_heuristic(transcript, video_duration, target_duration=TARGET_DURATION)
                print(f"[2/5] Heuristic segment: {plan.start:.2f}s -> {plan.end:.2f}s")
                print(f"      Hook: {plan.hook}")
        # Verify/snap to dialogue boundaries so we don't cut mid-sentence
        print("      Verifying clip cut/alignment (4 passes)...")
        fixed = verify_and_fix_clips(
            [(plan.start, plan.end)],
            transcript,
            video_duration,
            target_duration=TARGET_DURATION,
            preserve_first_as_hook=False,
        )
        if fixed:
            plan = SegmentPlan(start=fixed[0][0], end=fixed[-1][1], hook=plan.hook, title=plan.title, reason=plan.reason)
        print(f"      Final segment: {plan.start:.2f}s -> {plan.end:.2f}s")
        # 3) Collect words for captions within segment
        words = collect_words(transcript, plan.start, plan.end)
        if not words:
            print("      Warning: no word-level timestamps found; captions may be sparse.")

    if not words:
        print("      Warning: no word-level timestamps found; captions may be sparse.")

    # Resolve end image
    end_image_path = args.end_image
    if not end_image_path:
        for cand in ["input/endimg.png", "input/end.png", "input/end.jpg", "endimg.png"]:
            if os.path.exists(cand):
                end_image_path = cand
                break

    # Finalize title/description first (used on-video and saved as txt)
    out_dir = Path(args.output).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    all_text = (transcript.get("text") or "").strip()
    if not all_text:
        all_text = " ".join((s.get("text") or "").strip() for s in transcript.get("segments", []))
    hook_line = clean_hook(plan.hook or "", os.getenv("AI_ASR_LANGUAGE", ""))
    title = (plan.title or "").strip()
    if not title or title.lower() in {"viral short", "short video"}:
        # Prefer a meaningful generated title instead of a generic placeholder
        title = hook_line.strip()
    if not title or looks_repetitive(title):
        title = hook_line.strip() or (all_text[:70].strip() or "Must-Watch Moment")
    if len(title) > 90:
        title = title[:87].rstrip() + "..."

    # Final safety sanitization (never output garbage text)
    safe_hook = clean_hook(hook_line, os.getenv("AI_ASR_LANGUAGE", ""))
    safe_title = sanitize_english_text(title, safe_hook or "Must-Watch Moment", max_len=100)
    safe_desc_raw = (plan.reason or "").strip()
    if not safe_desc_raw or safe_desc_raw.lower().startswith("heuristic") or looks_repetitive(safe_desc_raw):
        snippet = " ".join(all_text.split())[:220].strip()
        snippet = sanitize_english_text(snippet, "A powerful moment worth watching.", max_len=220)
        safe_desc = f"{safe_hook}\n\n{snippet}\n\n#Shorts #Viral #YouTubeShorts"
    else:
        safe_desc = sanitize_english_text(safe_desc_raw, f"{safe_hook}\n\n#Shorts #Viral #YouTubeShorts", max_len=500)

    plan = SegmentPlan(start=plan.start, end=plan.end, hook=safe_hook, title=safe_title, reason=safe_desc)

    meta_path = out_dir / "title_description.txt"
    try:
        meta_path.write_text(
            f"Title: {safe_title}\n\nHook (on-screen): {safe_hook}\n\nDescription:\n{safe_desc}\n",
            encoding="utf-8",
        )
        print(f"Title/description saved to: {meta_path}")
    except Exception as e:
        print(f"Warning: could not write title/description: {e}")

    # If words/captions are garbage, disable captions rather than burning nonsense.
    caption_text = " ".join(w.text for w in words[:120]).strip()
    show_captions_final = (not args.no_captions)
    if show_captions_final and (not words or looks_repetitive(caption_text)):
        print("      Caption quality check failed; disabling burned captions to avoid garbage.")
        show_captions_final = False

    # Save plan for debugging
    plan_path = os.path.splitext(args.output)[0] + ".plan.json"
    try:
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump({
                "start": plan.start, "end": plan.end, "hook": plan.hook,
                "title": plan.title, "description": plan.reason,
                "duration": round(plan.end - plan.start, 3),
            }, f, ensure_ascii=False, indent=2)
        print(f"      Saved plan: {plan_path}")
    except Exception:
        pass

    # 4/5) Render
    build_short(
        video_path=stitched_input,
        plan=plan,
        words=words,
        logo_path=args.logo,
        output_path=args.output,
        keep_dimensions=args.keep_dimensions,
        show_hook=not args.no_hook,
        show_captions=show_captions_final,
        color_enhance=not args.no_enhance,
        end_image_path=end_image_path,
        ending_gap=args.ending_gap,
    )
    if stitch_temp and os.path.exists(stitch_temp):
        try:
            os.remove(stitch_temp)
        except OSError:
            pass


if __name__ == "__main__":
    main()
