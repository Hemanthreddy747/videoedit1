#!/usr/bin/env python3
"""
make_short.py
-------------
Turn a raw MP4 into a viral-style YouTube Short (9:16) with:
  - dialogue transcription (free open-source ASR API)
  - AI-picked viral segment + hook (free open-source LLM API)
  - burned-in captions
  - hook text overlay
  - auto zoom / punch-in motion
  - logo overlay

Default (universal/free):
  - LLM: OpenRouter (OpenAI-compatible, many free models incl. Chinese open-source Qwen/DeepSeek)
  - ASR: local faster-whisper (free, no API key, runs on your machine)

Usage:
  python make_short.py --input raw.mp4 --logo logo.png --output short.mp4

Requires:
  - ffmpeg installed and on PATH
  - AI_API_KEY in .env (free at https://openrouter.ai/)
  - AI_ASR_MODE=local (default) uses local Whisper; set AI_ASR_MODE=api to use an ASR API instead
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

# MoviePy 1.x imports
from moviepy.editor import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
)

# Never let a Windows console (cp1252) crash on Telugu/other Unicode text
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# -----------------------------
# Config (tweak to taste)
# -----------------------------
OUTPUT_W = 1080
OUTPUT_H = 1920  # 9:16 Shorts
TARGET_DURATION = 45  # seconds, target viral short length
MAX_DURATION = 58     # keep under 60s for Shorts
MIN_DURATION = 20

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
CAPTION_Y = int(OUTPUT_H * 0.78)  # keep above bottom UI safe zone
HOOK_Y = int(OUTPUT_H * 0.18)
WORDS_PER_CAPTION = 6
ZOOM_START = 1.0
ZOOM_END = 1.06  # subtle slow punch-in; keeps motion without being nauseating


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


def load_font(size: int, text: str = "") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if _needs_unicode_font(text):
        candidates = list(UNICODE_FONT_CANDIDATES) + [(p, 0) for p in FONT_CANDIDATES]
    else:
        candidates = [(p, 0) for p in FONT_CANDIDATES] + list(UNICODE_FONT_CANDIDATES)
    for p, index in candidates:
        if not os.path.exists(p):
            continue
        try:
            return ImageFont.truetype(p, size=size, index=index)
        except Exception:
            continue
    return ImageFont.load_default()


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _snap_to_segments(start: float, end: float, segments: list[dict], video_duration: float) -> tuple[float, float]:
    """Snap clip boundaries to nearby transcript segment boundaries for cleaner cuts."""
    if not segments:
        return start, end
    # snap start to nearest segment start within 1.5s
    best_s = start
    best_s_dist = 1.5
    for seg in segments:
        ss = float(seg.get("start", 0))
        d = abs(ss - start)
        if d < best_s_dist:
            best_s_dist = d
            best_s = ss
    # snap end to nearest segment end within 1.5s
    best_e = end
    best_e_dist = 1.5
    for seg in segments:
        se = float(seg.get("end", 0))
        d = abs(se - end)
        if d < best_e_dist:
            best_e_dist = d
            best_e = se
    s = clamp(best_s, 0, video_duration)
    e = clamp(best_e, 0, video_duration)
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

    current = list(clips)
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
            # (2) snap to dialogue boundaries
            s, e = _snap_to_segments(s, e, segments, video_duration)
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

        # enforce total duration (avoid micro clips)
        final = []
        total = 0.0
        for idx, (s, e) in enumerate(speech_ok):
            if total >= target_duration:
                break
            remain = target_duration - total
            if e - s > remain + 0.3:
                if remain < 4.0 and not (idx == 0 and preserve_first_as_hook):
                    continue
                cut = s + remain
                best_cut = cut
                for seg in segments:
                    se = float(seg.get("end", 0))
                    if s + 1.0 <= se <= s + remain + 0.3:
                        best_cut = se
                e = min(e, best_cut)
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

    start = clamp(best_start, 0, max(0, video_duration - target))
    end = clamp(start + target, start + MIN_DURATION, min(video_duration, start + MAX_DURATION))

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
    hook = " ".join(hook_words).strip().upper() if hook_words else "WATCH THIS"
    hook = hook[:50] if hook else "WATCH THIS"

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

    for r in results:
        consensus = sum(overlap(r["clips"], o["clips"]) for o in results if o is not r)
        # prefer reasonable total duration and some consensus
        dur_penalty = abs(r["total"] - target_duration) * 0.2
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
- First understand the whole message/story of the audio.
- Select only necessary parts that carry the message.
- Prefer FEWER, LONGER clips (each 6–20 seconds) that contain complete thoughts/sentences.
- Do NOT create micro-clips (avoid clips under 5 seconds unless absolutely needed).
- Total combined duration: {max(20, target_duration-10)} to {min(60, target_duration+10)} seconds (aim ~{target_duration}s).
- The FIRST clip must be the strongest HOOK (a real video moment from the audio) that makes people stop scrolling and keep watching. It can come from anywhere in the video.
- After the hook clip, place the remaining clips in chronological order so the story flows naturally and makes sense.
- Remove filler, greetings, repetition, dead air, and off-topic parts.
- Each clip boundary must be at a natural sentence/dialogue boundary.
- Return ONLY valid JSON.

Video duration: {video_duration:.2f}s

Return JSON:
{{
  "clips": [{{"start": <sec>, "end": <sec>, "reason": "<why this clip is meaningful / why it's the hook>"}}],
  "hook": "<short hook text, max 8 words>",
  "title": "<viral title>",
  "description": "<2-3 line YouTube description with hashtags>"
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
    # clean overlaps/order
    clips.sort()
    cleaned = []
    for s, e in clips:
        if cleaned and s < cleaned[-1][1]:
            s = cleaned[-1][1]
        if e - s >= 0.5:
            cleaned.append((s, e))
    clips = cleaned
    # enforce duration
    final = []
    total = 0.0
    for s, e in clips:
        if total >= target_duration + 10:
            break
        remain = target_duration + 10 - total
        if e - s > remain:
            e = s + remain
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
        if total >= target_duration:
            break
        if any(not (item["end"] <= c["start"] or item["start"] >= c["end"]) for c in chosen + rest):
            continue
        if (item["end"] - item["start"]) < 3.5:
            continue
        rest.append(item)
        total += (item["end"] - item["start"])
        if len(rest) >= 3 and total >= target_duration * 0.9:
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
    # 5) Trim to target duration but don't create tiny tail clips
    final = []
    total = 0.0
    for idx, (s, e) in enumerate(merged):
        if total >= target_duration:
            break
        remain = target_duration - total
        dur = e - s
        if dur > remain:
            if remain >= 5.0:
                e = s + remain
                dur = remain
            else:
                break
        if dur >= 4.0:
            final.append((round(s, 3), round(e, 3)))
            total += dur

    if not final:
        # fallback: one meaningful continuous window
        best = max(scored, key=lambda x: x["score"])
        s = clamp(best["start"] - 0.2, 0, video_duration)
        e = clamp(s + min(target_duration, max(10.0, best["dur"])), 0, video_duration)
        final = [(round(s, 3), round(e, 3))]

    # Hook from selected hook clip
    first_text = (hook_item.get("text") or "").strip()
    hook = " ".join(first_text.split()[:7]).upper()[:60] if first_text else "WATCH THIS"
    merged = []
    pad = 0.2
    for item in chosen:
        s = max(0.0, item["start"] - pad)
        e = min(video_duration, item["end"] + pad)
        if merged and s <= merged[-1][1] + 1.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    # 5) Trim to target duration but don't create tiny tail clips
    final = []
    total = 0.0
    for s, e in merged:
        if total >= target_duration:
            break
        remain = target_duration - total
        dur = e - s
        if dur > remain:
            # only cut if remainder is meaningful
            if remain >= 5.0:
                e = s + remain
                dur = remain
            else:
                break
        if dur >= 4.0:
            final.append((round(s, 3), round(e, 3)))
            total += dur

    if not final:
        # fallback: one meaningful continuous window
        best = max(scored, key=lambda x: x["score"])
        s = clamp(best["start"] - 0.2, 0, video_duration)
        e = clamp(s + min(target_duration, max(10.0, best["dur"])), 0, video_duration)
        final = [(round(s, 3), round(e, 3))]

    # Hook from first chosen block
    first_text = ""
    for item in chosen:
        if item.get("text"):
            first_text = item["text"].strip()
            break
    hook = " ".join(first_text.split()[:7]).upper()[:60] if first_text else "WATCH THIS"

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
    api_key = (
        os.getenv("AI_API_KEY")
        or os.getenv("OPENCODE_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("SILICONFLOW_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
    )
    base_url = os.getenv("AI_BASE_URL", "https://opencode.ai/inference/openai/v1").rstrip("/")
    llm_model = os.getenv("AI_LLM_MODEL", "big-pickle")
    llm_models_raw = os.getenv("AI_LLM_MODELS", "").strip()
    if llm_models_raw:
        llm_models = [m.strip() for m in llm_models_raw.split(",") if m.strip()]
    else:
        # Default: try multiple free OpenCode models for better consensus
        llm_models = [llm_model]
        for m in ["big-pickle", "iceman-free", "deepseek-v4.1-flash-free", "nemotron-3.5-lightning-free"]:
            if m not in llm_models:
                llm_models.append(m)
    asr_mode = os.getenv("AI_ASR_MODE", "local").strip().lower()  # "local" or "api"
    asr_model = os.getenv("AI_ASR_MODEL", "small")  # local whisper size, or API model name

    if not api_key or api_key in (
        "your_opencode_console_api_key_here",
        "your_openrouter_api_key_here",
        "your_siliconflow_api_key_here",
        "your_groq_api_key_here",
    ):
        raise SystemExit(
            "Missing AI_API_KEY. Create an OpenCode Console API key at https://opencode.ai/console "
            "(Account -> Personal API keys) and set it in .env (see .env.example)."
        )

    return {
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
def transcribe_video(client, config: dict, video_path: str, need_words: bool = True, workers: int = 0) -> dict:
    """
    Transcribe video audio.
    - AI_ASR_MODE=local (default): uses faster-whisper locally (free, no key), parallelized across CPU cores.
    - AI_ASR_MODE=api: uses an OpenAI-compatible /audio/transcriptions endpoint.
    Returns a dict with 'text', 'segments', and optionally 'words'.
    """
    asr_mode = config.get("asr_mode", "local")
    asr_model = config.get("asr_model", "small")

    if asr_mode == "local":
        print(f"[1/5] Transcribing audio locally with faster-whisper ({asr_model}, parallel)...")
        return _transcribe_local(video_path, asr_model, need_words=need_words, workers=workers)

    print(f"[1/5] Transcribing audio via API ({asr_model})...")
    return _transcribe_api(client, config, video_path, need_words=need_words)


def _decode_audio_pcm(video_path: str) -> np.ndarray:
    """Decode audio to mono 16kHz float32 PCM with ffmpeg (one shared decode for all workers)."""
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = "ffmpeg"
    cmd = [
        ffmpeg_exe, "-v", "error", "-i", video_path, "-vn",
        "-ac", "1", "-ar", "16000", "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg audio decode failed: {proc.stderr.decode('utf-8', 'ignore')[:300]}")
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


_WORKER_MODEL = None
_WORKER_MODEL_KEY = None


def _transcribe_chunk_worker(task: dict) -> dict:
    """Transcribe one audio chunk in a worker process (model loaded once per worker)."""
    global _WORKER_MODEL, _WORKER_MODEL_KEY
    from faster_whisper import WhisperModel

    key = (task["model_size"], task["cpu_threads"])
    if _WORKER_MODEL is None or _WORKER_MODEL_KEY != key:
        _WORKER_MODEL = WhisperModel(
            task["model_size"], device="cpu", compute_type="int8", cpu_threads=task["cpu_threads"]
        )
        _WORKER_MODEL_KEY = key

    kwargs = dict(
        language=task.get("language") or None,
        beam_size=1,
        vad_filter=task.get("vad_filter", True),
        condition_on_previous_text=False,
        word_timestamps=bool(task.get("need_words")),
    )
    segments_iter, _ = _WORKER_MODEL.transcribe(task["audio"], **kwargs)

    segments, words = [], []
    for seg in segments_iter:
        text = (seg.text or "").strip()
        if not text:
            continue
        segments.append({"start": float(seg.start), "end": float(seg.end), "text": text})
        if task.get("need_words") and seg.words:
            for w in seg.words:
                wt = (w.word or "").strip()
                if wt:
                    words.append({"word": wt, "start": float(w.start), "end": float(w.end)})

    offset = task["offset"]
    for s in segments:
        s["start"] += offset
        s["end"] += offset
    for w in words:
        w["start"] += offset
        w["end"] += offset
    return {"index": task["index"], "cutoff": task["cutoff"], "segments": segments, "words": words}


def _transcribe_local(video_path: str, model_size: str, need_words: bool = True, workers: int = 0) -> dict:
    """Parallel transcription: decode audio once, split into overlapping chunks, transcribe in parallel."""
    audio = _decode_audio_pcm(video_path)
    total = len(audio) / 16000.0
    if total < 1.0:
        raise RuntimeError("No audible audio decoded from input video.")

    cpu_count = os.cpu_count() or 1
    if workers <= 0:
        # Big models use ~1.5GB RAM each, so cap workers to protect a 16GB machine
        if model_size in ("medium", "large", "large-v1", "large-v2", "large-v3"):
            workers = max(2, min(4, cpu_count // 3))
        else:
            workers = max(2, min(7, cpu_count // 2))
    workers = max(1, min(workers, max(1, int(total // 60))))
    cpu_threads = max(1, cpu_count // workers)

    chunk_len = max(60.0, min(180.0, total / workers))
    overlap = 5.0
    stride = max(30.0, chunk_len - overlap)
    language = (os.getenv("AI_ASR_LANGUAGE", "").strip() or None)
    use_vad = os.getenv("AI_ASR_VAD", "1").strip().lower() not in ("0", "false", "no")
    if not need_words:
        print("      Word timestamps skipped (captions disabled) - faster.")
    if not use_vad:
        print("      VAD disabled (AI_ASR_VAD=0) - faster, less accurate on silence.")

    tasks = []
    idx = 0
    start = 0.0
    while start < total:
        end = min(total, start + chunk_len)
        cutoff = min(total, start + stride)
        tasks.append({
            "index": idx,
            "offset": start,
            "cutoff": cutoff,
            "audio": audio[int(start * 16000):int(end * 16000)],
            "model_size": model_size,
            "cpu_threads": cpu_threads,
            "language": language,
            "need_words": need_words,
            "vad_filter": use_vad,
        })
        if end >= total:
            break
        start += stride
        idx += 1

    print(f"      Using {workers} parallel worker(s), {cpu_threads} threads each, {len(tasks)} chunks.")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_transcribe_chunk_worker, tasks))

    results.sort(key=lambda r: r["index"])
    segments, words = [], []
    keep_from = 0.0
    for r in results:
        # Each chunk overlaps the previous one; only keep its unique time region
        end_limit = r["cutoff"]
        for s in r["segments"]:
            if keep_from <= s["start"] < end_limit:
                segments.append(s)
        for w in r["words"]:
            if keep_from <= w["start"] < end_limit:
                words.append(w)
        keep_from = end_limit

    # Fallback: if VAD found nothing, retry single-process without VAD
    if not segments:
        print("      No speech with VAD; retrying without VAD...")
        retry = _transcribe_chunk_worker({
            "index": 0, "offset": 0.0, "cutoff": total, "audio": audio,
            "model_size": model_size, "cpu_threads": cpu_count,
            "language": language, "need_words": need_words, "vad_filter": False,
        })
        segments, words = retry["segments"], retry["words"]

    if not segments:
        raise RuntimeError(
            "Transcription returned no text. Is the video audible?\n"
            "Tips: set AI_ASR_MODEL=small, or AI_ASR_LANGUAGE=te in .env, "
            "or use AI_ASR_MODE=api with a Whisper-compatible API."
        )

    segments.sort(key=lambda s: s["start"])
    words.sort(key=lambda w: w["start"])
    text = " ".join(s["text"] for s in segments).strip()
    print(f"      Transcribed {len(segments)} segments, {len(words)} words.")
    return {"text": text, "segments": segments, "words": words}


def _transcribe_api(client, config: dict, video_path: str, need_words: bool = True) -> dict:
    audio_path = extract_audio(video_path)

    def _normalize(result) -> dict:
        if hasattr(result, "model_dump"):
            return result.model_dump()
        if isinstance(result, dict):
            return result
        return json.loads(str(result))

    data = None
    # Try with verbose_json + word timestamps (works on Whisper-compatible endpoints)
    if need_words:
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
    else:
        print("      Word timestamps skipped (captions disabled) - faster.")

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
    """
    print(f"[2/5] Picking viral segment and hook with {config['llm_model']}...")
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
    prompt = f"""You are a short-form video editor optimizing for YouTube Shorts retention.

Given the transcript of a raw video (with timestamps in seconds), pick the SINGLE best contiguous
segment for a viral YouTube Short.

Rules:
- Segment length: {MIN_DURATION}-{MAX_DURATION} seconds (aim for ~{int(target)}s).
- Start at a moment that works as a HOOK (surprising, emotional, bold claim, curiosity gap).
- The segment must make sense on its own (no missing context).
- Prefer a segment with a clear payoff/punchline/insight.
- Hook text must be <= 8 words, punchy, ALL CAPS or Title Case, no hashtags.
- Do NOT start with greetings like "hey guys" or "welcome back".

Video duration: {video_duration:.2f}s

Return ONLY valid JSON with this exact schema:
{{
  "start": <number seconds>,
  "end": <number seconds>,
  "hook": "<short punchy hook text shown on screen>",
  "title": "<suggested youtube short title>",
  "reason": "<one sentence why this segment will perform>"
}}

TRANSCRIPT:
{transcript_text}
"""

    completion = client.chat.completions.create(
        model=config["llm_model"],
        messages=[
            {"role": "system", "content": "You output only valid JSON. No markdown, no commentary."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=400,
    )
    raw = completion.choices[0].message.content.strip()
    # Strip accidental code fences
    raw = raw.replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Try to recover JSON object
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            data = json.loads(raw[start : end + 1])
        else:
            raise RuntimeError(f"LLM returned invalid JSON: {raw[:500]}")

    start = clamp(float(data["start"]), 0, max(0, video_duration - 5))
    end = clamp(float(data["end"]), start + MIN_DURATION, min(video_duration, start + MAX_DURATION))
    # Make sure duration is within bounds
    if end - start > MAX_DURATION:
        end = start + MAX_DURATION
    if end - start < MIN_DURATION and video_duration >= MIN_DURATION:
        end = min(video_duration, start + MIN_DURATION)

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
            text = (w.get("word") or w.get("text") or "").strip()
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
        text = (s.get("text") or "").strip()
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


def make_vertical_crop(frame: np.ndarray, face_center: tuple[float, float], zoom: float = 1.0) -> np.ndarray:
    """Crop/resize a frame to 9:16 OUTPUT_W x OUTPUT_H with optional zoom and face bias."""
    h, w = frame.shape[:2]
    target_aspect = OUTPUT_W / OUTPUT_H
    # Base crop size (before zoom)
    crop_h = h
    crop_w = int(crop_h * target_aspect)
    if crop_w > w:
        crop_w = w
        crop_h = int(crop_w / target_aspect)

    # Apply zoom (zoom > 1 means tighter crop)
    crop_w = int(crop_w / zoom)
    crop_h = int(crop_h / zoom)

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
    img = Image.fromarray(cropped).resize((OUTPUT_W, OUTPUT_H), Image.LANCZOS)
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
    max_chars = 48
    wrapped = textwrap.fill(text.strip(), width=max_chars)
    lines = wrapped.split("\n")

    dummy = Image.new("RGBA", (width, 300), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    line_sizes = []
    max_w = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=2)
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
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 220))
        y += lh + 8
    return img


def render_hook_image(text: str, width: int, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> Image.Image:
    """Render the hook as a bold banner near the top."""
    wrapped = textwrap.fill(text.strip().upper(), width=18)
    lines = wrapped.split("\n")

    dummy = Image.new("RGBA", (width, 500), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    line_sizes = []
    max_w = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=5)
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
        draw.text((x, y), line, font=font, fill=(255, 230, 50, 255), stroke_width=5, stroke_fill=(0, 0, 0, 255))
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
    zoom_enabled: bool = True,
    keep_dimensions: bool = False,
    show_hook: bool = True,
    show_captions: bool = True,
    color_enhance: bool = True,
    end_image_path: Optional[str] = None,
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
        print("[3/5] Building video (original dimensions, no zoom)...")
        out_w, out_h = src.w, src.h
        video = src
        if enhance_settings:
            video = src.fl_image(lambda f: apply_color_enhancement(f, enhance_settings))
    else:
        print("[3/5] Building 9:16 video with auto-zoom..." if zoom_enabled else "[3/5] Building 9:16 video (no zoom)...")
        out_w, out_h = OUTPUT_W, OUTPUT_H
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
            if zoom_enabled:
                progress = t / max(duration, 0.1)
                pulse = 0.015 * np.sin(2 * np.pi * t / 3.0)
                zoom = ZOOM_START + (ZOOM_END - ZOOM_START) * progress + pulse
            else:
                zoom = 1.0
            return make_vertical_crop(frame, face_center, zoom=zoom)

        from moviepy.video.VideoClip import VideoClip

        video = VideoClip(make_frame=make_frame, duration=duration)
        video = video.set_audio(base.audio)
        video = video.set_fps(base.fps or 30)

    layers = [video]

    # Hook overlay (optional)
    print("[4/5] Adding captions/logo...")
    if show_hook and plan.hook:
        hook_font = load_font(max(36, int(out_h * 0.045)), plan.hook)
        hook_img = render_hook_image(plan.hook, out_w, hook_font)
        hook_y = int(out_h * 0.12)
        hook_clip = (
            ImageClip(np.array(hook_img))
            .set_duration(min(2.5, duration))
            .set_position(("center", hook_y))
            .crossfadein(0.1)
            .crossfadeout(0.3)
        )
        layers.append(hook_clip)

    # Caption overlays (word-group chunks) - professional readable style
    if show_captions:
        caption_sample = " ".join(w.text for w in words[:50])
        caption_font = load_font(max(22, int(out_h * 0.028)), caption_sample)
        caption_y = int(out_h * 0.82)
        groups = group_words(words, per=WORDS_PER_CAPTION)
        for grp in groups:
            text = " ".join(w.text for w in grp).strip()
            if not text:
                continue
            start = max(0, grp[0].start)
            end = min(duration, grp[-1].end + 0.15)
            if end - start < 0.15:
                end = min(duration, start + 0.4)
            cap_img = render_caption_image(text, out_w - 120, caption_font)
            cap_clip = (
                ImageClip(np.array(cap_img))
                .set_start(start)
                .set_duration(end - start)
                .set_position(("center", caption_y))
            )
            layers.append(cap_clip)
    else:
        print("      Captions disabled.")

    # Logo overlay (top-right, subtle)
    if logo_path and os.path.exists(logo_path):
        try:
            logo = Image.open(logo_path).convert("RGBA")
            # Scale logo relative to output width
            logo_w = max(100, int(out_w * 0.12))
            ratio = logo_w / logo.size[0]
            logo = logo.resize((logo_w, int(logo.size[1] * ratio)), Image.LANCZOS)
            # Slight transparency
            alpha = logo.split()[-1].point(lambda a: int(a * 0.85))
            logo.putalpha(alpha)
            logo_np = np.array(logo)
            logo_clip = (
                ImageClip(logo_np)
                .set_duration(duration)
                .set_position((out_w - logo_w - 40, 40))
            )
            layers.append(logo_clip)
            print("      Logo added.")
        except Exception as e:
            print(f"      Warning: could not add logo: {e}")
    else:
        if logo_path:
            print(f"      Warning: logo not found at {logo_path}, skipping.")

    final = CompositeVideoClip(layers, size=(out_w, out_h)).set_duration(duration)
    final = final.set_audio(video.audio)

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
    final.write_videofile(
        str(out),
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
    p = argparse.ArgumentParser(description="Generate a viral YouTube Short from a raw MP4 using a free/universal AI setup (OpenRouter LLM + local Whisper ASR by default).")
    p.add_argument("--input", "-i", default=None, help="Path to input video (optional). If omitted, auto-picks a video from input/")
    p.add_argument("--output", "-o", default="output/short.mp4", help="Output MP4 path")
    p.add_argument("--logo", "-l", default=None, help="Path to logo image (PNG recommended, optional)")
    p.add_argument("--duration", "-d", type=int, default=TARGET_DURATION, help="Target short duration in seconds (default: 45)")
    p.add_argument("--no-llm", action="store_true", help="Skip LLM; use heuristic segment selection")
    p.add_argument("--no-zoom", action="store_true", help="Disable auto-zoom/punch-in motion")
    p.add_argument("--keep-dimensions", action="store_true", help="Keep original video dimensions (no 9:16 crop)")
    p.add_argument("--multi-clip", action="store_true", help="Pick and stitch multiple best dialogue clips from different timings")
    p.add_argument("--no-hook", action="store_true", help="Disable hook text overlay")
    p.add_argument("--no-captions", action="store_true", help="Disable burned-in captions/subtitles")
    p.add_argument("--no-enhance", action="store_true", help="Disable auto color/temperature enhancement")
    p.add_argument("--workers", type=int, default=0, help="Parallel transcription workers (0 = auto: 4 for medium/large, up to 7 for small/tiny)")
    p.add_argument("--end-image", default=None, help="End image to append (default: input/endimg.png if present)")
    return p.parse_args()


def find_input_video() -> str | None:
    exts = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
    candidates = []
    for folder in ["input", "."]:
        p = Path(folder)
        if not p.exists():
            continue
        for f in p.iterdir():
            if f.is_file() and f.suffix.lower() in exts:
                candidates.append(f)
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
    print(f"  LLM: {config['llm_model']}")
    print(f"  ASR: {config['asr_mode']} ({config['asr_model']})")

    # Probe duration
    probe = VideoFileClip(input_path)
    video_duration = probe.duration
    probe.close()
    print(f"Input: {input_path} ({video_duration:.1f}s)")

    # 1) Transcribe (skip word timestamps when captions are off - much faster)
    transcript = transcribe_video(
        client, config, input_path,
        need_words=not args.no_captions,
        workers=args.workers,
    )
    # Fix missing segment end timestamps (some ASR models don't return them)
    for seg in transcript.get("segments", []):
        if float(seg.get("end", 0)) <= float(seg.get("start", 0)):
            seg["end"] = video_duration
        if float(seg.get("start", 0)) < 0:
            seg["start"] = 0.0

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
            plan = pick_viral_segment(client, config, transcript, video_duration)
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

    # 4/5) Render
    build_short(
        video_path=stitched_input,
        plan=plan,
        words=words,
        logo_path=args.logo,
        output_path=args.output,
        zoom_enabled=not args.no_zoom,
        keep_dimensions=args.keep_dimensions,
        show_hook=not args.no_hook,
        show_captions=not args.no_captions,
        color_enhance=not args.no_enhance,
        end_image_path=end_image_path,
    )

    # Save viral title + description
    try:
        out_dir = Path(args.output).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)
        all_text = (transcript.get("text") or "").strip()
        if not all_text:
            all_text = " ".join((s.get("text") or "").strip() for s in transcript.get("segments", []))
        hook_line = (plan.hook or "Must Watch").strip()
        title = (plan.title or "").strip()
        if not title or title.lower() == "viral short":
            title = hook_line.title()
        if len(title) > 90:
            title = title[:87].rstrip() + "..."
        desc = (plan.reason or "").strip()
        if not desc or desc.lower().startswith("heuristic"):
            desc = f"{hook_line.capitalize()} 🔥\n\nIn this short: " + (all_text[:220].strip() + ("..." if len(all_text) > 220 else "")) + "\n\n#Shorts #Viral #Trending #YouTubeShorts #Reels #FYP"
        meta_path = out_dir / "title_description.txt"
        meta_path.write_text(f"Title: {title}\n\nDescription:\n{desc}\n", encoding="utf-8")
        print(f"Title/description saved to: {meta_path}")
    except Exception as e:
        print(f"Warning: could not write title/description: {e}")

    if stitch_temp and os.path.exists(stitch_temp):
        try:
            os.remove(stitch_temp)
        except OSError:
            pass


if __name__ == "__main__":
    main()
