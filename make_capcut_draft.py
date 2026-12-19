#!/usr/bin/env python3
"""
make_capcut_draft.py
--------------------
Use AI to understand a raw MP4 and generate a CapCut Desktop draft (v9.7.x)
that you can open in CapCut, tweak, and render.

What it does:
  - Transcribes dialogues (local faster-whisper by default)
  - Uses an LLM to pick the viral segment + hook
  - Generates a CapCut draft folder in your CapCut drafts directory
  - Also exports captions.srt + plan.json as a fallback

Usage:
  python make_capcut_draft.py --input raw.mp4 --name "MyShort"

Then open CapCut Desktop -> the draft appears in your projects list.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time
import uuid
from pathlib import Path

from make_short import (
    TARGET_DURATION,
    MAX_DURATION,
    MIN_DURATION,
    SegmentPlan,
    clamp,
    collect_words,
    ensure_client,
    get_ai_config,
    group_words,
    pick_viral_segment,
    pick_viral_segment_heuristic,
    transcribe_video,
)

# CapCut 9.7.x drafts location (Windows)
CAPCUT_DRAFTS_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft"


def uid() -> str:
    return str(uuid.uuid4()).upper()


def us(seconds: float) -> int:
    # CapCut uses microseconds
    return int(round(seconds * 1_000_000))


def find_template_draft() -> Path | None:
    """Pick an existing draft to use as a structural template (same CapCut version)."""
    if not CAPCUT_DRAFTS_DIR.exists():
        return None
    drafts = [p for p in CAPCUT_DRAFTS_DIR.iterdir() if p.is_dir() and (p / "draft_content.json").exists()]
    if not drafts:
        return None
    # Prefer one that has both video and text tracks (like 1116)
    def score(p: Path) -> int:
        try:
            d = json.loads((p / "draft_content.json").read_text(encoding="utf-8"))
            types = [t.get("type") for t in d.get("tracks", [])]
            return (10 if "video" in types else 0) + (5 if "text" in types else 0)
        except Exception:
            return 0
    drafts.sort(key=score, reverse=True)
    return drafts[0]


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, data: dict):
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def make_srt(words, plan_start: float, plan_end: float, out_path: Path):
    groups = group_words(words, per=4)
    lines = []
    idx = 1
    for grp in groups:
        text = " ".join(w.text for w in grp).strip()
        if not text:
            continue
        start = max(0.0, grp[0].start)
        end = min(plan_end - plan_start, grp[-1].end + 0.15)
        if end <= start:
            end = start + 0.4
        lines.append(str(idx))
        lines.append(f"{fmt_srt(start)} --> {fmt_srt(end)}")
        lines.append(text.upper())
        lines.append("")
        idx += 1
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def fmt_srt(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    milli = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def _capcut_font_path(text: str) -> str:
    """Pick a font path CapCut can use; prefer a Unicode/Indic font for Telugu."""
    if any(ord(ch) > 255 for ch in (text or "")):
        for p in [
            "C:/Windows/Fonts/Nirmala.ttc",
            "C:/Windows/Fonts/NirmalaUI.ttf",
            "C:/Windows/Fonts/Gautami.ttf",
        ]:
            if os.path.exists(p):
                return p
    for p in ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/Arial.ttf"]:
        if os.path.exists(p):
            return p
    return "C:/Windows/Fonts/arialbd.ttf"


def build_text_content(text: str, font_size: float = 8.0) -> str:
    """Build CapCut text content JSON string (minimal)."""
    font_path = _capcut_font_path(text)
    style = {
        "fill": {
            "alpha": 1.0,
            "content": {"render_type": "solid", "solid": {"alpha": 1.0, "color": [1.0, 1.0, 1.0]}},
        },
        "font": {
            "id": "",
            "path": font_path,
            "resource_id": "",
        },
        "size": font_size,
        "range": [0, len(text)],
        "useLetterColor": True,
    }
    inner = {"styles": [style], "text": text}
    return json.dumps(inner, ensure_ascii=False)


def make_text_material(text: str, material_id: str, font_size: float = 8.0) -> dict:
    """Minimal CapCut text material."""
    content = build_text_content(text, font_size=font_size)
    font_path = _capcut_font_path(text)
    return {
        "add_type": 0,
        "alignment": 1,
        "background_alpha": 0.0,
        "background_color": "",
        "background_height": 0.14,
        "background_horizontal_offset": 0.0,
        "background_round_radius": 0.0,
        "background_style": 0,
        "background_vertical_offset": 0.0,
        "background_width": 0.14,
        "base_content": "",
        "bold_width": 0.0,
        "border_alpha": 1.0,
        "border_color": "",
        "border_width": 0.05,
        "caption_template_info": {"category_id": "", "category_name": "", "effect_id": "", "is_new": False, "path": "", "request_id": "", "resource_id": "", "resource_name": "", "source_platform": 0},
        "check_flag": 7,
        "combo_info": {"text_templates": []},
        "content": content,
        "fixed_height": -1.0,
        "fixed_width": -1.0,
        "font_category_id": "",
        "font_category_name": "",
        "font_id": "",
        "font_name": "",
        "font_path": font_path,
        "font_resource_id": "",
        "font_size": 8.0,
        "font_source_platform": 0,
        "font_team_id": "",
        "font_title": "none",
        "font_url": "",
        "fonts": [],
        "force_apply_line_max_width": False,
        "global_alpha": 1.0,
        "group_id": "",
        "has_shadow": True,
        "id": material_id,
        "initial_scale": 1.0,
        "inner_padding": -1.0,
        "is_rich_text": False,
        "italic_degree": 0,
        "ktv_color": "",
        "language": "",
        "layer_weight": 1,
        "letter_spacing": 0.0,
        "line_feed": 1,
        "line_max_width": 0.82,
        "line_spacing": 0.02,
        "multi_language_current": "none",
        "name": "",
        "original_size": [],
        "preset_category": "",
        "preset_category_id": "",
        "preset_has_set_alignment": False,
        "preset_id": "",
        "preset_index": 0,
        "preset_name": "",
        "recognize_task_id": "",
        "recognize_type": 0,
        "relevance_segment": [],
        "shadow_alpha": 0.8,
        "shadow_angle": -45.0,
        "shadow_color": "",
        "shadow_distance": 5.0,
        "shadow_point": {"x": 1.0, "y": -1.0},
        "shadow_smoothing": 0.5,
        "shape_clip_x": False,
        "shape_clip_y": False,
        "source_from": "",
        "style_name": "",
        "sub_type": 0,
        "text_alpha": 1.0,
        "text_color": "#FFFFFF",
        "text_curve": None,
        "text_preset_resource_id": "",
        "text_size": 30,
        "text_to_audio_ids": [],
        "tts_auto_update": False,
        "type": "text",
        "typesetting": 0,
        "underline": False,
        "underline_offset": 0.22,
        "underline_width": 0.05,
        "use_effect_default_color": True,
        "words": {"end_time": [], "start_time": [], "text": []},
    }


def make_text_segment(material_id: str, start_s: float, end_s: float, transform_y: float = -0.75) -> dict:
    """Minimal CapCut text segment."""
    return {
        "caption_info": None,
        "cartoon": False,
        "clip": {
            "alpha": 1.0,
            "flip": {"horizontal": False, "vertical": False},
            "rotation": 0.0,
            "scale": {"x": 1.0, "y": 1.0},
            "transform": {"x": 0.0, "y": transform_y},
        },
        "common_keyframes": [],
        "desc": "",
        "digital_human_template_group_id": "",
        "enable_adjust": True,
        "enable_adjust_mask": False,
        "enable_color_correct_adjust": False,
        "enable_color_curves": True,
        "enable_color_match_adjust": False,
        "enable_color_wheels": True,
        "enable_hsl": False,
        "enable_lut": True,
        "enable_smart_color_adjust": False,
        "enable_video_mask": True,
        "extra_material_refs": [],
        "group_id": "",
        "hdr_settings": {"intensity": 1.0, "mode": 1, "nits": 1000},
        "id": uid(),
        "intensifies_audio": False,
        "is_loop": False,
        "is_placeholder": False,
        "is_tone_modify": False,
        "keyframe_refs": [],
        "last_nonzero_volume": 1.0,
        "lyric_keyframes": None,
        "material_id": material_id,
        "raw_segment_id": "",
        "render_index": 14000,
        "render_timerange": {"duration": 0, "start": 0},
        "responsive_layout": {"enable": False, "horizontal_pos_layout": 0, "size_layout": 0, "target_follow": "", "vertical_pos_layout": 0},
        "reverse": False,
        "source_timerange": None,
        "speed": 1.0,
        "state": 0,
        "target_timerange": {"duration": us(end_s - start_s), "start": us(start_s)},
        "template_id": "",
        "template_scene": "default",
        "track_attribute": 0,
        "track_render_index": 0,
        "uniform_scale": {"on": True, "value": 1.0},
        "visible": True,
        "volume": 1.0,
    }

def build_draft(video_path: str, plan, words, draft_name: str, logo_path: str | None = None) -> Path:
    template_dir = find_template_draft()
    if template_dir is None:
        raise SystemExit(
            "Could not find an existing CapCut draft to use as template. "
            f"Expected drafts under: {CAPCUT_DRAFTS_DIR}\n"
            "Open CapCut once, create any empty project, then rerun this script."
        )

    print(f"[4/5] Using template draft: {template_dir.name}")
    content = load_json(template_dir / "draft_content.json")
    meta = load_json(template_dir / "draft_meta_info.json")

    seg_start = plan.start
    seg_end = plan.end
    seg_dur = seg_end - seg_start
    video_path_abs = str(Path(video_path).resolve()).replace("\\", "/")

    # --- Update video material ---
    videos = content.get("materials", {}).get("videos", [])
    if not videos:
        raise SystemExit("Template draft has no video material to clone.")
    vm = copy.deepcopy(videos[0])
    vm["id"] = uid()
    vm["material_name"] = Path(video_path).name
    vm["path"] = video_path_abs
    vm["media_path"] = ""
    vm["duration"] = us(seg_dur)
    vm["local_material_id"] = uid()
    # Keep width/height as-is; CapCut will read actual on open. But better set if we can.
    try:
        from moviepy.editor import VideoFileClip
        probe = VideoFileClip(video_path)
        vm["width"] = int(probe.w)
        vm["height"] = int(probe.h)
        vm["duration"] = us(seg_dur)
        probe.close()
    except Exception:
        pass
    content["materials"]["videos"] = [vm]

    # Trim speeds/sound_channel_mappings/canvases to one entry (matching one video)
    for key in ["speeds", "sound_channel_mappings", "canvases"]:
        arr = content.get("materials", {}).get(key, [])
        if arr:
            one = copy.deepcopy(arr[0])
            # point to video material where needed
            if "id" in one:
                one["id"] = uid()
            content["materials"][key] = [one]
        else:
            content["materials"][key] = []
    # Fix speed reference id used by segment
    speed_id = content["materials"]["speeds"][0]["id"] if content["materials"].get("speeds") else None
    scm_id = content["materials"]["sound_channel_mappings"][0]["id"] if content["materials"].get("sound_channel_mappings") else None
    canvas_id = content["materials"]["canvases"][0]["id"] if content["materials"].get("canvases") else None

    # --- Build video track ---
    video_tracks = [t for t in content.get("tracks", []) if t.get("type") == "video"]
    if not video_tracks:
        raise SystemExit("Template draft has no video track.")
    vtrack = copy.deepcopy(video_tracks[0])
    vseg = copy.deepcopy(vtrack["segments"][0])
    vseg["id"] = uid()
    vseg["material_id"] = vm["id"]
    vseg["source_timerange"] = {"start": us(seg_start), "duration": us(seg_dur)}
    vseg["target_timerange"] = {"start": 0, "duration": us(seg_dur)}
    vseg["render_timerange"] = {"start": 0, "duration": 0}
    vseg["speed"] = 1.0
    vseg["volume"] = 1.0
    # update extra_material_refs to point to our new speed/scm/canvas if present
    refs = []
    if speed_id:
        refs.append(speed_id)
        # also update speeds entry to reference nothing special; keep structure
        content["materials"]["speeds"][0]["curve_speed"] = None
        content["materials"]["speeds"][0]["mode"] = 0
        content["materials"]["speeds"][0]["speed"] = 1.0
        content["materials"]["speeds"][0]["type"] = "speed"
    if scm_id:
        refs.append(scm_id)
        content["materials"]["sound_channel_mappings"][0]["type"] = "none"
    if canvas_id:
        refs.append(canvas_id)
    vseg["extra_material_refs"] = refs
    vtrack["segments"] = [vseg]

    # --- Build text tracks (hook + captions) ---
    text_materials = []
    caption_segments = []

    # Hook text (first 2.5s, near top)
    hook_mat_id = uid()
    text_materials.append(make_text_material(plan.hook.upper(), hook_mat_id, font_size=10.0))
    hook_seg = make_text_segment(hook_mat_id, 0.0, min(2.5, seg_dur), transform_y=0.6)
    caption_segments.append(hook_seg)

    # Caption segments
    groups = group_words(words, per=4)
    for grp in groups:
        text = " ".join(w.text for w in grp).strip().upper()
        if not text:
            continue
        start = max(0.0, grp[0].start)
        end = min(seg_dur, grp[-1].end + 0.15)
        if end <= start:
            end = min(seg_dur, start + 0.4)
        mat_id = uid()
        text_materials.append(make_text_material(text, mat_id, font_size=8.0))
        seg = make_text_segment(mat_id, start, end, transform_y=-0.72)
        caption_segments.append(seg)

    content["materials"]["texts"] = text_materials

    # Rebuild tracks: keep video track, replace/add one text track
    text_tracks = [t for t in content.get("tracks", []) if t.get("type") == "text"]
    if text_tracks:
        ttrack = copy.deepcopy(text_tracks[0])
        ttrack["segments"] = caption_segments
    else:
        # clone video track shape minimally
        ttrack = copy.deepcopy(vtrack)
        ttrack["type"] = "text"
        ttrack["id"] = uid()
        ttrack["segments"] = caption_segments
    # Remove other old text tracks, keep non-video/non-text tracks as-is
    other_tracks = [t for t in content.get("tracks", []) if t.get("type") not in ("video", "text")]
    content["tracks"] = [vtrack] + [ttrack] + other_tracks

    # --- Optional logo overlay (image as a video track) ---
    if logo_path and os.path.exists(logo_path):
        try:
            logo_abs = str(Path(logo_path).resolve()).replace("\\", "/")
            logo_mat = copy.deepcopy(vm)
            logo_mat["id"] = uid()
            logo_mat["material_name"] = Path(logo_path).name
            logo_mat["path"] = logo_abs
            logo_mat["media_path"] = ""
            logo_mat["type"] = "photo"
            logo_mat["duration"] = us(seg_dur)
            logo_mat["width"] = 400
            logo_mat["height"] = 400
            logo_mat["local_material_id"] = uid()
            content["materials"]["videos"].append(logo_mat)

            # speed/scm/canvas refs for logo
            logo_speed_id = uid()
            logo_scm_id = uid()
            logo_canvas_id = uid()
            if content["materials"].get("speeds"):
                sp = copy.deepcopy(content["materials"]["speeds"][0])
                sp["id"] = logo_speed_id
                sp["speed"] = 1.0
                sp["type"] = "speed"
                content["materials"]["speeds"].append(sp)
            if content["materials"].get("sound_channel_mappings"):
                scm = copy.deepcopy(content["materials"]["sound_channel_mappings"][0])
                scm["id"] = logo_scm_id
                scm["type"] = "none"
                content["materials"]["sound_channel_mappings"].append(scm)
            if content["materials"].get("canvases"):
                cv = copy.deepcopy(content["materials"]["canvases"][0])
                cv["id"] = logo_canvas_id
                content["materials"]["canvases"].append(cv)

            logo_seg = copy.deepcopy(vseg)
            logo_seg["id"] = uid()
            logo_seg["material_id"] = logo_mat["id"]
            logo_seg["source_timerange"] = {"start": 0, "duration": us(seg_dur)}
            logo_seg["target_timerange"] = {"start": 0, "duration": us(seg_dur)}
            logo_seg["render_timerange"] = {"start": 0, "duration": 0}
            logo_seg["visible"] = True
            logo_seg["volume"] = 0.0
            # Position top-right and scale down
            logo_seg["clip"] = {
                "alpha": 0.9,
                "flip": {"horizontal": False, "vertical": False},
                "rotation": 0.0,
                "scale": {"x": 0.18, "y": 0.18},
                "transform": {"x": 0.72, "y": 0.82},
            }
            logo_seg["uniform_scale"] = {"on": True, "value": 1.0}
            refs = []
            if content["materials"].get("speeds"):
                refs.append(logo_speed_id)
            if content["materials"].get("sound_channel_mappings"):
                refs.append(logo_scm_id)
            if content["materials"].get("canvases"):
                refs.append(logo_canvas_id)
            logo_seg["extra_material_refs"] = refs

            logo_track = copy.deepcopy(vtrack)
            logo_track["id"] = uid()
            logo_track["type"] = "video"
            logo_track["segments"] = [logo_seg]
            content["tracks"].append(logo_track)
            print("      Logo overlay added to draft.")
        except Exception as e:
            print(f"      Warning: could not add logo overlay: {e}")

    # --- Update top-level content fields ---
    content["duration"] = us(seg_dur)
    content["name"] = ""
    content["id"] = uid()

    # --- Prepare draft folder ---
    safe_name = "".join(c for c in draft_name if c.isalnum() or c in (" ", "-", "_")).strip() or "AI_Short"
    draft_dir = CAPCUT_DRAFTS_DIR / safe_name
    n = 1
    base = safe_name
    while draft_dir.exists():
        n += 1
        safe_name = f"{base}_{n}"
        draft_dir = CAPCUT_DRAFTS_DIR / safe_name

    # Copy template folder structure, then overwrite key files
    shutil.copytree(template_dir, draft_dir)

    # Write updated content/meta
    draft_id = uid()
    meta["draft_id"] = draft_id
    meta["draft_name"] = safe_name
    meta["draft_fold_path"] = str(draft_dir).replace("\\", "/")
    meta["draft_root_path"] = str(CAPCUT_DRAFTS_DIR).replace("\\", "/")
    meta["tm_draft_create"] = int(time.time() * 1_000_000)
    meta["tm_draft_modified"] = int(time.time() * 1_000_000)
    meta["tm_duration"] = us(seg_dur)
    meta["draft_timeline_materials_size_"] = 0
    # Update materials list in meta to point to our video
    try:
        for mgroup in meta.get("draft_materials", []):
            if mgroup.get("type") == 0:
                mgroup["value"] = [{
                    "ai_group_type": "",
                    "create_time": int(time.time()),
                    "duration": us(seg_dur),
                    "extra_info": Path(video_path).name,
                    "file_Path": video_path_abs,
                    "height": vm.get("height", 0),
                    "id": vm.get("local_material_id", uid()),
                    "import_time": int(time.time()),
                    "import_time_ms": int(time.time() * 1_000_000),
                    "item_source": 1,
                    "md5": "",
                    "metetype": "video",
                    "roughcut_time_range": {"duration": us(seg_dur), "start": 0},
                    "sub_time_range": {"duration": -1, "start": -1},
                    "type": 0,
                    "width": vm.get("width", 0),
                }]
                break
    except Exception:
        pass

    save_json(draft_dir / "draft_content.json", content)
    save_json(draft_dir / "draft_meta_info.json", meta)
    # Remove stale bak to avoid confusion
    for bak in ["draft_content.json.bak", "template-2.tmp"]:
        p = draft_dir / bak
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass

    return draft_dir


def parse_args():
    p = argparse.ArgumentParser(description="Generate a CapCut Desktop (9.7.x) draft from a raw video using AI analysis.")
    p.add_argument("--input", "-i", required=True, help="Path to raw input MP4 video")
    p.add_argument("--name", "-n", default="AI_Viral_Short", help="Name for the CapCut draft project")
    p.add_argument("--logo", "-l", default=None, help="Path to logo image (PNG recommended, optional)")
    p.add_argument("--duration", "-d", type=int, default=TARGET_DURATION, help="Target short duration in seconds (default: 45)")
    p.add_argument("--no-llm", action="store_true", help="Skip LLM; use heuristic segment selection (no API)")
    p.add_argument("--out-dir", default="output", help="Folder to write captions.srt and plan.json fallback files")
    return p.parse_args()


def main():
    args = parse_args()
    input_path = args.input
    if not os.path.exists(input_path):
        raise SystemExit(f"Input video not found: {input_path}")

    target_duration = int(clamp(args.duration, MIN_DURATION, MAX_DURATION))

    config = get_ai_config()
    client = ensure_client(config)
    print(f"Using LLM API: {config['base_url']}")
    print(f"  Provider: {config['provider']}")
    print(f"  LLM: {config['llm_model']}")
    print(f"  ASR: {config['asr_mode']} ({config['asr_model']})")

    from moviepy.editor import VideoFileClip
    probe = VideoFileClip(input_path)
    video_duration = probe.duration
    probe.close()
    print(f"Input: {input_path} ({video_duration:.1f}s)")

    # 1) Transcribe
    transcript = transcribe_video(client, config, input_path)
    for seg in transcript.get("segments", []):
        if float(seg.get("end", 0)) <= float(seg.get("start", 0)):
            seg["end"] = video_duration

    # 2) Pick segment
    if args.no_llm:
        plan = pick_viral_segment_heuristic(transcript, video_duration, target_duration=target_duration)
        print(f"[2/5] Heuristic segment (no LLM): {plan.start:.2f}s -> {plan.end:.2f}s")
        print(f"      Hook: {plan.hook}")
    else:
        plan = pick_viral_segment(client, config, transcript, video_duration)

    words = collect_words(transcript, plan.start, plan.end)

    # 3) Export fallback files
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    srt_path = out_dir / "captions.srt"
    make_srt(words, plan.start, plan.end, srt_path)
    plan_path = out_dir / "plan.json"
    plan_path.write_text(json.dumps({
        "start": plan.start, "end": plan.end, "hook": plan.hook,
        "title": plan.title, "reason": plan.reason,
        "input": os.path.abspath(input_path),
    }, indent=2), encoding="utf-8")
    print(f"[3/5] Wrote fallback files: {srt_path} , {plan_path}")

    # 4) Build CapCut draft
    logo_path = args.logo
    if not logo_path:
        # auto-detect logo in input folder
        for cand in ["input/logo.png", "input/logo.jpg", "logo.png", "logo.jpg"]:
            if os.path.exists(cand):
                logo_path = cand
                print(f"[4/5] Auto-detected logo: {logo_path}")
                break
    draft_dir = build_draft(input_path, plan, words, args.name, logo_path=logo_path)

    print("[5/5] Done.")
    print(f"\nCapCut draft created: {draft_dir}")
    print("Open CapCut Desktop -> your draft should appear in the project list.")
    print(f"Hook: {plan.hook}")
    print(f"Title: {plan.title}")
    print(f"Segment: {plan.start:.2f}s - {plan.end:.2f}s")
    print("\nFallback (if draft doesn't open perfectly): import the video into CapCut,")
    print(f"then import captions from: {srt_path.resolve()}")


if __name__ == "__main__":
    main()
