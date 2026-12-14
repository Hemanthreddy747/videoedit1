"""Stage 6 - render.

Pipeline:
  segment clips (vertical, normalised, frame-accurate)
    -> concat
    -> burn captions + mix voice/music/original audio
    -> two-pass loudness normalisation
    -> cover, SRT, metadata
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from . import ffmpeg, qa, voice
from .plan import Plan

LOOKS = {
    "none": "",
    "clean": "eq=contrast=1.02:saturation=1.02",
    "punch": "eq=contrast=1.06:saturation=1.12:gamma=0.98,unsharp=5:5:0.6:5:5:0",
    "warm": "eq=contrast=1.04:saturation=1.10,colorbalance=rs=0.04:gs=0.0:bs=-0.04",
}


def _ff(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def video_chain(plan: Plan, seg: dict, has_audio: bool) -> str:
    s = plan.settings
    w, h = int(s["width"]), int(s["height"])
    fps = s["fps"]
    zoom = max(1.0, float(seg.get("zoom") or s.get("zoom") or 1.0))
    fx = min(1.0, max(0.0, float(seg.get("focus_x", s["focus_x"]))))
    fy = min(1.0, max(0.0, float(seg.get("focus_y", s["focus_y"]))))

    if s.get("fit") == "blur":
        base = (
            f"split=2[bg][fg];"
            f"[bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
            f"gblur=sigma=32,eq=brightness=-0.10:saturation=0.85[bgz];"
            f"[fg]scale={w}:{h}:force_original_aspect_ratio=decrease[fgz];"
            f"[bgz][fgz]overlay=(W-w)/2:(H-h)/2"
        )
        chain = base
    else:
        chain = (
            f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop=iw/{zoom:.4f}:ih/{zoom:.4f}:(iw-iw/{zoom:.4f})*{fx:.4f}:(ih-ih/{zoom:.4f})*{fy:.4f},"
            f"scale={w}:{h}:flags=lanczos"
        )

    look = LOOKS.get(str(s.get("look", "punch")), "")
    tail = f"setsar=1,fps={fps},{look + ',' if look else ''}format=yuv420p"
    return f"{chain},{tail}"


def render_segment(plan: Plan, seg: dict, out: Path) -> Path:
    s = plan.settings
    src = plan.source_info(seg["source"])
    duration = float(seg["end"]) - float(seg["start"])
    has_audio = bool(src.get("has_audio"))
    vf = video_chain(plan, seg, has_audio)

    args = ["-ss", f"{float(seg['start']):.3f}", "-t", f"{duration:.3f}", "-i", seg["source"]]
    if not has_audio:
        args += ["-f", "lavfi", "-t", f"{duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]

    audio_src = "[0:a]" if has_audio else "[1:a]"
    graph = (
        f"[0:v]{vf}[v];"
        f"{audio_src}aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"apad,atrim=0:{duration:.3f},asetpts=N/SR/TB[a]"
    )
    args += [
        "-filter_complex",
        graph,
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-preset",
        str(s["preset"]),
        "-crf",
        str(s["crf"]),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(s["fps"]),
        "-g",
        str(int(s["fps"]) * 2),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-t",
        f"{duration:.3f}",
        "-movflags",
        "+faststart",
        str(out),
    ]
    ffmpeg.ffmpeg(*args)
    return out


def _concat(plan: Plan, clips: list[Path], out: Path) -> Path:
    listing = plan.build / "concat.txt"
    lines = []
    for clip in clips:
        rel = clip.relative_to(plan.build).as_posix()
        lines.append(f"file '{rel}'")
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        ffmpeg.concat(listing, out, cwd=plan.build, copy=True)
    except ffmpeg.FFmpegError:
        print("  ! stream copy concat failed, re-encoding concat")
        ffmpeg.concat(listing, out, cwd=plan.build, copy=False)
    return out


def _mix_graph(plan: Plan, total: float, has_voice: bool, has_music: bool) -> str:
    s = plan.settings
    parts = []
    if has_voice:
        parts.append(f"[0:a]volume={float(s['orig_under_voice_db']):.1f}dB[orig]")
    else:
        parts.append("[0:a]anull[orig]")

    labels = ["[orig]"]
    if has_music:
        duck = float(s.get("music_duck", 6.0))
        parts.append(
            f"[2:a]aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={float(s['music_db']):.1f}dB,atrim=0:{total:.3f},"
            f"afade=t=out:st={max(0.0, total - float(s['music_fade'])):.3f}:d={float(s['music_fade']):.3f}[bed]"
        )
        if has_voice:
            parts.append(
                f"[bed][vkey]sidechaincompress=threshold=0.04:ratio=8:attack=15:release=280:makeup=1[bedduck]"
            )
        else:
            parts.append("[bed]anull[bedduck]")
        labels.append("[bedduck]")
    if has_voice:
        vchain = "aformat=sample_fmts=fltp:channel_layouts=stereo,acompressor=threshold=0.25:ratio=2:attack=10:release=180:makeup=1"
        if has_music:
            parts.append(f"[1:a]{vchain},asplit=2[voice][vkey]")
        else:
            parts.append(f"[1:a]{vchain}[voice]")
        labels.append("[voice]")

    mix = "".join(labels)
    parts.append(f"{mix}amix=inputs={len(labels)}:normalize=0:duration=first:dropout_transition=0[aout]")
    return ";".join(parts)


def _final_pass(plan: Plan, timeline: Path, out: Path, voice_track: Path | None, music: str | None) -> Path:
    s = plan.settings
    total = plan.total_duration()
    has_voice = voice_track is not None and Path(voice_track).exists()
    has_music = bool(music) and Path(str(music)).exists()

    args: list[str] = ["-i", str(timeline)]
    if has_voice:
        args += ["-i", str(voice_track)]
    if has_music:
        args += ["-stream_loop", "-1", "-i", str(music)]

    graph = _mix_graph(plan, total, has_voice, has_music)
    captions = plan.build / "captions.ass"
    if plan.setting("captions") and captions.exists() and plan.data.get("captions", {}).get("cues"):
        graph = f"[0:v]ass=filename=captions.ass[v];" + graph
        vmap = "[v]"
    else:
        vmap = "0:v"

    args += [
        "-filter_complex",
        graph,
        "-map",
        vmap,
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        str(s["preset"]),
        "-crf",
        str(s["crf"]),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-t",
        f"{total:.3f}",
        "-movflags",
        "+faststart",
        str(out),
    ]
    ffmpeg.ffmpeg(*args, cwd=plan.build)
    return out


def _normalise(plan: Plan, src: Path, out: Path) -> tuple[Path, dict]:
    """Hit the loudness target deterministically.

    loudnorm's dynamic mode undershoots on sparse narration, so we measure once,
    apply a fixed gain (limited to protect the true peak), then trim the residual
    with a second audio-only pass. Video is always stream-copied here.
    """
    s = plan.settings
    target = float(s["target_lufs"])
    peak = float(s["true_peak"])
    limiter = 10 ** ((peak - 0.35) / 20.0)  # headroom for AAC overshoot

    before = ffmpeg.measure_loudness(src, target, peak)
    gain = max(-20.0, min(18.0, target - before.get("input_i", target)))
    _apply_gain(src, out, gain, limiter if gain > 0 else None)

    after = ffmpeg.measure_loudness(out, target, peak)
    for _ in range(2):
        error = target - after.get("input_i", target)
        if abs(error) <= 0.5:
            break
        tmp = out.with_suffix(".trim.mp4")
        _apply_gain(out, tmp, max(-9.0, min(6.0, error)), limiter if error > 0 else None)
        tmp.replace(out)
        after = ffmpeg.measure_loudness(out, target, peak)
    return out, {"before": before, "after": after}


def _apply_gain(src: Path, dst: Path, gain_db: float, limiter: float | None) -> None:
    chain = [f"volume={gain_db:.2f}dB"]
    if limiter:
        chain.append(f"alimiter=limit={limiter:.4f}:attack=5:release=50:level=false")
    ffmpeg.ffmpeg(
        "-i",
        str(src),
        "-c:v",
        "copy",
        "-af",
        ",".join(chain),
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(dst),
    )


def render_cover(plan: Plan, video: Path, out: Path) -> Path:
    s = plan.settings
    w, h = int(s["width"]), int(s["height"])
    hook = ffmpeg.wrap_text((plan.story.get("hook") or plan.story.get("title") or plan.name).upper(), 17)
    at = min(0.6, max(0.0, plan.total_duration() / 3.0))
    font = ffmpeg.drawtext_font()
    base = (
        f"drawtext=text='{ffmpeg.escape_drawtext(hook)}':"
        f"fontsize={int(w * 0.085)}:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=28:"
        f"x=(w-text_w)/2:y=h*0.12:line_spacing=14"
    )
    draw = f"drawtext={font}:" + base[len("drawtext="):] if font else base
    ffmpeg.ffmpeg(
        "-ss",
        f"{at:.2f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-update",
        "1",
        "-vf",
        f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},{draw}",
        "-q:v",
        "2",
        str(out),
    )
    return out


def write_metadata(plan: Plan, out_dir: Path) -> None:
    story = plan.story
    meta = {
        "title": story.get("title") or plan.name,
        "hook": story.get("hook", ""),
        "description": story.get("description", ""),
        "tags": story.get("tags", []),
        "hashtags": story.get("hashtags", []),
        "alternate_hooks": story.get("alternates", []),
        "duration_seconds": plan.total_duration(),
        "width": plan.setting("width"),
        "height": plan.setting("height"),
        "fps": plan.setting("fps"),
        "loudness_target": plan.setting("target_lufs"),
        "voice_backend": (plan.data.get("voice") or {}).get("backend", ""),
        "segments": len(plan.timeline),
        "captions": plan.data.get("captions", {}),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "description.txt").write_text(meta["description"] + "\n", encoding="utf-8")


def run(plan: Plan, preview: bool = False, keep_temp: bool = True) -> Plan:
    s = plan.settings
    if preview:
        s["preset"] = "ultrafast"
        s["crf"] = 30
    if not plan.timeline:
        raise RuntimeError("timeline is empty; run the `cut` stage first")

    clips_dir = plan.dir("clips")
    out_dir = plan.dir("out")
    total = plan.total_duration()
    print(f"  timeline: {len(plan.timeline)} segments / {total:.2f}s -> {s['width']}x{s['height']}@{s['fps']}")

    clips = []
    for idx, seg in enumerate(plan.timeline, 1):
        clip = clips_dir / f"seg_{idx:03d}.mp4"
        print(f"  [{idx}/{len(plan.timeline)}] {seg['id']}  {seg['start']:.2f}-{seg['end']:.2f}s", end="\r")
        render_segment(plan, seg, clip)
        clips.append(clip)
    print(" " * 60, end="\r")

    timeline = _concat(plan, clips, plan.build / "timeline.mp4")
    print(f"  stitched: {timeline.name}")

    track = voice.build_track(plan) if plan.data.get("mode") != "original" else None
    if track:
        print(f"  voice bed: {track.name}")

    mixed = plan.build / "pass1.mp4"
    _final_pass(plan, timeline, mixed, track, s.get("music") or None)
    print("  captions + mix done")

    slug = plan.data.get("slug") or plan.name
    final = out_dir / f"{slug}.mp4"
    _, loud = _normalise(plan, mixed, final)
    print(f"  loudness: {loud['after'].get('input_i', float('nan')):.1f} LUFS")

    produced = {"video": str(final), "loudness": loud}
    if plan.setting("captions") and (plan.build / "captions.srt").exists():
        shutil.copyfile(plan.build / "captions.srt", out_dir / f"{slug}.srt")
        produced["srt"] = str(out_dir / f"{slug}.srt")
    if plan.setting("cover"):
        cover = render_cover(plan, final, out_dir / f"{slug}-cover.jpg")
        produced["cover"] = str(cover)
    write_metadata(plan, out_dir)

    if not keep_temp:
        for path in [mixed, plan.build / "timeline.mp4"]:
            Path(path).unlink(missing_ok=True)

    plan.data["outputs"] = produced
    plan.log_stage("render", f"{final.name}, {total:.2f}s")
    plan.mark_stage("render")
    plan.save()

    print("  QA:")
    report = qa.run(plan, quiet=False)
    plan.data["qa"] = report
    plan.save()
    return plan
