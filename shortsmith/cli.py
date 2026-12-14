"""Command line interface.

    shortsmith init     --raw raw --name my-short
    shortsmith analyze  --transcript
    shortsmith cut      --target 40
    shortsmith script   --topic "..." --lines-file lines.txt
    shortsmith voice
    shortsmith captions
    shortsmith render
    shortsmith qa
    shortsmith run      --raw raw --topic "..." --lines-file lines.txt
    shortsmith demo
    shortsmith status
    shortsmith doctor
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from . import analyze, captions, cut, demo, ffmpeg, integrations, qa, render, script, voice
from .integrations import shortsgen
from .plan import DEFAULTS, Plan, describe, slugify

BANNER = r"""
 shortsmith - raw footage in, finished Short out
 cut dead air -> stitch -> hook -> voice -> captions -> render -> QA
""".strip("\n")


def _coerce(value: str):
    low = value.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            pass
    if value.startswith(("[", "{")):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    return value


def _apply_overrides(plan: Plan, pairs: list[str] | None) -> None:
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        plan.settings[key.strip()] = _coerce(value)


def _find_plan(explicit: str | None) -> Plan:
    if explicit:
        return Plan.load(explicit)
    candidates = sorted(Path("build").glob("*/plan.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        return Plan.load(candidates[0])
    raise SystemExit("no plan found. Run `shortsmith init --raw <folder> --name <name>` first.")


def _step(index: int, total: int, title: str) -> None:
    print(f"\n[{index}/{total}] {title}")


def _init(args) -> int:
    raw = Path(args.raw).resolve()
    if not raw.exists():
        raise SystemExit(f"raw folder does not exist: {raw}")
    build_root = Path(args.build).resolve()
    name = args.name or slugify(raw.name)
    build = build_root / name
    plan_path = build / "plan.json"
    if plan_path.exists() and not args.force:
        print(f"plan already exists: {plan_path} (use --force to reset)")
        return 0
    if plan_path.exists():
        shutil.rmtree(build, ignore_errors=True)

    plan = Plan.create(name, raw, build)
    _apply_overrides(plan, args.setting)
    _apply_overrides(plan, args.setting)
    if args.target:
        plan.settings["max_duration"] = float(args.target)
    plan.save()
    print(f"created {plan_path}")
    print(f"  raw    : {raw}")
    print(f"  build  : {build}")
    print(f"  target : {plan.setting('max_duration')}s")
    return 0


def _analyze(args) -> int:
    plan = _find_plan(args.project)
    _apply_overrides(plan, args.setting)
    print(f"analyzing {plan.data['raw_dir']}")
    analyze.run(plan, with_transcript=args.transcript, force=args.force)
    print(f"  {len(plan.sources)} source(s) measured")
    return 0


def _cut(args) -> int:
    plan = _find_plan(args.project)
    _apply_overrides(plan, args.setting)
    if getattr(args, "engine", None):
        plan.settings["cut_engine"] = args.engine
    cut.run(plan, target=args.target)
    print(f"  {len(plan.timeline)} segments, {plan.total_duration():.2f}s -> {plan.build / 'cut-report.md'}")
    print(f"  engine(s): {plan.data.get('cut_engines')}")
    return 0


def _script(args) -> int:
    plan = _find_plan(args.project)
    _apply_overrides(plan, args.setting)
    lines = args.line or None
    script.run(
        plan,
        topic=args.topic,
        lines=lines,
        lines_file=args.lines_file,
        hook=args.hook,
        cta=args.cta,
        mode=args.mode,
    )
    story = plan.story
    print(f"  hook : {story.get('hook')}")
    for idx, line in enumerate(story.get("lines") or [], 1):
        print(f"  {idx:>2}. {line}")
    print(f"  -> {plan.build / 'script.md'}")
    return 0


def _voice(args) -> int:
    plan = _find_plan(args.project)
    _apply_overrides(plan, args.setting)
    voice.run(plan, backend=args.backend, force=args.force)
    info = plan.data.get("voice") or {}
    print(f"  backend {info.get('backend')} / {info.get('voice', '')}  "
          f"{info.get('total', 0):.1f}s voice ({info.get('coverage', 0) * 100:.0f}% coverage)")
    return 0


def _captions(args) -> int:
    plan = _find_plan(args.project)
    _apply_overrides(plan, args.setting)
    captions.run(plan)
    info = plan.data.get("captions") or {}
    print(f"  {info.get('cues')} cues, {info.get('words')} words -> captions.ass / captions.srt")
    return 0


def _render(args) -> int:
    plan = _find_plan(args.project)
    _apply_overrides(plan, args.setting)
    render.run(plan, preview=args.preview, keep_temp=not args.clean_temp)
    out = (plan.data.get("outputs") or {}).get("video")
    print(f"\n  output: {out}")
    if (plan.data.get("qa") or {}).get("passed") is False:
        print("  QA found blocking issues - see out/QA.md")
        return 2
    return 0


def _qa(args) -> int:
    plan = _find_plan(args.project)
    report = qa.run(plan, quiet=False)
    print(f"  -> {plan.out_dir / 'QA.md'}")
    return 0 if report["passed"] else 2


def _run(args) -> int:
    started = time.time()
    raw = Path(args.raw).resolve()
    build = Path(args.build) / (args.name or slugify(raw.name))
    plan_path = build / "plan.json"

    if not plan_path.exists() or args.force:
        code = _init(
            argparse.Namespace(
                raw=str(raw),
                build=str(args.build),
                name=args.name,
                target=args.target,
                setting=args.setting,
                force=True,
            )
        )
        if code:
            return code
    plan = Plan.load(plan_path)
    _apply_overrides(plan, args.setting)

    total = 7
    mode = "original" if args.original else "narrated"
    if getattr(args, "engine", None):
        plan.settings["cut_engine"] = args.engine

    _step(1, total, "analyze footage")
    analyze.run(plan, with_transcript=args.transcript or args.original, force=False, quiet=False)

    _step(2, total, "cut dead air + stitch plan")
    cut.run(plan, target=args.target)
    print(f"  {len(plan.timeline)} segments / {plan.total_duration():.2f}s")

    _step(3, total, "hook + narration")
    script.run(
        plan,
        topic=args.topic,
        lines_file=args.lines_file,
        hook=args.hook,
        cta=args.cta,
        mode=mode,
    )
    print(f"  hook: {plan.story.get('hook')}")

    if mode == "narrated":
        _step(4, total, f"voice fill ({voice.ensure_backend_hint()})")
        voice.run(plan, backend=args.backend, force=False)
        _step(5, total, "captions")
        captions.run(plan)
    else:
        _step(4, total, "voice fill (using original audio)")
        voice.run(plan)
        _step(5, total, "captions from source transcript")
        captions.run(plan)

    _step(6, total, "render")
    render.run(plan, preview=args.preview, keep_temp=not args.clean_temp)

    _step(7, total, "QA")
    report = qa.run(plan, quiet=False)

    out = (plan.data.get("outputs") or {}).get("video")
    print("\n" + "=" * 66)
    print(f"  {plan.story.get('title')}")
    print(f"  video   : {out}")
    print(f"  duration: {plan.total_duration():.2f}s")
    print(f"  QA      : {'PASS' if report['passed'] else 'FAIL'}")
    print(f"  elapsed : {time.time() - started:.1f}s")
    print("=" * 66)
    return 0 if report["passed"] else 2


def _status(args) -> int:
    plan = _find_plan(args.project)
    print(BANNER + "\n")
    print(describe(plan))
    print("\nstages:")
    stages = plan.data.get("stages") or {}
    for stage in ["analyze", "cut", "script", "voice", "captions", "render", "qa"]:
        print(f"  {'x' if stage in stages else '-'} {stage:<9} {stages.get(stage, '')}")
    outputs = plan.data.get("outputs") or {}
    if outputs:
        print("\noutputs:")
        for key, value in outputs.items():
            if isinstance(value, str):
                print(f"  {key:<8} {value}")
    qa_data = plan.data.get("qa") or {}
    if qa_data:
        print(f"\nqa: {'PASS' if qa_data.get('passed') else 'FAIL'}")
    return 0


def _doctor(args) -> int:
    print(BANNER + "\n")
    tools = ffmpeg.check_tools()
    for name, ok in tools.items():
        print(f"  [{'ok' if ok else '--'}] ffmpeg:{name}")
    if not tools["ffmpeg"]:
        print("\n  install ffmpeg:  winget install Gyan.FFmpeg   (or brew install ffmpeg)")

    print("\n  upstream integrations:")
    for key, item in integrations.status().items():
        mark = "ok" if item["available"] else "--"
        detail = item["detail"] or item["version"]
        print(f"  [{mark}] {key:<16} {detail}")
        if not item["available"]:
            print(f"         {item['install']}")

    print(f"\n  TTS backend : {voice.ensure_backend_hint()}")
    print(f"  python      : {sys.version.split()[0]}")
    ready = tools["ffmpeg"] and tools["ffprobe"]
    print("\n  minimum viable: ffmpeg + one TTS backend. Everything else is an upgrade.")
    return 0 if ready else 1


def _deps(args) -> int:
    print(BANNER + "\n")
    if args.install:
        names = args.names or ["auto-editor", "edge-tts"]
        return integrations.install(names)
    print("optional upstream tools (all free, all optional):\n")
    table = integrations.status()
    for key, item in table.items():
        mark = "ok" if item["available"] else "--"
        print(f"  [{mark}] {key}")
        print(f"       {item['purpose']}")
        print(f"       {item['repo']}  ({item['license']})")
        print(f"       install: {item['install']}\n")
    print("install the quick set:  shortsmith deps --install")
    print("install specific:       shortsmith deps --install --names faster-whisper scenedetect")
    return 0


def _clip(args) -> int:
    video = Path(args.video).resolve()
    if not video.exists():
        raise SystemExit(f"video not found: {video}")
    name = args.name or slugify(video.stem)
    build = Path(args.build).resolve() / name
    plan_path = build / "plan.json"
    if plan_path.exists() and not args.force:
        plan = Plan.load(plan_path)
    else:
        if plan_path.exists():
            shutil.rmtree(build, ignore_errors=True)
        plan = Plan.create(name, video.parent, build)
    _apply_overrides(plan, args.setting)
    plan.settings["max_duration"] = float(args.max_clip_seconds)
    plan.data["mode"] = "original"

    work = plan.dir("clip")
    if args.json:
        payload = json.loads(Path(args.json).read_text(encoding="utf-8"))
        print(f"importing highlights from {args.json}")
    else:
        repo = shortsgen.repo_path(args.repo)
        if not repo:
            raise SystemExit(
                "AI-Youtube-Shorts-Generator not found.\n"
                "  git clone https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator.git\n"
                "  set SHORTS_GEN_DIR to that folder (or pass --repo)\n"
                "  or skip the repo entirely: shortsmith clip --video x.mp4 --json highlights.json"
            )
        payload = shortsgen.run(
            repo,
            video,
            work / "highlights.json",
            num_clips=args.num_clips,
            mode=args.mode,
            language=args.language,
        )

    data = shortsgen.normalise(payload)
    clips = data["clips"][: args.num_clips]
    if not clips:
        raise SystemExit("no usable highlights in the JSON (expected start/end per clip)")

    entry = analyze.add_source(plan, video)
    if data["segments"]:
        words = shortsgen.words_from_segments(data["segments"])
        entry["transcript"] = {
            "text": " ".join(s["text"] for s in data["segments"]),
            "words": words,
            "segments": data["segments"],
            "engine": "shorts-generator",
        }
        plan.save()

    timeline = []
    for idx, clip in enumerate(clips):
        duration = min(clip["end"] - clip["start"], float(args.max_clip_seconds))
        timeline.append(
            {
                "id": f"s{idx + 1:02d}",
                "source": str(video),
                "start": round(clip["start"], 3),
                "end": round(clip["start"] + duration, 3),
                "role": "hook" if idx == 0 else ("payoff" if idx == len(clips) - 1 else "body"),
                "line": clip["title"] or clip["hook"],
                "group": f"g{idx + 1:02d}",
                "zoom": 1.0,
                "focus_x": float(plan.setting("focus_x")),
                "focus_y": float(plan.setting("focus_y")),
                "highlight_score": clip["score"],
                "highlight_reason": clip["reason"],
            }
        )
    plan.data["timeline"] = timeline
    plan.data["clip_source"] = str(args.json or work / "highlights.json")
    plan.data["highlight_clips"] = clips

    story = plan.story
    story["topic"] = args.topic or video.stem.replace("_", " ")
    story["hook"] = clips[0]["hook"] or clips[0]["title"] or story.get("hook") or ""
    story["lines"] = [c["hook"] or c["title"] for c in clips if (c["hook"] or c["title"])]
    story["alternates"] = [c["title"] for c in clips if c["title"]]
    script.build_metadata(plan)
    cut.write_report(plan)
    plan.save()

    print(f"  {len(timeline)} highlight clip(s), {plan.total_duration():.1f}s: {plan.story.get('title')}")
    captions.run(plan)
    render.run(plan, preview=args.preview, keep_temp=not args.clean_temp)
    report = qa.run(plan, quiet=False)
    print(f"\n  output: {(plan.data.get('outputs') or {}).get('video')}")
    return 0 if report["passed"] else 2


def _demo(args) -> int:
    print(BANNER + "\n")
    return demo.run(plan_name="demo", work_dir=args.work)


def _install_skill(args) -> int:
    src = Path(__file__).resolve().parent.parent / ".opencode" / "skills" / "shortsmith"
    if not src.exists():
        raise SystemExit(f"skill folder not found: {src}")
    dest = Path(args.dest) if args.dest else Path(os.path.expanduser("~/.config/opencode/skills/shortsmith"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    print(f"installed skill -> {dest}")
    print("restart OpenCode to pick it up (or keep it in .opencode/skills/ inside a repo).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shortsmith", description="Raw footage in, finished YouTube Short out.")
    parser.add_argument("--version", action="version", version="shortsmith 0.1.0")
    sub = parser.add_subparsers(dest="command")

    def add_project(p):
        p.add_argument("--project", "-p", help="plan.json or build folder (default: newest under build/)")
        p.add_argument("--set", "-s", dest="setting", action="append", help="override a setting, e.g. -s focus_x=0.6")

    p_init = sub.add_parser("init", help="create a project from a footage folder")
    p_init.add_argument("--raw", default="raw")
    p_init.add_argument("--build", default="build")
    p_init.add_argument("--name")
    p_init.add_argument("--target", type=float, default=None, help="target duration in seconds")
    p_init.add_argument("--set", "-s", dest="setting", action="append")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_init)

    p_an = sub.add_parser("analyze", help="probe, silence detect, scene detect, loudness")
    add_project(p_an)
    p_an.add_argument("--transcript", action="store_true", help="run local speech-to-text if installed")
    p_an.add_argument("--force", action="store_true")
    p_an.set_defaults(func=_analyze)

    p_cut = sub.add_parser("cut", help="build the cut list (EDL)")
    add_project(p_cut)
    p_cut.add_argument("--target", type=float)
    p_cut.add_argument("--engine", choices=["auto", "auto-editor", "ffmpeg"])
    p_cut.set_defaults(func=_cut)

    p_scr = sub.add_parser("script", help="hook, narration lines, metadata")
    add_project(p_scr)
    p_scr.add_argument("--topic")
    p_scr.add_argument("--line", action="append", help="narration line (repeatable)")
    p_scr.add_argument("--lines-file", help="text file, one line per beat")
    p_scr.add_argument("--hook")
    p_scr.add_argument("--cta")
    p_scr.add_argument("--mode", choices=["narrated", "original"], default="narrated")
    p_scr.set_defaults(func=_script)

    p_v = sub.add_parser("voice", help="synthesize and fit narration")
    add_project(p_v)
    p_v.add_argument("--backend", choices=["auto", "edge", "sapi", "say", "none"])
    p_v.add_argument("--force", action="store_true")
    p_v.set_defaults(func=_voice)

    p_cap = sub.add_parser("captions", help="build ASS + SRT captions")
    add_project(p_cap)
    p_cap.set_defaults(func=_captions)

    p_r = sub.add_parser("render", help="render the final vertical video")
    add_project(p_r)
    p_r.add_argument("--preview", action="store_true", help="fast, low quality")
    p_r.add_argument("--clean-temp", action="store_true")
    p_r.set_defaults(func=_render)

    p_q = sub.add_parser("qa", help="re-run QA on the rendered file")
    add_project(p_q)
    p_q.set_defaults(func=_qa)

    p_run = sub.add_parser("run", help="full pipeline in one command")
    p_run.add_argument("--raw", default="raw")
    p_run.add_argument("--build", default="build")
    p_run.add_argument("--name")
    p_run.add_argument("--topic")
    p_run.add_argument("--lines-file")
    p_run.add_argument("--hook")
    p_run.add_argument("--cta")
    p_run.add_argument("--target", type=float)
    p_run.add_argument("--transcript", action="store_true")
    p_run.add_argument("--original", action="store_true", help="keep source audio, caption from transcript")
    p_run.add_argument("--engine", choices=["auto", "auto-editor", "ffmpeg"], help="dead-air cut engine")
    p_run.add_argument("--backend", choices=["auto", "edge", "sapi", "say", "none"])
    p_run.add_argument("--preview", action="store_true")
    p_run.add_argument("--clean-temp", action="store_true")
    p_run.add_argument("--set", "-s", dest="setting", action="append")
    p_run.add_argument("--force", action="store_true")
    p_run.set_defaults(func=_run)

    p_st = sub.add_parser("status", help="show project state")
    add_project(p_st)
    p_st.set_defaults(func=_status)

    p_d = sub.add_parser("doctor", help="check ffmpeg, TTS and upstream integrations")
    p_d.set_defaults(func=_doctor)

    p_deps = sub.add_parser("deps", help="show or install optional upstream tools")
    p_deps.add_argument("--install", action="store_true")
    p_deps.add_argument("--names", nargs="*", help="auto-editor edge-tts faster-whisper scenedetect")
    p_deps.set_defaults(func=_deps)

    p_clip = sub.add_parser("clip", help="long video -> highlight clips (uses AI-Youtube-Shorts-Generator)")
    p_clip.add_argument("--video", required=True)
    p_clip.add_argument("--build", default="build")
    p_clip.add_argument("--name")
    p_clip.add_argument("--repo", help="path to AI-Youtube-Shorts-Generator (or set SHORTS_GEN_DIR)")
    p_clip.add_argument("--json", help="import an existing highlights JSON instead of running the repo")
    p_clip.add_argument("--num-clips", type=int, default=3)
    p_clip.add_argument("--max-clip-seconds", type=float, default=55.0)
    p_clip.add_argument("--mode", choices=["local", "api"], default="local")
    p_clip.add_argument("--language")
    p_clip.add_argument("--topic")
    p_clip.add_argument("--preview", action="store_true")
    p_clip.add_argument("--clean-temp", action="store_true")
    p_clip.add_argument("--set", "-s", dest="setting", action="append")
    p_clip.add_argument("--force", action="store_true")
    p_clip.set_defaults(func=_clip)

    p_demo = sub.add_parser("demo", help="generate synthetic footage and run the pipeline")
    p_demo.add_argument("--work", default="demo")
    p_demo.set_defaults(func=_demo)

    p_is = sub.add_parser("install-skill", help="copy the agent skill into ~/.config/opencode/skills")
    p_is.add_argument("--dest")
    p_is.set_defaults(func=_install_skill)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        print(BANNER + "\n")
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except (ffmpeg.FFmpegError, RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
