"""Stage 7 - pre-publish QA.

Machine-checkable rules only: resolution, loudness, hook window, caption safety,
duration. Judgement calls stay in the skill checklist.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import ffmpeg
from .plan import Plan


def _check(name: str, ok: bool, detail: str, level: str = "error") -> dict:
    return {"name": name, "ok": bool(ok), "level": level, "detail": detail}


def inspect(plan: Plan, video: str | Path, quiet: bool = True) -> dict:
    settings = plan.settings
    path = Path(video)
    checks: list[dict] = []
    metrics: dict = {}

    if not path.exists():
        return {"passed": False, "checks": [_check("output exists", False, f"missing {path}")], "metrics": {}}

    info = ffmpeg.probe(path)
    metrics.update(
        {
            "duration": info.duration,
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "size_mb": round(path.stat().st_size / 1_048_576, 2),
            "bitrate_mbps": round(info.bitrate / 1_000_000, 2) if info.bitrate else 0.0,
        }
    )
    want_w, want_h = int(settings["width"]), int(settings["height"])
    checks.append(
        _check(
            "vertical 9:16",
            info.width == want_w and info.height == want_h,
            f"{info.width}x{info.height} (want {want_w}x{want_h})",
        )
    )
    checks.append(_check("has audio", info.has_audio, "audio stream present" if info.has_audio else "no audio stream"))

    lo, hi = 3.0, float(settings.get("hard_max_duration", 180))
    checks.append(
        _check("duration in range", lo <= info.duration <= hi, f"{info.duration:.1f}s (3-{hi:.0f}s allowed)")
    )
    checks.append(
        _check(
            "short enough to hold",
            info.duration <= 60,
            f"{info.duration:.1f}s (under 60s keeps retention; up to 180s is allowed)",
            level="warn",
        )
    )

    loud = ffmpeg.measure_loudness(path, float(settings["target_lufs"]), float(settings["true_peak"]))
    metrics["lufs"] = round(loud.get("input_i", float("nan")), 2)
    metrics["true_peak"] = round(loud.get("input_tp", float("nan")), 2)
    checks.append(
        _check(
            "loudness -14 LUFS",
            abs(metrics["lufs"] - float(settings["target_lufs"])) <= 1.5,
            f"{metrics['lufs']} LUFS",
        )
    )
    checks.append(
        _check("true peak under -1 dBTP", metrics["true_peak"] <= -1.0, f"{metrics['true_peak']} dBTP")
    )

    blacks = ffmpeg.detect_black(path, min_dur=0.20, pix_th=0.12)
    head_black = [b for b in blacks if b[0] < 0.6]
    checks.append(
        _check(
            "hook frame is not black",
            not head_black,
            "first frame has picture" if not head_black else f"black from {head_black[0][0]:.2f}s",
        )
    )
    metrics["black_ranges"] = blacks

    head_silence = [s for s in ffmpeg.detect_silence(path, -34.0, 0.5) if s[0] < 0.25]
    checks.append(
        _check(
            "audio starts immediately",
            not head_silence,
            "no dead air at 0s" if not head_silence else f"silence at {head_silence[0][0]:.2f}s",
        )
    )

    cues = int((plan.data.get("captions") or {}).get("cues") or 0)
    checks.append(
        _check("burned captions", cues > 0, f"{cues} cues", level="warn" if cues == 0 else "error")
    )
    safe = float(settings.get("safe_bottom", 0.22))
    checks.append(
        _check(
            "bottom UI safe zone",
            safe >= 0.15,
            f"captions sit {safe * 100:.0f}% above the bottom edge (need >=15%)",
        )
    )

    cov = float((plan.data.get("voice") or {}).get("coverage") or 0.0)
    metrics["voice_coverage"] = cov
    if plan.data.get("mode") != "original":
        checks.append(
            _check(
                "narration covers the cut",
                cov >= 0.35,
                f"{cov * 100:.0f}% of runtime has voice (sparse is fine, silence is not)",
                level="warn",
            )
        )

    failed = [c for c in checks if not c["ok"] and c["level"] == "error"]
    passed = not failed
    report = {"passed": passed, "checks": checks, "metrics": metrics}
    if not quiet:
        for check in checks:
            mark = "PASS" if check["ok"] else ("FAIL" if check["level"] == "error" else "WARN")
            print(f"    [{mark}] {check['name']}: {check['detail']}")
    return report


def run(plan: Plan, quiet: bool = False) -> dict:
    video = (plan.data.get("outputs") or {}).get("video")
    if not video:
        raise RuntimeError("no rendered video in plan.outputs")
    report = inspect(plan, video, quiet=quiet)
    out_dir = plan.out_dir
    (out_dir / "qa.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(plan, report)
    plan.log_stage("qa", "passed" if report["passed"] else "failed")
    plan.mark_stage("qa")
    return report


def write_markdown(plan: Plan, report: dict) -> None:
    metrics = report.get("metrics", {})
    rows = ["# QA report", "", f"**Result: {'PASS' if report['passed'] else 'FAIL'}**", ""]
    if metrics:
        rows += [
            f"- duration: {metrics.get('duration', 0):.2f}s",
            f"- frame: {metrics.get('width')}x{metrics.get('height')} @ {metrics.get('fps')} fps",
            f"- loudness: {metrics.get('lufs')} LUFS / TP {metrics.get('true_peak')} dBTP",
            f"- size: {metrics.get('size_mb')} MB",
            f"- voice coverage: {metrics.get('voice_coverage', 0) * 100:.0f}%",
            "",
        ]
    rows += ["| check | result | detail |", "| --- | --- | --- |"]
    for check in report["checks"]:
        mark = "PASS" if check["ok"] else ("FAIL" if check["level"] == "error" else "WARN")
        rows.append(f"| {check['name']} | {mark} | {check['detail']} |")
    rows += ["", "## Human checks (do these every time)", ""]
    rows += [
        "1. Watch the first 3 seconds on a phone, sound on. Does the hook land before any intro?",
        "2. Watch at 1x once. Any dead air, flash frame, or cut mid-word?",
        "3. Listen on a phone speaker: voice above music, no clipping, no sibilance spikes.",
        "4. Read every caption for spelling, names, and numbers.",
        "5. Check the cover and title at feed size next to competitors.",
        "6. Confirm the upload processed: captions, sync, and no crop at the edges.",
    ]
    (plan.out_dir / "QA.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
