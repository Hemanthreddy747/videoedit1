"""Synthetic footage + one-command smoke test.

`shortsmith demo` renders three fake source clips (speech-like audio gating so
silence detection has something to find), then runs the whole pipeline. Use it
to verify an install without touching real footage.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from . import ffmpeg


def generate(raw_dir: str | Path, clips: int = 3, seconds: float = 10.0) -> list[Path]:
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    made = []
    hues = [0, 70, 140, 210, 280]
    for idx in range(clips):
        out = raw / f"raw_{idx + 1:02d}.mp4"
        hue = hues[idx % len(hues)]
        label = f"RAW {idx + 1}"
        font = ffmpeg.drawtext_font()
        vf_parts = [f"hue=h={hue}:s=1.15"]
        if font:
            vf_parts.append(
                f"drawtext={font}:text='{label}':fontsize=110:fontcolor=white@0.85:"
                f"x=80:y=h-200:box=1:boxcolor=black@0.4:boxborderw=18"
            )
        vf = ",".join(vf_parts)
        af = "volume='if(lt(mod(t,3.2),2.4),0.9,0)':eval=frame"
        ffmpeg.ffmpeg(
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=1920x1080:rate=30:duration={seconds}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={300 + idx * 40}:sample_rate=48000:duration={seconds}",
            "-vf",
            vf,
            "-af",
            af,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(out),
        )
        made.append(out)
        print(f"  generated {out.name}")
    return made


def run(plan_name: str = "demo", work_dir: str | Path = "demo") -> int:
    from . import cli

    work = Path(work_dir)
    raw = work / "raw"
    print("Demo: generating synthetic footage")
    generate(raw)

    print("\nDemo: running the pipeline")
    argv = [
        "run",
        "--raw",
        str(raw),
        "--build",
        str(work / "build"),
        "--name",
        plan_name,
        "--topic",
        "turning raw clips into a short",
        "--hook",
        "Stop editing shorts by hand.",
        "--lines-file",
        str(write_demo_lines(work)),
        "--force",
    ]
    code = cli.main(argv)
    if code == 0:
        print("\nDemo finished. Open demo/build/demo/out/ to inspect the export.")
    return code


def write_demo_lines(work: Path) -> Path:
    path = work / "lines.txt"
    path.write_text(
        "\n".join(
            [
                "Most people lose two hours per short.",
                "Cut the silence, keep the beat.",
                "Then let one voice carry the story.",
                "This is the whole workflow.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def clean(work_dir: str | Path = "demo") -> None:
    shutil.rmtree(Path(work_dir), ignore_errors=True)
