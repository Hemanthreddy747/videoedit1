# shortsmith

**Raw footage in, finished YouTube Short out.**

`shortsmith` is a small, opinionated orchestrator that turns a folder of raw
clips into a vertical YouTube Short — dead air removed, shots stitched, a hook
and narration written, voice filled, captions burned in, loudness normalised,
and QA'd against the numbers that actually matter.

It does **not** re-invent video editing. The hard parts are delegated to proven
open-source projects; shortsmith is the thin glue that holds them together and
makes the result look like a Short.

```
raw/*.mp4
   │
   ├─ analyze   probe + silence + shots + loudness      (ffmpeg, PySceneDetect)
   ├─ cut       dead-air removal → EDL → segments        (auto-editor, ffmpeg)
   ├─ script    hook, narration lines, title/caption     (built-in hook bank)
   ├─ voice     TTS, fit each line to its beat           (edge-tts → SAPI → say)
   ├─ captions  word-timed ASS karaoke + SRT             (faster-whisper optional)
   ├─ render    reframe 9:16, stitch, mix, -14 LUFS      (ffmpeg/libass)
   └─ qa        resolution, LUFS, true peak, safe zone   (built-in)
```

## Why another one?

Most "AI shorts" tools are a black box that re-encode everything twice and
hand you a 500 MB file with burned-in mistakes. `shortsmith` keeps one editable
state file (`plan.json`) so every stage is inspectable and re-runnable:

```
demo/build/demo/
  plan.json          # sources, EDL, story, voice placements, captions, outputs
  cut-report.md      # what was kept and what was thrown away
  script.md          # hook + narration + metadata
  captions.ass/.srt
  out/<slug>.mp4     # final Short
  out/<slug>-cover.jpg
  out/QA.md          # pass/fail per check
```

Re-render without re-cutting, re-voice without re-rendering, or hand-edit the
timeline in `plan.json` and run `render` again.

## Requirements

- Python 3.10+
- **FFmpeg** and **ffprobe** on `PATH` (a build with `libx264`, `libass`,
  `loudnorm`, `sidechaincompress`; the gyan.dev Windows build is fine)

Everything else is optional and auto-detected:

| Tool | Gives you | Install |
| --- | --- | --- |
| [auto-editor](https://github.com/WyattBlue/auto-editor) | better dead-air cuts (we parse its EDL) | `pip install auto-editor` |
| [edge-tts](https://github.com/rany2/edge-tts) | natural neural narration | `pip install edge-tts` |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | word-accurate captions for original audio | `pip install faster-whisper` |
| [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) | shot boundaries for pacing | `pip install scenedetect[opencv]` |
| [AI-Youtube-Shorts-Generator](https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator) | long video → scored highlight clips | see below |

With no optional tools, shortsmith still works: it falls back to ffmpeg
`silencedetect` and Windows SAPI / macOS `say` for voice.

## Install

```bash
git clone <this repo> && cd shortsmith
python -m venv .venv && .venv\Scripts\activate    # or: source .venv/bin/activate
pip install -e ".[recommended]"
shortsmith doctor
```

`doctor` prints a checklist of ffmpeg features and every integration, with the
exact command to install whatever is missing.

## Quickstart

```bash
# 1. prove the whole thing works, no footage needed (synthetic clips)
shortsmith demo

# 2. your own footage
shortsmith init --raw path/to/footage --name my-short
shortsmith run  --raw path/to/footage --name my-short \
                --topic "why your edit feels slow" --lines-file lines.txt

# 3. or drive each stage yourself
shortsmith analyze  -p build/my-short
shortsmith cut      -p build/my-short --target 40
shortsmith script   -p build/my-short --hook "Your edit is slow for one reason."
shortsmith voice    -p build/my-short --backend edge
shortsmith captions -p build/my-short
shortsmith render   -p build/my-short
shortsmith qa       -p build/my-short
```

`lines.txt` is one narration line per line; each line gets a proportional slice
of the cut. Without it, `script` fills lines from the topic using a hook bank —
replace them with `--lines-file` for real content.

### Original-audio mode (footage with speech)

If your clips already contain a good voice, keep it and only caption it:

```bash
shortsmith run --raw clips --original --transcript --engine auto-editor
```

`--transcript` runs faster-whisper (if installed) to produce word-level
captions; `--original` skips TTS and keeps the source mix.

## Long video → highlight clips

The `clip` command consumes
[AI-Youtube-Shorts-Generator](https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator)
(MIT), which does transcript + LLM virality ranking + face-tracked 9:16 crops.

```bash
git clone https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator.git
export SHORTS_GEN_DIR=./AI-Youtube-Shorts-Generator     # or pass --repo
shortsmith deps --install --names faster-whisper
shortsmith clip --video long-talk.mp4 --num-clips 3
```

- Local mode needs an LLM key (`OPENAI_API_KEY` or `GEMINI_API_KEY`) in that
  repo's `.env`.
- shortsmith imports only the repo's `--output-json` (highlights + transcript)
  and builds its own timeline from it — it does not use the repo's rendered
  clips. That keeps captions, loudness and safe-zone handling under our control.
- No repo? Hand-write a highlights file and import it:

```json
[{"start": 132.4, "end": 168.0, "title": "the mistake", "hook_sentence": "This is why your edit drags."}]
```

```bash
shortsmith clip --video long-talk.mp4 --json highlights.json --num-clips 1
```

## How each stage decides things

- **cut** — auto-editor proposes keep-ranges; we merge micro-gaps, pad by ~60 ms
  so consonants survive, split shots longer than `max_shot` at nearby scene
  changes, drop anything under `min_segment`, then trim to `max_duration`.
  `cut-report.md` records the engine used per source and every kept range.
- **script** — hooks are front-loaded ≤ 7 words and, in narrated mode, become
  the **first spoken line** (not just cover text); narration lines are allocated
  to shots by *estimated speech length*, not shot count, so the voice never
  sprints through one beat and idles through the next.
- **voice** — each line is synthesised, then time-fitted to its beat with a
  small speed change (`atempo`) and trimmed/padded. The finished narration bed is
  normalised to `voice_lufs` (-16) so the final mix is predictable.
- **captions** — word timings become ASS karaoke (`\kf`) cues, max 3 words and
  ~1.4 s each, sitting above the bottom 22% safe zone; an SRT is exported too.
- **render** — per-segment vertical reframe (centre-weighted crop or blurred
  background), stitch, burn captions, mix original-under-voice + optional ducked
  music, then measure → fixed gain → limiter → residual trim until the file is
  within 0.5 LU of `target_lufs` with true peak under `true_peak`.
- **qa** — fails the build on wrong resolution, missing audio, out-of-range
  duration, loudness/peak drift, black first frame, dead air at 0 s, missing or
  low captions, or captions inside the UI zone.

## Settings

Any default can be overridden per project. Edit `plan.json`, or pass
`-s key=value` on `init` / `run` / a stage command.

```bash
shortsmith run --raw clips -s focus_y=0.35 -s tts_voice=en-US-AriaNeural
shortsmith render -p build/my-short -s caption_size=86 -s look=warm
```

Common keys (full list in `shortsmith/plan.py`):

| Key | Default | Meaning |
| --- | --- | --- |
| `max_duration` | `45` | target Short length in seconds |
| `target_lufs` / `true_peak` | `-14` / `-1.5` | loudness target / ceiling |
| `min_segment` | `0.6` | discard kept shots shorter than this |
| `max_shot` | `8` | split shots longer than this |
| `cut_engine` | `auto` | `auto` · `auto-editor` · `ffmpeg` |
| `scenes_engine` | `auto` | `auto` · `pyscenedetect` · `ffmpeg` |
| `fit` | `crop` | `crop` (centre) or `blur` (blurred background) |
| `focus_x` / `focus_y` | `0.5` / `0.42` | crop focus (0–1) |
| `look` | `punch` | `none` · `clean` · `punch` · `warm` |
| `tts` | `auto` | `auto` · `edge` · `sapi` · `say` · `none` |
| `voice_lufs` | `-16` | narration bed loudness before mixing |
| `orig_under_voice_db` | `-15` | source audio level under narration |
| `music` / `music_db` | `""` / `-20` | bed music file / level, auto-ducked |
| `caption_size` | `78` | caption font size (1080-wide frame) |
| `karaoke` | `true` | word-by-word highlight in ASS |
| `cover` | `true` | render a 1080x1920 JPG cover |

## The agent skill

This repo also ships an OpenCode skill so an agent can drive the pipeline
end-to-end. Install it into your global skills folder:

```bash
shortsmith install-skill
```

It lives at `.opencode/skills/shortsmith/` and contains `SKILL.md` plus
`references/` (hooks, EDL/cuts, audio, clipping). Restart OpenCode to pick it up.

## Troubleshooting

- **`Fontconfig error: Cannot load default config file`** on Windows: this
  ffmpeg build has no fontconfig. shortsmith passes an explicit `fontfile` for
  `drawtext` and uses DirectWrite for libass, so you should not see it from our
  commands. If a custom filter does, add `fontfile='C\:/Windows/Fonts/arialbd.ttf'`.
- **"Timeline is empty" from auto-editor** — the audio is too quiet for its
  default threshold. shortsmith falls back to ffmpeg silence detection
  automatically; the cut report tells you which engine ran.
- **Loudness lands far from target** — check that the narration actually
  synthesised (`voice/line_*.wav`); a silent voice bed leaves only room tone.
  `shortsmith status -p <project>` shows coverage.
- **`faster-whisper` fails with `metadata_errors`** — newer PyAV releases dropped
  a parameter faster-whisper still passes. shortsmith decodes audio through
  ffmpeg and hands off a float32 array, so this is already avoided; if you call
  faster-whisper directly, pin `av<19` or decode the same way.
- **PowerShell writes a BOM** into JSON/hand-edited files with `Set-Content
  -Encoding utf8`; shortsmith reads JSON as `utf-8-sig`, but other tools may not.
- **Console output looks red** — auto-editor/ffmpeg write progress to stderr;
  PowerShell shows it as `NativeCommandError`. Trust the exit code, not the color.

## Credits & license

shortsmith is MIT (see `LICENSE`). It calls FFmpeg, auto-editor, edge-tts,
faster-whisper, PySceneDetect and AI-Youtube-Shorts-Generator — each under its
own license. See `NOTICE.md` before redistributing anything.

Not affiliated with YouTube or Google.
