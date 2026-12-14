---
name: shortsmith-shorts
description: Turn raw footage into a finished vertical YouTube Short with the shortsmith CLI — dead-air cuts, hook and narration, TTS voice fill, burned captions, -14 LUFS mix, and a numeric QA gate. Use when the user wants to assemble, cut, voice, caption, or QA a Short (9:16) from local video files.
---

# shortsmith — raw footage to finished Short

Use this skill when the user has local video files and wants a **finished,
vertical YouTube Short**, not editing advice. You drive the `shortsmith` CLI;
you do not hand-write ffmpeg graphs for the main path.

The pipeline is one editable state file (`plan.json`) plus seven idempotent
stages. Prefer `run` for the first pass, then individual stages when a result
needs fixing. Never re-cut to fix an audio or caption problem.

## 0. Preflight

```bash
shortsmith doctor
```

- `ffmpeg` + `ffprobe` must be `ok`. That is the only hard requirement.
- `auto-editor`, `edge-tts`, `faster-whisper`, `scenedetect`,
  `shorts-generator` may be `--`; each has a fallback. Install the quick pair
  with `shortsmith deps --install` if the user wants better cuts/narration.
- If ffmpeg is missing, the user must install it (`winget install Gyan.FFmpeg`,
  `brew install ffmpeg`, or apt). Do not try to bundle it.

Ask only what blocks the work: footage folder, topic, target length, and whether
the clips already contain usable speech. Assume and state everything else.

## 1. Choose the mode

| Footage | Mode | Command |
| --- | --- | --- |
| Silent / b-roll / music-only | **narrated** (default) | `shortsmith run --raw <dir> ...` |
| Already has good talking | **original** | `shortsmith run --raw <dir> --original --transcript ...` |
| One long video, want highlights | **clip** | `shortsmith clip --video <file> ...` |

Do not voice over footage that already has a presenter talking; use `--original`
and caption it. Do not use `clip` mode for a folder of short b-roll clips.

## 2. Narrated Short (main path)

Write the narration yourself — the built-in lines are a safe fallback, not good
copy. One line per beat, spoken length 2–5 s each:

```bash
shortsmith run \
  --raw path/to/footage \
  --name "cold-open" \
  --topic "why your edit feels slow" \
  --hook "Your edit is slow for one reason." \
  --lines-file lines.txt \
  --target 40
```

`lines.txt` format: one line per line, blank lines and `#` comments ignored.
Optional bullets (`- `, `1. `) are stripped. In narrated mode the `--hook` is
spoken as the first line; do not repeat it inside `lines.txt` (shortsmith skips
the duplicate if you do).

Then inspect, in this order:

1. `build/<name>/cut-report.md` — engine used, kept ranges, % removed.
2. `build/<name>/script.md` — hook, lines, title, description, hashtags.
3. `build/<name>/out/QA.md` — every check with pass/fail and the measured value.

### Fixing a bad first pass

- **Too long / too short:** `shortsmith cut -p build/<name> --target <sec>` then
  `render`. Do not re-run `analyze`.
- **Bad hook / weak lines:** edit `story.hook` and `story.lines` in `plan.json`,
  then `shortsmith script`, `voice`, `captions`, `render`.
- **Wrong reframe:** `-s focus_y=0.35` (eyes higher) or `-s fit=blur`, then
  `render`. `focus_y` 0.42 is eye-line centre for most talking heads.
- **Captions too big/small:** `-s caption_size=86` then `captions`, `render`.
- **Voice sounds wrong / wrong accent:** `shortsmith voice --backend edge -s
  tts_voice=en-US-AriaNeural` (list voices with `edge-tts --list-voices`).
- **No network for edge-tts:** `shortsmith voice --backend sapi` (Windows) or
  `--backend say` (macOS).

## 3. Original-audio Short

```bash
shortsmith run --raw path/to/talking --original --transcript --engine auto-editor
```

- `--transcript` needs `faster-whisper`; without it there are no captions, so
  either install it or deliver without captions and say so.
- Tighten with `--target`; the cut stage removes dead air but keeps speech.
- If the presenter's audio is noisy, do not add music by default.

## 4. Highlight clips from a long video

```bash
shortsmith clip --video long-talk.mp4 --num-clips 3 --max-clip-seconds 55
```

Needs `SHORTS_GEN_DIR` (or `--repo`) pointing at a clone of
`Anil-matcha/AI-Youtube-Shorts-Generator`, plus an LLM key in its `.env`.
Offline path: write a highlights JSON and pass `--json highlights.json`:

```json
[{"start": 132.4, "end": 168.0, "title": "the mistake",
  "hook_sentence": "This is why your edit drags."}]
```

Details and the JSON schema: `references/clipping.md`.

## 5. QA gate — do not declare success without it

`render` runs QA automatically; `shortsmith qa -p build/<name>` re-runs it. A
finished Short must show **QA PASS**. The gate checks:

- 1080x1920, audio present, duration in range (3–180 s);
- integrated loudness within ±1 LU of **-14 LUFS**, true peak ≤ **-1 dBTP**;
- first frame not black, no dead air at 0 s;
- captions exist (≥1 cue) and sit ≥15% above the bottom edge.

A `[WARN]` on narration coverage (<35%) is not blocking, but investigate it: it
usually means a TTS line failed, so check `voice/line_*.wav` exist.

If QA fails on loudness, do **not** hand-apply a random gain. Check that the
voice bed is present and non-silent, then re-run `render` (it measures, applies
a bounded gain + limiter, and trims the residual).

## 6. Deliver

Report the exact output paths:

- `build/<name>/out/<slug>.mp4` — upload this;
- `build/<name>/out/<slug>.srt` — upload as subtitles too (helps indexing);
- `build/<name>/out/<slug>-cover.jpg` — 1080x1920 cover;
- `build/<name>/out/metadata.json` / `description.txt` — title, description,
  hashtags.

Give the user the measured loudness/peak and the runtime. Mention any stage that
fell back (e.g. "cuts used ffmpeg silence detection because auto-editor found no
timeline").

## Guardrails

- Keep `plan.json`; it is the receipt for the edit. Do not delete `build/` to
  "start clean" unless the user asks — it costs a full re-analyze.
- Do not loop `run` repeatedly to chase a number. Each stage is idempotent;
  isolate the failing stage.
- Do not add music or SFX unasked; a clean voice bed usually beats a bed that
  fights it.
- Never claim a video is ready from console text alone. Read `out/QA.md`.
- The demo (`shortsmith demo`) writes synthetic 1920x1080 test clips under
  `demo/`; use it to smoke-test an install, not as deliverable content.

## References

- `references/hooks.md` — hook patterns, beat structure, line pacing.
- `references/edl.md` — how cuts/EDL work and how to hand-edit the timeline.
- `references/audio.md` — voice fitting, loudness math, music ducking.
- `references/clipping.md` — long-video highlight import and schema.
