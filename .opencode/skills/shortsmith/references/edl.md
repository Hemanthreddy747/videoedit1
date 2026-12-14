# Cuts, EDL, and the timeline

## What the cut stage does

`shortsmith cut` converts measured footage into `plan.json → timeline`, a list of
`{source, start, end}` segments. Two engines:

1. **auto-editor** (default when installed): shortsmith asks for a CMX3600 EDL
   (`auto-editor <src> --export edl --edit audio --margin 0.08s,0.15s`) and
   parses the *source in/out* timecodes. We never use its rendered output.
2. **ffmpeg silencedetect** (fallback): keeps everything between detected
   silences (`silence_db` -32 dB, `silence_min` 0.28 s).

Then, for both engines:

- merge spans separated by less than `merge_gap` (0.18 s);
- pad each kept span (`pad_start` 0.06 s, `pad_end` 0.10 s) so consonants and
  breath tails survive the cut;
- split spans longer than `max_shot` (8 s) at a nearby scene change when one is
  available, else at the cap;
- drop spans shorter than `min_segment` (0.6 s);
- trim from the tail until total length ≤ `max_duration`.

`build/<name>/cut-report.md` records the engine per source and every kept range.

## Inspecting the EDL

```bash
shortsmith cut -p build/my-short --engine auto-editor
cat build/my-short/cut-report.md
```

The underlying files are in `build/<name>/prep/edl/*.edl`. Each event's 5th/6th
timecodes are source in/out; shortsmith uses those two columns only.

## Hand-editing the timeline

`plan.json` is the source of truth. You can edit `timeline` directly and run
`render`; no re-analyze, no re-cut.

```json
{
  "id": "s03",
  "source": "C:/clips/take2.mp4",
  "start": 12.4,
  "end": 16.9,
  "role": "value",
  "line": "Get the crop right and the rest follows.",
  "zoom": 1.05,
  "focus_x": 0.5,
  "focus_y": 0.4
}
```

Valid edits:

- reorder segments (drag objects) to change the story order;
- change `start` / `end` to tighten a shot — keep ≥ 0.6 s;
- set `zoom` 1.0–1.15 for a punch-in; set `focus_x`/`focus_y` 0–1 to move the
  crop window;
- change `role` only for reporting; it does not affect rendering.

After editing, run `captions` (timings shift) then `render`.

## Engine selection

```bash
shortsmith cut -p build/my-short --engine ffmpeg    # force silence detection
shortsmith cut -p build/my-short --engine auto-editor
```

Use `ffmpeg` when auto-editor's EDL is empty (very quiet audio, threshold too
high) or when you want a purely brightness-of-silence cut. Use `auto-editor` when
the footage has speech and you want its smarter loudness threshold.

Tune auto-editor without leaving shortsmith:

```bash
shortsmith cut -p build/my-short -s ae_edit=audio:0.02 -s ae_margin=0.1s,0.15s
```

`ae_edit` accepts auto-editor expressions (`audio`, `audio:0.02`, `audio:-30dB`,
`motion`, …). `0.02` is a normalized amplitude threshold; lower keeps more.

## Constraints that matter

- **Frame accuracy:** segment renders seek with `-ss` before input and are
  still re-encoded at the target fps, so cuts land on the intended frame.
- **Source must be seekable:** use local files, not network streams.
- **No zero-length segments:** anything under `min_segment` is dropped, which is
  why a heavily-cut source can produce a short timeline.
- **One timeline per project:** to make two Shorts from the same footage, use
  two projects (`shortsmith init --name a`, `--name b`).
