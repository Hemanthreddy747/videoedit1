# Long video → highlight clips

## What `shortsmith clip` is for

One long video (podcast, talk, interview, stream) and the user wants one or more
vertical highlights. shortsmith delegates the expensive editorial work to
[Anil-matcha/AI-Youtube-Shorts-Generator](https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator)
(MIT): Whisper transcript, LLM virality ranking, hook sentences, face-tracked
9:16 crops.

shortsmith imports **only its `--output-json`** (chosen highlights + transcript)
and rebuilds the timeline itself. That means captions, loudness, safe-zone and
cover are always handled by shortsmith, not by the upstream renderer.

## Setup

```bash
git clone https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator.git
cd AI-Youtube-Shorts-Generator
pip install -r requirements-local.txt
# put OPENAI_API_KEY or GEMINI_API_KEY in .env for --mode local
```

Then either export `SHORTS_GEN_DIR=/path/to/AI-Youtube-Shorts-Generator` or pass
`--repo` on each call. `shortsmith doctor` shows whether it was found.

## Run

```bash
shortsmith clip --video long-talk.mp4 --num-clips 3 --max-clip-seconds 55
```

- `--mode local` (default) needs an LLM key; `--mode api` uses the repo's hosted
  path if configured.
- `--language` passes through to the repo.
- All selected clips go into **one** project `build/<name>/` as a multi-beat
  timeline, then `captions` + `render` + `qa` run automatically.
- Output uses the first clip's hook as the Short's hook; other clips become
  beats. For separate Shorts per highlight, call `clip` once per highlight with
  `--num-clips 1` and different `--name`.

## Offline import (no repo, no LLM)

Pass a hand-written or externally generated JSON:

```bash
shortsmith clip --video long-talk.mp4 --json highlights.json --num-clips 1
```

Accepted schema — a list, or an object with `shorts` / `clips` / `highlights` /
`moments`. Per item:

| Field | Required | Notes |
| --- | --- | --- |
| `start` (or `start_time`, `startTime`) | yes | seconds, float |
| `end` (or `end_time`, `endTime`) | yes | seconds, must be > start |
| `title` / `name` | no | used as the beat line |
| `hook_sentence` / `hook` | no | preferred for the opening line |
| `score` / `viral_score` | no | recorded for ordering/debug |
| `virality_reason` / `reason` | no | recorded in `plan.json` |

Example:

```json
{
  "shorts": [
    {
      "start_time": 132.4,
      "end_time": 168.0,
      "title": "the mistake",
      "hook_sentence": "This is why your edit drags.",
      "score": 8.7,
      "virality_reason": "clear problem, concrete fix"
    }
  ],
  "transcript": {
    "segments": [
      {"start": 132.4, "end": 135.0, "text": "most edits drag because of one thing"}
    ]
  }
}
```

If `transcript.segments` is present, shortsmith builds word-ish caption timings
from it (proportional to word length). Otherwise, run `--transcript` during
`analyze` with faster-whisper installed to get real word timings.

## Choosing good highlights

Prefer moments that:

- start with a complete sentence, not "so, um";
- have a clear tension → resolution inside the clip;
- are 20–55 s; longer needs a stronger hook;
- do not depend on unseen visual context — vertical reframe can hide it;
- stand alone to a viewer who never saw the long video.

Reject moments that reference "earlier" or "as you can see" unless the clip
shows it.

## Failure modes

- **Repo not found:** clone it, set `SHORTS_GEN_DIR`, or use `--json`.
- **No LLM key:** local mode fails; either add a key or use the offline JSON.
- **Empty transcript / zero clips:** Whisper failed on the audio, or all clips
  were shorter than the minimum. Check the repo's log; try `--language`.
- **Clips too long:** lower `--max-clip-seconds`; shortsmith trims from the tail
  of each highlight, so make sure the payoff is not at the very end.
- **Black first frame:** the chosen start lands on a cut. Nudge `start` +0.3 s in
  the JSON and re-import.
