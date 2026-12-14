# Voice, loudness, and music

## Voice backends

`shortsmith voice` tries backends in order and records which one ran in
`plan.json → voice.backend`:

| Backend | What it is | Needs |
| --- | --- | --- |
| `edge` | Microsoft Edge neural voices (`rany2/edge-tts`) | `pip install edge-tts`, network |
| `sapi` | Windows SAPI via PowerShell | Windows |
| `say` | macOS `say` | macOS |
| `none` | no voice (captions only) | — |

Force one with `--backend edge|sapi|say|none`. Pick a voice with
`-s tts_voice=...`; list edge voices with `edge-tts --list-voices`. Rate is
`-s tts_rate=-5` (percent for edge, -10..10 for SAPI).

Synth output is cached under `build/<name>/voice/cache/`, so re-runs with the
same text and voice do not hit the network again.

## Fitting a line to its beat

Each narration line is synthesised, then fitted to the group's duration:

- if the voice is **shorter** than the beat, it is padded (left at native speed);
- if it is **longer**, it is sped up with `atempo` up to `MAX_SPEED` (1.45x),
  then hard-trimmed with a short fade-out.

A line that reports `x1.00 padded` is fine; a line at `x1.4+` was probably too
long for the cut. Fix it by shortening the line (better) or giving it more
shots, not by allowing 2x speed (it sounds chipmunked and hurts retention).

The assembled narration bed (`voice/voice-track.wav`) is normalised to
`voice_lufs` (**-16 LUFS**) before the final mix. This is deliberate: it makes
the mix deterministic regardless of how loud the TTS backend happens to be.

## The final mix

`render` builds:

```
voice bed  ── gentle compressor (2:1, ~-12 dBFS threshold) ─┐
source audio under voice (orig_under_voice_db, -15 dB)      ├─ amix (no normalize) ─>
bed music (music_db, auto-ducked by sidechain)  ───────────┘
```

Then loudness normalisation:

1. measure integrated loudness on the mixed file (`loudnorm` in analysis mode);
2. apply a **single bounded gain** to hit `target_lufs` (-14);
3. if gain > 0, run `alimiter` with ceiling `true_peak - 0.35 dB`;
4. measure again; trim residual error (up to two passes, bounded).

This is why shortsmith does not need a two-pass loudnorm: on sparse narration
loudnorm's dynamic mode undershoots and leaves you 1–2 LU quiet. The
measure → gain → limit approach lands within ±0.5 LU on the demo.

### Targets

- integrated **-14 LUFS** (±1 LU accepted by QA);
- true peak **≤ -1 dBTP** (default target `-1.5` leaves AAC overshoot headroom);
- no long-term loudness above -9 LUFS at any point.

### Music

Optional. Set `music` to a file and `music_db` (default -20, i.e. 20 dB under
full scale):

```bash
shortsmith render -p build/my-short -s music=assets/bed.mp3 -s music_db=-22
```

The bed is looped to length, faded out at `music_fade`, and **sidechain-ducked**
by the voice (`music_duck`, default 6 dB) so it drops whenever narration plays.
Do not add music when the footage already has clean presenter audio unless the
user asks.

## Diagnosing loudness failures

- QA fails low (< -15 LUFS): usually a silent voice bed. Check
  `voice/line_*.wav` exist and `plan.json → voice.coverage > 0`.
- QA fails high (> -13 LUFS): too much source audio under the voice, or an
  over-compressed bed. Lower `orig_under_voice_db` or make the narration bed
  quieter via `voice_lufs`.
- TP fails (> -1 dBTP): the limiter ceiling is too high for the codec; lower
  `true_peak` to `-2.0` and re-render.
- Do not "fix" loudness by editing the final MP4 with an arbitrary gain. Re-run
  `render` so the measurement, limiter and residual passes stay consistent.

## Checking on real hardware

Judge the mix on a phone speaker and cheap earbuds, not monitors. Voice must be
intelligible at low volume and must not clip on consonant peaks. If the user
reports a specific problem, reproduce it with the same file before changing
settings.
