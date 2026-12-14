# Hooks, beats, and line pacing

## The first 1.5 seconds

A Short is judged before the first word finishes. The **first frame** and the
**first sentence** must both carry the promise. There is no intro, no logo, no
"hey guys", no slow fade from black.

- Hook length: aim for **≤ 7 words**, spoken in ≤ 2.5 s.
- Hook type: a specific claim, a mistake, or a stake ("You are editing this
  backwards", "This cost me two weeks").
- The hook is also the first burned caption. Read it on a phone; if it is two
  lines, cut words until it is one.

## Beat structure for 30–55 s

| Beat | Share | Job |
| --- | --- | --- |
| hook | 8–12% | state the promise / problem |
| context | 15% | why the viewer should care, one sentence |
| value 1 | 25% | first concrete step or reveal |
| value 2 | 25% | second step / the twist |
| payoff | 15% | the result, shown or stated |
| cta | 5% | one action, no cross-promo before payoff |

One idea per beat. If a line needs two breaths, it is two lines.

## Line pacing

- **2–5 seconds per narrated line.** Under 2 s feels rushed; over 6 s the visual
  edit runs out of room.
- ~2.6 words/second spoken is the planning rate used by `script._estimate`, so
  a 12-word line needs ~5 s of cut. Write lines to fit the beats you actually
  have, not the beats you wish you had.
- Groups are allocated **proportionally to line length**, so a long line gets
  more shots and a short line fewer. Keep the longest and shortest lines within
  about 2x of each other or the pacing will lurch.
- Open loops: tease the payoff early ("the third one is the fix"), pay it off
  late. Never tease something you do not show.

## Hook bank (deterministic, editable)

`shortsmith script` can fill a hook from `HOOK_PATTERNS` (topic substituted):

- "Stop doing {topic} the hard way."
- "Nobody tells you this part of {topic}."
- "This is why your {topic} is not working."
- "Everyone gets {topic} backwards. Here is the fix."
- "I tested every {topic} trick. Only one worked."
- "{topic}: what they show you vs what actually pays."

Treat these as scaffolding. Replace the hook with the user's real angle via
`--hook` or by editing `story.hook` in `plan.json`.

## Titles and descriptions

- Title: front-load the promise in the first ~40 characters; ≤ 60 total; no
  clickbait the video does not pay off.
- First 1–2 description lines repeat the promise and carry the main keyword.
- 3–5 hashtags, one of them `#Shorts` unless the user objects.
- Add the generated SRT as subtitles on upload — it is indexed and helps muted
  viewers.

## Common hook mistakes

- Starting with the channel name or a greeting.
- A hook that describes the topic instead of creating tension.
- A hook the footage cannot show (talking about a result you never display).
- Repeating the title word-for-word as the first caption — wasted second.
