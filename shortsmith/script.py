"""Stage 3 - editorial: hook, narration lines, grouping and metadata.

Two modes:
  * narrated  - your footage is silent/b-roll, we write and voice the story.
  * original  - your footage already has the talking; we cut it and caption it.

The hook bank is deterministic on purpose: an agent can pick a variant, edit it,
and re-run. No API key required, no network call.
"""
from __future__ import annotations

import re
from pathlib import Path

from .plan import Plan, slugify

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "was", "were",
    "have", "has", "had", "but", "not", "all", "can", "will", "just", "how", "why", "what",
    "when", "who", "into", "out", "about", "them", "then", "than", "there", "their", "they",
    "its", "it's", "our", "ours", "his", "her", "she", "him", "one", "two", "get", "got",
    "make", "made", "like", "more", "most", "some", "any", "every", "very", "really", "does",
    "did", "doing", "done", "been", "being", "because", "while", "after", "before", "over",
    "under", "again", "also", "only", "even", "still", "much", "many", "such", "own", "same",
    "here", "where", "which", "these", "those", "i'm", "i've", "don't", "doesn't", "didn't",
}

HOOK_PATTERNS = [
    "Stop doing {topic} the hard way.",
    "Nobody tells you this part of {topic}.",
    "I wasted months on {topic}. Here is the shortcut.",
    "This is why your {topic} is not working.",
    "The {topic} mistake almost everyone makes.",
    "You are one decision away from {topic}.",
    "If I restarted {topic} today, I would do this first.",
    "Three things I wish I knew before {topic}.",
    "{topic} in 30 seconds. Watch the hands.",
    "Everyone gets {topic} backwards. Here is the fix.",
    "This one change fixed my {topic} overnight.",
    "Do not start {topic} until you see this.",
    "The fastest way to {topic} looks wrong.",
    "I tested every {topic} trick. Only one worked.",
    "{topic}: what they show you vs what actually pays.",
]

BEAT_LABELS = ["hook", "context", "value", "value", "payoff", "cta"]


def keywords(texts: list[str], limit: int = 8) -> list[str]:
    counts: dict[str, int] = {}
    for text in texts:
        for raw in re.findall(r"[A-Za-z][A-Za-z'\-]{2,}", (text or "").lower()):
            if raw in STOPWORDS:
                continue
            counts[raw] = counts.get(raw, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    return [word for word, _ in ranked[:limit]]


def hook_variants(topic: str, limit: int = 6) -> list[str]:
    topic = (topic or "this").strip().rstrip(".")
    return [pattern.format(topic=topic) for pattern in HOOK_PATTERNS][:limit]


def auto_lines(topic: str, keyword_list: list[str]) -> list[str]:
    """A safe, generic 4-beat fallback. Agents should overwrite this in plan.json."""
    kw = (keyword_list + ["it", "this", "the result"])[:3]
    return [
        f"Here is what nobody shows you about {topic}.",
        f"It starts with {kw[0]}, not {kw[1]}.",
        f"Get {kw[0]} right and {kw[2]} follows.",
        "That is the whole trick. Try it on your next attempt.",
    ]


def read_lines_file(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line)
        lines.append(line)
    return lines


def _estimate(line: str, wps: float = 2.6) -> float:
    words = max(1, len(line.split()))
    return words / wps + 0.35


def assign_groups(plan: Plan) -> None:
    """Attach narration lines to groups of consecutive timeline segments.

    Groups are sized by how long each line takes to say, not by segment count:
    a 3 s line gets about a third of the time a 9 s line gets, so the voice never
    sprints through one beat and idles through the next.
    """
    segments = plan.timeline
    lines = [ln for ln in (plan.story.get("lines") or []) if ln.strip()]
    if not segments:
        return

    if not lines:
        for idx, seg in enumerate(segments):
            seg["group"] = f"g{idx + 1:02d}"
            seg["line"] = ""
        plan.story["lines"] = []
        return

    weights = [_estimate(line) for line in lines]
    total_weight = sum(weights) or 1.0
    total_duration = sum(seg["end"] - seg["start"] for seg in segments)
    boundaries, running = [], 0.0
    for weight in weights:
        running += weight / total_weight * total_duration
        boundaries.append(running)

    buckets: list[list[int]] = [[] for _ in lines]
    cursor = 0.0
    for idx, seg in enumerate(segments):
        mid = cursor + (seg["end"] - seg["start"]) / 2
        group = next((i for i, edge in enumerate(boundaries) if mid < edge), len(lines) - 1)
        buckets[group].append(idx)
        cursor += seg["end"] - seg["start"]

    # every line needs at least one shot; borrow from the longest neighbour
    for group, indexes in enumerate(buckets):
        if not indexes:
            donor = max(range(len(buckets)), key=lambda i: len(buckets[i]))
            if len(buckets[donor]) > 1:
                buckets[group].append(buckets[donor].pop())
            else:
                buckets[group].append(min(range(len(segments)), key=lambda i: abs(i - group)))

    # no shot may belong to two groups
    seen: set[int] = set()
    for group, indexes in enumerate(buckets):
        buckets[group] = sorted(set(indexes) - seen)
        seen.update(buckets[group])

    plan.data["groups"] = []
    for group, indexes in enumerate(buckets):
        if not indexes:
            continue
        gid = f"g{group + 1:02d}"
        for idx in indexes:
            segments[idx]["group"] = gid
            segments[idx]["line"] = lines[group]
        plan.data["groups"].append(
            {"id": gid, "text": lines[group], "segments": [segments[i]["id"] for i in indexes]}
        )


def build_metadata(plan: Plan) -> None:
    story = plan.story
    hook = (story.get("hook") or "").strip()
    lines = story.get("lines") or []
    topic = story.get("topic") or plan.name.replace("-", " ")

    title = hook or (lines[0] if lines else topic)
    title = re.sub(r"\s+", " ", title).strip().rstrip(".")
    if len(title) > 60:
        title = title[:57].rsplit(" ", 1)[0] + "..."

    tags = [h.lstrip("#") for h in (story.get("hashtags") or [])]
    body = "\n".join(f"- {line}" for line in lines)
    description = "\n".join(
        [
            title,
            "",
            body,
            "",
            " ".join(story.get("hashtags") or []),
        ]
    ).strip()

    story["title"] = title
    story["description"] = description
    story["tags"] = tags
    plan.data["slug"] = slugify(title or topic, plan.name)


def run(
    plan: Plan,
    topic: str | None = None,
    lines: list[str] | None = None,
    lines_file: str | None = None,
    hook: str | None = None,
    cta: str | None = None,
    mode: str = "narrated",
) -> Plan:
    story = plan.story
    if topic:
        story["topic"] = topic.strip()
    if not story.get("topic"):
        story["topic"] = plan.name.replace("-", " ")

    corpus = [story.get("topic", "")] + [seg.get("line", "") for seg in plan.timeline]
    for src in plan.sources:
        corpus.append((src.get("transcript") or {}).get("text", "") or "")
    kw = keywords(corpus)

    if lines_file:
        story["lines"] = read_lines_file(lines_file)
    elif lines:
        story["lines"] = [ln.strip() for ln in lines if ln.strip()]
    elif mode == "narrated" and not story.get("lines"):
        story["lines"] = auto_lines(story["topic"], kw)

    # Original mode: the transcript is the script. Use it for description/beats.
    if mode == "original" and not story.get("lines"):
        spoken = []
        for src in plan.sources:
            for seg in (src.get("transcript") or {}).get("segments") or []:
                text = (seg.get("text") or "").strip()
                if text:
                    spoken.append(text)
        if spoken:
            story["lines"] = spoken

    if hook:
        story["hook"] = hook.strip()
    elif not story.get("hook"):
        alt = hook_variants(story["topic"])
        story["hook"] = alt[0]
        story["alternates"] = alt[1:]
    if cta is not None:
        story["cta"] = cta.strip()
    elif "cta" not in story or not story.get("cta"):
        story["cta"] = "Follow for part two."

    # In narrated mode the hook must be the first spoken beat, not just cover text.
    if mode == "narrated" and story.get("hook"):
        current = story.get("lines") or []
        if not current or current[0].strip().lower() != story["hook"].strip().lower():
            story["lines"] = [story["hook"].strip(), *current]

    plan.data["mode"] = mode
    story["keywords"] = kw
    narration = story.get("lines") or []
    lead = [] if (narration and narration[0].strip().lower() == story["hook"].strip().lower()) else [story["hook"]]
    story["beats"] = [
        {"beat": beat, "text": text}
        for beat, text in zip(BEAT_LABELS, [*lead, *narration, story["cta"]])
        if text
    ]
    if mode == "original":
        # Captions come from the source transcript, so narration grouping would
        # only mismatch spoken lines to shots. Keep one group per shot.
        for idx, seg in enumerate(plan.timeline):
            seg["group"] = f"g{idx + 1:02d}"
            seg["line"] = ""
        plan.data["groups"] = []
    else:
        assign_groups(plan)
    build_metadata(plan)

    plan.log_stage("script", f"mode={mode}, {len(story.get('lines') or [])} lines")
    plan.mark_stage("script")
    plan.save()
    write_script(plan)
    return plan


def write_script(plan: Plan) -> None:
    story = plan.story
    rows = [f"# {story.get('title') or plan.name}", "", f"**Hook:** {story.get('hook','')}", ""]
    rows.append("## Narration")
    for idx, line in enumerate(story.get("lines") or [], 1):
        rows.append(f"{idx}. {line}")
    rows += ["", f"**CTA:** {story.get('cta','')}", "", "## Alternate hooks"]
    for alt in story.get("alternates") or []:
        rows.append(f"- {alt}")
    rows += ["", "## Description", "", "```", story.get("description", ""), "```", ""]
    (plan.build / "script.md").write_text("\n".join(rows), encoding="utf-8")
