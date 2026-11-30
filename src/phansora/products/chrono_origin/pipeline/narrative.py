"""A Narrative chronology, researched part by part, and searched before it is shaped.

One call that searched and wrote a whole story came back uneven: the model listed the
opening scene by scene, then summarized whole stretches of the middle and end into single
entries and skipped others outright, because one answer has one budget and the list it was
asked for did not fit in it. So a narrative is outlined first into the story's consecutive
parts, and each part is researched on its own, with the whole narrative prompt and the
room to list every occurrence in it. The parts run side by side and are joined in story
order.

Every step is two calls. The grounded call researches and answers in plain notes; a
second call, with no search, turns the notes into JSON. On 2026-11-30 a Narrative run on
gemini-3.5-flash-lite made 22 grounded calls that each asked for JSON, and not one of them
searched: the model wrote the JSON from memory, and the chronology had no sources. A search
prompt that asks for JSON is complied with instead of searched (gemini_research), so the
search prompt no longer asks for it.

Nothing here is about any one story: the outline names the parts each story has.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

from phansora.shared.ai import usage
from phansora.shared.ai.research import GroundedAnswer

from ..models import ResearchSpec
from . import research_modes
from .dated_list import DatedItem, parse_dated_list

logger = logging.getLogger(__name__)

Search = Callable[[str], GroundedAnswer]
# A call with no search that answers in JSON: the research client's reason_json.
Shape = Callable[[str], Dict[str, Any]]


@dataclass(frozen=True)
class Part:
    """One consecutive stretch of the story. A story that could not be outlined is one
    part with no name."""

    name: str = ""
    passages: str = ""
    begins: str = ""
    ends: str = ""


def is_narrative(spec: Optional[ResearchSpec]) -> bool:
    return spec is not None and spec.kind == "chronology" and spec.sequence == "narrative"


# ---------------------------------------------------------------------------- outline
def outline_prompt(title: str, context: Optional[str]) -> str:
    """The grounded call that finds the story's parts, answered as notes."""
    subject = research_modes._subject(title, context)
    return f"""\
Using live web search, find the source texts that narrate the story of {subject}, and divide that story into its consecutive parts, in the order the story itself tells it.

A part is one stretch of the story: a phase, a journey, a period in one place, or a run of chapters. Together the parts cover the whole story from the first occurrence the texts narrate to the last, with no gap between one part and the next and no overlap. Make each part small enough that every occurrence in it can be listed one by one: no more than about fifteen occurrences. A short story may be a single part; a long one may need twenty or more. Follow only the story the source texts tell: not its background, genealogy, interpretation, or later traditions about it.

Answer as a numbered list in plain text, one number per part, in story order. For each part give a short name for it, the passages that narrate it in every text that tells it, its first occurrence, and its last occurrence."""


def outline_shape_prompt(notes: str) -> str:
    """The call with no search that turns the outline's notes into JSON."""
    return f"""\
Below are notes dividing a story into its consecutive parts, numbered in story order. Turn them into JSON: one object per numbered part, in the same order. Use only what the notes say. Do not add, drop, merge or reorder parts, and leave a field empty where the notes do not give it.

Return a JSON array and nothing else:

[
  {{
    "part": "A short name for this stretch of the story",
    "passages": "The passages that narrate it, in every text that tells it",
    "begins": "The first occurrence in this part",
    "ends": "The last occurrence in this part"
  }}
]

THE NOTES:

{notes}"""


# ------------------------------------------------------------------------------ parts
_NOTES = (
    "ANSWER IN NOTES, NOT JSON. Write your answer as a numbered list in plain text, one "
    "number per occurrence, in story order. For each give: what happens, named briefly; the "
    "exact passage references in every text that tells it; which texts tell it; its date, "
    "only if the texts give one, and how certain it is; what in the texts places it here; "
    "whether the texts agree, and where they differ; and a sentence or two on what happens, "
    "as the narrative tells it. The notes are put into a structured list afterwards, so "
    "leave no occurrence out and do not summarize several into one."
)


def part_prompt(title: str, context: Optional[str], spec: ResearchSpec,
                parts: List[Part], index: int) -> str:
    """The grounded call for one part: the narrative rules, held to that part, answered
    as notes."""
    prompt = research_modes.chronology_research(title, context, spec).rstrip()
    if len(parts) > 1:
        part = parts[index]
        before = parts[index - 1] if index > 0 else None
        after = parts[index + 1] if index + 1 < len(parts) else None
        bounds = []
        if part.passages:
            bounds.append(f"It is narrated in {part.passages}.")
        if part.begins and part.ends:
            bounds.append(f'It runs from "{part.begins}" to "{part.ends}".')
        if before and before.ends:
            bounds.append(f'The part before it ends with "{before.ends}"; leave that out.')
        if after and after.begins:
            bounds.append(f'The part after it begins with "{after.begins}"; leave that out.')
        prompt += (
            "\n\nTHIS PART OF THE STORY. This request covers one part of the narrative only: "
            f'part {index + 1} of {len(parts)}, "{part.name}". ' + " ".join(bounds)
            + " List every occurrence the texts narrate within this part, from its first to "
            "its last, one entry each, and nothing outside it. The other parts are researched "
            "separately, so an occurrence left out here is missing from the chronology."
        )
    return f"{prompt}\n\n{_NOTES}\n"


def part_shape_prompt(spec: ResearchSpec, notes: str) -> str:
    """The call with no search that turns a part's notes into the chronology's JSON."""
    return (
        "Below are research notes listing the occurrences of a narrative, numbered in story "
        "order. Turn them into JSON: one object per numbered entry, in the same order. Use "
        "only what the notes say. Do not add, drop, merge, split or reorder entries, and leave "
        "a field empty where the notes do not give it.\n\n"
        f"{research_modes.chronology_template(spec)}\n\nTHE NOTES:\n\n{notes}"
    )


# ---------------------------------------------------------------------------- reading
def _entries(data: Any) -> List[Any]:
    """The list a shaping call returned: a bare array arrives wrapped as `events`, and a
    model may name its own key."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return value
    return []


def parse_outline(data: Any, max_parts: int) -> List[Part]:
    """The parts the outline named, in order; empty when it named none."""
    parts: List[Part] = []
    for entry in _entries(data):
        if not isinstance(entry, dict):
            continue
        name = " ".join(str(entry.get("part") or "").split())
        if not name:
            continue
        parts.append(Part(
            name=name[:120],
            passages=" ".join(str(entry.get("passages") or "").split())[:300],
            begins=" ".join(str(entry.get("begins") or "").split())[:200],
            ends=" ".join(str(entry.get("ends") or "").split())[:200],
        ))
    if len(parts) > max_parts:
        logger.warning("The outline named %d parts; researching the first %d.", len(parts), max_parts)
    return parts[:max_parts]


def _key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()


def join_parts(per_part: List[Tuple[Part, List[DatedItem]]]) -> List[DatedItem]:
    """The parts' events in story order, each labeled with its part. An event both sides
    of a boundary listed is kept once."""
    joined: List[DatedItem] = []
    for part, items in per_part:
        for item in items:
            if joined and _key(joined[-1].title) == _key(item.title):
                continue
            joined.append(replace(item, stage=part.name) if part.name else item)
    return joined


# ---------------------------------------------------------------------------- the run
def _shaped(shape: Shape, prompt: str, what: str) -> Any:
    try:
        return shape(prompt)
    except Exception as exc:  # noqa: BLE001 - logged; the caller decides what is missing
        logger.warning("Shaping the %s failed: %s", what, exc)
        return {}


def research(
    search: Search,
    shape: Shape,
    title: str,
    context: Optional[str],
    spec: ResearchSpec,
    *,
    workers: int,
    max_parts: int,
    progress: Callable[[int, str], None],
) -> Tuple[List[DatedItem], List[GroundedAnswer]]:
    """The narrative's events in story order, and every grounded answer they came from."""
    progress(10, "Outlining the story")
    outline = search(outline_prompt(title, context))
    parts: List[Part] = []
    if (outline.text or "").strip():
        parts = parse_outline(_shaped(shape, outline_shape_prompt(outline.text), "outline"), max_parts)
    if len(parts) < 2:
        # Too short to split, or the outline could not be read: the story is one part.
        logger.info("Narrative outline gave %d parts; researching the story as one.", len(parts))
        parts = [Part()]

    done = [0]
    lock = threading.Lock()

    def one(index: int) -> Tuple[List[DatedItem], List[GroundedAnswer], dict]:
        usage.start()
        usage.stage("chase")
        prompt = part_prompt(title, context, spec, parts, index)
        answers: List[GroundedAnswer] = []
        items: List[DatedItem] = []
        # Asked twice at most: notes that came back empty or could not be shaped are the
        # model's off moment, not a fact about the part.
        for _ in range(2):
            answer = search(prompt)
            answers.append(answer)
            if not (answer.text or "").strip():
                continue
            shaped = _shaped(shape, part_shape_prompt(spec, answer.text), f"part {index + 1}")
            items = parse_dated_list(json.dumps(_entries(shaped)))
            if items:
                break
        if not items:
            logger.warning('Narrative part %d ("%s") came back empty; it is missing from the '
                           "chronology.", index + 1, parts[index].name)
        with lock:
            done[0] += 1
            progress(15 + int(65 * done[0] / len(parts)), f"Researched part {done[0]} of {len(parts)}")
        return items, answers, usage.snapshot()

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(parts)))) as pool:
        results = list(pool.map(one, range(len(parts))))

    answers: List[GroundedAnswer] = [outline]
    for _, part_answers, snap in results:
        usage.absorb(snap)
        answers.extend(part_answers)
    return join_parts([(parts[i], r[0]) for i, r in enumerate(results)]), answers
