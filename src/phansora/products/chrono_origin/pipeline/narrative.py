"""A Narrative chronology, researched part by part.

One call that searched and wrote a whole story came back uneven: the model listed the
opening scene by scene, then summarized whole stretches of the middle and end into single
entries and skipped others outright, because one answer has one budget and the list it was
asked for did not fit in it. So a narrative is outlined first, in one small call, into the
story's consecutive parts, and each part is researched in its own call, with the whole
narrative prompt and the room to list every occurrence in it. The parts run side by side
and are joined in story order.

Nothing here is about any one story: the outline names the parts each story has.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable, List, Optional, Tuple

from phansora.shared.ai import usage
from phansora.shared.ai.research import GroundedAnswer

from ..models import ResearchSpec
from . import research_modes
from .dated_list import DatedItem, parse_dated_list

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Part:
    """One consecutive stretch of the story."""

    name: str
    passages: str = ""
    begins: str = ""
    ends: str = ""


def is_narrative(spec: Optional[ResearchSpec]) -> bool:
    return spec is not None and spec.kind == "chronology" and spec.sequence == "narrative"


def outline_prompt(title: str, context: Optional[str]) -> str:
    subject = research_modes._subject(title, context)
    return f"""\
Using live web search, find the source texts that narrate the story of {subject}, and divide that story into its consecutive parts, in the order the story itself tells it.

A part is one stretch of the story: a phase, a journey, a period in one place, or a run of chapters. Together the parts cover the whole story from the first occurrence the texts narrate to the last, with no gap between one part and the next and no overlap. Make each part small enough that every occurrence in it can be listed one by one: no more than about fifteen occurrences. A short story may be a single part; a long one may need twenty or more. Follow only the story the source texts tell: not its background, genealogy, interpretation, or later traditions about it.

Return the result as a JSON array and nothing else, one object per part, in story order:

[
  {{
    "part": "A short name for this stretch of the story",
    "passages": "The passages that narrate it, in every text that tells it, e.g. Book 1, chapters 1-3; Book 4, chapter 2",
    "begins": "The first occurrence in this part",
    "ends": "The last occurrence in this part"
  }}
]

No prose before or after the array. No code fences."""


def part_prompt(title: str, context: Optional[str], spec: ResearchSpec,
                parts: List[Part], index: int) -> str:
    """The whole narrative prompt, held to one part of the story."""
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
    return (
        research_modes.chronology_prompt(title, context, spec).rstrip()
        + "\n\nTHIS PART OF THE STORY. This request covers one part of the narrative only: "
        f'part {index + 1} of {len(parts)}, "{part.name}". ' + " ".join(bounds)
        + " List every occurrence the texts narrate within this part, from its first to its "
        "last, one entry each, and nothing outside it. The other parts are researched "
        "separately, so an occurrence left out here is missing from the chronology.\n"
    )


_ARRAY = re.compile(r"\[.*\]", re.S)


def parse_outline(text: str, max_parts: int) -> List[Part]:
    """The parts the outline named, in order; empty when it named none."""
    match = _ARRAY.search(text or "")
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return []
    parts: List[Part] = []
    for entry in data if isinstance(data, list) else []:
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
            joined.append(replace(item, stage=part.name))
    return joined


Search = Callable[[str], GroundedAnswer]


def research(
    search: Search,
    title: str,
    context: Optional[str],
    spec: ResearchSpec,
    *,
    workers: int,
    max_parts: int,
    progress: Callable[[int, str], None],
) -> Optional[Tuple[List[DatedItem], List[GroundedAnswer]]]:
    """The narrative researched part by part, or None when the story could not be outlined
    (the caller then researches it in one call, as before)."""
    progress(10, "Outlining the story")
    outline = search(outline_prompt(title, context))
    parts = parse_outline(outline.text, max_parts)
    if len(parts) < 2:
        logger.info("Narrative outline gave %d parts; researching it in one call.", len(parts))
        return None

    done = [0]
    lock = threading.Lock()

    def one(index: int) -> Tuple[List[DatedItem], List[GroundedAnswer], dict]:
        usage.start()
        usage.stage("chase")
        prompt = part_prompt(title, context, spec, parts, index)
        answers: List[GroundedAnswer] = []
        items: List[DatedItem] = []
        # Asked twice at most: an answer that could not be read is the model's off moment,
        # not a fact about the part.
        for _ in range(2):
            try:
                answer = search(prompt)
            except Exception as exc:  # noqa: BLE001 - one part's failure is logged, not fatal
                logger.warning("Narrative part %d failed: %s", index + 1, exc)
                continue
            answers.append(answer)
            items = parse_dated_list(answer.text or "")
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
    items = join_parts([(parts[i], r[0]) for i, r in enumerate(results)])
    return items, answers
