"""A Narrative chronology is outlined into the story's parts, and each part researched in
its own call, so the whole story comes back at one level of detail. Every grounded call
answers in notes, and a second call with no search turns the notes into JSON.

The failures this pins: one call asked to write a whole story listed its opening scene by
scene and summarized the rest; and grounded calls that asked for JSON wrote it from memory
without searching once.
"""
from __future__ import annotations

import json
import re

import pytest

from phansora.products.chrono_origin.models import ResearchSpec, TraceRequest
from phansora.products.chrono_origin.pipeline import narrative
from phansora.products.chrono_origin.pipeline import orchestrator as orch
from phansora.shared.ai.research import GroundedAnswer

OUTLINE = [
    {"part": "The beginning", "passages": "Book 1, chapters 1-2", "begins": "A", "ends": "B"},
    {"part": "The journey", "passages": "Book 1, chapters 3-5", "begins": "C", "ends": "D"},
    {"part": "The end", "passages": "Book 2", "begins": "E", "ends": "F"},
]
EVENTS = {
    1: [{"title": "A", "date": ""}, {"title": "B", "date": ""}],
    # The part after repeats the event its neighbor ended with.
    2: [{"title": "B", "date": ""}, {"title": "C", "date": ""}, {"title": "D", "date": ""}],
    3: [{"title": "E", "date": ""}, {"title": "F", "date": ""}],
}


class StoryClient:
    """Search answers in notes; shaping reads the notes back into JSON."""

    def __init__(self, outline=OUTLINE, events=EVENTS, fail=()):
        self.searches, self.shaped = [], []
        self.outline, self.events, self.fail = outline, events, set(fail)

    def grounded_search(self, prompt):
        self.searches.append(prompt)
        if "divide that story into its consecutive parts" in prompt:
            return GroundedAnswer(text="notes: outline", citations=[], queries=["outline"])
        found = re.search(r"part (\d+) of \d+", prompt)
        n = int(found.group(1)) if found else 0
        if n in self.fail:
            return GroundedAnswer(text="", citations=[], queries=[])
        return GroundedAnswer(text=f"notes: part {n}", citations=[{"url": f"https://x.test/{n}"}],
                              queries=[f"part {n}"])

    def reason_json(self, prompt, use_reasoning_model=True):
        self.shaped.append(prompt)
        assert not use_reasoning_model
        notes = prompt.rsplit("THE NOTES:", 1)[1].strip()
        if notes == "notes: outline":
            return {"events": self.outline}
        return {"events": self.events.get(int(notes.rsplit(" ", 1)[1]), [])}


NARRATIVE = {"kind": "chronology", "perspectives": ["narrative"], "sequence": "narrative"}


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(orch, "get_cached", lambda *a, **k: None)
    monkeypatch.setattr(orch, "save_cached", lambda *a, **k: None)

    def go(client, research=NARRATIVE):
        req = TraceRequest(title="The Voyage", research=ResearchSpec(**research))
        return orch.TraceOrchestrator(client=client).run(req)

    return go


def titles(trace):
    return [trace.origin.source_title] + [e.source_title for e in trace.timeline]


def test_each_part_is_researched_in_its_own_call_and_joined_in_story_order(run):
    client = StoryClient()
    trace = run(client)
    assert len(client.searches) == 4 and len(client.shaped) == 4
    assert titles(trace) == ["A", "B", "C", "D", "E", "F"]
    # Each card is labeled with the part of the story it belongs to.
    assert [e.era_label for e in trace.timeline] == ["The beginning", "The journey", "The journey",
                                                     "The end", "The end"]
    assert {c.url for c in trace.citations} == {"https://x.test/1", "https://x.test/2", "https://x.test/3"}


def test_no_search_asks_for_json_and_the_shaping_call_does_no_research(run):
    client = StoryClient()
    run(client)
    for prompt in client.searches:
        assert "JSON array" not in prompt and '"title":' not in prompt
    assert "ANSWER IN NOTES, NOT JSON" in client.searches[1]
    for prompt in client.shaped:
        assert "Use only what the notes say" in prompt and "web search" not in prompt
    # The part's shaping call carries the chronology's own fields.
    assert '"passage":' in client.shaped[1] and '"placement":' in client.shaped[1]


def test_a_part_prompt_carries_the_whole_narrative_prompt_and_its_bounds(run):
    client = StoryClient()
    run(client)
    middle = next(p for p in client.searches if "part 2 of 3" in p)
    assert "NOT EVERY PASSAGE IS AN EVENT" in middle and "TRANSITIONS ARE EVENTS" in middle
    assert '"The journey"' in middle and "Book 1, chapters 3-5" in middle
    assert 'The part before it ends with "B"' in middle
    assert 'The part after it begins with "E"' in middle


def test_a_part_that_comes_back_empty_is_asked_again_then_left_out(run):
    client = StoryClient(fail={2})
    trace = run(client)
    assert sum("part 2 of 3" in p for p in client.searches) == 2
    assert titles(trace) == ["A", "B", "E", "F"]


def test_a_story_that_cannot_be_outlined_is_researched_as_one_part(run):
    client = StoryClient(outline=[{"part": "All of it"}], events={0: EVENTS[3] + EVENTS[1]})
    trace = run(client)
    assert len(client.searches) == 2
    assert "THIS PART OF THE STORY" not in client.searches[1]
    assert "ANSWER IN NOTES, NOT JSON" in client.searches[1]
    assert titles(trace) == ["E", "F", "A", "B"]


def test_a_dated_chronology_is_still_one_call_with_no_shaping(run):
    client = StoryClient()
    client.grounded_search = lambda prompt, c=client: (
        c.searches.append(prompt), GroundedAnswer(text=json.dumps(EVENTS[1]), citations=[], queries=[]))[1]
    run(client, research={"kind": "chronology", "perspectives": ["historical"], "sequence": "historical"})
    assert len(client.searches) == 1 and client.shaped == []


def test_the_outline_is_read_leniently_and_capped():
    data = {"parts": [{"part": " One "}, {"nope": 1}, "x", {"part": "Two"}, {"part": "Three"}]}
    assert [p.name for p in narrative.parse_outline(data, max_parts=2)] == ["One", "Two"]
    assert narrative.parse_outline({}, max_parts=5) == []
    assert [p.name for p in narrative.parse_outline([{"part": "Bare"}], max_parts=5)] == ["Bare"]


def test_the_prompts_name_no_story():
    spec = ResearchSpec(**NARRATIVE)
    for prompt in (narrative.outline_prompt("X", None), narrative.outline_shape_prompt("n"),
                   narrative.part_prompt("X", None, spec, [narrative.Part()], 0),
                   narrative.part_shape_prompt(spec, "n")):
        for word in ("Jesus", "Gospel", "Luke", "Bethlehem"):
            assert word not in prompt
