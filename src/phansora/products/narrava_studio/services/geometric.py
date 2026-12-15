"""Geometric narration videos: the AI plans and designs, and never writes code.

  plan_geometric  the narration's words + the form library -> scenes and caption phrases
  design_form     a description -> one composed form, pure data from fixed primitives

Both ask Anthropic for JSON (llm.geometry_json), check the answer (geometric_plan,
geometry_schema), and ask once more with what was wrong. A second bad answer is a
GeometryFailed. The studio draws everything itself; nothing here is ever run.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import llm
from .geometric_plan import Words, check_plan
from .geometry_schema import ANIMS, COLORS, SHAPE_ARGS, SHAPES, check_form

logger = logging.getLogger("narrava-studio")

# Output ceilings. The plan's phrases cover every word, so a long narration needs room;
# thinking counts against the same budget.
_PLAN_MAX_TOKENS = 32000
_FORM_MAX_TOKENS = 16000


class GeometryFailed(ValueError):
    """The model's answer was unusable twice. ``problems`` says how, for the log."""

    def __init__(self, what: str, problems: List[str]) -> None:
        super().__init__(f"{what}: " + " | ".join(problems[:8]))
        self.problems = problems


def ask_twice(
    what: str,
    system: str,
    user: str,
    max_tokens: int,
    check: Callable[[Any, bool], Tuple[Optional[Any], List[str]]],
    *,
    model_var: str = llm.GEOMETRY_MODEL_VAR,
) -> Any:
    """Ask, check, and ask once more with the problems listed. Sketchbook's plan uses it
    too (sketchbook.py), with its own model."""
    problems: List[str] = []
    for attempt in range(2):
        final = attempt == 1
        prompt = user if not problems else user + _feedback(problems)
        try:
            raw = llm.geometry_json(system, prompt, max_output_tokens=max_tokens, model_var=model_var)
        except ValueError as exc:
            problems = [f"The answer could not be read as JSON ({exc}). Answer with one JSON object only."]
            continue
        result, problems = check(raw, final)
        if not problems:
            return result
        logger.warning("%s: attempt %d had problems: %s", what, attempt + 1, problems[:5])
    raise GeometryFailed(what, problems)


def _feedback(problems: List[str]) -> str:
    lines = "\n".join(f"- {p}" for p in problems[:20])
    return f"\n\nYour previous answer could not be used:\n{lines}\nAnswer again, fixing every point."


# ── The plan ─────────────────────────────────────────────────────────────────
_PLAN_SYSTEM = """You plan a sacred-geometry video for a spoken narration. The video shows \
one geometric figure at a time, glowing over a dark ground, while the narration plays and \
its words appear as caption cards.

You choose, from a fixed library of forms:
1. SCENES. Cut where the meaning, the mental image, turns: a visual beat, typically 4-12 \
seconds long (one reference video had 15 scenes over 134 seconds). Never cut mid-thought. \
Every scene starts on a word, given by its index.
2. A FORM for each scene, whose symbolism fits what the words in that scene say. Use only \
the ids in the catalog. Never use the same form for two neighboring scenes, and vary the \
forms across the whole video rather than returning to a favorite.
3. MOMENTS. Each form lists moments (a seed of light, an eye opening). Tie each moment you \
use to the index of the word that should set it off: the word that names or turns the \
image. A moment's word must lie inside its own scene.
4. PARAMS. Optionally set a form's params, within their min and max, where a value other \
than the default serves the words. Leave the rest out.
5. PHRASES. Group every word into caption cards by meaning, 2-8 words each, as \
[first_word_index, last_word_index]. The phrases cover every word exactly once, in order, \
and never run awkwardly across the end of a sentence.

Answer with one JSON object and nothing else:
{"scenes": [{"start_word": 0, "title": "a short title", "form": "<catalog id>", \
"params": {"<name>": 1.0}, "moments": {"<moment id>": 12}, "why": "the words -> the image"}], \
"phrases": [[0, 3], [4, 9]]}"""


def plan_geometric(
    words: List[Any],
    duration_sec: float,
    theme: str,
    forms: List[Dict[str, Any]],
    *,
    max_scenes: int = 24,
) -> Dict[str, Any]:
    """The narration's measured words and the form library -> ``{"scenes", "phrases"}``.

    Every position is a word index; the studio turns them into seconds from the audio."""
    timed = Words(words, duration_sec)
    catalog = {f["id"]: f for f in forms}
    user = _plan_prompt(timed, theme, forms, max_scenes)
    return ask_twice(
        "Geometric plan", _PLAN_SYSTEM, user, _PLAN_MAX_TOKENS,
        lambda raw, final: check_plan(raw, timed, catalog, max_scenes=max_scenes, final=final),
    )


def _plan_prompt(words: Words, theme: str, forms: List[Dict[str, Any]], max_scenes: int) -> str:
    catalog = json.dumps(
        [
            {k: f.get(k) for k in ("id", "name", "description", "tags", "moments", "params")}
            for f in forms
        ],
        ensure_ascii=False,
    )
    numbered = "\n".join(
        f"{i}\t{w}\t{s:.2f}" for i, (w, s) in enumerate(zip(words.text, words.starts))
    )
    return (
        f"Theme: {theme}\n"
        f"Narration length: {words.duration:.1f} seconds, {len(words)} words.\n"
        f"At most {max_scenes} scenes.\n\n"
        f"Form catalog (JSON):\n{catalog}\n\n"
        f"The words, one per line as index<TAB>word<TAB>start second:\n{numbered}"
    )


# ── A new form ───────────────────────────────────────────────────────────────
_SHAPE_NOTES = {
    "circle": "a circle",
    "ngon": "a regular polygon of n sides",
    "star": "a star polygon {n/step}: n points joined every step-th point",
    "flowerOfLife": "the Flower of Life: overlapping circles in hexagonal rings",
    "seedOfLife": "the Seed of Life: seven overlapping circles",
    "metatron": "Metatron's Cube: thirteen circles, every center joined by a line",
    "vesica": "the vesica piscis: two circles through each other's centers",
    "hexagram": "two interlaced triangles",
    "cube": "a 3-D cube in wireframe, turned by tilt",
    "tesseract": "a 4-D hypercube in wireframe, turned by tilt",
    "lemniscate": "the infinity figure-eight",
    "spiral": "a spiral of a number of turns",
    "labyrinth": "a classical labyrinth of concentric rings",
    "rays": "rays out from the center; inner is where they start, as a fraction of size",
    "eye": "an eye; open is how far it is open, 0 to 1",
    "grid": "a lattice of rings around the center",
    "dot": "a point of light",
    "orb": "a soft blurred sphere of light",
}
_ANIM_NOTES = {
    "drawIn": "the lines draw themselves on",
    "fadeIn": "fades in",
    "fadeOut": "fades out",
    "spin": "turns; amount is turns per duration, negative turns the other way",
    "grow": "scales up from nothing; amount is the scale it reaches",
    "shrink": "scales down to nothing",
    "converge": "assembles from pieces spread outward",
    "dissolve": "breaks into drifting particles",
    "pulse": "brightens and swells with the voice",
    "orbit": "travels in a circle around the center; amount is the radius",
    "flare": "a burst of light",
    "trace": "a light runs along the path with a tail",
}


def _form_system() -> str:
    shapes = "\n".join(
        f"- {name}: {_SHAPE_NOTES[name]}"
        + (
            " (args: " + ", ".join(f"{a} {lo:g}-{hi:g}" for a, (lo, hi, _w) in SHAPE_ARGS[name].items()) + ")"
            if name in SHAPE_ARGS else ""
        )
        for name in SHAPES
    )
    anims = "\n".join(f"- {name}: {_ANIM_NOTES[name]}" for name in ANIMS)
    colors = ", ".join(COLORS)
    return f"""You design one sacred-geometry figure for a narration video, as data. The \
studio draws it from fixed primitives; you write no code. Make it striking, balanced and \
symmetric, in the spirit of the theme, and fitting the words it accompanies.

A form is a stack of layers (1-24), drawn in order, each one primitive shape:
{shapes}

Every layer: "shape"; "args" (only the shape's own, listed above); "size" 0.05-1.6 in units \
of the figure's radius (default 1); "at" [x, y], each -1.5 to 1.5 (default [0, 0], the \
center); "color" one of the theme's palette names: {colors} (names only, never a hex \
value); "width" line width 0.5-6 (default 2); "alpha" 0-1 (default 1); "spin" radians per \
second -1 to 1 (default 0); "tilt" -3.2 to 3.2 (cube and tesseract only); "anims" up to 6.

Each animation: "type" one of:
{anims}
"from" is when it begins: "start", "end", or the id of one of the form's moments; "dur" \
seconds 0.1-20 (default 1.5); "amount" optional, -5 to 5.

"moments" (up to 6) are the beats a narration can set off, such as the eye opening: \
{{"id": "lowercase-with-hyphens", "label": "a short label"}}. Every moment should set off \
at least one animation.

Answer with one JSON object and nothing else:
{{"name": "up to 60 characters", "description": "up to 300 characters", "tags": ["up to 8"], \
"moments": [{{"id": "open", "label": "Gates open"}}], "layers": [{{"shape": "ngon", \
"args": {{"n": 7}}, "size": 0.9, "color": "primary", "anims": [{{"type": "drawIn", \
"from": "start", "dur": 2.5}}, {{"type": "dissolve", "from": "open", "dur": 2}}]}}]}}"""


def design_form(description: str, theme: str, words: str = "") -> Dict[str, Any]:
    """A description (and the scene's words, if any) -> one composed form, checked."""
    user = f"Theme: {theme}\nDesign this form: {description.strip()}"
    if words.strip():
        user += f"\n\nThe narration it accompanies:\n{words.strip()}"

    def check(raw: Any, _final: bool) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        # Tolerate the form wrapped as {"form": {...}}.
        if isinstance(raw, dict) and "layers" not in raw and isinstance(raw.get("form"), dict):
            raw = raw["form"]
        return check_form(raw)

    return ask_twice("Form design", _form_system(), user, _FORM_MAX_TOKENS, check)
