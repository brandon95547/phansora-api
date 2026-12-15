"""Sketchbook videos: a narration or a song, drawn as a hand-painted picture book.

  plan_sketchbook  the measured words + the studio's kit -> cast, scenes, new props, phrases

The studio sends its kit (every setting, prop, pose, expression, effect and camera move it
can draw, from sketchbook/schema.js kitForPlanner) with each request, so this module never
keeps a second copy of it. The model casts the characters once (builder settings, so each
one looks the same all through), plans each scene from the kit, and may design a prop the
kit lacks as data: closed outlines in palette colors. Nothing here is ever run; the studio
checks the plan again (schema.js cleanPlan) before it draws a line of it.

The answer is checked here (sketchbook_plan.check_plan) and asked for once more with what
was wrong (geometric.ask_twice), on Anthropic, NARRAVA_SKETCH_MODEL else ANTHROPIC_MODEL.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from . import llm
from .geometric import ask_twice
from .geometric_plan import Words
from .sketchbook_plan import check_plan

# The cast, every scene's picture and the phrases: a long narration needs room, and
# thinking counts against the same budget.
_PLAN_MAX_TOKENS = 48000

_PLAN_SYSTEM = """You plan a hand-drawn video for a narration or a song: a picture book in \
watercolor and ink, one scene at a time, while the voice plays and its words appear as \
caption cards. You draw only with the KIT you are given; you never write code.

1. CAST. Decide who appears: at most 8 characters, each an object with an "id" (short, \
kebab-case) and settings from kit.character (age, body, build, skin, hair, hairColor, \
facialHair, top, topColor, bottom, bottomColor, shoes, headwear, headwearColor, \
accessories, accentColor), every value one of the listed choices. A character keeps these \
settings all through the video, so choose them to be recognizable. Dress people for their \
time and place (robes, tunics, mantles, laurels and crowns for the ancient world). When \
the words are about ideas rather than people, cast a narrator or a thinker who carries \
them. Portray sacred and historical figures simply and respectfully. Never make a \
character look like a real living person.
2. SCENES. Cut where the mental image turns: a visual beat, usually 4-10 seconds. Never \
cut mid-thought. Every scene starts on a word, given by its index ("start_word"), the \
first at 0. Each scene has: "title" (short), "setting" (a kit setting id), "time" and \
"weather" (from the kit), "camera": {"move": a kit camera move, "focus": a cast id or \
omitted}, "cast": at most 4 entries {"who", "pose", "expression", "facing", "x" (-1 left \
.. 1 right), "depth" (far, mid or near), "move" (a kit cast move), and optionally "change": \
{"word_index", "pose", "expression"} for a turn on a word inside the scene}, "props": at \
most 6 {"prop" (a kit prop id or one you designed), "x", "depth", "lift" (0..1, for \
floating things), "held_by" (a cast id in the scene, optional)}, and "effects": at most 4 \
{"effect" (a kit effect), "on" (a cast id, for tears, glow or fire in the hands), \
"word_index" (optional: the word that sets it off), "amount" (0.1..1)}.
3. MEANING. Show what the words say. Abstract ideas become pictures the kit can draw: a \
word's meaning as an open book or scroll in someone's hands, light as light-rays or a \
glow, a star at dawn for the morning star, darkness for evil or despair, a fall as a \
character who falls. Vary settings, framing (depth) and camera moves; do not repeat the \
same picture in neighboring scenes. Keep people in the middle of the frame (x within \
-0.6..0.6) unless the scene is about distance.
4. NEW PROPS. Only when a scene truly needs an object the kit lacks, design it in "props": \
{"id", "name", "describe", "height" (in units where an adult is 1000), "float" (true for \
things in the air), "parts": [...]} with at most 14 parts back to front, each \
{"pts": [[x, y], ...] (3-40 points, a closed outline) or "ellipse": [cx, cy, rx, ry], \
"color" (a kit color name), optional "color2", "sharp", "lines" (inner ink lines)}. \
Coordinates: 100 units = the prop's height, its base at (0, 0), y from -100 (top) to 0. \
Keep shapes simple and recognizable. At most 12 new props.
5. PHRASES. Group every word into caption cards by meaning, 2-8 words each, as \
[first_word_index, last_word_index]. The phrases cover every word exactly once, in order.

Answer with one JSON object and nothing else:
{"cast": [...], "props": [...], "scenes": [...], "phrases": [[0, 3], [4, 9]]}"""


def plan_sketchbook(
    words: List[Any],
    duration_sec: float,
    kit: Dict[str, Any],
    *,
    max_scenes: int = 24,
) -> Dict[str, Any]:
    """The measured words and the kit -> ``{"cast", "props", "scenes", "phrases"}``.

    Every position is a word index; the studio turns them into seconds from the audio."""
    timed = Words(words, duration_sec)
    user = _plan_prompt(timed, kit, max_scenes)
    return ask_twice(
        "Sketchbook plan", _PLAN_SYSTEM, user, _PLAN_MAX_TOKENS,
        lambda raw, final: check_plan(raw, timed, kit, max_scenes=max_scenes, final=final),
        model_var=llm.SKETCH_MODEL_VAR,
    )


def _plan_prompt(words: Words, kit: Dict[str, Any], max_scenes: int) -> str:
    numbered = "\n".join(
        f"{i}\t{w}\t{s:.2f}" for i, (w, s) in enumerate(zip(words.text, words.starts))
    )
    return (
        f"Length: {words.duration:.1f} seconds, {len(words)} words.\n"
        f"At most {max_scenes} scenes.\n\n"
        f"The kit (JSON):\n{json.dumps(kit, ensure_ascii=False)}\n\n"
        f"The words, one per line as index<TAB>word<TAB>start second:\n{numbered}"
    )
