"""Checking and mending a geometric plan before it goes back to the studio.

The model chooses where scenes cut (as word indices), which library form each scene uses,
and which word sets off each of the form's moments; the audio decides when. Everything it
answers is checked here against the narration's words and the form catalog:

  - scene 0 starts at word 0; starts are in range and strictly increasing;
  - a scene shorter than MIN_SCENE_SEC joins its neighbor;
  - neighbors never use the same form (a repeat is one continuous scene);
  - params are the form's own, clamped; moments are the form's own, on a word of the scene;
  - phrases cover every word once, in order, at most MAX_PHRASE_WORDS each.

What cannot be mended (no scenes, an unknown form) and what the model should hear about
(the same form twice in a row) come back as ``problems``, for one retry with feedback.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

MIN_SCENE_SEC = 3.0
MAX_PHRASE_WORDS = 8
# A rebuilt phrase is at most this long: a little under the cap, so a long sentence splits
# into even pieces rather than a full card and a stub.
REBUILT_PHRASE_WORDS = 7
_SENTENCE_END = (".", "!", "?", ";", ":", "…")


class Words:
    """The narration's measured words, by index."""

    def __init__(self, words: Sequence[Any], duration_sec: float) -> None:
        self.text = [str(_get(w, "w")) for w in words]
        self.starts = [float(_get(w, "s")) for w in words]
        self.ends = [float(_get(w, "e")) for w in words]
        self.duration = max(float(duration_sec), self.ends[-1] if self.ends else 0.0)

    def __len__(self) -> int:
        return len(self.text)

    def span_sec(self, start: int, next_start: Optional[int]) -> float:
        end = self.starts[next_start] if next_start is not None else self.duration
        return end - self.starts[start]


def _get(word: Any, key: str) -> Any:
    return word[key] if isinstance(word, dict) else getattr(word, key)


def _whole(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(round(number)) if math.isfinite(number) else None


def check_plan(
    raw: Any,
    words: Words,
    forms: Dict[str, Any],
    *,
    max_scenes: int,
    final: bool,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """``(plan, [])`` when the answer is usable, mended; ``(None, problems)`` when not.

    ``forms`` maps a form id to its catalog entry (``params`` and ``moments``). On the
    ``final`` attempt a repeated form is mended (the two scenes become one) instead of
    being sent back as a problem.
    """
    scenes = raw.get("scenes") if isinstance(raw, dict) else None
    if not isinstance(scenes, list) or not scenes:
        return None, ['The answer has no scenes. Answer {"scenes": [...], "phrases": [...]}.']

    problems: List[str] = []
    picked: List[Dict[str, Any]] = []
    for i, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            continue
        start = _whole(scene.get("start_word"))
        form = scene.get("form")
        if start is None:
            problems.append(f"Scene {i} has no start_word.")
            continue
        if form not in forms:
            problems.append(f"Scene {i} uses the form '{form}', which is not in the catalog. Use a catalog id.")
            continue
        picked.append({**scene, "start_word": min(max(start, 0), len(words) - 1)})
    if not picked and not problems:
        problems.append("The answer has no usable scenes.")
    if problems:
        return None, problems

    # In order, one scene per start, the first at word 0.
    picked.sort(key=lambda s: s["start_word"])
    ordered: List[Dict[str, Any]] = []
    for scene in picked:
        if ordered and scene["start_word"] == ordered[-1]["start_word"]:
            continue
        ordered.append(scene)
    ordered[0]["start_word"] = 0

    repeats = [
        f"Scenes starting at words {a['start_word']} and {b['start_word']} both use '{a['form']}'. "
        "Neighbors must use different forms; join them into one scene or pick another form."
        for a, b in zip(ordered, ordered[1:]) if a["form"] == b["form"]
    ]
    if repeats and not final:
        return None, repeats

    ordered = _join_repeats(_join_short(ordered, words))
    while len(ordered) > max_scenes:
        ordered = _join_repeats(_drop_shortest(ordered, words))

    out = []
    for i, scene in enumerate(ordered):
        last = (ordered[i + 1]["start_word"] - 1) if i + 1 < len(ordered) else len(words) - 1
        out.append(_scene(scene, forms[scene["form"]], words, last))
    return {"scenes": out, "phrases": check_phrases(raw.get("phrases"), words)}, []


def _bounds(scenes: List[Dict[str, Any]], i: int) -> Tuple[int, Optional[int]]:
    return scenes[i]["start_word"], scenes[i + 1]["start_word"] if i + 1 < len(scenes) else None


def _remove(scenes: List[Dict[str, Any]], i: int) -> List[Dict[str, Any]]:
    """Scene i goes; its words join the scene before it (or, for the first, the next)."""
    if i == 0:
        nxt = {**scenes[1], "start_word": 0}
        return [nxt] + scenes[2:]
    return scenes[:i] + scenes[i + 1:]


def _join_short(scenes: List[Dict[str, Any]], words: Words) -> List[Dict[str, Any]]:
    while len(scenes) > 1:
        short = [
            i for i in range(len(scenes))
            if words.span_sec(*_bounds(scenes, i)) < MIN_SCENE_SEC
        ]
        if not short:
            break
        scenes = _remove(scenes, short[0])
    return scenes


def _drop_shortest(scenes: List[Dict[str, Any]], words: Words) -> List[Dict[str, Any]]:
    i = min(range(len(scenes)), key=lambda k: words.span_sec(*_bounds(scenes, k)))
    return _remove(scenes, i)


def _join_repeats(scenes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The same form twice in a row is one continuous scene: the first goes on."""
    out: List[Dict[str, Any]] = []
    for scene in scenes:
        if out and out[-1]["form"] == scene["form"]:
            continue
        out.append(scene)
    return out


def _scene(scene: Dict[str, Any], form: Dict[str, Any], words: Words, last: int) -> Dict[str, Any]:
    start = scene["start_word"]
    params: Dict[str, float] = {}
    raw_params = scene.get("params") if isinstance(scene.get("params"), dict) else {}
    for name, spec in (form.get("params") or {}).items():
        value = raw_params.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        lo, hi = sorted((float(spec["min"]), float(spec["max"])))
        params[name] = min(hi, max(lo, float(value)))
    moments: Dict[str, int] = {}
    raw_moments = scene.get("moments") if isinstance(scene.get("moments"), dict) else {}
    for moment in form.get("moments") or []:
        index = _whole(raw_moments.get(moment["id"]))
        if index is not None:
            moments[moment["id"]] = min(max(index, start), last)
    title = scene.get("title") if isinstance(scene.get("title"), str) else ""
    why = scene.get("why") if isinstance(scene.get("why"), str) else ""
    return {
        "start_word": start,
        "title": title.strip()[:80] or " ".join(words.text[start:min(last, start + 5) + 1])[:80],
        "form": scene["form"],
        "params": params,
        "moments": moments,
        "why": why.strip()[:400],
    }


def check_phrases(raw: Any, words: Words) -> List[List[int]]:
    """The model's caption phrases if they cover every word once, in order; a phrase over
    the cap is split. Anything else is rebuilt from the words' own punctuation."""
    pairs: List[Tuple[int, int]] = []
    expect = 0
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return rebuild_phrases(words)
        first, last = _whole(item[0]), _whole(item[1])
        if first != expect or last is None or last < first:
            return rebuild_phrases(words)
        pairs.append((first, last))
        expect = last + 1
    if expect != len(words):
        return rebuild_phrases(words)
    out: List[List[int]] = []
    for first, last in pairs:
        if last - first + 1 > MAX_PHRASE_WORDS:
            out.extend(_even_chunks(first, last))
        else:
            out.append([first, last])
    return out


def rebuild_phrases(words: Words) -> List[List[int]]:
    """Sentences, each cut into even pieces of at most REBUILT_PHRASE_WORDS."""
    out: List[List[int]] = []
    first = 0
    for i, word in enumerate(words.text):
        if i == len(words) - 1 or word.rstrip("\"'”’)»]").endswith(_SENTENCE_END):
            out.extend(_even_chunks(first, i))
            first = i + 1
    return out


def _even_chunks(first: int, last: int) -> List[List[int]]:
    count = last - first + 1
    pieces = math.ceil(count / REBUILT_PHRASE_WORDS)
    out, at = [], first
    for k in range(pieces):
        size = count // pieces + (1 if k < count % pieces else 0)
        out.append([at, at + size - 1])
        at += size
    return out
