"""Checking and mending a Sketchbook plan before it goes back to the studio.

The model casts the characters, picks each scene from the studio's kit and ties scene
starts and moments to word indices. Here, against the words and the kit sent with the
request:

  - scene 0 starts at word 0; starts are in range and strictly increasing;
  - a scene shorter than MIN_SCENE_SEC joins its neighbor; past ``max_scenes``, the
    shortest scenes join theirs;
  - every name a scene uses is the kit's, the cast's or a designed prop's;
  - a moment's word lies inside its own scene;
  - phrases cover every word once, in order (geometric_plan.check_phrases).

What the model should hear about (an unknown setting, a cast member nobody cast) comes back
as ``problems`` for one retry; on the final attempt it is dropped instead. The studio's own
check (schema.js cleanPlan) cleans every value after this one.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .geometric_plan import MIN_SCENE_SEC, Words, _whole, check_phrases


def _ids(items: Any) -> set:
    out = set()
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            out.add(item["id"])
        elif isinstance(item, str):
            out.add(item)
    return out


def check_plan(
    raw: Any,
    words: Words,
    kit: Dict[str, Any],
    *,
    max_scenes: int,
    final: bool,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """``(plan, [])`` when the answer is usable, mended; ``(None, problems)`` when not."""
    scenes = raw.get("scenes") if isinstance(raw, dict) else None
    if not isinstance(scenes, list) or not scenes:
        return None, ['The answer has no scenes. Answer {"cast": [...], "props": [...], "scenes": [...], "phrases": [...]}.']

    cast = [c for c in raw.get("cast") or [] if isinstance(c, dict) and isinstance(c.get("id"), str)]
    designed = [p for p in raw.get("props") or [] if isinstance(p, dict) and isinstance(p.get("id"), str)]
    cast_ids = {c["id"] for c in cast}
    settings = _ids(kit.get("settings"))
    props = _ids(kit.get("props")) | {p["id"] for p in designed}

    problems: List[str] = []
    picked: List[Dict[str, Any]] = []
    for i, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            continue
        start = _whole(scene.get("start_word"))
        if start is None:
            problems.append(f"Scene {i} has no start_word.")
            continue
        if scene.get("setting") not in settings:
            problems.append(f"Scene {i} uses the setting '{scene.get('setting')}', which is not in the kit.")
        for entry in scene.get("cast") or []:
            who = entry.get("who") if isinstance(entry, dict) else None
            if who not in cast_ids:
                problems.append(f"Scene {i} has '{who}' in it, who is not in the cast. Add them to the cast or leave them out.")
        for entry in scene.get("props") or []:
            prop = entry.get("prop") if isinstance(entry, dict) else None
            if prop not in props:
                problems.append(f"Scene {i} uses the prop '{prop}', which is neither in the kit nor designed in props.")
        picked.append({**scene, "start_word": min(max(start, 0), len(words) - 1)})
    if not picked:
        return None, problems or ["The answer has no usable scenes."]
    if problems and not final:
        return None, problems

    picked.sort(key=lambda s: s["start_word"])
    ordered: List[Dict[str, Any]] = []
    for scene in picked:
        if ordered and scene["start_word"] == ordered[-1]["start_word"]:
            continue
        ordered.append(scene)
    ordered[0]["start_word"] = 0
    ordered = _join_short(ordered, words, max_scenes)

    out = []
    for i, scene in enumerate(ordered):
        last = (ordered[i + 1]["start_word"] - 1) if i + 1 < len(ordered) else len(words) - 1
        out.append(_scene(scene, scene["start_word"], last, cast_ids, props, settings))
    return {"cast": cast, "props": designed, "scenes": out, "phrases": check_phrases(raw.get("phrases"), words)}, []


def _join_short(scenes: List[Dict[str, Any]], words: Words, max_scenes: int) -> List[Dict[str, Any]]:
    """Scenes too short to read, and any past the cap, join the scene before them."""
    def length(i: int) -> float:
        nxt = scenes[i + 1]["start_word"] if i + 1 < len(scenes) else None
        return words.span_sec(scenes[i]["start_word"], nxt)

    while len(scenes) > 1:
        lengths = [length(i) for i in range(len(scenes))]
        shortest = min(range(len(scenes)), key=lambda i: lengths[i])
        if lengths[shortest] >= MIN_SCENE_SEC and len(scenes) <= max_scenes:
            break
        # The first scene absorbs the second; any other is absorbed by the one before it.
        gone = 1 if shortest == 0 else shortest
        scenes = scenes[:gone] + scenes[gone + 1:]
    return scenes


def _scene(scene: Dict[str, Any], first: int, last: int, cast_ids: set, props: set, settings: set) -> Dict[str, Any]:
    """The scene with every name known and every word index inside it."""
    def inside(value: Any) -> Optional[int]:
        n = _whole(value)
        return n if n is not None and first <= n <= last else None

    out = dict(scene)
    if out.get("setting") not in settings:
        out["setting"] = "void"
    cast = []
    for entry in scene.get("cast") or []:
        if not isinstance(entry, dict) or entry.get("who") not in cast_ids:
            continue
        entry = dict(entry)
        change = entry.get("change")
        if isinstance(change, dict):
            wi = inside(change.get("word_index"))
            if wi is None:
                entry.pop("change", None)
            else:
                entry["change"] = {**change, "word_index": wi}
        cast.append(entry)
    out["cast"] = cast
    out["props"] = [p for p in scene.get("props") or [] if isinstance(p, dict) and p.get("prop") in props]
    effects = []
    for e in scene.get("effects") or []:
        if not isinstance(e, dict):
            continue
        e = dict(e)
        if "word_index" in e:
            wi = inside(e.get("word_index"))
            if wi is None:
                e.pop("word_index")
            else:
                e["word_index"] = wi
        effects.append(e)
    out["effects"] = effects
    return out
