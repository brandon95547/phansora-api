"""Narrava's Sketchbook video: the plan's checks and mends, the retry with feedback, the
model it asks for, and the route. The model is stubbed at llm.geometry_json."""
from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi", reason="fastapi not installed on this host")

from fastapi.testclient import TestClient  # noqa: E402

from phansora.products.narrava_studio import server  # noqa: E402
from phansora.products.narrava_studio.services import llm, sketchbook  # noqa: E402

# 40 words, one a second; a sentence ends every 10 words.
WORDS = [
    {"w": f"word{i}{'.' if i % 10 == 9 else ''}", "s": float(i), "e": i + 0.8}
    for i in range(40)
]
KIT = {
    "settings": [{"id": "meadow", "describe": "hills"}, {"id": "night-sky", "describe": "stars"}, {"id": "void", "describe": "paper"}],
    "props": [{"id": "book", "describe": "a book"}, {"id": "star", "describe": "a star", "float": True}],
    "poses": ["stand", "kneel"],
}
CAST = [{"id": "reader", "age": "adult", "top": "robe"}]


@pytest.fixture
def model(monkeypatch):
    """Answers each call with the next queued answer; keeps prompts and model variables."""
    asked: list[tuple[str, str]] = []
    answers: list = []

    def fake(system, user, *, max_output_tokens, model_var=llm.GEOMETRY_MODEL_VAR):
        asked.append((user, model_var))
        return answers.pop(0)

    monkeypatch.setattr(llm, "geometry_json", fake)
    monkeypatch.setattr(llm, "geometry_configured", lambda: True)
    return asked, answers


def _scene(start, setting="meadow", **extra):
    return {"start_word": start, "title": f"t{start}", "setting": setting, **extra}


def _plan(**kw):
    return sketchbook.plan_sketchbook(WORDS, 40.0, KIT, max_scenes=kw.get("max_scenes", 24))


def test_a_good_plan_comes_back_with_its_cast_and_props(model):
    asked, answers = model
    star = {"id": "lute", "name": "Lute", "height": 300, "parts": [{"ellipse": [0, -40, 30, 40], "color": "tan"}]}
    answers.append({
        "cast": CAST, "props": [star],
        "scenes": [_scene(0, cast=[{"who": "reader", "pose": "kneel"}], props=[{"prop": "lute"}]), _scene(15, "night-sky")],
        "phrases": [[i, i + 4] for i in range(0, 40, 5)],
    })
    out = _plan()
    assert [s["start_word"] for s in out["scenes"]] == [0, 15]
    assert out["cast"] == CAST and out["props"] == [star]
    assert out["scenes"][0]["props"] == [{"prop": "lute"}]
    user, model_var = asked[0]
    assert model_var == llm.SKETCH_MODEL_VAR
    assert "0\tword0\t0.00" in user and '"night-sky"' in user


def test_unknown_names_go_back_once_then_are_dropped(model):
    asked, answers = model
    bad = {"cast": CAST, "scenes": [_scene(0, "mars", cast=[{"who": "ghost"}], props=[{"prop": "laser"}])]}
    answers.extend([bad, bad])
    out = _plan()
    assert len(asked) == 2
    second = asked[1][0]
    assert "'mars'" in second and "'ghost'" in second and "'laser'" in second
    scene = out["scenes"][0]
    assert scene["setting"] == "void" and scene["cast"] == [] and scene["props"] == []


def test_word_moments_outside_their_scene_are_dropped(model):
    _asked, answers = model
    answers.append({"cast": CAST, "scenes": [
        _scene(0, cast=[{"who": "reader", "change": {"word_index": 30, "pose": "kneel"}}],
               effects=[{"effect": "glow", "word_index": 3}, {"effect": "rain", "word_index": 25}]),
        _scene(20),
    ]})
    first = _plan()["scenes"][0]
    assert "change" not in first["cast"][0]
    assert first["effects"] == [{"effect": "glow", "word_index": 3}, {"effect": "rain"}]


def test_short_scenes_and_scenes_past_the_cap_join_their_neighbors(model):
    _asked, answers = model
    answers.append({"cast": [], "scenes": [_scene(0), _scene(1), _scene(10), _scene(20), _scene(30)]})
    out = _plan(max_scenes=3)
    starts = [s["start_word"] for s in out["scenes"]]
    assert len(starts) == 3 and starts[0] == 0


def test_the_route_answers_and_checks_its_input(model):
    _asked, answers = model
    answers.append({"cast": CAST, "scenes": [_scene(0)]})
    api = TestClient(server.app)
    body = {"words": WORDS, "duration_sec": 40, "kit": KIT}
    r = api.post("/storyboard/sketchbook", json=body)
    assert r.status_code == 200 and r.json()["scenes"][0]["setting"] == "meadow"
    assert api.post("/storyboard/sketchbook", json={**body, "words": []}).status_code == 422


def test_without_a_key_the_route_answers_503(monkeypatch):
    monkeypatch.setattr(llm, "geometry_configured", lambda: False)
    r = TestClient(server.app).post("/storyboard/sketchbook", json={"words": WORDS, "duration_sec": 40, "kit": KIT})
    assert r.status_code == 503 and "DEEPSEEK_API_KEY" in r.json()["detail"]


def test_the_plan_asks_deepseek_with_thinking_and_reads_its_answer(monkeypatch):
    from phansora.shared.ai import deepseek

    sent = {}

    def fake_chat(**kw):
        sent.update(kw)
        return deepseek.ChatReply('```json\n{"scenes": []}\n```', "stop")

    monkeypatch.setattr(deepseek, "chat_sync", fake_chat)
    monkeypatch.setattr(deepseek, "api_key", lambda: "k")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setenv("NARRAVA_SKETCH_MODEL", "deepseek-v4-pro")
    out = llm.geometry_json("s", "u", max_output_tokens=900, model_var=llm.SKETCH_MODEL_VAR)
    assert out == {"scenes": []}
    assert sent["cfg"].model == "deepseek-v4-pro" and sent["disable_thinking"] is False and sent["json_mode"] is True


def test_a_cut_off_answer_is_sent_back(monkeypatch):
    from phansora.shared.ai import deepseek

    monkeypatch.setattr(deepseek, "chat_sync", lambda **kw: deepseek.ChatReply('{"scenes": [', "length"))
    monkeypatch.setattr(deepseek, "api_key", lambda: "k")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    with pytest.raises(ValueError):
        llm.geometry_json("s", "u", max_output_tokens=900)
