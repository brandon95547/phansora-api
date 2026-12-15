"""Narrava's geometric video: the plan's checks and mends, the composed-form schema, the
retry with feedback, and the routes. The model is stubbed at llm.geometry_json."""
from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi", reason="fastapi not installed on this host")

from fastapi.testclient import TestClient  # noqa: E402

from phansora.products.narrava_studio import server  # noqa: E402
from phansora.products.narrava_studio.services import geometric, llm  # noqa: E402
from phansora.products.narrava_studio.services.geometric_plan import Words, check_phrases, rebuild_phrases  # noqa: E402
from phansora.products.narrava_studio.services.geometry_schema import check_form  # noqa: E402

# 40 words, one a second; a sentence ends every 10 words.
WORDS = [
    {"w": f"word{i}{'.' if i % 10 == 9 else ''}", "s": float(i), "e": i + 0.8}
    for i in range(40)
]
FORMS = [
    {"id": "metatron", "name": "Metatron's Cube", "description": "unity", "tags": ["unity"],
     "moments": [{"id": "seed", "label": "Seed"}, {"id": "open", "label": "Eye opens"}],
     "params": {"spin": {"min": -0.2, "max": 0.2, "default": 0.04, "label": "Spin"}}},
    {"id": "flower", "name": "Flower of Life", "description": "creation", "tags": [],
     "moments": [], "params": {}},
    {"id": "cube", "name": "Converging Cube", "description": "structure", "tags": [],
     "moments": [{"id": "shroud", "label": "Shroud"}], "params": {}},
]


@pytest.fixture
def model(monkeypatch):
    """Answers each call with the next queued answer (an exception is raised); keeps prompts."""
    asked: list[str] = []
    answers: list = []

    def fake(system, user, *, max_output_tokens, **_):
        asked.append(user)
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(llm, "geometry_json", fake)
    monkeypatch.setattr(llm, "geometry_configured", lambda: True)
    return asked, answers


def _plan(**kw):
    return geometric.plan_geometric(WORDS, 40.0, "occult", FORMS, max_scenes=kw.get("max_scenes", 24))


def _scene(start, form, **extra):
    return {"start_word": start, "title": f"t{start}", "form": form, **extra}


# ── The plan's checks and mends ──────────────────────────────────────────────
def test_a_good_plan_comes_back_as_asked(model):
    asked, answers = model
    phrases = [[i, i + 4] for i in range(0, 40, 5)]
    answers.append({"scenes": [_scene(0, "metatron"), _scene(12, "flower"), _scene(25, "cube")], "phrases": phrases})
    out = _plan()
    assert [s["start_word"] for s in out["scenes"]] == [0, 12, 25]
    assert out["phrases"] == phrases
    assert "0\tword0\t0.00" in asked[0] and '"metatron"' in asked[0] and "occult" in asked[0]


def test_starts_are_sorted_deduplicated_clamped_and_the_first_is_word_zero(model):
    _asked, answers = model
    answers.append({"scenes": [_scene(500, "cube"), _scene(4, "metatron"), _scene(20, "flower"), _scene(20, "cube")]})
    out = _plan()
    # 500 lands on the last word (39), whose one second then joins the scene before it.
    assert [(s["start_word"], s["form"]) for s in out["scenes"]] == [(0, "metatron"), (20, "flower")]


def test_a_scene_under_three_seconds_joins_its_neighbor(model):
    _asked, answers = model
    # 10..11 is two seconds long: it goes, and its words join the scene before.
    answers.append({"scenes": [_scene(0, "metatron"), _scene(10, "flower"), _scene(12, "cube"), _scene(30, "flower")]})
    out = _plan()
    assert [(s["start_word"], s["form"]) for s in out["scenes"]] == [(0, "metatron"), (12, "cube"), (30, "flower")]


def test_a_short_first_scene_hands_word_zero_to_the_next(model):
    _asked, answers = model
    answers.append({"scenes": [_scene(0, "metatron"), _scene(2, "flower"), _scene(20, "cube")]})
    out = _plan()
    assert [(s["start_word"], s["form"]) for s in out["scenes"]] == [(0, "flower"), (20, "cube")]


def test_too_many_scenes_lose_the_shortest(model):
    _asked, answers = model
    answers.append({"scenes": [_scene(0, "metatron"), _scene(15, "flower"), _scene(20, "cube"), _scene(30, "metatron")]})
    out = geometric.plan_geometric(WORDS, 40.0, "occult", FORMS, max_scenes=3)
    assert [s["start_word"] for s in out["scenes"]] == [0, 20, 30]


def test_params_are_the_forms_own_and_clamped(model):
    _asked, answers = model
    answers.append({"scenes": [_scene(0, "metatron", params={"spin": 9, "colour": 1, "x": "big"})]})
    assert _plan()["scenes"][0]["params"] == {"spin": 0.2}


def test_moments_are_the_forms_own_and_land_inside_their_scene(model):
    _asked, answers = model
    answers.append({"scenes": [
        _scene(0, "metatron", moments={"seed": 3, "open": 30, "bogus": 2}),
        _scene(20, "cube", moments={"shroud": 1}),
    ]})
    first, second = _plan()["scenes"]
    assert first["moments"] == {"seed": 3, "open": 19}
    assert second["moments"] == {"shroud": 20}


def test_a_missing_title_is_taken_from_the_words(model):
    _asked, answers = model
    answers.append({"scenes": [{"start_word": 0, "form": "flower"}]})
    assert _plan()["scenes"][0]["title"].startswith("word0 word1")


# ── Phrases ──────────────────────────────────────────────────────────────────
def test_phrases_that_do_not_cover_every_word_are_rebuilt_from_sentences():
    words = Words(WORDS, 40.0)
    assert check_phrases([[0, 3], [5, 39]], words) == rebuild_phrases(words)
    rebuilt = rebuild_phrases(words)
    # Every sentence is ten words: two even cards of five, never across a full stop.
    assert rebuilt[:2] == [[0, 4], [5, 9]] and len(rebuilt) == 8
    assert [i for p in rebuilt for i in range(p[0], p[1] + 1)] == list(range(40))


def test_an_overlong_phrase_is_split_and_the_rest_kept():
    words = Words(WORDS, 40.0)
    assert check_phrases([[0, 1], [2, 11], [12, 39]], words)[:3] == [[0, 1], [2, 6], [7, 11]]


def test_missing_phrases_are_rebuilt(model):
    _asked, answers = model
    answers.append({"scenes": [_scene(0, "flower")], "phrases": "nope"})
    assert _plan()["phrases"] == rebuild_phrases(Words(WORDS, 40.0))


# ── Retry once with feedback, then fail ──────────────────────────────────────
def test_an_unknown_form_is_sent_back_once_with_what_was_wrong(model):
    asked, answers = model
    answers.extend([
        {"scenes": [_scene(0, "pentagram")]},
        {"scenes": [_scene(0, "flower")]},
    ])
    assert _plan()["scenes"][0]["form"] == "flower"
    assert "pentagram" not in asked[0] and "'pentagram', which is not in the catalog" in asked[1]


def test_a_repeated_form_is_sent_back_then_joined_on_the_last_try(model):
    asked, answers = model
    twice = {"scenes": [_scene(0, "flower"), _scene(15, "flower"), _scene(25, "cube")]}
    answers.extend([twice, twice])
    out = _plan()
    assert "both use 'flower'" in asked[1]
    assert [(s["start_word"], s["form"]) for s in out["scenes"]] == [(0, "flower"), (25, "cube")]


def test_bad_json_then_no_scenes_fails(model):
    asked, answers = model
    answers.extend([ValueError("Could not parse JSON"), {"scenes": []}])
    with pytest.raises(geometric.GeometryFailed):
        _plan()
    assert len(asked) == 2 and "could not be read as JSON" in asked[1]


# ── The composed form's schema ───────────────────────────────────────────────
def test_numbers_are_clamped_text_cut_lists_capped_and_unknown_args_dropped():
    form, problems = check_form({
        "name": "N" * 90, "tags": ["t" * 40] * 12,
        "moments": [{"id": "open", "label": "Gates open"}],
        "layers": [{
            "shape": "star", "args": {"n": 40, "step": 1.6, "rings": 3}, "size": 9, "at": [3, -3],
            "width": 0, "alpha": 2, "spin": -4, "tilt": 9,
            "anims": [{"type": "drawIn", "dur": 100, "amount": 50}, {"type": "dissolve", "from": "open"}] * 4,
        }] * 30,
    })
    assert problems == []
    layer = form["layers"][0]
    assert len(form["name"]) == 60 and len(form["tags"]) == 8 and len(form["tags"][0]) == 24
    assert len(form["layers"]) == 24 and len(layer["anims"]) == 6
    assert layer["args"] == {"n": 24, "step": 2}
    assert (layer["size"], layer["at"], layer["width"], layer["alpha"], layer["spin"], layer["tilt"]) == (
        1.6, [1.5, -1.5], 0.5, 1.0, -1.0, 3.2)
    assert layer["anims"][0] == {"type": "drawIn", "from": "start", "dur": 20.0, "amount": 5.0}
    assert layer["anims"][1]["from"] == "open" and layer["color"] == "primary"


def test_defaults_fill_what_is_left_out():
    form, _ = check_form({"name": "Dot", "layers": [{"shape": "dot", "anims": [{"type": "pulse"}]}]})
    assert form["layers"][0] == {
        "shape": "dot", "args": {}, "size": 1.0, "at": [0.0, 0.0], "color": "primary", "width": 2.0,
        "alpha": 1.0, "spin": 0.0, "tilt": 0.0, "anims": [{"type": "pulse", "from": "start", "dur": 1.5}],
    }


@pytest.mark.parametrize("change,says", [
    ({"layers": [{"shape": "hexagon"}]}, "layers.0.shape"),
    ({"layers": [{"shape": "dot", "anims": [{"type": "wiggle"}]}]}, "layers.0.anims.0.type"),
    ({"layers": [{"shape": "dot", "color": "#ffcc00"}]}, "layers.0.color"),
    ({"layers": [{"shape": "dot", "anims": [{"type": "spin", "from": "dawn"}]}]}, "'dawn'"),
    ({"moments": [{"id": "Open"}]}, "moments.0.id"),
    ({"moments": [{"id": "a"}, {"id": "a"}]}, "unique"),
    ({"layers": []}, "at least one layer"),
    ({"layers": [{"shape": "dot", "at": [0]}]}, "layers.0.at"),
])
def test_what_cannot_be_mended_is_refused_in_plain_words(change, says):
    form, problems = check_form({"name": "x", "layers": [{"shape": "dot"}], **change})
    assert form is None and any(says in p for p in problems), problems


def test_a_refused_design_is_asked_again_with_the_problems(model):
    asked, answers = model
    answers.extend([
        {"name": "x", "layers": [{"shape": "hexagon"}]},
        {"form": {"name": "Seven Gates", "layers": [{"shape": "ngon", "args": {"n": 7}}]}},
    ])
    form = geometric.design_form("seven gates", "occult", "the seven gates open")
    assert form["layers"][0]["args"] == {"n": 7}
    assert "the seven gates open" in asked[0] and "layers.0.shape" in asked[1]


# ── The routes ───────────────────────────────────────────────────────────────
def _plan_body(**kw):
    return {"words": WORDS, "duration_sec": 40, "theme": "occult", "forms": FORMS, **kw}


def test_without_a_key_both_routes_answer_503(monkeypatch):
    monkeypatch.setattr(llm, "geometry_configured", lambda: False)
    api = TestClient(server.app)
    for path, body in (("/storyboard/geometric", _plan_body()),
                       ("/geometry/form/design", {"description": "a gate", "theme": "occult"})):
        r = api.post(path, json=body)
        assert r.status_code == 503 and "ANTHROPIC_API_KEY" in r.json()["detail"]


def test_the_plan_route_answers(model):
    _asked, answers = model
    answers.append({"scenes": [_scene(0, "metatron", moments={"seed": 2}), _scene(20, "cube")]})
    r = TestClient(server.app).post("/storyboard/geometric", json=_plan_body())
    assert r.status_code == 200
    body = r.json()
    assert body["scenes"][0] == {"start_word": 0, "title": "t0", "form": "metatron", "params": {},
                                 "moments": {"seed": 2}, "why": ""}
    assert body["phrases"][0] == [0, 4]


def test_the_routes_check_their_input(model):
    api = TestClient(server.app)
    assert api.post("/storyboard/geometric", json=_plan_body(words=[])).status_code == 422
    assert api.post("/storyboard/geometric", json=_plan_body(max_scenes=61)).status_code == 422
    assert api.post("/geometry/form/design", json={"description": "x" * 601, "theme": "occult"}).status_code == 422


def test_a_second_bad_answer_is_a_502_that_says_nothing_inside(model):
    _asked, answers = model
    answers.extend([{"scenes": [_scene(0, "nope")]}, {"scenes": [_scene(0, "nope")]}])
    r = TestClient(server.app).post("/storyboard/geometric", json=_plan_body())
    assert r.status_code == 502 and "nope" not in r.json()["detail"]


def test_the_design_route_answers_with_the_form(model):
    _asked, answers = model
    answers.append({"name": "Eye", "moments": [{"id": "open", "label": "Opens"}],
                    "layers": [{"shape": "eye", "args": {"open": 0}, "anims": [{"type": "grow", "from": "open"}]}]})
    r = TestClient(server.app).post("/geometry/form/design", json={"description": "an eye", "theme": "occult"})
    assert r.status_code == 200
    assert r.json()["form"]["layers"][0]["anims"][0]["from"] == "open"


def test_an_account_refusal_is_the_provider_503(model):
    _asked, answers = model
    answers.append(llm.ProviderRejected("Anthropic rejected the API key.", status=401, provider="Anthropic"))
    r = TestClient(server.app).post("/geometry/form/design", json={"description": "an eye", "theme": "occult"})
    assert r.status_code == 503 and r.json()["detail"]["code"] == "provider_rejected"
