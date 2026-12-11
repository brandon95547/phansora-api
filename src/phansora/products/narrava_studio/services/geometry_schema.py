"""The composed geometric form: what the AI may design, as data built from fixed primitives.

The browser checks the same rules in its own form-schema.js, so the two must stay in step:
the same shapes, animations, palette names, ranges and caps.

What is out of range is mended, not refused: numbers are clamped, text is cut to length,
lists are capped and unknown shape arguments are dropped. What cannot be mended is refused:
an unknown shape, animation or palette name, an `at` that is not two numbers, a bad or
repeated moment id, no layers, and an animation set off by a moment the form does not have.
``check_form`` returns those refusals as plain lines the model can be asked to fix.
"""
from __future__ import annotations

import re
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, BeforeValidator, ConfigDict, ValidationError, field_validator, model_validator

SHAPES = (
    "circle", "ngon", "star", "flowerOfLife", "seedOfLife", "metatron", "vesica", "hexagram",
    "cube", "tesseract", "lemniscate", "spiral", "labyrinth", "rays", "eye", "grid", "dot", "orb",
)
ANIMS = (
    "drawIn", "fadeIn", "fadeOut", "spin", "grow", "shrink", "converge", "dissolve", "pulse",
    "orbit", "flare", "trace",
)
COLORS = ("primary", "secondary", "hot", "accent")

# Each shape's own arguments: name -> (min, max, whole number). Any other name is dropped.
SHAPE_ARGS: Dict[str, Dict[str, Tuple[float, float, bool]]] = {
    "ngon": {"n": (3, 12, True)},
    "star": {"n": (5, 24, True), "step": (2, 11, True)},
    "rays": {"count": (4, 96, True), "inner": (0, 1, False)},
    "spiral": {"turns": (1, 12, False)},
    "grid": {"rings": (1, 8, True)},
    "labyrinth": {"rings": (3, 9, True)},
    "flowerOfLife": {"rings": (1, 3, True)},
    "eye": {"open": (0, 1, False)},
}

MAX_LAYERS = 24
MAX_ANIMS = 6
MAX_MOMENTS = 6
MAX_TAGS = 8
MOMENT_ID = re.compile(r"^[a-z][a-z0-9-]{0,23}$")


def _number(value: Any) -> float:
    # bool is an int in Python; true is not a size.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a number")
    return float(value)


def _clamped(lo: float, hi: float):
    def clamp(value: Any) -> float:
        return min(hi, max(lo, _number(value)))
    return BeforeValidator(clamp)


def _cut(limit: int):
    def cut(value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("must be text")
        return value.strip()[:limit]
    return BeforeValidator(cut)


def _capped(limit: int):
    def cap(value: Any) -> list:
        if not isinstance(value, list):
            raise ValueError("must be a list")
        return value[:limit]
    return BeforeValidator(cap)


class Anim(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal[ANIMS]  # type: ignore[valid-type]
    # "start", "end", or one of this form's moment ids (checked on the form).
    from_: str = "start"
    dur: Annotated[float, _clamped(0.1, 20)] = 1.5
    amount: Optional[Annotated[float, _clamped(-5, 5)]] = None

    @model_validator(mode="before")
    @classmethod
    def _from_key(cls, data: Any) -> Any:
        # `from` is a Python keyword, so it is read into from_ and written back as `from`.
        if isinstance(data, dict) and "from" in data:
            data = {**data, "from_": data["from"]}
        return data

    @field_validator("from_", mode="before")
    @classmethod
    def _from_text(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be 'start', 'end' or a moment id")
        return value.strip()


class Layer(BaseModel):
    model_config = ConfigDict(extra="ignore")

    shape: Literal[SHAPES]  # type: ignore[valid-type]
    args: Dict[str, float] = {}
    size: Annotated[float, _clamped(0.05, 1.6)] = 1.0
    at: Tuple[Annotated[float, _clamped(-1.5, 1.5)], Annotated[float, _clamped(-1.5, 1.5)]] = (0.0, 0.0)
    color: Literal[COLORS] = "primary"  # type: ignore[valid-type]
    width: Annotated[float, _clamped(0.5, 6)] = 2.0
    alpha: Annotated[float, _clamped(0, 1)] = 1.0
    spin: Annotated[float, _clamped(-1, 1)] = 0.0
    tilt: Annotated[float, _clamped(-3.2, 3.2)] = 0.0
    anims: Annotated[List[Anim], _capped(MAX_ANIMS)] = []

    @model_validator(mode="before")
    @classmethod
    def _shape_args(cls, data: Any) -> Any:
        """Keep the arguments this shape takes, clamped; drop the rest and any non-number."""
        if not isinstance(data, dict):
            return data
        allowed = SHAPE_ARGS.get(data.get("shape"), {}) if isinstance(data.get("shape"), str) else {}
        raw = data.get("args") if isinstance(data.get("args"), dict) else {}
        args: Dict[str, float] = {}
        for name, (lo, hi, whole) in allowed.items():
            try:
                value = min(hi, max(lo, _number(raw.get(name))))
            except ValueError:
                continue
            args[name] = float(round(value)) if whole else value
        return {**data, "args": args}


class Moment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    label: Annotated[str, _cut(40)] = ""

    @field_validator("id", mode="before")
    @classmethod
    def _id(cls, value: Any) -> str:
        if not isinstance(value, str) or not MOMENT_ID.match(value):
            raise ValueError("must be lowercase letters, digits and hyphens, starting with a letter, at most 24")
        return value


class ComposedForm(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: Annotated[str, _cut(60)]
    description: Annotated[str, _cut(300)] = ""
    tags: Annotated[List[Annotated[str, _cut(24)]], _capped(MAX_TAGS)] = []
    moments: Annotated[List[Moment], _capped(MAX_MOMENTS)] = []
    layers: Annotated[List[Layer], _capped(MAX_LAYERS)]

    @model_validator(mode="after")
    def _whole(self) -> "ComposedForm":
        if not self.name:
            raise ValueError("the form needs a name")
        if not self.layers:
            raise ValueError("the form needs at least one layer")
        ids = [m.id for m in self.moments]
        if len(set(ids)) != len(ids):
            raise ValueError("moment ids must be unique")
        known = {"start", "end", *ids}
        for li, layer in enumerate(self.layers):
            for ai, anim in enumerate(layer.anims):
                if anim.from_ not in known:
                    raise ValueError(
                        f"layers.{li}.anims.{ai}.from names '{anim.from_}', which is not 'start', "
                        f"'end' or one of the form's moments"
                    )
        self.tags = [t for t in self.tags if t]
        return self

    def as_data(self) -> Dict[str, Any]:
        """The form as the browser stores it: `from` spelled as such, `at` a list."""
        data = self.model_dump(exclude_none=True)
        for layer in data["layers"]:
            layer["at"] = list(layer["at"])
            for anim in layer["anims"]:
                anim["from"] = anim.pop("from_")
        return data


def check_form(raw: Any) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """``(form, [])`` for a usable form, mended where it can be; ``(None, problems)`` when not."""
    if not isinstance(raw, dict):
        return None, ["The answer must be one JSON object: the form."]
    try:
        return ComposedForm.model_validate(raw).as_data(), []
    except ValidationError as exc:
        return None, [_say(err) for err in exc.errors()]


def _say(err: Dict[str, Any]) -> str:
    where = ".".join(str(p) for p in err.get("loc", ()) if p != "from_") or "form"
    if err.get("loc") and err["loc"][-1] == "from_":
        where += ".from"
    message = str(err.get("msg", "is not valid")).removeprefix("Value error, ")
    if err.get("type") == "literal_error":
        message = f"'{err.get('input')}' is not allowed; {message[0].lower()}{message[1:]}"
    return f"{where}: {message}"
