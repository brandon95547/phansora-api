"""Pydantic request/response models for Narrava Studio."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


# ── Voices ───────────────────────────────────────────────────────────────────
class VoicePreset(BaseModel):
    id: str
    name: str
    description: str
    language: str = "en"
    gender: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


# ── Script generation ────────────────────────────────────────────────────────
class ScriptGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=4000)
    # What KIND of piece this is: documentary, explainer, story, promotional, educational.
    style: str = "documentary"
    tone: Optional[str] = None
    target_duration_sec: Optional[int] = Field(default=None, ge=10, le=3600)
    # The documentary's house style (see services/styles.DOC_STYLES) — the SAME value the
    # storyboard is built with, so the words and the pictures come out of one description
    # of the film. Bounded string rather than a Literal for the same reason as below: an
    # unknown name writes unstyled instead of 422-ing over a creative preference.
    doc_style: Optional[str] = Field(default=None, max_length=40)
    # Optional structured research (Research Atlas's research dataset). When present it is
    # rendered into the prompt as the factual knowledge base — the brief stays creative
    # direction only. A free-form dict rather than a typed model so the dataset can grow
    # on the Research Atlas side without a lockstep deploy here; absent means "write from
    # the brief alone", exactly as before.
    research: Optional[dict] = None


class ScriptSegment(BaseModel):
    id: str
    index: int
    text: str
    start_sec: float
    end_sec: float
    keywords: List[str] = Field(default_factory=list)


class Script(BaseModel):
    title: str
    full_text: str
    segments: List[ScriptSegment] = Field(default_factory=list)
    estimated_duration_sec: float = 0.0
    source: Literal["prompt", "provided"] = "prompt"


class ScriptGenerateResponse(BaseModel):
    script: Script


# ── Import: write from a document's chosen chapters ──────────────────────────
class ChapterPick(BaseModel):
    title: str = Field(default="", max_length=300)
    summary: str = Field(default="", max_length=2000)


class FromChaptersRequest(BaseModel):
    book_title: Optional[str] = Field(default=None, max_length=300)
    chapters: List[ChapterPick] = Field(..., min_length=1, max_length=40)
    # What the conversation settled (services/converse): the angle, audience and tone the
    # chapters are to be told in. Absent writes a plain adaptation.
    direction: Optional[str] = Field(default=None, max_length=4000)
    style: str = Field(default="documentary", max_length=40)
    tone: Optional[str] = Field(default=None, max_length=400)
    target_duration_sec: Optional[int] = Field(default=None, ge=10, le=3600)
    doc_style: Optional[str] = Field(default=None, max_length=40)


# ── The narration conversation (AI and Import tabs) ──────────────────────────
class ConverseTopic(BaseModel):
    index: int = Field(..., ge=0)
    title: str = Field(default="", max_length=300)
    summary: str = Field(default="", max_length=2000)
    recommended: bool = False


class ConverseTurn(BaseModel):
    question: str = Field(..., max_length=400)
    answer: str = Field(..., min_length=1, max_length=1000)


class ConverseRequest(BaseModel):
    # describe: the AI tab, starting from "Describe your narration".
    # topics: the Import tab, starting from the topics a document was found to have.
    kind: Literal["describe", "topics"] = "describe"
    # The first thing they wrote: the description, or which topics they want.
    description: str = Field(..., min_length=1, max_length=2000)
    topics: List[ConverseTopic] = Field(default_factory=list, max_length=120)
    document_title: Optional[str] = Field(default=None, max_length=300)
    # What the video is, in a line ("Video Short · Storytelling · about 60 seconds").
    video: Optional[str] = Field(default=None, max_length=300)
    turns: List[ConverseTurn] = Field(default_factory=list, max_length=8)
    # Write now: no more questions, the brief as it stands.
    finish: bool = False


class ConverseResponse(BaseModel):
    done: bool
    question: Optional[str] = None
    choices: List[str] = Field(default_factory=list)
    brief: str = ""
    topics: List[int] = Field(default_factory=list)


# ── The guide: a question about the studio, answered from its articles ───────
class GuideArticle(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    body: str = Field(..., min_length=1, max_length=8000)


class GuideTurn(BaseModel):
    question: str = Field(..., max_length=500)
    answer: str = Field(..., max_length=3000)


class GuideRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    # The studio's how-to articles, sent by its server with every question.
    articles: List[GuideArticle] = Field(..., min_length=1, max_length=300)
    history: List[GuideTurn] = Field(default_factory=list, max_length=8)
    # What the video is, in a line ("Video Short · Storytelling").
    video: Optional[str] = Field(default=None, max_length=300)
    # Where they are and what the project already has ("In the editor… The Narration tool is
    # open. The project is empty…"), so the answer starts from there.
    where: Optional[str] = Field(default=None, max_length=600)


class GuideResponse(BaseModel):
    answer: str
    # The titles of the articles it answered from, the most useful first.
    articles: List[str] = Field(default_factory=list)


# ── Enhance (Write tab: polish narration the user typed) ─────────────────────
# Not a generation. The words are the user's; this returns the same narration written
# better. The cap is generous because it is applied to a whole script at once.
#
# `style` is the VOICE to rewrite it in (see services/enhance_styles) — the one thing
# there is to steer here, since the text already says what it wants to say and only the
# way it says it is in question. Bounded string rather than a Literal, and for the same
# reason doc_style is: a name this version does not know polishes in the default calm
# voice instead of 422-ing over a creative preference. No duration, no tone: both belong
# to writing a script, not to rereading one.
class ScriptEnhanceRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    style: Optional[str] = Field(default=None, max_length=40)


class ScriptEnhanceResponse(BaseModel):
    text: str


# ── AI media generation (Media tab "Generate with AI") ───────────────────────
class AnimationGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=2000)
    duration_sec: int = Field(default=8, ge=2, le=30)
    width: int = Field(default=1280, ge=320, le=1920)
    height: int = Field(default=720, ge=320, le=1920)
    # Transparent renders composite over other footage (encoded as VP9 webm with
    # alpha downstream); solid renders become plain mp4.
    transparent: bool = False
    # Animation style id (minimal, educational, motion-graphics, whiteboard,
    # playful). Bounded string, not a Literal: an unknown name falls back to
    # 'minimal' instead of 422-ing over a creative preference.
    style: Optional[str] = Field(default=None, max_length=40)
    # The renderer's validation error from a failed previous attempt, so one retry
    # can tell the model exactly what to fix.
    feedback: Optional[str] = Field(default=None, max_length=2000)


class AnimationGenerateResponse(BaseModel):
    html: str
    duration_sec: int
    width: int
    height: int
    transparent: bool


# ── Media clips ──────────────────────────────────────────────────────────────
class MediaClip(BaseModel):
    id: str
    segment_id: str
    type: Literal["image", "video"] = "image"
    url: str
    thumbnail_url: Optional[str] = None
    source: str = ""
    license: Optional[str] = None
    license_url: Optional[str] = None
    attribution: Optional[str] = None
    title: Optional[str] = None
    query: str = ""
    start_sec: float = 0.0
    end_sec: float = 0.0


# ── Media search (replace-a-clip) ────────────────────────────────────────────
class MediaSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    media_type: Literal["image", "video"] = "image"
    limit: int = Field(default=48, ge=1, le=60)
    # "stock" fans out across the free-to-use providers; "web" is DuckDuckGo image search.
    source: Literal["stock", "web"] = "stock"


class MediaSearchResponse(BaseModel):
    clips: List[MediaClip]


# ── Storyboard (AI first visual pass) ────────────────────────────────────────
# An experienced-documentary-editor pass over the narration: where should the
# VISUAL change, and what should fill each section. Boundaries follow the story
# (a new idea / person / place / event / time period / visual concept), never a
# fixed interval or every sentence.
class StoryboardRequest(BaseModel):
    full_text: str = Field(..., min_length=3, max_length=20000)
    # The narration's real rendered length on the timeline; scene times are laid
    # out across it (the model never guesses seconds).
    total_duration_sec: float = Field(..., gt=0, le=36000)
    max_scenes: int = Field(default=24, ge=1, le=80)
    # Measured (start, end) per word of full_text, from POST /narration/align. With these
    # every boundary sits on a real word; without them the layout models how long the text
    # takes to say, which is close but drifts by a word or two — visible once a scene is
    # only a few seconds long. Must be positionally 1:1 with full_text's words or it is
    # ignored, since a mismatch would put every scene on the wrong word.
    word_times: Optional[List[Tuple[float, float]]] = Field(default=None)
    # The documentary's house style (see services/styles.DOC_STYLES) — the same value the
    # narration was written under. A plain bounded string rather than a Literal on purpose:
    # an unknown name falls back to unstyled, where a Literal would 422 the whole build
    # over a creative preference.
    style: Optional[str] = Field(default=None, max_length=40)
    # What the words ARE: a voiced narration script, or a song's lyrics transcribed off its
    # music track (POST /lyrics/transcribe). The timings and layout are identical; the
    # editor the model is asked to be is not — a documentary cuts on ideas, a music video
    # on the lyric and the music.
    source: Literal["narration", "lyrics"] = "narration"


class StoryboardScene(BaseModel):
    id: str
    index: int
    text: str                       # the narration span this visual covers
    start_sec: float
    end_sec: float
    rationale: str = ""             # one line: why the visual changes here
    media_type: Literal["image", "video"] = "image"
    search_terms: List[str] = Field(default_factory=list)
    # What the viewer sees, written to stand alone in front of an image/video generator:
    # subject, action, environment, mood, framing, period detail — and never the narration
    # restated. This is the scene's actual content; `text` is the audio it sits over.
    visual_prompt: str = ""
    # Superseded by visual_prompt. Kept so projects saved before it, and any model that
    # still answers in the old shape, keep rendering.
    visual_ideas: List[str] = Field(default_factory=list)


# ── One candidate picture for a scene ────────────────────────────────────────
# Ideas are ALTERNATIVES, not a sequence: the storyboard sidebar's arrows step between
# them and the editor picks one. `search_terms` belong to the idea on screen — a different
# picture wants a different query — which is why they travel together rather than sitting
# on the scene.
class SceneIdea(BaseModel):
    visual_prompt: str = ""
    search_terms: List[str] = Field(default_factory=list)
    media_type: Literal["image", "video"] = "image"


# ── One scene's visual direction, with no re-cutting and no timing ───────────
class SceneSuggestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    # How many alternatives to write. The sidebar asks for 3 — five made the call slow
    # enough to time out at the proxy, and the fourth and fifth were rarely looked at. The
    # ceiling keeps one request from turning into an unbounded generation.
    count: int = Field(default=3, ge=1, le=8)
    # Prompts the client already has on screen. Given these, the model diversifies against
    # them instead of rewording them — which is what makes a top-up round worth making.
    have: List[str] = Field(default_factory=list, max_length=8)
    # Same house style the narration and the storyboard were made under, so a scene's
    # alternatives match the rest of the film rather than reverting to neutral the moment
    # you ask for more.
    style: Optional[str] = Field(default=None, max_length=40)


class SceneSuggestResponse(BaseModel):
    rationale: str = ""
    media_type: Literal["image", "video"] = "image"
    search_terms: List[str] = Field(default_factory=list)
    visual_prompt: str = ""
    visual_ideas: List[str] = Field(default_factory=list)
    # The alternatives. The four fields above mirror ideas[0] so a client written before
    # this existed keeps working unchanged.
    ideas: List[SceneIdea] = Field(default_factory=list)
    # True when the model failed outright or returned fewer ideas than asked for. Without
    # it a total LLM outage and a good answer are the same 200 to the caller, and the
    # client would cache "this scene only has one idea" forever.
    degraded: bool = False


# ── Planning scenes before anything is recorded (services/plan.py) ──────────
class PlanRequest(BaseModel):
    # An idea ("a short history of lighthouses") or a script already written.
    idea: str = Field(..., min_length=3, max_length=20000)
    # How long the video should run. The scenes' lengths are made to add up to it.
    total_duration_sec: float = Field(..., ge=5, le=3600)
    max_scenes: int = Field(default=24, ge=1, le=80)
    style: Optional[str] = Field(default=None, max_length=40)


class PlannedScene(BaseModel):
    name: str                       # a short label for the scene list, 2-4 words
    text: str                       # its script: the words to be spoken over it
    visual_prompt: str = ""         # what the viewer sees, standing alone
    media_type: Literal["image", "video"] = "image"
    search_terms: List[str] = Field(default_factory=list)
    seconds: float                  # how long it holds the screen


class PlanResponse(BaseModel):
    scenes: List[PlannedScene] = Field(default_factory=list)


class StoryboardResponse(BaseModel):
    scenes: List[StoryboardScene] = Field(default_factory=list)


# ── Geometric narration videos ───────────────────────────────────────────────
class GeometricWord(BaseModel):
    w: str = Field(..., max_length=200)
    s: float = Field(..., ge=0)
    e: float = Field(..., ge=0)


class FormParamSpec(BaseModel):
    min: float
    max: float
    default: float
    label: str = Field(default="", max_length=80)


class FormMomentSpec(BaseModel):
    id: str = Field(..., min_length=1, max_length=40)
    label: str = Field(default="", max_length=80)


class GeometricFormEntry(BaseModel):
    """One library form as the planner sees it: what it means, and what it can be told."""
    id: str = Field(..., min_length=1, max_length=80)
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=600)
    tags: List[str] = Field(default_factory=list, max_length=16)
    moments: List[FormMomentSpec] = Field(default_factory=list, max_length=12)
    params: Dict[str, FormParamSpec] = Field(default_factory=dict, max_length=16)


class GeometricStoryboardRequest(BaseModel):
    words: List[GeometricWord] = Field(..., min_length=1, max_length=6000)
    duration_sec: float = Field(..., gt=0, le=36000)
    theme: str = Field(..., min_length=1, max_length=40)
    forms: List[GeometricFormEntry] = Field(..., min_length=1, max_length=200)
    max_scenes: int = Field(default=24, ge=1, le=60)


class GeometricScene(BaseModel):
    start_word: int
    title: str
    form: str
    params: Dict[str, float] = Field(default_factory=dict)
    # moment id -> the index of the word that sets it off
    moments: Dict[str, int] = Field(default_factory=dict)
    why: str = ""


class GeometricStoryboardResponse(BaseModel):
    scenes: List[GeometricScene]
    # [first_word, last_word] per caption card, covering every word once, in order
    phrases: List[Tuple[int, int]]


# ── Sketchbook videos ────────────────────────────────────────────────────────
class SketchbookRequest(BaseModel):
    words: List[GeometricWord] = Field(..., min_length=1, max_length=6000)
    duration_sec: float = Field(..., gt=0, le=36000)
    # The studio's kit (sketchbook/schema.js kitForPlanner): every name a plan may use.
    kit: Dict[str, Any]
    max_scenes: int = Field(default=24, ge=1, le=60)


class SketchbookResponse(BaseModel):
    # Each is checked again, value by value, by the studio (schema.js cleanPlan).
    cast: List[Dict[str, Any]] = Field(default_factory=list)
    props: List[Dict[str, Any]] = Field(default_factory=list)
    scenes: List[Dict[str, Any]]
    phrases: List[Tuple[int, int]]


class FormDesignRequest(BaseModel):
    description: str = Field(..., min_length=1, max_length=600)
    theme: str = Field(..., min_length=1, max_length=40)
    # The scene's narration, so the form fits what is said over it.
    words: str = Field(default="", max_length=2000)


class FormDesignResponse(BaseModel):
    # A composed form, checked by services/geometry_schema.py (the same rules as the
    # studio's form-schema.js). A plain dict so `from` keeps its name.
    form: Dict[str, Any]
