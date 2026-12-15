"""Narrava Studio FastAPI entrypoint.

Mounted by phansora.main under ``/studio``. Endpoints:

  GET  /voices             -> preset narration voices
  POST /script/generate    -> prompt      -> narrator script (timed beats)   [LLM]
  POST /script/enhance     -> narration   -> the same narration, in a voice  [DeepSeek]
  POST /script/from-chapters -> chosen chapters of a document -> narrator script [LLM]
  POST /ebook/analyze      -> a document  -> its chapters, condensed and ranked (a job)  [DeepSeek]
  GET  /ebook/jobs/{id}    -> where that reading has got to, and its result
  POST /narration/converse -> what they said so far -> the next question, or the brief  [DeepSeek]
  POST /narration/guide    -> a question + the studio's how-to articles -> an answer  [DeepSeek]
  POST /media/animation    -> description -> canvas animation document       [LLM]
  POST /media/search       -> query       -> stock or web media to place
  POST /scene/suggest      -> one scene   -> fresh visual direction          [LLM]
  POST /storyboard         -> narration   -> media-placeholder scenes        [LLM]
  POST /storyboard/geometric -> measured words + form library -> geometry scenes and caption phrases [Anthropic]
  POST /geometry/form/design -> a description -> one composed geometric form (data only) [Anthropic]
  POST /storyboard/sketchbook -> measured words + the studio's kit -> cast, scenes, new props, phrases [Anthropic]
  POST /narration/align    -> audio + script -> word timings
  POST /lyrics/transcribe  -> song        -> sung words with timings
  POST /lyrics/align       -> song + lyrics  -> word timings

All blocking work (LLM SDK calls, media HTTP) runs in a thread executor so the
event loop stays responsive.
"""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from phansora.shared.auth import enforce_user_scope
from phansora.shared.errors import fail
from phansora.shared.utils.uploads import save_upload

from .config import get_settings
from .models import (
    AnimationGenerateRequest,
    ConverseRequest,
    ConverseResponse,
    FormDesignRequest,
    FormDesignResponse,
    FromChaptersRequest,
    GuideRequest,
    GeometricStoryboardRequest,
    GeometricStoryboardResponse,
    GuideResponse,
    AnimationGenerateResponse,
    MediaSearchRequest,
    MediaSearchResponse,
    PlanRequest,
    PlanResponse,
    SceneSuggestRequest,
    SceneSuggestResponse,
    ScriptEnhanceRequest,
    ScriptEnhanceResponse,
    ScriptGenerateRequest,
    ScriptGenerateResponse,
    SketchbookRequest,
    SketchbookResponse,
    StoryboardRequest,
    StoryboardResponse,
)
from .services import (
    align, animation, converse, documents, geometric, guide, llm, media, plan, script, sketchbook, storyboard, voices,
    web_images,
)
from .services.jobs import jobs

logger = logging.getLogger("narrava-studio")

app = FastAPI(
    title="Narrava Studio API",
    description="AI-assisted video production: script, storyboard, timings and media.",
    version="0.1.0",
    # Only the Node worker calls this product today, but the dependency costs one
    # dict read per request and means a browser token could never act cross-user
    # here either, should a direct client route ever be added.
    dependencies=[Depends(enforce_user_scope)],
)

settings = get_settings()
# No CORS layer of its own: phansora.main wraps every mounted product in one, from the
# same CORS_ALLOW_ORIGINS, and that outer layer's headers are the ones a browser sees.


@app.get("/")
def root():
    return {"name": "narrava-studio", "status": "ok", "version": "0.1.0"}


@app.get("/health")
def health():
    # `configured` is the script/storyboard provider; AI media generation is a
    # SEPARATE key, so it gets its own field — otherwise a host with scripts working
    # and animations 503-ing looks healthy here.
    return {
        "status": "ok",
        "provider": settings.provider,
        "configured": llm.provider_configured(),
        "animation_configured": animation.provider_configured(),
        "animation_model": animation.model_name(),
        "geometry_configured": llm.geometry_configured(),
    }


def _ensure_llm() -> None:
    if not llm.provider_configured():
        raise HTTPException(
            status_code=503,
            detail=f"{llm.required_key_name()} is not configured.",
        )


def _provider_error(exc: llm.ProviderRejected) -> HTTPException:
    """503, not 502: the provider is reachable and answered — it declined.

    502 reads as "the upstream is broken, try again later", which sends whoever is on call
    to look at the wrong thing and tells the editor to retry something that cannot succeed.
    503 with the provider's own reason names the account action that actually fixes it, and
    matches what _ensure_llm answers for a missing key — the same class of problem, one
    step further along.

    `detail` is an object rather than a string so the layers above can tell this apart from
    every other 503 (a transcription host being down, most often) without matching on prose.
    """
    logger.error("LLM provider refused the request: %s %s", exc.provider, exc.status)
    return HTTPException(
        status_code=503,
        detail={"code": "provider_rejected", "message": str(exc)},
    )


# Narration and music arrive from the Node app directly, not through nginx, so nginx's
# 352 MB cap never applies here. The ceiling is the Node app's own limit on a Studio upload
# (MAX_UPLOAD_BYTES in its src/narrava-studio/routes.js): anything a user can add to a
# project can still be timed, and nothing larger can fill this host's disk.
MAX_MEDIA_BYTES = 512 * 1024 * 1024


async def _receive(file: UploadFile, *, prefix: str) -> str:
    """The upload, streamed to a temp file under the cap; the caller removes it."""
    suffix = os.path.splitext(file.filename or "")[1][:8] or ".mp3"
    fd, temp_path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.close(fd)
    await save_upload(file, Path(temp_path), max_bytes=MAX_MEDIA_BYTES)
    return temp_path


@app.get("/voices")
def get_voices():
    return {"voices": voices.list_voices()}


@app.post("/script/generate", response_model=ScriptGenerateResponse)
async def generate_script(req: ScriptGenerateRequest):
    _ensure_llm()
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: script.generate_script(
                req.prompt,
                style=req.style,
                tone=req.tone,
                target_duration_sec=req.target_duration_sec,
                doc_style=req.doc_style,
                research=req.research,
            ),
        )
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Script generation failed")
        raise fail(502, "Script generation failed.", exc, logger=logger, context="Script generation failed") from exc
    return ScriptGenerateResponse(script=result)


@app.post("/script/enhance", response_model=ScriptEnhanceResponse)
async def enhance_narration(req: ScriptEnhanceRequest):
    """Narration the user typed -> the same narration, in the voice they picked.

    Its own key check rather than _ensure_llm: this one is pinned to DeepSeek, so a host
    running the OpenAI provider would pass the generic check and then fail on the call.
    """
    if not llm.deepseek_configured():
        raise HTTPException(
            status_code=503,
            detail="DEEPSEEK_API_KEY is not configured.",
        )
    try:
        # In a thread: the DeepSeek call is blocking httpx, and this process runs a single
        # uvicorn worker — a blocking call on the event loop stalls every other request.
        text = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: script.enhance_narration(req.text, style=req.style),
        )
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Narration enhance failed")
        raise fail(502, "Enhancing the narration failed.", exc, logger=logger, context="Narration enhance failed") from exc
    return ScriptEnhanceResponse(text=text)


# An imported document, as uploaded. Phansora caps it first; this is the backstop.
MAX_DOCUMENT_BYTES = 100 * 1024 * 1024


def _ensure_deepseek() -> None:
    """For the routes pinned to DeepSeek, which a host on the OpenAI provider would pass
    _ensure_llm for and then fail on the call (see enhance_narration)."""
    if not llm.deepseek_configured():
        raise HTTPException(status_code=503, detail="DEEPSEEK_API_KEY is not configured.")


@app.post("/script/from-chapters", response_model=ScriptGenerateResponse)
async def script_from_chapters(req: FromChaptersRequest):
    """The topics chosen from an imported document -> a narration about them."""
    _ensure_llm()
    chapters = [c.model_dump() for c in req.chapters if c.summary.strip() or c.title.strip()]
    if not chapters:
        raise HTTPException(status_code=400, detail="Choose at least one topic.")
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: script.from_chapters(
                req.book_title, chapters, direction=req.direction, style=req.style, tone=req.tone,
                target_duration_sec=req.target_duration_sec, doc_style=req.doc_style,
            ),
        )
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Writing from chapters failed")
        raise fail(502, "Writing the narration failed.", exc, logger=logger, context="From chapters failed") from exc
    return ScriptGenerateResponse(script=result)


@app.post("/ebook/analyze")
async def ebook_analyze(file: UploadFile = File(...), title: Optional[str] = Form(None)):
    """Start reading an imported document. Returns a job to poll: a book takes minutes."""
    _ensure_deepseek()
    ext = os.path.splitext(file.filename or "")[1].lower()
    fmt = documents.FORMATS.get(ext)
    if not fmt:
        supported = ", ".join(sorted({e.lstrip(".") for e in documents.FORMATS}))
        raise HTTPException(status_code=400, detail=f"Unsupported document format '{ext or 'unknown'}'. Supported: {supported}.")
    # Kept on disk past the response: the job reads it long after the request is gone,
    # and removes it when it is done (documents.read).
    fd, path = tempfile.mkstemp(suffix=ext, prefix="narrava_document_")
    os.close(fd)
    try:
        await save_upload(file, Path(path), max_bytes=MAX_DOCUMENT_BYTES)
    except Exception:
        os.unlink(path)
        raise
    name = (title or os.path.splitext(file.filename or "")[0] or "Untitled").strip()[:200]
    job = jobs.submit(lambda handle: documents.read(handle, path, fmt, name))
    return {"job_id": job.id, "status": job.status}


@app.get("/ebook/jobs/{job_id}")
def ebook_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired.")
    return job.to_dict()


@app.post("/narration/converse", response_model=ConverseResponse)
async def narration_converse(req: ConverseRequest):
    """One turn of the narration conversation: the next question, or the brief."""
    _ensure_deepseek()
    if req.kind == "topics" and not req.topics:
        raise HTTPException(status_code=400, detail="There are no topics to choose from.")
    try:
        out = await asyncio.get_running_loop().run_in_executor(None, lambda: converse.next_turn(req))
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Narration conversation failed")
        raise fail(502, "The AI could not answer.", exc, logger=logger, context="Narration converse failed") from exc
    return ConverseResponse(**out)


@app.post("/narration/guide", response_model=GuideResponse)
async def narration_guide(req: GuideRequest):
    """A question to the editor's guide, answered from the studio's how-to articles."""
    _ensure_deepseek()
    try:
        out = await asyncio.get_running_loop().run_in_executor(None, lambda: guide.answer(req))
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Guide question failed")
        raise fail(502, "The guide could not answer.", exc, logger=logger, context="Guide question failed") from exc
    return GuideResponse(**out)


@app.post("/media/animation", response_model=AnimationGenerateResponse)
async def generate_media_animation(req: AnimationGenerateRequest):
    """A described visual -> a self-contained HTML5 Canvas animation document.

    The caller (Node) renders it to video headlessly and imports the video into
    the project's media library; the HTML itself is never stored or shown.
    """
    if not animation.provider_configured():
        raise HTTPException(
            status_code=503,
            detail=f"{animation.required_key_name()} is not configured.",
        )
    try:
        html = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: animation.generate_animation_html(
                req.prompt,
                duration_sec=req.duration_sec,
                width=req.width,
                height=req.height,
                transparent=req.transparent,
                style=req.style,
                feedback=req.feedback,
            ),
        )
    except ValueError as exc:
        # The model produced an unusable document — a retryable outcome, not a 5xx
        # infrastructure failure. 422 tells the caller to retry with feedback.
        #
        # Logged with the model that produced it: a 422 rate is how you tell a model
        # that cannot hold the renderFrame contract from a prompt that is asking for
        # something impossible, and the bare status in the access log says neither.
        logger.warning(
            "Animation rejected (%s via %s): %s",
            animation.model_name(), animation.provider_name(), exc,
        )
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Animation generation failed")
        raise fail(502, "Animation generation failed.", exc, logger=logger, context="Animation generation failed") from exc
    return AnimationGenerateResponse(
        html=html,
        duration_sec=req.duration_sec,
        width=req.width,
        height=req.height,
        transparent=req.transparent,
    )


@app.post("/media/search", response_model=MediaSearchResponse)
async def search_media(req: MediaSearchRequest):
    """Search fair-use media for a query — powers 'replace this clip'.

    ``source="web"`` is the Media panel's "Search Web Images" instead: DuckDuckGo, images
    only, and none of it free-to-use stock (see services/web_images.py).
    """
    if req.source == "web":
        if req.media_type != "image":
            raise HTTPException(status_code=400, detail="Web search finds images only.")
        try:
            clips = await asyncio.get_running_loop().run_in_executor(
                None, lambda: web_images.search_web_images(req.query, limit=req.limit),
            )
        except web_images.WebSearchUnavailable as exc:
            # 503 with a code and the reason: the editor shows it in place of the grid, so a
            # throttled search reads as "wait a minute" — never as "no results", and never as
            # the generic "service isn't responding" a bare 503 turns into on the client.
            logger.warning("Web image search unavailable: %s", exc.__cause__ or exc)
            raise HTTPException(
                status_code=503,
                detail={"code": "web_search_unavailable", "message": str(exc)},
            ) from exc
        return MediaSearchResponse(clips=clips)

    clips = await asyncio.get_running_loop().run_in_executor(
        None,
        lambda: media.search_media(
            req.query,
            segment_id="search",
            media_type=req.media_type,
            limit=req.limit,
            # Interactive search reports "no results" itself — a fake placeholder tile
            # would look like a real result the editor could place.
            allow_placeholder=False,
        ),
    )
    return MediaSearchResponse(clips=clips)


@app.post("/scene/suggest", response_model=SceneSuggestResponse)
async def suggest_scene(req: SceneSuggestRequest):
    """Fresh visual direction for ONE placeholder that is already correctly placed.

    Deliberately not /storyboard: that one re-cuts the narration and demands measured word
    timings, neither of which makes sense when the user is asking "give me better ideas for
    this shot" about a scene whose position is already right.
    """
    _ensure_llm()
    try:
        suggestion = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: storyboard.suggest_for_span(
                req.text, count=req.count, have=req.have, style=req.style,
            ),
        )
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Scene suggestion failed")
        raise fail(502, "Scene suggestion failed.", exc, logger=logger, context="Scene suggestion failed") from exc
    return SceneSuggestResponse(
        rationale=suggestion.get("rationale", ""),
        media_type=suggestion.get("media_type", "image"),
        search_terms=suggestion.get("search_terms", []),
        visual_prompt=suggestion.get("visual_prompt", ""),
        visual_ideas=suggestion.get("visual_ideas", []),
        ideas=suggestion.get("ideas", []),
        degraded=bool(suggestion.get("degraded", False)),
    )


@app.post("/storyboard/plan", response_model=PlanResponse)
async def plan_scenes(req: PlanRequest):
    """Scenes planned from an idea or a written script, before anything is recorded.

    Not /storyboard: there is no voice to time against yet, so each scene comes back with the
    length it should hold and its script, and the studio lays them end to end.
    """
    _ensure_llm()
    try:
        out = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: plan.plan_from_idea(
                req.idea, req.total_duration_sec, max_scenes=req.max_scenes, style=req.style,
            ),
        )
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Scene planning failed")
        raise fail(502, "Scene planning failed.", exc, logger=logger, context="Scene planning failed") from exc
    return PlanResponse(**out)


@app.post("/narration/align")
async def align_narration(
    file: UploadFile = File(...),
    full_text: str = Form(...),
    language: Optional[str] = Form(None),
    total_duration_sec: Optional[float] = Form(None),
):
    """Measured word timings for a rendered narration, for /storyboard to lay scenes on.

    Kept separate from /storyboard rather than folded into it: the timings are useful on
    their own (captions, subtitles, a word-accurate scrubber) and this way the storyboard
    endpoint stays a plain JSON call.

    Failure is an error, not a degraded result. 503 means the host cannot do this at all
    and an operator has to fix it; 422 means this particular audio and script do not go
    together and the user has to.
    """
    temp_path = await _receive(file, prefix="narrava_align_")
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: align.aligned_words(
                temp_path,
                full_text,
                language=language,
                total_duration_sec=total_duration_sec,
            ),
        )
    except align.AlignmentUnavailable as exc:
        logger.error("Narration alignment unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except align.AlignmentFailed as exc:
        logger.warning("Narration alignment failed: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
    # `guessed` is positional with `words`: which of them the transcript placed rather than
    # heard. Separate list, not a wider tuple — `words` is posted back into /storyboard,
    # whose model pins each entry to two floats.
    return {
        "aligned": True,
        "words": result["words"],
        "guessed": result["guessed"],
        "heard_ratio": result["heard_ratio"],
    }


@app.post("/lyrics/transcribe")
async def transcribe_lyrics(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    total_duration_sec: Optional[float] = Form(None),
):
    """The words sung on a music track, each with the second it is sung — for a music
    video's captions and storyboard, where there is no narration script to align.

    Same contract as /narration/align, plus the words themselves: ``text`` is the
    transcript and ``words`` is positional over it exactly as /narration/align's is over the
    script, so the caption builder and /storyboard take either without knowing which it
    was. 503 means the host cannot transcribe at all; 422 means this audio has no singing
    on it (or cannot be read) and the user has to pick another track.
    """
    temp_path = await _receive(file, prefix="narrava_lyrics_")
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: align.transcribed_lyrics(
                temp_path,
                language=language,
                total_duration_sec=total_duration_sec,
            ),
        )
    except align.AlignmentUnavailable as exc:
        logger.error("Lyrics transcription unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except align.AlignmentFailed as exc:
        logger.warning("Lyrics transcription failed: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
    return {"text": result["text"], "words": result["words"], "guessed": result["guessed"]}


@app.post("/lyrics/align")
async def align_lyrics(
    file: UploadFile = File(...),
    full_text: str = Form(...),
    language: Optional[str] = Form(None),
    total_duration_sec: Optional[float] = Form(None),
):
    """When each word of a song's KNOWN lyrics is sung — /lyrics/transcribe with the words
    supplied instead of guessed.

    Whisper over a full band mishears freely, and a caption card holding the wrong words
    reads to the viewer as a card in the wrong place. So once the user has saved the lyrics
    for a song, only the timing is taken from the recording.

    ``text`` comes back as well as ``words``, and it is NOT the text that was posted: a
    pasted sheet carries section markers and blank lines that no caption should show, and
    the timings are positional over the cleaned version. Caption what comes back.

    503 means the host cannot transcribe at all; 422 means these lyrics and this song do
    not go together, and the user has to fix which is wrong.
    """
    temp_path = await _receive(file, prefix="narrava_lyrics_")
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: align.lyric_alignment(
                temp_path,
                full_text,
                language=language,
                total_duration_sec=total_duration_sec,
            ),
        )
    except align.AlignmentUnavailable as exc:
        logger.error("Lyrics alignment unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except align.AlignmentFailed as exc:
        logger.warning("Lyrics alignment failed: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
    return {
        "text": result["text"],
        "words": result["words"],
        "guessed": result["guessed"],
        "heard_ratio": result["heard_ratio"],
    }


@app.post("/storyboard", response_model=StoryboardResponse)
async def build_storyboard(req: StoryboardRequest):
    """AI first visual pass: narration -> media-placeholder scenes at story-flow
    boundaries, each with media suggestions."""
    _ensure_llm()
    try:
        scenes = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: storyboard.build_storyboard(
                req.full_text,
                total_duration_sec=req.total_duration_sec,
                max_scenes=req.max_scenes,
                word_times=req.word_times,
                style=req.style,
                source=req.source,
            ),
        )
    except storyboard.NarrationNotTimed as exc:
        # Placeholders that are only nearly on the voice are the bug, so an untimed
        # narration is refused rather than approximated.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Storyboard build failed")
        raise fail(502, "Storyboard build failed.", exc, logger=logger, context="Storyboard build failed") from exc
    return StoryboardResponse(scenes=scenes)


def _ensure_geometry() -> None:
    """The geometric plan and form design are pinned to Anthropic, whatever the provider
    switch says, so they check their own key (as enhance_narration checks DeepSeek's)."""
    if not llm.geometry_configured():
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY is not configured.")


@app.post("/storyboard/geometric", response_model=GeometricStoryboardResponse)
async def geometric_storyboard(req: GeometricStoryboardRequest):
    """A timed narration and the form library -> geometry scenes and caption phrases.

    Every position in the answer is a word index; the studio turns them into seconds."""
    _ensure_geometry()
    try:
        out = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: geometric.plan_geometric(
                [w.model_dump() for w in req.words],
                req.duration_sec,
                req.theme,
                [f.model_dump() for f in req.forms],
                max_scenes=req.max_scenes,
            ),
        )
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except geometric.GeometryFailed as exc:
        raise fail(502, "The AI could not plan this video. Try again.", exc, logger=logger,
                   context="Geometric plan unusable") from exc
    except Exception as exc:  # noqa: BLE001
        raise fail(502, "Planning the video failed.", exc, logger=logger, context="Geometric plan failed") from exc
    return GeometricStoryboardResponse(**out)


@app.post("/storyboard/sketchbook", response_model=SketchbookResponse)
async def sketchbook_storyboard(req: SketchbookRequest):
    """Timed words and the studio's kit -> a hand-drawn video's cast, scenes and phrases.

    Every position in the answer is a word index; the studio turns them into seconds."""
    _ensure_geometry()
    try:
        out = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: sketchbook.plan_sketchbook(
                [w.model_dump() for w in req.words], req.duration_sec, req.kit, max_scenes=req.max_scenes,
            ),
        )
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except geometric.GeometryFailed as exc:
        raise fail(502, "The AI could not plan this video. Try again.", exc, logger=logger,
                   context="Sketchbook plan unusable") from exc
    except Exception as exc:  # noqa: BLE001
        raise fail(502, "Planning the video failed.", exc, logger=logger, context="Sketchbook plan failed") from exc
    return SketchbookResponse(**out)


@app.post("/geometry/form/design", response_model=FormDesignResponse)
async def design_geometry_form(req: FormDesignRequest):
    """A described figure -> one composed form, as data built from the engine's primitives."""
    _ensure_geometry()
    try:
        form = await asyncio.get_running_loop().run_in_executor(
            None, lambda: geometric.design_form(req.description, req.theme, req.words),
        )
    except llm.ProviderRejected as exc:
        raise _provider_error(exc) from exc
    except geometric.GeometryFailed as exc:
        raise fail(502, "The AI could not design this form. Try again.", exc, logger=logger,
                   context="Form design unusable") from exc
    except Exception as exc:  # noqa: BLE001
        raise fail(502, "Designing the form failed.", exc, logger=logger, context="Form design failed") from exc
    return FormDesignResponse(form=form)


if __name__ == "__main__":
    import uvicorn
    from dotenv import load_dotenv

    # Run on its own, nothing else has loaded .env (in the API, phansora.config does).
    load_dotenv()

    port = int(os.getenv("PORT", "8010"))
    uvicorn.run("phansora.products.narrava_studio.server:app", host="0.0.0.0", port=port, reload=True)
