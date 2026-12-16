"""lesson_render.py -- render a lesson: text, flashcards, audio (Task 6.2).

`01_PROJECT_DESIGN.md` §7.2 item 1: a lesson renders as text + flashcard images
(Flux) + XTTS audio, and its exercises check answers client-side. This module
owns the *rendering* half of Language Teacher, and -- critically -- the VRAM
SEQUENCING (§7.1 "each sub-module ... never exceeds 16GB"): Flux flashcard
generation and XTTS/whisper must NEVER be co-resident. The recipe is:

    batch the flashcard images (Flux)  ->  RELEASE  ->  narrate (XTTS)

Every engine acquire goes through `acquire_engine()`, which -- because all
four Language Teacher engines share ONE product id
(`config.LANGUAGE_TEACHER_PRODUCT_ID`), so the Model Manager's ordinary
one-PRODUCT-at-a-time rule never fires on a within-Language-Teacher change --
explicitly unloads any resident SIBLING from `LANGUAGE_TEACHER_ENGINE_KEYS`
first (the same trick `audio_studio/tts.acquire_engine` uses within its own
product). The unload/load lines the Model Manager logs are the "engine swaps
logged correctly" evidence the task asks for.

Reuse, not reinvention (§7.3 "Reuses the master-table jobs"):
  * **Flashcards** run the shared Flux **T2I recipe**
    (`image_studio/workflows/generate_t2i.json`) through `comfy_driver`, at a
    small square size -- flashcards never hit the fp8 OOM edge, so no Q5_K_S
    fallback is needed.
  * **Audio** is `audio_studio/tts.synthesize()` (XTTS-v2, all 7 languages)
    via its `render()` once the engine is acquired here.

Both flashcards and audio are **cached in the session** (the caller stashes the
returned lists in the ephemeral `SessionStore`), so a re-open of the lesson
does not re-run the engines. Every result travels as an in-memory base64
`data:` URL (the app-wide no-on-disk-footprint convention) so there is no
separate media-serving route to path-traversal-guard.

Sandbox (`dev_phases/01_SANDBOX_WORKFLOW.md`): `comfy_driver`'s MockComfyClient
returns labelled placeholder PNGs and `tts`'s MockXTTS writes valid placeholder
WAVs, so the whole render pipeline -- batching, the engine swaps, the session
cache -- runs end to end here; only image/audio QUALITY is a Phase-8 ledger row.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend import comfy_driver, config, job_context, model_manager, session, vlm
from backend.knowledge_base import ingest as kb_ingest
from backend.products.atelier.language_teacher import course_author as ca
from backend.products.atelier.language_teacher.exercises import normalize_answer
from backend.products.audio_studio import audio_io
from backend.products.audio_studio import tts as tts_engine

log = logging.getLogger("offline_ai.atelier.language_teacher.render")

PRODUCT_ID = config.LANGUAGE_TEACHER_PRODUCT_ID

# The shared Flux T2I recipe (Image Studio owns the file; Language Teacher
# reuses it, per §7.3). Resolve relative to this package so there is no import
# of Image Studio's service module (which would pull heavy deps).
_IMAGE_STUDIO_WORKFLOWS = (
    Path(__file__).resolve().parents[1].parent / "image_studio" / "workflows"
)
FLASHCARD_WORKFLOW = _IMAGE_STUDIO_WORKFLOWS / "generate_t2i.json"

# A progress callback: (fraction 0..1, phase label) -- mirrors tts/stt.
ProgressCb = Callable[[float, str], None]
MadeCb = Callable[[Dict[str, Any]], None]


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


def _nothing_made(_one: Dict[str, Any]) -> None:
    pass


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class LessonRenderError(RuntimeError):
    """Base class for everything this module raises."""


# ===========================================================================
# Engine acquisition -- one Language Teacher engine resident at a time
# ===========================================================================


def _register_inprocess_engines(manager) -> None:
    """Register the XTTS + whisper loader/unloader pairs so `manager.acquire`
    can drive them in real mode too (idempotent; the mock needs no loader)."""
    tts_engine.register_with_manager(manager)
    kb_ingest.register_whisper_with_manager(manager)


def acquire_engine(
    target_key: str, *, manager=None, product_id: Optional[str] = None
) -> dict:
    """Make `target_key` the ONLY Language Teacher engine resident under
    `product_id`, unloading any resident sibling from
    `LANGUAGE_TEACHER_ENGINE_KEYS` first (the within-product swap the Model
    Manager's one-PRODUCT rule does not cover). Returns the post-acquire
    status. This is the single choke point that keeps Flux and XTTS/whisper
    from ever co-residing beyond budget."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    _register_inprocess_engines(manager)
    status = manager.status()
    loaded = set(status["loaded_models"])
    resident_others = loaded - {target_key}
    if status["active_product"] == product_id and resident_others:
        log.info(
            "Language Teacher: swapping engine -- unloading %s before loading "
            "'%s' (one engine at a time, §7.1)",
            sorted(resident_others), target_key,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [target_key])


def release_engines(*, manager=None, product_id: Optional[str] = None) -> bool:
    """Unload whatever Language Teacher engine is resident (the "then RELEASE"
    step between batching flashcards and narrating). Returns True iff something
    was actually unloaded."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    return manager.unload_product(product_id)


# ===========================================================================
# Walking a course: the foreign strings + flashcard prompts a lesson carries
# ===========================================================================


@dataclass
class ForeignString:
    """One target-language string in a lesson that needs audio. `id` is stable
    across renders so the frontend can bind a play button to it and the session
    cache can key by it."""

    id: str
    item_index: int
    kind: str  # "vocab" | "vocab_example" | "example"
    text: str

    def to_public(self) -> Dict[str, Any]:
        return {"id": self.id, "item_index": self.item_index, "kind": self.kind, "text": self.text}


@dataclass
class FlashcardRequest:
    """One vocab item's flashcard: the term (label) + the image prompt."""

    id: str
    item_index: int
    term: str
    prompt: str


def get_lesson(course: Dict[str, Any], unit_index: int, lesson_index: int) -> Dict[str, Any]:
    """Return the lesson at (unit_index, lesson_index) or raise LessonRenderError."""
    try:
        return course["units"][unit_index]["lessons"][lesson_index]
    except (KeyError, IndexError, TypeError) as exc:
        raise LessonRenderError(
            f"no lesson at unit {unit_index}, lesson {lesson_index}"
        ) from exc


def foreign_strings(lesson: Dict[str, Any]) -> List[ForeignString]:
    """Every target-language string in `lesson` that gets audio (§7.2 "audio
    for every foreign-language string"): vocab terms, vocab examples, and
    example-sentence texts. Grammar notes (English) and exercises (answer would
    be given away) are excluded."""
    out: List[ForeignString] = []
    for ii, item in enumerate(lesson.get("items", [])):
        itype = item.get("type")
        if itype == ca.ITEM_VOCAB:
            term = (item.get("term") or "").strip()
            if term:
                out.append(ForeignString(id=f"i{ii}:term", item_index=ii, kind="vocab", text=term))
            example = (item.get("example") or "").strip()
            if example:
                out.append(
                    ForeignString(id=f"i{ii}:example", item_index=ii, kind="vocab_example", text=example)
                )
        elif itype == ca.ITEM_EXAMPLE:
            text = (item.get("text") or "").strip()
            if text:
                out.append(ForeignString(id=f"i{ii}:text", item_index=ii, kind="example", text=text))
    return out


def flashcard_requests(lesson: Dict[str, Any], language: str = "") -> List[FlashcardRequest]:
    """Every vocab item's flashcard request (§7.2 "flashcard images generated
    lazily per vocab item"). `language` is the course's: an imported course may have its
    picture descriptions in it, and those are made anew in English (KI-199)."""
    out: List[FlashcardRequest] = []
    for ii, item in enumerate(lesson.get("items", [])):
        if item.get("type") != ca.ITEM_VOCAB:
            continue
        prompt = ca.flashcard_prompt(item, language)
        if not prompt:
            continue
        out.append(
            FlashcardRequest(
                id=f"i{ii}:card", item_index=ii, term=(item.get("term") or "").strip(), prompt=prompt
            )
        )
    return out


# ===========================================================================
# Flashcards: batch the Flux T2I recipe
# ===========================================================================


def _flashcard_full_prompt(prompt: str) -> str:
    return f"{prompt}. {config.LANGUAGE_TEACHER_FLASHCARD_STYLE}"


def _stable_seed(text: str) -> int:
    """A deterministic per-prompt seed so a re-render of the same flashcard is
    reproducible (and the mock placeholder is stable)."""
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16) % (2**32)


def _flashcard_params(prompt: str) -> Dict[str, dict]:
    """Inject into the shared generate_t2i recipe by node title (same titles
    Image Studio's generate uses)."""
    edge = int(config.LANGUAGE_TEACHER_FLASHCARD_EDGE)
    return {
        "title:Positive Prompt": {"text": _flashcard_full_prompt(prompt)},
        "title:Flux Guidance": {"guidance": float(config.LANGUAGE_TEACHER_FLASHCARD_GUIDANCE)},
        "title:Sampler": {
            "seed": _stable_seed(prompt),
            "steps": int(config.LANGUAGE_TEACHER_FLASHCARD_STEPS),
            "denoise": 1.0,
        },
        "title:Empty Latent": {"width": edge, "height": edge, "batch_size": 1},
    }


def render_flashcards(
    requests: List[FlashcardRequest],
    *,
    save_dir: Path,
    manager=None,
    on_progress: Optional[ProgressCb] = None,
    acquire: bool = True,
    on_made: MadeCb = _nothing_made,
) -> List[Dict[str, Any]]:
    """Batch-generate a flashcard image per request via the shared Flux T2I
    recipe, returning `[{id, item_index, term, data_url}]`. Acquires Flux
    (`image_primary`) ONCE for the whole batch (swapping out any other Language
    Teacher engine first) unless `acquire=False`. The caller RELEASES afterward
    (`release_engines`) before narrating."""
    progress = on_progress or _noop_progress
    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if not requests:
        return []
    if acquire:
        acquire_engine(config.LANGUAGE_TEACHER_IMAGE_KEY, manager=manager)
    log.info(
        "Language Teacher: batching %d flashcard(s) via Flux (est VRAM %.2fGB)",
        len(requests), manager.estimated_vram_gb(),
    )
    results: List[Dict[str, Any]] = []
    total = len(requests)
    for idx, req in enumerate(requests):
        progress(idx / total, f"Drawing flashcard {idx + 1}/{total}: {req.term or req.prompt[:24]}")
        try:
            images = comfy_driver.run_workflow(
                FLASHCARD_WORKFLOW,
                _flashcard_params(req.prompt),
                save_dir=save_dir / req.id.replace(":", "_"),
                workflow_name="language_teacher_flashcard",
            )
        except comfy_driver.ComfyError as exc:
            raise LessonRenderError(f"flashcard generation failed for '{req.term}': {exc}") from exc
        if not images:
            raise LessonRenderError(f"flashcard generation returned no image for '{req.term}'")
        image = images[0]
        results.append(
            {
                "id": req.id,
                "item_index": req.item_index,
                "term": req.term,
                "data_url": vlm.image_bytes_to_data_url(image.data, "image/png"),
            }
        )
        on_made(results[-1])
    progress(1.0, "Flashcards done")
    log.info("Language Teacher: %d flashcard(s) rendered", len(results))
    return results


# ===========================================================================
# Audio: batch XTTS narration of every foreign string
# ===========================================================================


def narrate_strings(
    strings: List[ForeignString],
    language: str,
    *,
    save_dir: Path,
    manager=None,
    on_progress: Optional[ProgressCb] = None,
    acquire: bool = True,
    on_made: MadeCb = _nothing_made,
) -> List[Dict[str, Any]]:
    """Batch-synthesize XTTS audio for every foreign string, returning
    `[{id, item_index, kind, text, data_url, duration_s}]`. Acquires XTTS
    (`tts`) ONCE (swapping out Flux first) unless `acquire=False`. Uses
    `tts.render` per string against the already-acquired engine. A string the
    voice can't speak is left out, and the others are still made (KI-224)."""
    progress = on_progress or _noop_progress
    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if not strings:
        return []
    if language not in config.LANGUAGE_TEACHER_LANGUAGES:
        raise LessonRenderError(
            f"unsupported language '{language}' -- must be one of "
            f"{sorted(config.LANGUAGE_TEACHER_LANGUAGES)}"
        )
    if acquire:
        acquire_engine(config.LANGUAGE_TEACHER_TTS_KEY, manager=manager)
    log.info(
        "Language Teacher: narrating %d string(s) in %s via XTTS (est VRAM %.2fGB)",
        len(strings), language, manager.estimated_vram_gb(),
    )
    results: List[Dict[str, Any]] = []
    total = len(strings)
    for idx, fs in enumerate(strings):
        progress(idx / total, f"Narrating {idx + 1}/{total}: {fs.text[:24]}")
        try:
            result = tts_engine.render(
                config.AUDIO_STUDIO_TTS_ENGINE_XTTS,
                fs.text,
                language,
                out_path=save_dir / f"{fs.id.replace(':', '_')}.wav",
            )
        except tts_engine.TTSError as exc:
            job_context.check_cancelled()  # a cancelled job's engine goes away under it
            log.warning("Language Teacher: no sound for '%s' (%s): %s", fs.text[:32], language, exc)
            continue
        wav_bytes = result.wav_path.read_bytes()
        results.append(
            {
                "id": fs.id,
                "item_index": fs.item_index,
                "kind": fs.kind,
                "text": fs.text,
                "data_url": audio_io.audio_bytes_to_data_url(wav_bytes, "audio/wav"),
                "duration_s": round(result.duration_s, 2),
            }
        )
        on_made(results[-1])
    progress(1.0, "Narration done")
    log.info("Language Teacher: %d narration clip(s) rendered", len(results))
    return results


# ===========================================================================
# The full lesson-media batch: flashcards -> RELEASE -> narrate
# ===========================================================================


def _sound_missing(missing: int, total: int, reason: str = "") -> str:
    """What the page says under a lesson whose sound isn't all there, or "" (KI-224)."""
    if not missing:
        return ""
    what = ("This lesson has no sound." if missing == total else
            f"The sound is missing for {missing} of the {total} words and sentences.")
    return f"{what} {reason or 'The voice failed. Everything else in the lesson is ready.'}"


def render_lesson_media(
    course: Dict[str, Any],
    unit_index: int,
    lesson_index: int,
    *,
    save_dir: Path,
    manager=None,
    on_progress: Optional[ProgressCb] = None,
    have: Optional[Dict[str, Any]] = None,
    redo: bool = False,
    keep: MadeCb = _nothing_made,
) -> Dict[str, Any]:
    """The lazy, batch-queued lesson-media build (§7.2): draw every flashcard
    (Flux), RELEASE Flux, then narrate every foreign string (XTTS) -- the exact
    VRAM sequence the task pins ("batch the image generation, then release,
    then narrate"). Returns `{flashcards, audio, sound_missing, unfinished}`: two
    lists of in-memory data-URL results the caller caches in the session, and what to
    tell the user when the voice failed, else "" (KI-224: the cards took minutes, so a
    failed voice doesn't take them away). `have` is an earlier result: its cards and
    clips are kept, and only the rest is made; with `redo` everything is made anew and
    takes the old one's place. After each card and clip `keep` gets the lesson as it
    is by then, for when the job is cancelled or fails (KI-249)."""
    progress = on_progress or _noop_progress
    manager = manager or model_manager.get_manager()
    lesson = get_lesson(course, unit_index, lesson_index)
    language = course.get("language")
    strings, pictures = foreign_strings(lesson), flashcard_requests(lesson, language)
    cards = {card["id"]: card for card in (have or {}).get("flashcards", [])}
    clips = {clip["id"]: clip for clip in (have or {}).get("audio", [])}
    to_draw = [p for p in pictures if redo or p.id not in cards]
    to_say = [fs for fs in strings if redo or fs.id not in clips]

    def so_far(sound_missing: str = "") -> Dict[str, Any]:
        flashcards = [cards[p.id] for p in pictures if p.id in cards]
        audio = [clips[fs.id] for fs in strings if fs.id in clips]
        return {"flashcards": flashcards, "audio": audio, "sound_missing": sound_missing,
                "unfinished": len(flashcards) + len(audio) < len(pictures) + len(strings)}

    def made(where: Dict[str, Any]) -> MadeCb:
        def add(one: Dict[str, Any]) -> None:
            where[one["id"]] = one
            keep(so_far())
        return add

    def card_progress(frac: float, phase: str) -> None:
        progress(0.6 * frac, phase)  # flashcards are ~60% of the work

    render_flashcards(to_draw, save_dir=save_dir / "flashcards", manager=manager,
                      on_progress=card_progress, on_made=made(cards))

    # ---- RELEASE: Flux is unloaded before any voice work (the swap is logged).
    if cards:
        released = release_engines(manager=manager)
        log.info("Language Teacher: released Flux before narration (unloaded=%s)", released)

    def audio_progress(frac: float, phase: str) -> None:
        progress(0.6 + 0.4 * frac, phase)  # narration is the remaining ~40%

    reason = ""
    try:
        tts_engine.check_language(language)  # before the voice is loaded
        narrate_strings(to_say, language, save_dir=save_dir / "audio", manager=manager,
                        on_progress=audio_progress, on_made=made(clips))
    except (tts_engine.SpeechNotInstalledError, model_manager.ExclusiveGpuLockError) as exc:
        job_context.check_cancelled()
        reason = str(exc)  # these two say in plain words what to do
        log.warning("Language Teacher: a lesson without sound: %s", exc)
    except Exception:  # noqa: BLE001 -- whatever the voice broke on, the cards are there
        job_context.check_cancelled()
        log.exception("Language Teacher: the voice failed; showing the lesson without sound")
    progress(1.0, "Lesson media ready")
    silent = sum(fs.id not in clips for fs in strings)
    return {**so_far(_sound_missing(silent, len(strings), reason)), "unfinished": False}


# ===========================================================================
# Exercise answer checking (server helper; the SAME logic runs client-side)
# ===========================================================================


def check_answer(user_answer: str, item: Dict[str, Any]) -> bool:
    """True iff `user_answer` matches the exercise item's answer (normalized).
    The design puts check-answer logic client-side; this is the server-side
    mirror used by tests + any programmatic caller."""
    if item.get("type") != ca.ITEM_EXERCISE:
        raise LessonRenderError("check_answer only applies to exercise items")
    return normalize_answer(user_answer) == normalize_answer(item.get("answer", ""))
