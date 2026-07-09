"""service.py -- Acting Coach API router (Task 6.7).

`01_PROJECT_DESIGN.md` §7.2 item 4 + `dev_phases/PHASE_6_ATELIER.md` Task 6.7.
Mounted under `/api/atelier/acting_coach/...` by
`backend/products/atelier/__init__.py`, alongside the picker shell (Task 6.1) and
the other Atelier sub-modules. Acting Coach is a VLM SCENE PARTNER plus an
objective DELIVERY-FEEDBACK loop; every model touchpoint runs under Acting
Coach's OWN product-scope (`config.ACTING_PRODUCT_ID`), one engine at a time.

The module-view flow (§7.2 "script setup -> scene run-through (cue audio, record,
advance) -> per-line feedback panel"):

    GET    /config                 catalogs (voices, emotions/paces) + honest note
    GET    /job/{id}               shared poll for every background job

    -- Script setup (paste or generate) --
    POST   /script/parse           parse a pasted "NAME: line" script (sync)
    POST   /script/generate        VLM authors a scene from a premise -> job
    GET    /scripts                session script list (summaries)
    GET    /script/{id}            one script (full)
    DELETE /script/{id}            drop a script

    -- Scene run-through --
    POST   /scene/start            pick character + voices + per-line intents (sync)
    GET    /scene/{id}             current run-through state (whose turn, cursor)
    POST   /scene/{id}/cue         voice the current cue line (XTTS) -> job (advances)
    POST   /scene/{id}/say         record -> whisper advance + SER/FER + pacing -> job
    POST   /scene/{id}/skip        advance past the current line (sync)
    POST   /scene/{id}/reset       restart the run-through (sync)
    DELETE /scene/{id}             drop a scene

All scripts / scenes / jobs live in the ephemeral `SessionStore` under the Acting
Coach product-scope and are wiped on leaving the sub-module (the picker's switch
hook, Task 6.1). Every audio/clip download travels as an in-memory base64 `data:`
URL -- no separate file-serving route to path-traversal-guard.

Honest framing (the risk row): `config.ACTING_HONEST_NOTE` -- "These are
objective signals from small models -- not a judgment of good acting." -- is
surfaced in `/config` and stamped on every delivery report.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session
from backend.products.atelier.acting_coach import delivery_feedback as df
from backend.products.atelier.acting_coach import jobs
from backend.products.atelier.acting_coach import scene_partner as sp
from backend.products.audio_studio import audio_io
from backend.products.audio_studio import stt as stt_engine
from backend.products.audio_studio import tts as tts_engine

log = logging.getLogger("offline_ai.atelier.acting_coach")

router = APIRouter(prefix="/api/atelier/acting_coach", tags=["atelier_acting_coach"])

PRODUCT_ID = config.ACTING_PRODUCT_ID
FEATURE = "acting_coach"
WAV_MIME = "audio/wav"

_SCRIPTS_KEY = "acting_scripts"   # {script_id: script dict}
_SCENES_KEY = "acting_scenes"     # {scene_id: run-through dict}


def _job_key(job_id: str) -> str:
    return f"acting_job:{job_id}"


# ---------------------------------------------------------------------------
# Idle policy + result dirs
# ---------------------------------------------------------------------------


def _touch_idle() -> None:
    idle_policy.get_policy().touch(PRODUCT_ID, feature=FEATURE)


def _register_idle() -> None:
    idle_policy.get_policy().register_feature(PRODUCT_ID, FEATURE, idle_policy.STYLE_SERVICE)
    _touch_idle()


def _results_dir(sub: str) -> Path:
    directory = session.get_store().temp_dir(PRODUCT_ID) / sub
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ---------------------------------------------------------------------------
# Data-URL helpers (audio/clips travel as in-memory base64, like Wedding/Dance)
# ---------------------------------------------------------------------------


def _download_payload(data: bytes, filename: str, mime: str) -> Dict[str, Any]:
    data_url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
    return {"filename": filename, "data_url": data_url, "bytes": len(data)}


def _decode_media(url: str, *, kind: str = "recording") -> tuple:
    """Decode a base64 `data:audio/...`|`data:video/...` URL to `(bytes, mime)`."""
    try:
        data, mime = audio_io.data_url_to_media_bytes(url)
    except audio_io.AudioDataError as exc:
        raise HTTPException(status_code=422, detail=f"could not decode the {kind}: {exc}") from exc
    if not data:
        raise HTTPException(status_code=422, detail=f"the {kind} was empty")
    max_bytes = config.ACTING_MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(status_code=422, detail=f"the {kind} is too large (max {config.ACTING_MAX_UPLOAD_MB}MB)")
    return data, mime


def _decode_image(url: str) -> tuple:
    """Decode a base64 `data:image/...` URL (a webcam still) to `(bytes, mime)`."""
    if not url or not url.startswith("data:image/"):
        raise HTTPException(status_code=422, detail="expected a base64 data:image/... URL for the camera frame")
    try:
        header, payload = url.split(",", 1)
        mime = header[5:].split(";", 1)[0].strip().lower() or "image/png"
        data = base64.b64decode(payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"could not decode the camera frame: {exc}") from exc
    if not data:
        raise HTTPException(status_code=422, detail="the camera frame was empty")
    return data, mime


def _ext_for_mime(mime: str) -> str:
    return {
        "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
        "audio/webm": "webm", "audio/ogg": "ogg", "audio/mpeg": "mp3",
        "audio/mp4": "m4a", "video/webm": "webm", "video/mp4": "mp4",
    }.get((mime or "").split(";", 1)[0].strip().lower(), "bin")


# ---------------------------------------------------------------------------
# Engine swap (one Acting engine resident at a time)
# ---------------------------------------------------------------------------


def _swap_to_engine(manager, key: str) -> None:
    """Unload any resident Acting sibling before loading `key`, so only one
    Acting engine (VLM / XTTS / whisper / classifiers) is resident (the one-
    engine-at-a-time rule the Model Manager's one-PRODUCT rule doesn't cover
    within a single product-scope)."""
    status = manager.status()
    loaded = set(status["loaded_models"])
    siblings = loaded & (set(config.ACTING_ENGINE_KEYS) - {key})
    if status["active_product"] == PRODUCT_ID and siblings:
        log.info("Acting Coach: swapping engine -- unloading %s before '%s'", sorted(siblings), key)
        manager.unload_product(PRODUCT_ID)


# ---------------------------------------------------------------------------
# Job plumbing
# ---------------------------------------------------------------------------


def _start_job(kind: str, meta: Dict[str, Any], worker) -> jobs.ActingJob:
    job = jobs.new_job(kind, meta=meta)
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: worker(job))
    return job


class JobResponse(BaseModel):
    id: str
    kind: str
    status: str
    progress: float
    phase: str
    result: Optional[Dict[str, Any]] = None
    error: str
    meta: Dict[str, Any]


def _to_response(job: jobs.ActingJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.ActingJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on leaving Acting Coach)",
        )
    return _to_response(job)


# ===========================================================================
# GET /config -- pure data for the module view
# ===========================================================================


@router.get("/config")
def get_config() -> Dict[str, Any]:
    return {
        "honest_note": config.ACTING_HONEST_NOTE,
        "mock_classifier_note": config.ACTING_MOCK_CLASSIFIER_NOTE,
        "mock_transcribe_note": config.ACTING_MOCK_TRANSCRIBE_NOTE,
        "camera_off_note": config.ACTING_CAMERA_OFF_NOTE,
        "vlm_backend": config.component_mode("vlm"),
        "whisper_backend": config.component_mode("whisper"),
        "classifier_backend": config.component_mode("acting_ser"),
        "languages": dict(config.ACTING_LANGUAGES),
        "default_language": config.ACTING_DEFAULT_LANGUAGE,
        "voices": [
            {"id": vid, "name": v["name"], "speaker": v["speaker"]}
            for vid, v in config.ACTING_VOICE_LIBRARY.items()
        ],
        "default_voice": config.ACTING_DEFAULT_VOICE,
        "intent_emotions": [
            {"id": eid, "label": e["label"]} for eid, e in config.ACTING_INTENT_EMOTIONS.items()
        ],
        "default_intent_emotion": config.ACTING_DEFAULT_INTENT_EMOTION,
        "intent_paces": [
            {"id": pid, "label": p["label"]} for pid, p in config.ACTING_INTENT_PACES.items()
        ],
        "default_intent_pace": config.ACTING_DEFAULT_INTENT_PACE,
        "ser_labels": list(config.ACTING_SER_LABELS),
        "fer_labels": list(config.ACTING_FER_LABELS),
        "gen_bounds": {
            "min_lines": config.ACTING_GEN_MIN_LINES,
            "max_lines": config.ACTING_GEN_MAX_LINES,
            "default_lines": config.ACTING_GEN_DEFAULT_LINES,
        },
        "max_scenes": config.ACTING_MAX_SCENES,
        "advance_min_ratio": config.ACTING_ADVANCE_MIN_RATIO,
    }


# ===========================================================================
# Script library (session-scoped, in-memory)
# ===========================================================================


def _scripts(store: session.SessionStore) -> Dict[str, Any]:
    existing = store.get_result(PRODUCT_ID, _SCRIPTS_KEY)
    if not isinstance(existing, dict):
        existing = {}
        store.record_result(PRODUCT_ID, _SCRIPTS_KEY, existing)
    return existing


def _store_script(store: session.SessionStore, script: Dict[str, Any]) -> None:
    scripts = _scripts(store)
    if script["id"] not in scripts and len(scripts) >= config.ACTING_MAX_SCENES:
        raise HTTPException(
            status_code=422,
            detail=f"the script library is full ({config.ACTING_MAX_SCENES}) -- delete one first",
        )
    scripts[script["id"]] = script


def _get_script_or_404(store: session.SessionStore, script_id: str) -> Dict[str, Any]:
    script = _scripts(store).get(script_id)
    if not isinstance(script, dict):
        raise HTTPException(
            status_code=404,
            detail=f"unknown script '{script_id}' (scripts are wiped on leaving Acting Coach)",
        )
    return script


@router.get("/scripts")
def list_scripts() -> Dict[str, Any]:
    scripts = _scripts(session.get_store())
    return {"scripts": [sp.scene_summary(s) for s in scripts.values()]}


@router.get("/script/{script_id}")
def get_script(script_id: str) -> Dict[str, Any]:
    return _get_script_or_404(session.get_store(), script_id)


@router.delete("/script/{script_id}")
def delete_script(script_id: str) -> Dict[str, Any]:
    scripts = _scripts(session.get_store())
    if script_id not in scripts:
        raise HTTPException(status_code=404, detail=f"unknown script '{script_id}'")
    scripts.pop(script_id, None)
    return {"status": "ok", "deleted": script_id}


# ---- POST /script/parse -- parse a pasted script -------------------------


class ParseScriptRequest(BaseModel):
    text: str
    title: str = ""


@router.post("/script/parse")
def parse_script(payload: ParseScriptRequest) -> Dict[str, Any]:
    _register_idle()
    try:
        script = sp.parse_script(payload.text, title=payload.title)
    except sp.SceneError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _store_script(session.get_store(), script)
    log.info("acting: parsed script '%s' (%d line(s), %s)", script["id"],
             len(script["lines"]), ", ".join(script["characters"]))
    return {"script": script, "summary": sp.scene_summary(script)}


# ---- POST /script/generate -- VLM authors a scene ------------------------


class GenerateScriptRequest(BaseModel):
    premise: str
    user_character: str = "ME"
    other_character: str = "PARTNER"
    n_lines: int = config.ACTING_GEN_DEFAULT_LINES
    language: str = config.ACTING_DEFAULT_LANGUAGE


def _run_generate_job(job: jobs.ActingJob, spec: sp.SceneSpec) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Writing the scene…")
    _swap_to_engine(manager, config.ACTING_VLM_KEY)
    _register_inprocess(manager)
    manager.acquire(PRODUCT_ID, [config.ACTING_VLM_KEY])
    _touch_idle()
    author = sp.get_author()
    try:
        script = asyncio.run(author.author(spec))
    except sp.SceneError as exc:
        log.warning("acting generate job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    try:
        _store_script(session.get_store(), script)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return
    job.update_meta(backend=author.backend, est_vram_gb=manager.estimated_vram_gb(),
                    loaded_models=list(manager.status()["loaded_models"]))
    job.complete(
        {"script": script, "summary": sp.scene_summary(script)},
        phase=f"Scene ready — {len(script['lines'])} line(s)",
    )
    log.info("acting generate job %s: complete (%s, scene '%s')", job.id, author.backend, script["id"])


@router.post("/script/generate", response_model=JobResponse)
def generate_script(payload: GenerateScriptRequest) -> JobResponse:
    _register_idle()
    spec = sp.SceneSpec(
        premise=payload.premise, user_character=payload.user_character,
        other_character=payload.other_character, n_lines=payload.n_lines,
        language=payload.language,
    )
    job = _start_job("generate", {"premise": payload.premise[:80]}, lambda j: _run_generate_job(j, spec))
    return _to_response(job)


def _register_inprocess(manager) -> None:
    """Register XTTS / whisper / the classifiers so `manager.acquire` can drive
    their loaders in real mode too (idempotent; the mocks need no loader)."""
    tts_engine.register_with_manager(manager)
    from backend.knowledge_base import ingest as kb_ingest

    kb_ingest.register_whisper_with_manager(manager)
    df.register_with_manager(manager)


# ===========================================================================
# Scene run-through (session-scoped, in-memory)
# ===========================================================================


def _scenes(store: session.SessionStore) -> Dict[str, Any]:
    existing = store.get_result(PRODUCT_ID, _SCENES_KEY)
    if not isinstance(existing, dict):
        existing = {}
        store.record_result(PRODUCT_ID, _SCENES_KEY, existing)
    return existing


def _get_scene_or_404(store: session.SessionStore, scene_id: str) -> Dict[str, Any]:
    scene = _scenes(store).get(scene_id)
    if not isinstance(scene, dict):
        raise HTTPException(
            status_code=404,
            detail=f"unknown scene '{scene_id}' (scenes are wiped on leaving Acting Coach)",
        )
    return scene


def _is_user_line(scene: Dict[str, Any], line: Dict[str, Any]) -> bool:
    return str(line.get("character", "")).strip().casefold() == str(scene["user_character"]).strip().casefold()


def _current_line(scene: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    lines = scene["script"]["lines"]
    cursor = scene["cursor"]
    if cursor >= len(lines):
        return None
    return lines[cursor]


def _voice_for(scene: Dict[str, Any], character: str) -> Dict[str, Any]:
    voice_id = (scene.get("voices") or {}).get(character) or config.ACTING_DEFAULT_VOICE
    entry = config.ACTING_VOICE_LIBRARY.get(voice_id) or config.ACTING_VOICE_LIBRARY[config.ACTING_DEFAULT_VOICE]
    return {"id": voice_id, "name": entry["name"], "speaker": entry["speaker"]}


def _scene_public(scene: Dict[str, Any]) -> Dict[str, Any]:
    lines = scene["script"]["lines"]
    cursor = scene["cursor"]
    current = _current_line(scene)
    current_public = None
    if current is not None:
        is_user = _is_user_line(scene, current)
        current_public = {
            "index": current["index"],
            "character": current["character"],
            "text": current["text"],
            "kind": "user" if is_user else "cue",
            "voice": None if is_user else _voice_for(scene, current["character"]),
            "intent": (scene.get("intents") or {}).get(str(current["index"])) if is_user else None,
        }
    return {
        "id": scene["id"],
        "script": sp.scene_summary(scene["script"]),
        "user_character": scene["user_character"],
        "language": scene["language"],
        "voices": dict(scene.get("voices") or {}),
        "intents": dict(scene.get("intents") or {}),
        "camera_enabled": scene.get("camera_enabled", False),
        "cursor": cursor,
        "line_count": len(lines),
        "done": cursor >= len(lines),
        "current": current_public,
        "feedback": scene.get("feedback") or {},
        "lines": [
            {
                "index": ln["index"],
                "character": ln["character"],
                "text": ln["text"],
                "kind": "user" if _is_user_line(scene, ln) else "cue",
            }
            for ln in lines
        ],
        "note": config.ACTING_HONEST_NOTE,
    }


class SceneStartRequest(BaseModel):
    script_id: str
    user_character: str
    voices: Dict[str, str] = {}          # {character: voice_id} for non-user characters
    intents: Dict[str, Dict[str, str]] = {}  # {line_index: {emotion, pace}} for user lines
    language: Optional[str] = None
    camera_enabled: bool = False


@router.post("/scene/start")
def start_scene(payload: SceneStartRequest) -> Dict[str, Any]:
    _register_idle()
    store = session.get_store()
    script = _get_script_or_404(store, payload.script_id)

    characters_cf = {c.strip().casefold() for c in script["characters"]}
    user_character = payload.user_character.strip()
    if user_character.casefold() not in characters_cf:
        raise HTTPException(
            status_code=422,
            detail=f"'{user_character}' is not a character in this scene -- pick one of {script['characters']}",
        )

    # Validate voices + intents against the known vocab.
    voices: Dict[str, str] = {}
    for character, voice_id in (payload.voices or {}).items():
        if voice_id not in config.ACTING_VOICE_LIBRARY:
            raise HTTPException(status_code=422, detail=f"unknown voice '{voice_id}'")
        voices[character] = voice_id
    intents: Dict[str, Dict[str, str]] = {}
    for line_index, intent in (payload.intents or {}).items():
        emotion = intent.get("emotion")
        pace = intent.get("pace")
        if emotion is not None and emotion not in config.ACTING_INTENT_EMOTIONS:
            raise HTTPException(status_code=422, detail=f"unknown intended emotion '{emotion}'")
        if pace is not None and pace not in config.ACTING_INTENT_PACES:
            raise HTTPException(status_code=422, detail=f"unknown intended pace '{pace}'")
        intents[str(line_index)] = {"emotion": emotion, "pace": pace}

    language = payload.language if payload.language in config.ACTING_LANGUAGES else script.get("language")
    language = language if language in config.ACTING_LANGUAGES else config.ACTING_DEFAULT_LANGUAGE

    scenes = _scenes(store)
    scene_id = f"run-{payload.script_id[-6:]}-{len(scenes)}"
    scene = {
        "id": scene_id,
        "script": script,
        "user_character": user_character,
        "voices": voices,
        "intents": intents,
        "language": language,
        "camera_enabled": bool(payload.camera_enabled),
        "cursor": 0,
        "feedback": {},
    }
    scenes[scene_id] = scene
    log.info("acting: started scene '%s' from script '%s' as '%s' (%d line(s))",
             scene_id, payload.script_id, user_character, len(script["lines"]))
    return {"scene": _scene_public(scene)}


@router.get("/scene/{scene_id}")
def get_scene(scene_id: str) -> Dict[str, Any]:
    return {"scene": _scene_public(_get_scene_or_404(session.get_store(), scene_id))}


@router.delete("/scene/{scene_id}")
def delete_scene(scene_id: str) -> Dict[str, Any]:
    scenes = _scenes(session.get_store())
    if scene_id not in scenes:
        raise HTTPException(status_code=404, detail=f"unknown scene '{scene_id}'")
    scenes.pop(scene_id, None)
    return {"status": "ok", "deleted": scene_id}


@router.post("/scene/{scene_id}/skip")
def skip_line(scene_id: str) -> Dict[str, Any]:
    store = session.get_store()
    scene = _get_scene_or_404(store, scene_id)
    if _current_line(scene) is None:
        raise HTTPException(status_code=422, detail="the scene is already finished")
    scene["cursor"] += 1
    _register_idle()
    return {"scene": _scene_public(scene)}


@router.post("/scene/{scene_id}/reset")
def reset_scene(scene_id: str) -> Dict[str, Any]:
    store = session.get_store()
    scene = _get_scene_or_404(store, scene_id)
    scene["cursor"] = 0
    scene["feedback"] = {}
    _register_idle()
    return {"scene": _scene_public(scene)}


# ---- POST /scene/{id}/cue -- voice the current cue line (XTTS) ------------


def _run_cue_job(job: jobs.ActingJob, scene_id: str) -> None:
    manager = model_manager.get_manager()
    store = session.get_store()
    scene = _scenes(store).get(scene_id)
    if not isinstance(scene, dict):
        job.fail(f"unknown scene '{scene_id}' (scenes are wiped on leaving Acting Coach)")
        return
    line = _current_line(scene)
    if line is None:
        job.fail("the scene is already finished")
        return
    if _is_user_line(scene, line):
        job.fail("the current line is YOUR line -- record it instead of asking for a cue")
        return

    voice = _voice_for(scene, line["character"])
    job.mark_running(phase=f"Voicing {line['character']}…")
    _swap_to_engine(manager, config.ACTING_TTS_KEY)
    out_path = _results_dir(f"cue/{job.id}") / "cue.wav"
    try:
        wav_path = tts_engine.synthesize(
            line["text"], scene["language"], builtin_speaker=voice["speaker"],
            out_path=out_path, product_id=PRODUCT_ID, manager=manager,
        )
    except tts_engine.TTSError as exc:
        log.warning("acting cue job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    _touch_idle()
    data = Path(wav_path).read_bytes()

    # Advance past the (now-voiced) cue line.
    scene["cursor"] = line["index"] + 1
    job.update_meta(character=line["character"], voice=voice["id"],
                    est_vram_gb=manager.estimated_vram_gb(),
                    loaded_models=list(manager.status()["loaded_models"]))
    job.complete(
        {
            "line": {"index": line["index"], "character": line["character"], "text": line["text"]},
            "voice": voice,
            "audio": _download_payload(data, f"cue_{line['index']}.wav", WAV_MIME),
            "scene": _scene_public(scene),
        },
        phase=f"{line['character']} delivered line {line['index'] + 1}",
    )
    log.info("acting cue job %s: complete (line %d, %s, voice=%s)", job.id, line["index"],
             line["character"], voice["id"])


@router.post("/scene/{scene_id}/cue", response_model=JobResponse)
def cue_line(scene_id: str) -> JobResponse:
    store = session.get_store()
    scene = _get_scene_or_404(store, scene_id)
    line = _current_line(scene)
    if line is None:
        raise HTTPException(status_code=422, detail="the scene is already finished")
    if _is_user_line(scene, line):
        raise HTTPException(status_code=422, detail="the current line is YOUR line -- record it (POST /say)")
    _register_idle()
    job = _start_job("cue", {"scene_id": scene_id, "line": line["index"]}, lambda j: _run_cue_job(j, scene_id))
    return _to_response(job)


# ---- POST /scene/{id}/say -- record -> transcribe advance + feedback -----


class SayRequest(BaseModel):
    audio: str                              # base64 data URL of the recording
    camera_frame: Optional[str] = None      # base64 data:image/... (webcam still)
    force: bool = False                     # advance even without a fuzzy match
    # Per-line intended delivery -- overrides whatever was set at scene start for
    # this line (the run-through UI picks it just before recording). None keeps
    # the stored intent (or leaves it unset).
    intended_emotion: Optional[str] = None
    intended_pace: Optional[str] = None
    # Sandbox demo aids (honored only in the matching mock modes; ignored in real):
    mock_spoken_text: Optional[str] = None  # what the user "said" (mock whisper can't hear)
    ser_hint: Optional[str] = None          # bias the mock speech-emotion top class
    fer_hint: Optional[str] = None          # bias the mock facial-expression top class


def _run_say_job(job: jobs.ActingJob, scene_id: str, req: SayRequest,
                 audio: bytes, audio_mime: str, frame: Optional[bytes]) -> None:
    manager = model_manager.get_manager()
    store = session.get_store()
    scene = _scenes(store).get(scene_id)
    if not isinstance(scene, dict):
        job.fail(f"unknown scene '{scene_id}' (scenes are wiped on leaving Acting Coach)")
        return
    line = _current_line(scene)
    if line is None:
        job.fail("the scene is already finished")
        return
    if not _is_user_line(scene, line):
        job.fail("the current line is a CUE line -- play it (POST /cue) instead of recording")
        return

    line_index = line["index"]
    save_dir = _results_dir(f"say/{job.id}")
    clip_path = save_dir / f"recording.{_ext_for_mime(audio_mime)}"
    clip_path.write_bytes(audio)
    _register_inprocess(manager)

    # 1) Transcribe (whisper) -- for the fuzzy-match advance AND pacing timestamps.
    job.mark_running(phase="Transcribing your line…")
    _swap_to_engine(manager, config.ACTING_STT_KEY)
    stt_engine.acquire(manager=manager, product_id=PRODUCT_ID)
    _touch_idle()
    try:
        result = stt_engine.render(clip_path, language=scene["language"])
    except stt_engine.STTError as exc:
        job.fail(str(exc))
        return
    is_mock_whisper = config.component_mode("whisper") == "mock"
    if is_mock_whisper and req.mock_spoken_text is not None:
        transcript = req.mock_spoken_text
    else:
        transcript = result.text
    segments = [(s.start, s.end) for s in result.segments]
    duration_s = result.duration_s

    # 2) Fuzzy-match advance (pure).
    match = sp.fuzzy_match(line["text"], transcript)
    advanced = bool(match.matched or req.force)

    # 3) Delivery feedback -- SER (+ FER if camera) + pacing.
    job.update(progress=0.6, phase="Reading the delivery signals…")
    df.acquire(manager=manager, product_id=PRODUCT_ID)
    _touch_idle()
    stored_intent = (scene.get("intents") or {}).get(str(line_index)) or {}
    intent = {
        "emotion": req.intended_emotion if req.intended_emotion is not None else stored_intent.get("emotion"),
        "pace": req.intended_pace if req.intended_pace is not None else stored_intent.get("pace"),
    }
    # Persist the effective intent so a re-open of the scene shows it.
    scene.setdefault("intents", {})[str(line_index)] = intent
    camera_enabled = bool(scene.get("camera_enabled") and frame is not None)
    report = df.analyze_line(
        line_index=line_index,
        transcript=transcript,
        duration_s=duration_s,
        segments=segments,
        audio=audio,
        frame=frame,
        intended_emotion=intent.get("emotion"),
        intended_pace=intent.get("pace"),
        camera_enabled=camera_enabled,
        ser_hint=req.ser_hint if config.component_mode("acting_ser") == "mock" else None,
        fer_hint=req.fer_hint if config.component_mode("acting_fer") == "mock" else None,
    )
    report_public = report.to_public()
    scene.setdefault("feedback", {})[str(line_index)] = report_public

    if advanced:
        scene["cursor"] = line_index + 1

    job.update_meta(matched=match.matched, advanced=advanced, whisper_backend=result.backend,
                    classifier_backend=report.speech_emotion.backend,
                    est_vram_gb=manager.estimated_vram_gb(),
                    loaded_models=list(manager.status()["loaded_models"]))
    job.complete(
        {
            "line": {"index": line_index, "character": line["character"], "text": line["text"]},
            "match": match.to_public(),
            "advanced": advanced,
            "feedback": report_public,
            "scene": _scene_public(scene),
        },
        phase=("Advanced" if advanced else "Line not matched — try again or skip"),
    )
    log.info("acting say job %s: line %d matched=%s (ratio %.2f) advanced=%s -- SER top '%s'%s",
             job.id, line_index, match.matched, match.ratio, advanced,
             report.speech_emotion.top,
             f", FER top '{report.facial_expression.top}'" if report.facial_expression else "")


@router.post("/scene/{scene_id}/say", response_model=JobResponse)
def say_line(scene_id: str, payload: SayRequest) -> JobResponse:
    store = session.get_store()
    scene = _get_scene_or_404(store, scene_id)
    line = _current_line(scene)
    if line is None:
        raise HTTPException(status_code=422, detail="the scene is already finished")
    if not _is_user_line(scene, line):
        raise HTTPException(status_code=422, detail="the current line is a CUE line -- play it (POST /cue)")
    if payload.intended_emotion is not None and payload.intended_emotion not in config.ACTING_INTENT_EMOTIONS:
        raise HTTPException(status_code=422, detail=f"unknown intended emotion '{payload.intended_emotion}'")
    if payload.intended_pace is not None and payload.intended_pace not in config.ACTING_INTENT_PACES:
        raise HTTPException(status_code=422, detail=f"unknown intended pace '{payload.intended_pace}'")
    audio, audio_mime = _decode_media(payload.audio, kind="recording")
    frame: Optional[bytes] = None
    if payload.camera_frame:
        frame_bytes, _ = _decode_image(payload.camera_frame)
        frame = frame_bytes
    _register_idle()
    job = _start_job(
        "say", {"scene_id": scene_id, "line": line["index"]},
        lambda j: _run_say_job(j, scene_id, payload, audio, audio_mime, frame),
    )
    return _to_response(job)
