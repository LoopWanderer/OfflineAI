"""service.py -- Dance Coach API router (Task 6.6).

`01_PROJECT_DESIGN.md` §7.2 item 3 + `dev_phases/PHASE_6_ATELIER.md` Task 6.6.
Mounted under `/api/atelier/dance_coach/...` by
`backend/products/atelier/__init__.py`, alongside the picker shell (Task 6.1) and
the other Atelier sub-modules. Dance Coach is the objective-mirror feedback loop:
pick/record a reference -> record an attempt -> match score + per-limb feedback +
overlay playback. Every model touchpoint runs under Dance Coach's OWN
product-scope (`config.DANCE_PRODUCT_ID`), one engine at a time.

The module-view flow (§7.2 "pick/record reference -> record attempt -> score +
per-limb feedback + overlay playback"):

    GET    /config                 catalogs + capability + the honest note (form data)
    GET    /job/{id}               shared poll for every background job

    -- Reference (primary: uploaded video; optional: MimicMotion; + demo clips) --
    GET    /references             session reference list (summaries)
    GET    /reference/{id}         one reference (summary + clip for playback)
    DELETE /reference/{id}         drop a reference
    POST   /reference/upload       extract pose from an uploaded/recorded clip -> job
    POST   /reference/demo         synthesize a demo-movement reference clip -> job
    POST   /reference/mimicmotion  OPTIONAL MimicMotion reference clip (gated) -> job

    -- Attempt -> score --
    POST   /attempt                extract attempt pose, DTW-compare, overlay -> job

    -- Practice music (ACE-Step presets) --
    POST   /music                  a practice beat from a preset/prompt -> job

    -- Instruction chat ("teach me the basic step of X") --
    POST   /chat                   VLM text guidance (SSE, KB-grounded)

All references / jobs live in the ephemeral `SessionStore` under the Dance Coach
product-scope and are wiped on leaving the sub-module (the picker's switch hook,
Task 6.1). Every clip/overlay download travels as an in-memory base64 `data:` URL
-- no separate file-serving route to path-traversal-guard.

Honest framing (the risk row): `config.DANCE_HONEST_NOTE` -- "An objective
practice mirror -- it measures match to the reference, it does not judge artistry"
-- is surfaced in `/config` and stamped on every score result.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session, vlm
from backend.products.atelier.dance_coach import compare as cmp
from backend.products.atelier.dance_coach import jobs
from backend.products.atelier.dance_coach import pose as pose_mod
from backend.products.atelier.dance_coach import reference_gen as refgen
from backend.products.audio_studio import music as music_engine

log = logging.getLogger("offline_ai.atelier.dance_coach")

router = APIRouter(prefix="/api/atelier/dance_coach", tags=["atelier_dance_coach"])

PRODUCT_ID = config.DANCE_PRODUCT_ID
FEATURE = "dance_coach"
GIF_MIME = "image/gif"
WAV_MIME = "audio/wav"

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

_REFERENCES_KEY = "dance_references"   # {ref_id: reference dict}, insertion-ordered


def _job_key(job_id: str) -> str:
    return f"dance_job:{job_id}"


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
# Data-URL helpers (clips travel as in-memory base64, like Wedding)
# ---------------------------------------------------------------------------

_EXT_BY_MIME = {
    "image/gif": "gif", "image/webp": "webp", "image/apng": "png", "image/png": "png",
    "video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov",
    "video/x-matroska": "mkv", "video/ogg": "ogv",
}


def _decode_data_url(url: str) -> tuple:
    """Parse a `data:<mime>;base64,<payload>` clip upload into `(bytes, mime)`."""
    if not url or not url.startswith("data:"):
        raise HTTPException(status_code=422, detail="expected a base64 data: URL for the clip")
    try:
        header, payload = url.split(",", 1)
        mime = header[5:].split(";", 1)[0].strip().lower() or "application/octet-stream"
        data = base64.b64decode(payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"could not decode the clip data URL: {exc}") from exc
    if not data:
        raise HTTPException(status_code=422, detail="the uploaded clip was empty")
    return data, mime


def _clip_ext(mime: str) -> str:
    return _EXT_BY_MIME.get((mime or "").split(";", 1)[0].strip().lower(), "bin")


def _download_payload(data: bytes, filename: str, mime: str) -> Dict[str, Any]:
    data_url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
    return {"filename": filename, "data_url": data_url, "bytes": len(data)}


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in (name or "dance"))[:48]


# ---------------------------------------------------------------------------
# Job plumbing
# ---------------------------------------------------------------------------


def _start_job(kind: str, meta: Dict[str, Any], worker) -> jobs.DanceJob:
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


def _to_response(job: jobs.DanceJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.DanceJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on leaving Dance Coach)",
        )
    return _to_response(job)


# ===========================================================================
# GET /config -- pure data for the module view
# ===========================================================================


@router.get("/config")
def get_config() -> Dict[str, Any]:
    return {
        "honest_note": config.DANCE_HONEST_NOTE,
        "mock_pose_note": config.DANCE_MOCK_POSE_NOTE,
        "pose_backend": config.component_mode("dance_pose"),
        "demo_movements": [
            {"id": mid, "name": m["name"], "description": m["description"]}
            for mid, m in config.DANCE_DEMO_MOVEMENTS.items()
        ],
        "default_demo_movement": config.DANCE_DEFAULT_DEMO_MOVEMENT,
        "limb_labels": dict(config.DANCE_LIMB_LABELS),
        "music_presets": [
            {"id": pid, "name": p["name"]} for pid, p in config.DANCE_MUSIC_PRESETS.items()
        ],
        "default_music_preset": config.DANCE_DEFAULT_MUSIC_PRESET,
        "music_bounds": {
            "min_s": config.DANCE_MUSIC_MIN_DURATION_S,
            "max_s": config.DANCE_MUSIC_MAX_DURATION_S,
            "default_s": config.DANCE_MUSIC_DEFAULT_DURATION_S,
        },
        "mimicmotion": refgen.mimicmotion_capability(),
        "mimicmotion_note": config.DANCE_MIMICMOTION_NOTE,
        "max_references": config.DANCE_MAX_REFERENCES,
    }


# ===========================================================================
# Reference store (session-scoped, in-memory)
# ===========================================================================


def _references(store: session.SessionStore) -> Dict[str, Any]:
    existing = store.get_result(PRODUCT_ID, _REFERENCES_KEY)
    if not isinstance(existing, dict):
        existing = {}
        store.record_result(PRODUCT_ID, _REFERENCES_KEY, existing)
    return existing


def _public_reference(ref: Dict[str, Any], *, include_clip: bool = False) -> Dict[str, Any]:
    out = {
        "id": ref["id"],
        "name": ref["name"],
        "source": ref["source"],
        "movement": ref.get("movement"),
        "summary": ref.get("summary", {}),
        "note": ref.get("note", ""),
    }
    if include_clip and ref.get("clip"):
        out["clip"] = ref["clip"]
    return out


def _get_reference_or_404(store: session.SessionStore, ref_id: str) -> Dict[str, Any]:
    ref = _references(store).get(ref_id)
    if not isinstance(ref, dict):
        raise HTTPException(
            status_code=404,
            detail=f"unknown reference '{ref_id}' (references are wiped on leaving Dance Coach)",
        )
    return ref


def _store_reference(store: session.SessionStore, ref: Dict[str, Any]) -> None:
    refs = _references(store)
    if ref["id"] not in refs and len(refs) >= config.DANCE_MAX_REFERENCES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"the reference library is full ({config.DANCE_MAX_REFERENCES}) -- "
                f"delete one before adding another"
            ),
        )
    refs[ref["id"]] = ref


@router.get("/references")
def list_references() -> Dict[str, Any]:
    refs = _references(session.get_store())
    return {"references": [_public_reference(r) for r in refs.values()]}


@router.get("/reference/{ref_id}")
def get_reference(ref_id: str) -> Dict[str, Any]:
    return _public_reference(_get_reference_or_404(session.get_store(), ref_id), include_clip=True)


@router.delete("/reference/{ref_id}")
def delete_reference(ref_id: str) -> Dict[str, Any]:
    refs = _references(session.get_store())
    if ref_id not in refs:
        raise HTTPException(status_code=404, detail=f"unknown reference '{ref_id}'")
    refs.pop(ref_id, None)
    return {"status": "ok", "deleted": ref_id}


def _make_reference_record(
    ref_id: str, name: str, source: str, seq: pose_mod.PoseSequence,
    clip_bytes: bytes, clip_mime: str, clip_name: str,
    *, movement: Optional[str] = None, gen: Optional[Dict[str, Any]] = None, note: str = "",
) -> Dict[str, Any]:
    return {
        "id": ref_id,
        "name": name or "Reference",
        "source": source,
        "movement": movement,
        "gen": gen or {},
        "note": note,
        "summary": seq.summary(),
        "clip": _download_payload(clip_bytes, clip_name, clip_mime),
        "_seq": seq,  # kept in-memory for scoring; never sent to the client
    }


# ===========================================================================
# POST /reference/upload -- pose extraction over an uploaded/recorded clip
# ===========================================================================


class ReferenceUploadRequest(BaseModel):
    clip: str                 # base64 data URL of the reference video/clip
    name: str = "Reference"


def _run_reference_upload_job(job: jobs.DanceJob, data: bytes, mime: str, name: str) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Tracking the reference pose…")
    pose_mod.acquire(manager=manager)
    _touch_idle()
    save_dir = _results_dir(f"reference/{job.id}")
    ext = _clip_ext(mime)
    clip_path = save_dir / f"reference.{ext}"
    clip_path.write_bytes(data)
    try:
        seq = refgen.build_reference(clip_path)
    except pose_mod.PoseExtractionError as exc:
        job.fail(str(exc))
        return
    ref_id = f"ref-{job.id}"
    record = _make_reference_record(
        ref_id, name, "upload", seq, data, mime, f"reference.{ext}",
    )
    try:
        _store_reference(session.get_store(), record)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return
    job.update_meta(est_vram_gb=manager.estimated_vram_gb(),
                    loaded_models=list(manager.status()["loaded_models"]))
    job.complete(
        {"reference": _public_reference(record, include_clip=True)},
        phase="Reference ready",
    )
    log.info("dance reference job %s: complete (upload, %s)", job.id, seq.summary())


@router.post("/reference/upload", response_model=JobResponse)
def upload_reference(payload: ReferenceUploadRequest) -> JobResponse:
    data, mime = _decode_data_url(payload.clip)
    _register_idle()
    job = _start_job(
        "reference", {"source": "upload"},
        lambda j: _run_reference_upload_job(j, data, mime, payload.name),
    )
    return _to_response(job)


# ===========================================================================
# POST /reference/demo -- synthesize a demo-movement reference clip
# ===========================================================================


class ReferenceDemoRequest(BaseModel):
    movement: str = config.DANCE_DEFAULT_DEMO_MOVEMENT
    name: str = ""


def _resolve_movement(movement: str) -> str:
    movement = (movement or config.DANCE_DEFAULT_DEMO_MOVEMENT).strip()
    if movement not in config.DANCE_DEMO_MOVEMENTS:
        raise HTTPException(
            status_code=422,
            detail=f"unknown movement '{movement}' -- must be one of {list(config.DANCE_DEMO_MOVEMENTS)}",
        )
    return movement


def _run_reference_demo_job(job: jobs.DanceJob, movement: str, name: str) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Preparing the reference clip…")
    save_dir = _results_dir(f"reference/{job.id}")
    gen = {"movement": movement, "n_frames": config.DANCE_DEMO_FRAMES,
           "cycles": config.DANCE_DEMO_CYCLES, "fps": config.DANCE_DEFAULT_FPS}
    clip_path = refgen.make_reference_clip(
        movement, save_dir / "reference.gif",
        n_frames=gen["n_frames"], cycles=gen["cycles"], fps=gen["fps"], size=config.DANCE_CLIP_SIZE,
    )
    data = clip_path.read_bytes()
    job.update(phase="Tracking the reference pose…")
    pose_mod.acquire(manager=manager)
    _touch_idle()
    try:
        seq = refgen.build_reference(clip_path)
    except pose_mod.PoseExtractionError as exc:
        job.fail(str(exc))
        return
    ref_id = f"ref-{job.id}"
    movement_name = config.DANCE_DEMO_MOVEMENTS[movement]["name"]
    record = _make_reference_record(
        ref_id, name or movement_name, "demo", seq, data, GIF_MIME, "reference.gif",
        movement=movement, gen=gen,
        note="Demo reference (a simple synthetic movement) so you can try the loop here.",
    )
    try:
        _store_reference(session.get_store(), record)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return
    job.update_meta(est_vram_gb=manager.estimated_vram_gb())
    job.complete(
        {"reference": _public_reference(record, include_clip=True)},
        phase="Reference ready",
    )
    log.info("dance reference job %s: complete (demo '%s')", job.id, movement)


@router.post("/reference/demo", response_model=JobResponse)
def demo_reference(payload: ReferenceDemoRequest) -> JobResponse:
    movement = _resolve_movement(payload.movement)
    _register_idle()
    job = _start_job(
        "reference", {"source": "demo", "movement": movement},
        lambda j: _run_reference_demo_job(j, movement, payload.name),
    )
    return _to_response(job)


# ===========================================================================
# POST /reference/mimicmotion -- OPTIONAL MimicMotion reference clip (gated)
# ===========================================================================


class ReferenceMimicRequest(BaseModel):
    movement: str = config.DANCE_DEFAULT_DEMO_MOVEMENT
    name: str = ""


def _run_reference_mimic_job(job: jobs.DanceJob, movement: str, name: str) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Generating a reference clip (MimicMotion)…")
    save_dir = _results_dir(f"reference/{job.id}")
    gen = {"movement": movement, "n_frames": config.DANCE_DEMO_FRAMES,
           "cycles": config.DANCE_DEMO_CYCLES, "fps": config.DANCE_DEFAULT_FPS}

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    try:
        result = refgen.generate_reference_clip(
            movement, save_dir / "reference.gif",
            n_frames=gen["n_frames"], cycles=gen["cycles"], fps=gen["fps"],
            size=config.DANCE_CLIP_SIZE, on_progress=on_progress,
        )
    except refgen.MimicMotionUnavailableError as exc:
        job.fail(str(exc))
        return
    except refgen.ReferenceError as exc:
        job.fail(str(exc))
        return
    clip_path = save_dir / result.filename
    job.update(phase="Tracking the reference pose…")
    pose_mod.acquire(manager=manager)
    _touch_idle()
    try:
        seq = refgen.build_reference(clip_path)
    except pose_mod.PoseExtractionError as exc:
        job.fail(str(exc))
        return
    ref_id = f"ref-{job.id}"
    movement_name = config.DANCE_DEMO_MOVEMENTS[movement]["name"]
    record = _make_reference_record(
        ref_id, name or movement_name, "mimicmotion", seq, result.clip_bytes, result.mime,
        result.filename, movement=movement, gen=gen,
        note=str(result.meta.get("note", "")),
    )
    try:
        _store_reference(session.get_store(), record)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return
    job.update_meta(backend=result.backend, est_vram_gb=manager.estimated_vram_gb())
    job.complete(
        {"reference": _public_reference(record, include_clip=True), "backend": result.backend},
        phase="Reference ready",
    )
    log.info("dance reference job %s: complete (mimicmotion '%s', %s)", job.id, movement, result.backend)


@router.post("/reference/mimicmotion", response_model=JobResponse)
def mimicmotion_reference(payload: ReferenceMimicRequest) -> JobResponse:
    cap = refgen.mimicmotion_capability()
    if not cap.get("available"):
        raise HTTPException(status_code=409, detail=str(cap.get("reason", config.DANCE_MIMICMOTION_NOTE)))
    movement = _resolve_movement(payload.movement)
    _register_idle()
    job = _start_job(
        "mimicmotion", {"movement": movement},
        lambda j: _run_reference_mimic_job(j, movement, payload.name),
    )
    return _to_response(job)


# ===========================================================================
# POST /attempt -- extract attempt pose, DTW-compare, render overlay
# ===========================================================================


class AttemptDemoSpec(BaseModel):
    quality: str = "good"          # "good" | "off"
    limb: Optional[str] = None     # override the movement's default off-limb


class AttemptRequest(BaseModel):
    reference_id: str
    clip: Optional[str] = None            # base64 data URL of the attempt clip
    demo: Optional[AttemptDemoSpec] = None  # or synthesize a demo attempt


def _prepare_attempt_clip(
    req: AttemptRequest, ref: Dict[str, Any], save_dir: Path
) -> tuple:
    """Return `(clip_path, planted)` for the attempt: an uploaded clip, or a
    synthesized demo attempt (good/off) keyed on the reference's demo movement."""
    if req.clip:
        data, mime = _decode_data_url(req.clip)
        ext = _clip_ext(mime)
        path = save_dir / f"attempt.{ext}"
        path.write_bytes(data)
        return path, {}
    if req.demo is None:
        raise HTTPException(status_code=422, detail="provide an attempt clip, or a demo spec")
    movement = ref.get("movement")
    if not movement:
        raise HTTPException(
            status_code=422,
            detail="demo attempts need a demo/MimicMotion reference (with a known movement); "
                   "for an uploaded reference, upload or record your attempt clip",
        )
    gen = ref.get("gen", {})
    quality = (req.demo.quality or "good").strip().lower()
    if quality not in ("good", "off"):
        raise HTTPException(status_code=422, detail="demo quality must be 'good' or 'off'")
    limb = req.demo.limb or config.DANCE_DEMO_MOVEMENTS[movement].get("off_limb", "left_arm")
    result = refgen.make_attempt_clip(
        movement, save_dir / "attempt.gif", quality=quality,
        n_frames=int(gen.get("n_frames", config.DANCE_DEMO_FRAMES)),
        cycles=float(gen.get("cycles", config.DANCE_DEMO_CYCLES)),
        fps=float(gen.get("fps", config.DANCE_DEFAULT_FPS)),
        size=config.DANCE_CLIP_SIZE, limb=limb,
    )
    return result["path"], result["planted"]


def _run_attempt_job(job: jobs.DanceJob, req: AttemptRequest) -> None:
    store = session.get_store()
    ref = _references(store).get(req.reference_id)
    if not isinstance(ref, dict) or not isinstance(ref.get("_seq"), pose_mod.PoseSequence):
        job.fail(f"unknown reference '{req.reference_id}' (references are wiped on leaving Dance Coach)")
        return
    manager = model_manager.get_manager()
    job.mark_running(phase="Preparing your attempt…")
    save_dir = _results_dir(f"attempt/{job.id}")

    try:
        clip_path, planted = _prepare_attempt_clip(req, ref, save_dir)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return

    job.update(phase="Tracking your pose…")
    pose_mod.acquire(manager=manager)
    _touch_idle()
    try:
        attempt_seq = pose_mod.extract_pose_sequence(clip_path, keep_frames=True)
    except pose_mod.PoseExtractionError as exc:
        job.fail(str(exc))
        return

    job.update(progress=0.6, phase="Aligning to the reference (DTW)…")
    ref_seq: pose_mod.PoseSequence = ref["_seq"]
    report = cmp.score_match(attempt_seq, ref_seq)

    job.update(progress=0.85, phase="Rendering the overlay…")
    overlay_path = cmp.render_overlay(
        attempt_seq, ref_seq, cmp.dtw(attempt_seq, ref_seq),
        save_dir / "overlay.gif",
    )
    overlay_bytes = Path(overlay_path).read_bytes()
    attempt_bytes = Path(clip_path).read_bytes()

    job.update_meta(score=report.score, est_vram_gb=manager.estimated_vram_gb(),
                    loaded_models=list(manager.status()["loaded_models"]))
    job.complete(
        {
            "report": report.to_public(),
            "overlay": _download_payload(overlay_bytes, "dance_overlay.gif", GIF_MIME),
            "attempt_clip": _download_payload(attempt_bytes, "dance_attempt.gif", GIF_MIME),
            "reference": _public_reference(ref),
            "planted": planted,   # demo attempts expose what was planted (debug/tests)
        },
        phase=f"Score: {report.score:.0f}/100",
    )
    log.info(
        "dance attempt job %s: complete (score=%.1f, ref='%s', est VRAM %.2fGB)",
        job.id, report.score, req.reference_id, manager.estimated_vram_gb(),
    )


@router.post("/attempt", response_model=JobResponse)
def score_attempt(payload: AttemptRequest) -> JobResponse:
    if not (payload.clip or payload.demo):
        raise HTTPException(status_code=422, detail="provide an attempt clip, or a demo spec")
    _register_idle()
    job = _start_job(
        "score", {"reference_id": payload.reference_id},
        lambda j: _run_attempt_job(j, payload),
    )
    return _to_response(job)


# ===========================================================================
# POST /music -- an ACE-Step practice beat from a preset (background job)
# ===========================================================================


class MusicRequest(BaseModel):
    preset: str = config.DANCE_DEFAULT_MUSIC_PRESET
    prompt: str = ""
    duration_s: Optional[float] = None
    instrumental: Optional[bool] = None
    seed: Optional[int] = None


def _resolve_music(req: MusicRequest) -> Dict[str, Any]:
    presets = config.DANCE_MUSIC_PRESETS
    preset = presets.get((req.preset or "").strip() or config.DANCE_DEFAULT_MUSIC_PRESET)
    if preset is None:
        raise HTTPException(
            status_code=422,
            detail=f"unknown music preset '{req.preset}' -- must be one of {list(presets)}",
        )
    prompt = (req.prompt or "").strip() or preset["prompt"]
    if req.prompt.strip() and preset["prompt"] not in prompt:
        prompt = f"{preset['prompt']}, {req.prompt.strip()}"
    duration = req.duration_s if req.duration_s is not None else preset["duration_s"]
    duration = max(config.DANCE_MUSIC_MIN_DURATION_S,
                   min(config.DANCE_MUSIC_MAX_DURATION_S, float(duration)))
    instrumental = preset["instrumental"] if req.instrumental is None else bool(req.instrumental)
    return {"preset_id": req.preset, "preset_name": preset["name"], "prompt": prompt,
            "duration_s": duration, "instrumental": instrumental}


def _swap_to_engine(manager, key: str) -> None:
    """Unload any resident Dance sibling (pose/VLM) before loading `key`, so the
    practice-music/instruction engine is the only Dance engine resident (the
    one-engine-at-a-time rule the Model Manager's one-PRODUCT rule doesn't cover
    within a single product-scope)."""
    status = manager.status()
    loaded = set(status["loaded_models"])
    siblings = loaded & (set(config.DANCE_ENGINE_KEYS) - {key})
    if status["active_product"] == PRODUCT_ID and siblings:
        log.info("Dance Coach: swapping engine -- unloading %s before '%s'", sorted(siblings), key)
        manager.unload_product(PRODUCT_ID)


def _run_music_job(job: jobs.DanceJob, spec: Dict[str, Any], seed: Optional[int]) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase=f"Composing the {spec['preset_name']}…")
    _swap_to_engine(manager, config.DANCE_MUSIC_KEY)

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    out_path = _results_dir(f"music/{job.id}") / "practice.wav"
    try:
        result = music_engine.generate(
            spec["prompt"], duration=spec["duration_s"], seed=seed,
            instrumental=spec["instrumental"], out_path=out_path,
            product_id=PRODUCT_ID, on_progress=on_progress, manager=manager,
        )
    except music_engine.MusicError as exc:
        log.warning("dance music job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    wav_bytes = Path(result.wav_path).read_bytes()
    safe = _safe_filename(spec["preset_name"] or "practice")
    job.update_meta(preset=spec["preset_id"], backend=result.backend, seed=result.seed,
                    duration_s=round(result.duration_s, 2), est_vram_gb=manager.estimated_vram_gb())
    job.complete(
        {
            "song": _download_payload(wav_bytes, f"{safe}.wav", WAV_MIME),
            "preset": spec["preset_id"], "preset_name": spec["preset_name"],
            "duration_s": round(result.duration_s, 2), "seed": result.seed,
            "backend": result.backend,
        },
        phase=f"Practice track ready — {spec['preset_name']} (~{result.duration_s:.0f}s)",
    )
    log.info("dance music job %s: complete (%s, %.1fs, backend=%s)",
             job.id, spec["preset_id"], result.duration_s, result.backend)


@router.post("/music", response_model=JobResponse)
def make_music(payload: MusicRequest) -> JobResponse:
    spec = _resolve_music(payload)
    _register_idle()
    job = _start_job(
        "music", {"preset": spec["preset_id"], "duration_s": spec["duration_s"]},
        lambda j: _run_music_job(j, spec, payload.seed),
    )
    return _to_response(job)


# ===========================================================================
# POST /chat -- VLM instruction chat ("teach me the basic step of X"), SSE
# ===========================================================================


class ChatRequest(BaseModel):
    message: str


@router.post("/chat")
async def instruction_chat(payload: ChatRequest, request: Request) -> StreamingResponse:
    """Stream a dance-instructor reply token by token (SSE) -- TEXT guidance only,
    grounded on the shared KB (e.g. a technique PDF the user added). Keeps a
    rolling chat history in the ephemeral session (wiped on leaving Dance Coach)."""
    user_message = (payload.message or "").strip()
    if not user_message:
        raise HTTPException(status_code=422, detail="message must not be empty")

    store = session.get_store()
    _register_idle()

    store.add_turn(PRODUCT_ID, "user", user_message)
    messages = store.build_chat_messages(PRODUCT_ID, system=config.DANCE_INSTRUCTION_SYSTEM_PROMPT)

    from backend.products.text_hub import kb_client

    grounding = await asyncio.to_thread(
        kb_client.ground, user_message, config.DANCE_KB_BUDGET_TOKENS,
        k=config.DANCE_KB_QUERY_K, min_score=config.DANCE_KB_MIN_SCORE, max_images=0,
    )
    messages = grounding.apply_to_messages(messages)
    prelude = [{"sources": grounding.source_payload}] if grounding.grounded else None
    if grounding.grounded:
        log.info("dance chat: grounded on %s", ", ".join(grounding.source_names()))

    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(_acquire_vlm, manager)
    except vlm.VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def record_reply(reply: str) -> None:
        store.add_turn(PRODUCT_ID, "assistant", reply)
        await session.maybe_roll_summary(PRODUCT_ID)

    stream = vlm.sse_token_stream(
        vlm.get_client(), messages,
        is_disconnected=request.is_disconnected,
        on_complete=record_reply, prelude=prelude, label=PRODUCT_ID,
    )
    return StreamingResponse(stream, media_type="text/event-stream", headers=_SSE_HEADERS)


def _acquire_vlm(manager) -> dict:
    """Make the VLM the only Dance engine resident (swap out pose/music first)."""
    _swap_to_engine(manager, config.DANCE_VLM_KEY)
    return manager.acquire(PRODUCT_ID, [config.DANCE_VLM_KEY])
