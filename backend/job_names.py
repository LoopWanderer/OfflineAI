"""job_names.py -- the plain, user-facing name of each kind of job.

The owner's decision B8 (2026-12-15): the busy (503) message is plain, with no
internal names, e.g. "Busy: the Video Studio face swap is still running. Try
again when it finishes." The internal detail (model keys, product ids, what
the load would unload) goes to the log only.

Each product's job runner names its job ticket with `plain_name(product_id,
mode)` (`backend/job_context.py`), and the Model Manager puts that name in the
busy message. The names follow the page's own words (tab and button labels).
A name is a noun phrase that reads after "Busy:" and before "is still
running".

This module imports nothing from the app, so any job runner can use it.
"""

from __future__ import annotations

from typing import Dict, Tuple

# The product as the user sees it (the dashboard tile, or the Atelier card).
PRODUCT_NAMES: Dict[str, str] = {
    "text_hub": "Text Hub",
    "image_studio": "Image Studio",
    "audio_studio": "Audio Studio",
    "video_studio": "Video Studio",
    "knowledge_base": "Knowledge Base",
    "knowledge_base_visual_pdf": "Knowledge Base",
    "image_studio_training": "Image Studio",
    "atelier": "Atelier",
    "atelier_language_teacher": "Language Teacher",
    "atelier_wedding": "Wedding",
    "atelier_brand_designer": "Brand Designer",
    "atelier_clothes_designer": "Clothes Designer",
}

# (product id, job mode or kind) -> the job's plain name.
JOB_NAMES: Dict[Tuple[str, str], str] = {
    # Image Studio
    ("image_studio", "generate"): "the Image Studio image generation",
    ("image_studio", "enhance"): "the Image Studio enhancement",
    ("image_studio", "inpaint"): "the Image Studio inpaint",
    ("image_studio", "outpaint"): "the Image Studio outpaint",
    ("image_studio", "replacebg"): "the Image Studio background replacement",
    ("image_studio", "removebg"): "the Image Studio background removal",
    ("image_studio", "upscale"): "the Image Studio upscale",
    ("image_studio", "facerestore"): "the Image Studio face restore",
    ("image_studio", "sketch"): "the Image Studio sketch render",
    ("image_studio", "style"): "the Image Studio style transfer",
    ("image_studio", "tryon"): "the Image Studio try-on",
    ("image_studio", "subject_caption"): "the Custom Subject auto-caption",
    ("image_studio", "subject_train"): "the Custom Subject training",
    ("image_studio", "subject_infer"): "the Custom Subject generation",
    ("image_studio", "faceswap"): "the Image Studio face swap",
    ("image_studio", "staging_structure"): "the Virtual Staging room analysis",
    ("image_studio", "staging_furnish"): "the Virtual Staging furnish",
    ("image_studio", "staging_restyle"): "the Virtual Staging restyle",
    ("image_studio", "staging_exterior"): "the Virtual Staging exterior",
    ("image_studio", "staging_place_furniture"): "the Virtual Staging furniture placement",
    ("image_studio", "staging_multiview"): "the Virtual Staging multi-view",
    ("image_studio", "staging_sweep"): "the Staging pan-and-zoom clip",
    ("image_studio", "staging_touch_up"): "the Virtual Staging touch-up",
    ("image_studio", "staging_upscale"): "the Virtual Staging upscale",
    ("image_studio", "staging_lookaround"): "the look-around tour's 360° view",
    # Audio Studio
    ("audio_studio", "tts"): "the Audio Studio text-to-speech",
    ("audio_studio", "transcribe"): "the Audio Studio transcription",
    ("audio_studio", "music"): "the Audio Studio music generation",
    ("audio_studio", "music_mix"): "the Audio Studio vocal mix",
    # Video Studio
    ("video_studio", "faceswap"): "the Video Studio face swap",
    ("video_studio", "upscale"): "the Video Studio upscale",
    ("video_studio", "style"): "the Video Studio style filter",
    ("video_studio", "style_redraw"): "the Video Studio AI redraw",
    # Text Hub
    ("text_hub", "translate"): "the Text Hub translation",
    ("text_hub", "essay"): "the Text Hub essay",
    ("text_hub", "novel"): "the Text Hub novel draft",
    # Knowledge Base (its ingestion of an uploaded document)
    ("knowledge_base", "ingest"): "the Knowledge Base's document processing",
    # Atelier
    ("atelier_language_teacher", "author"): "the Language Teacher course authoring",
    ("atelier_language_teacher", "lesson_media"): "the Language Teacher lesson pictures and audio",
    ("atelier_wedding", "plan"): "the Wedding plan",
    ("atelier_wedding", "invitation"): "the Wedding invitation design",
    ("atelier_wedding", "photo"): "the Wedding photo fix-up",
    ("atelier_wedding", "music"): "the Wedding song",
    ("atelier_brand_designer", "concept"): "the Brand Designer concept",
    ("atelier_brand_designer", "logos"): "the Brand Designer logo drawing",
    ("atelier_clothes_designer", "analyze"): "the Clothes Designer photo analysis",
    ("atelier_clothes_designer", "design"): "the Clothes Designer design",
    ("atelier_clothes_designer", "tryon"): "the Clothes Designer try-on",
}


def plain_name(product_id: str, mode: str) -> str:
    """The job's plain name, e.g. "the Video Studio face swap". A job this
    table doesn't know gets its product's name ("an Image Studio job"), and
    an unknown product "another job": never an internal id."""
    name = JOB_NAMES.get((product_id, mode))
    if name:
        return name
    product = PRODUCT_NAMES.get(product_id)
    if product is None:
        return "another job"
    article = "an" if product[0].upper() in "AEIOU" else "a"
    return f"{article} {product} job"


def busy_message(name: str) -> str:
    """The plain busy (503) message for a request that a running job blocks."""
    return f"Busy: {name} is still running. Try again when it finishes."
