"""Task 5.2 mock-mode demo: XTTS-v2 TTS + voice cloning, end to end.

Run from the repo root:

    python scripts/demo_tts.py

It proves every sandbox-tier "Done when" item for Task 5.2 against the live
backend (via `TestClient` -- no server process, no network), plus the internal
`tts.synthesize()` API and the Higgs load-swap directly:

1. all 7 languages synthesize -> a valid WAV each (Text->Speech tab);
2. a cloned voice (from a synthetic ~6s reference) sounds DIFFERENT from the
   default -- proving the reference clip flows through to synthesis;
3. long multi-page text works via sentence chunking + concatenation
   (n_chunks > 1, one longer clip);
4. "save voice to disk" export -> delete -> import round-trips a cloned voice
   (reuse across restarts by re-uploading);
5. the internal `synthesize(text, lang, voice) -> Path` API Atelier imports
   in Phase 6;
6. the Model Manager lazy-loads XTTS on submit (~5GB estimate) and Release
   VRAM returns to baseline (service policy);
7. the optional Higgs pack (when enabled) load-swaps XTTS out FIRST -- the two
   never co-reside (`loaded_models` goes ['tts'] -> ['tts_emotional'] -> ['tts']).

In the sandbox (`EXECUTION_MODE="mock"`) each clip is a placeholder tone whose
pitch is keyed on language/voice/engine (a sidecar JSON records the request),
so only audio QUALITY / real cloning fidelity are deferred to Phase 8
(docs/DEFERRED_VERIFICATION.md, rows DV-181..DV-186); every other path here is
the real code.
"""

from __future__ import annotations

import base64
import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.audio_studio import jobs, tts  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def wav_data_url(seconds: float = 6.0, *, freq: int = 140, sample_rate: int = 16000) -> str:
    """A synthetic ~6s reference clip (a stand-in for a real recording)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        import math
        import struct

        frames = bytearray()
        for i in range(int(seconds * sample_rate)):
            frames += struct.pack("<h", int(0.2 * 32767 * math.sin(2 * math.pi * freq * i / sample_rate)))
        wav_file.writeframes(bytes(frames))
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def submit_tts(client: TestClient, payload: dict, label: str) -> dict:
    response = client.post("/api/audio_studio/tts", json=payload)
    assert response.status_code == 200, (label, response.text)
    job_id = response.json()["id"]
    assert jobs.join(job_id, timeout=15.0), f"{label}: job did not finish"
    final = client.get(f"/api/audio_studio/job/{job_id}").json()
    assert final["status"] == "complete", (label, final)
    meta = final["meta"]
    print(
        f"  {label}: {meta['engine']}/{meta['backend']} lang={meta['language']} "
        f"chunks={meta['n_chunks']} {final['audio']['duration_s']}s @ {meta['sample_rate']}Hz"
        f"{' [CLONED ' + meta['speaker_label'] + ']' if meta.get('cloned') else ''}"
    )
    return final


def first_frames(data_url: str, n: int = 80) -> bytes:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    with wave.open(io.BytesIO(raw), "rb") as wav_file:
        return wav_file.readframes(min(n, wav_file.getnframes()))


def vram(client: TestClient) -> float:
    return client.get("/api/models/status").json()["estimated_vram_gb"]


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001 -- no GPU in the sandbox
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    rule("OFFLINE AI -- Audio Studio TTS + voice cloning (XTTS-v2, mock mode)")
    print("  Driving /api/audio_studio/* + the internal tts.synthesize() API.")

    with TestClient(app) as client:
        client.post("/api/products/audio_studio/activate")

        rule("1. All 7 languages synthesize (Text->Speech)")
        heads = {}
        sentences = {
            "en": "Hello, this is a test of the speech synthesizer.",
            "es": "Hola, esta es una prueba del sintetizador de voz.",
            "fr": "Bonjour, ceci est un test du synthetiseur vocal.",
            "de": "Hallo, dies ist ein Test des Sprachsynthesizers.",
            "ru": "Privet, eto proverka sintezatora rechi.",
            "zh": "你好，这是语音合成的测试。",
            "ja": "こんにちは、これは音声合成のテストです。",
        }
        for lang in config.AUDIO_STUDIO_LANGUAGES:
            final = submit_tts(client, {"text": sentences[lang], "language": lang}, f"tts ({lang})")
            heads[lang] = first_frames(final["audio"]["data_url"])
        assert len(set(heads.values())) == len(heads), "languages should sound distinct"
        print(f"  -> all {len(heads)} languages produced DISTINCT audio; XTTS now resident, est VRAM {vram(client):.1f}GB")

        rule("2. Long multi-page text -> sentence chunking + concatenation")
        long_text = " ".join(
            f"This is paragraph sentence number {i}, long enough to force several chunks."
            for i in range(20)
        )
        short = submit_tts(client, {"text": "One short line."}, "short text")
        long = submit_tts(client, {"text": long_text}, "long text")
        assert long["meta"]["n_chunks"] > 1 and long["audio"]["duration_s"] > short["audio"]["duration_s"]
        print(f"  -> long text split into {long['meta']['n_chunks']} chunks and concatenated into one "
              f"{long['audio']['duration_s']}s clip")

        rule("3. Clone a voice (~6s reference) -> synthesize with it")
        ref = wav_data_url(6.0, freq=140)
        cloned = client.post("/api/audio_studio/clone", json={"name": "Marco", "audio": ref}).json()
        print(f"  cloned voice saved: id={cloned['id']!r} name={cloned['name']!r} ~{cloned['duration_s']}s")
        default_clip = submit_tts(client, {"text": "The same words, spoken twice.", "language": "en"}, "default voice")
        cloned_clip = submit_tts(
            client,
            {"text": "The same words, spoken twice.", "language": "en", "speaker": cloned["id"]},
            "cloned voice",
        )
        assert cloned_clip["meta"]["cloned"] is True
        assert first_frames(default_clip["audio"]["data_url"]) != first_frames(cloned_clip["audio"]["data_url"])
        print("  -> the cloned voice's audio DIFFERS from the default (reference clip flowed through)")

        rule("4. Save voice to disk: export -> delete -> import (reuse across restarts)")
        bundle = client.post(f"/api/audio_studio/voices/{cloned['id']}/export").json()
        print(f"  exported bundle: {bundle['filename']} ({len(bundle['data_url'])} chars, {bundle['mime']})")
        client.delete(f"/api/audio_studio/voices/{cloned['id']}")
        after_delete = [v["id"] for v in client.get("/api/audio_studio/voices").json()["voices"] if v["kind"] == "cloned"]
        imported = client.post("/api/audio_studio/voices/import", json={"bundle": bundle["data_url"]}).json()
        after_import = [v["name"] for v in client.get("/api/audio_studio/voices").json()["voices"] if v["kind"] == "cloned"]
        print(f"  after delete: cloned voices = {after_delete}; after import: {after_import}")
        assert not after_delete and imported["name"] == "Marco"

        rule("5. Internal API: tts.synthesize(text, lang, voice) -> Path (Atelier imports this)")
        p_default = tts.synthesize("Narrated by the default voice.", "en")
        p_cloned = tts.synthesize(
            "Narrated by a cloned voice.", "en",
            voice=_reference_to_tempfile(ref),
        )
        print(f"  synthesize() default -> {Path(p_default).name} ({Path(p_default).stat().st_size} bytes)")
        print(f"  synthesize() cloned  -> {Path(p_cloned).name} ({Path(p_cloned).stat().st_size} bytes)")
        assert Path(p_default).exists() and Path(p_cloned).exists()

        rule("6. Model Manager: XTTS resident on submit; Release VRAM -> baseline")
        print(f"  est VRAM with XTTS resident: {vram(client):.1f}GB (MODEL_TABLE 'tts' = "
              f"{config.MODEL_TABLE['tts'].vram_gb}GB)")
        client.post("/api/vram/release")
        print(f"  after Release VRAM: est VRAM {vram(client):.1f}GB, models = "
              f"{client.get('/api/models/status').json()['loaded_models']}")
        assert vram(client) == 0.0

        rule("7. Optional Higgs pack: the one-at-a-time load-swap (XTTS out FIRST)")
        _demo_higgs_swap(manager)

        rule("8. Exit-wipe: leaving Audio Studio drops the voice library + unloads the engine")
        submit_tts(client, {"text": "wipe me"}, "pre-wipe tts")
        print(f"  before wipe: est VRAM {vram(client):.1f}GB, cloned voices = "
              f"{[v['name'] for v in client.get('/api/audio_studio/voices').json()['voices'] if v['kind']=='cloned']}")
        client.post("/api/session/wipe", json={"product_id": "audio_studio"})
        print(f"  after wipe:  est VRAM {vram(client):.1f}GB, cloned voices = "
              f"{[v['name'] for v in client.get('/api/audio_studio/voices').json()['voices'] if v['kind']=='cloned']}")
        assert vram(client) == 0.0

    rule("DONE -- 7 languages, cloning, chunking, export/import, synthesize() API, "
         "VRAM lazy-load + Higgs swap all verified in mock mode")
    return 0


def _reference_to_tempfile(data_url: str) -> Path:
    import tempfile

    raw = base64.b64decode(data_url.split(",", 1)[1])
    handle, name = tempfile.mkstemp(suffix=".wav")
    import os

    os.close(handle)
    Path(name).write_bytes(raw)
    return Path(name)


def _demo_higgs_swap(manager) -> None:
    """Show the load-one-at-a-time swap with the Higgs flag ON (mock mode: the
    mock Higgs engine is always 'present' when enabled)."""
    original = config.AUDIO_STUDIO_HIGGS_ENABLED
    config.AUDIO_STUDIO_HIGGS_ENABLED = True
    try:
        manager.release_all()
        tts.reset_synthesizers()
        print(f"  higgs_available() with flag ON: {tts.higgs_available()}")
        tts.acquire_engine(manager, "xtts", "audio_studio")
        print(f"  load XTTS   -> loaded_models={manager.status()['loaded_models']} "
              f"(est {manager.estimated_vram_gb():.1f}GB)")
        tts.acquire_engine(manager, "higgs", "audio_studio")
        print(f"  switch Higgs-> loaded_models={manager.status()['loaded_models']} "
              f"(est {manager.estimated_vram_gb():.1f}GB)  <- XTTS was unloaded FIRST")
        assert manager.status()["loaded_models"] == ["tts_emotional"]
        tts.acquire_engine(manager, "xtts", "audio_studio")
        print(f"  switch back -> loaded_models={manager.status()['loaded_models']} "
              f"(est {manager.estimated_vram_gb():.1f}GB)")
        assert manager.status()["loaded_models"] == ["tts"]
        manager.release_all()
    finally:
        config.AUDIO_STUDIO_HIGGS_ENABLED = original
        tts.reset_synthesizers()


if __name__ == "__main__":
    raise SystemExit(main())
