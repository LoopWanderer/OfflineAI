"""Task 0.14 -- Phase 0 offline verification, automated at the API level.

The runnable half of the phase-closing offline test. `docs/VERIFY_PHASE0.md`
is the human checklist walked with the network cable OUT; THIS script
automates the API-level checks in that checklist and prints PASS / FAIL per
item, so the operator runs one command instead of hand-driving every route.

    python scripts/verify_phase0.py                 # boots its own server, checks it, stops it
    python scripts/verify_phase0.py --base-url http://127.0.0.1:8000
    python scripts/verify_phase0.py --port 8123     # boot on a specific port
    python scripts/verify_phase0.py --video talk.mp4 --audio talk.wav   # real mode

In real mode (`OFFLINE_AI_EXECUTION_MODE=real`, or vlm/embeddings/whisper set
real in `OFFLINE_AI_COMPONENT_MODES`) give P0-07 a real clip and a real
recording with `--video` and `--audio`: the generated stand-ins (an mp4 header
with no frames, a 220 Hz tone) hold nothing for a real decoder or whisper. Real
mode also allows longer for each request and document, and P0-04 wants "Paris".

By default the script BOOTS THE APP ITSELF -- it spawns `uvicorn
backend.main:app` exactly the way `start_offline_ai.bat` does (minus the
browser), waits for readiness, runs every check against the live HTTP
surface, and stops it again. That makes it fully self-contained: on the
production machine you just run it after the offline install; in the Claude
Code on web sandbox it is the mock-mode demo. Point `--base-url` at an
already-running instance (e.g. one launched by `start_offline_ai.bat`) to
verify that exact process instead of spawning a new one.

What it checks (each prints PASS / FAIL), mapping to the Phase-0 "Offline
verify" and "Definition of Done":

    P0-01  offline environment switches + the whole app import graph
    P0-02  dashboard renders: six tiles, all assets local (no CDN)
    P0-03  live VRAM/RAM meters (GET /api/resources)
    P0-04  VLM answers a TEXT prompt, streamed token-by-token (SSE)
    P0-05  the model lazy-loaded and sits within the 16GB budget
    P0-06  the VLM memory guard is enforced (downscale + image cap)
    P0-07  KB ingests one document / image / video / audio each
    P0-08  a grounded KB query returns hits + serves the original media
    P0-09  per-item KB delete
    P0-10  Clear Knowledge Base
    P0-11  session wipe endpoint (leaving a product)
    P0-12  session wipe semantics: nothing session-related survives
    P0-13  Release VRAM returns the meter to baseline
    P0-14  a server restart empties the KB (ephemeral across restarts)

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode
(`EXECUTION_MODE="mock"`, the sandbox default) every check above runs for
real against the real routing/KB/session/Model-Manager code paths -- only
the engine OUTPUTS are mocked (the VLM's answer text, the image caption,
the transcript) and the VRAM figures are the Model Manager's estimates
rather than a `pynvml` reading. So this script PASSING in the sandbox proves
the plumbing, not the model quality or the real gigabytes. The three things
it cannot prove without the 16GB card -- a real VLM answer to a text/image
prompt, real peak VRAM staying < 16GB, and the real `pynvml` meter tracking
`nvidia-smi` -- are the deferred rows this task registered in
`docs/DEFERRED_VERIFICATION.md` (DV-036 ... DV-039) and are confirmed in
Phase 8 by flipping `OFFLINE_AI_EXECUTION_MODE=real` and re-running this
same script on the production machine with the network unplugged.

Exit code: 0 iff every check passed, else 1.
"""

from __future__ import annotations

import argparse
import io
import math
import mimetypes
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import httpx

# Allow `python scripts/verify_phase0.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from backend import config  # noqa: E402  (also sets the offline env switches)

REAL = any(config.component_mode(name) == "real"
           for name in ("vlm", "embeddings", "whisper"))

# A generous ceiling for any single HTTP call. Model loads (real mode) and
# background ingestion can be slow on a budget card; streaming keeps the UI
# alive long before this trips. Override with --http-timeout.
DEFAULT_HTTP_TIMEOUT_S = 900.0 if REAL else 120.0
# How long to wait for a spawned server to answer GET /api/products.
SERVER_READY_TIMEOUT_S = 90.0
# How long to wait for one KB document to reach `complete` / `error`.
INGEST_TIMEOUT_S = 900.0 if REAL else 180.0
# Peak VRAM budget for the production 16GB card (the whole point of Phase 0).
VRAM_BUDGET_GB = 16.0


# ---------------------------------------------------------------------------
# Check result + a tiny registry
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """One checklist line's outcome."""

    check_id: str
    name: str
    passed: bool
    detail: str = ""
    # A short reminder of what real hardware still has to confirm for this
    # item (printed under a PASS in mock mode -- never used to fake a pass).
    hardware_note: str = ""


@dataclass
class Context:
    """State threaded across checks (baseline reading, ingested doc ids)."""

    baseline_vram_gb: Optional[float] = None
    doc_ids: Dict[str, str] = field(default_factory=dict)  # media_type -> doc_id
    # Real files for P0-07 (--video / --audio); the generated stand-ins otherwise.
    media: Dict[str, Path] = field(default_factory=dict)  # media_type -> file


# ---------------------------------------------------------------------------
# Sample media builders (all generated in-process; work offline). Copied from
# scripts/test_kb_ingest.py so this script has no cross-script import.
# ---------------------------------------------------------------------------


def make_pdf(pages_text: List[str]) -> bytes:
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n_pages = len(pages_text)
    page_start, content_start = 4, 4 + len(pages_text)
    kids = " ".join(f"{page_start + i} 0 R" for i in range(n_pages))
    objs = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>"),
        (3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]
    for i, text in enumerate(pages_text):
        objs.append((page_start + i,
                     f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                     f"/Resources << /Font << /F1 3 0 R >> >> "
                     f"/Contents {content_start + i} 0 R >>"))
        stream = f"BT /F1 12 Tf 72 720 Td ({esc(text)}) Tj ET"
        objs.append((content_start + i,
                     f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"))
    objs.sort()
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = {}
    for num, body in objs:
        offsets[num] = out.tell()
        out.write(f"{num} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    max_obj = max(o[0] for o in objs)
    out.write(f"xref\n0 {max_obj + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for num in range(1, max_obj + 1):
        out.write(f"{offsets[num]:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {max_obj + 1} /Root 1 0 R >>\n"
              f"startxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def make_png() -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (800, 600), "white")
    ImageDraw.Draw(image).ellipse((250, 150, 550, 450), fill="red")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_big_png(long_edge: int = 2000) -> bytes:
    """A deliberately oversized image so the memory guard has to downscale."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (long_edge, long_edge * 3 // 4), "white")
    ImageDraw.Draw(image).ellipse(
        (long_edge // 4, long_edge // 6, long_edge * 3 // 4, long_edge * 2 // 3),
        fill="red",
    )
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_wav(seconds: float = 4.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(
            struct.pack("<h", int(2500 * math.sin(2 * math.pi * 220 * i / rate)))
            for i in range(int(rate * seconds))
        ))
    return buf.getvalue()


def make_mp4() -> bytes:
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 256


# ---------------------------------------------------------------------------
# The managed server (spawns uvicorn like start_offline_ai.bat does)
# ---------------------------------------------------------------------------


def _free_port(preferred: int, host: str = "127.0.0.1") -> int:
    """Return `preferred` if bindable, else an OS-chosen free port. Keeps the
    script from colliding with a `start_offline_ai.bat` already on :8000."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


class ManagedServer:
    """Owns a `uvicorn backend.main:app` subprocess. `start()`/`stop()` bracket
    the checks; `restart()` bounces it for the KB-ephemerality check (the fresh
    process's startup wipe empties `store/`)."""

    def __init__(self, host: str, port: int, log_path: Path) -> None:
        self.host = host
        self.port = port
        self.log_path = log_path
        self._proc: Optional[subprocess.Popen] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(self.log_path, "ab")
        env = dict(os.environ)
        cuda_libs = _REPO_ROOT / "engines" / "llama_cpp" / "lib"
        if sys.platform.startswith("linux") and cuda_libs.is_dir():
            # As start_offline_ai.sh does: faster-whisper loads CUDA 12's
            # libcublas by name, and it ships beside llama-server.
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                [str(cuda_libs)] + [p for p in [env.get("LD_LIBRARY_PATH")] if p])
        # Inherit the environment so OFFLINE_AI_EXECUTION_MODE=real (Phase 8)
        # and the offline switches propagate to the child.
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app",
             "--host", self.host, "--port", str(self.port), "--log-level", "warning"],
            cwd=str(_REPO_ROOT), env=env,
            stdout=log_file, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        self._wait_ready()

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + SERVER_READY_TIMEOUT_S
        url = f"{self.base_url}/api/products"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"uvicorn exited early (code {self._proc.returncode}); "
                    f"see {self.log_path}"
                )
            try:
                if httpx.get(url, timeout=2.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        raise RuntimeError(
            f"server did not become ready within {SERVER_READY_TIMEOUT_S:.0f}s "
            f"at {self.base_url}; see {self.log_path}"
        )

    def stop(self) -> None:
        if self._proc is None:
            return
        self._proc.terminate()
        try:
            self._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=5)
        self._proc = None

    def restart(self) -> None:
        self.stop()
        self.start()


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


class Api:
    """Thin httpx wrapper bound to one base_url."""

    def __init__(self, base_url: str, timeout_s: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout_s

    def get(self, path: str, **kw) -> httpx.Response:
        return httpx.get(f"{self.base_url}{path}", timeout=self.timeout, **kw)

    def post(self, path: str, **kw) -> httpx.Response:
        return httpx.post(f"{self.base_url}{path}", timeout=self.timeout, **kw)

    def delete(self, path: str, **kw) -> httpx.Response:
        return httpx.delete(f"{self.base_url}{path}", timeout=self.timeout, **kw)

    def vram_used_gb(self) -> float:
        return float(self.get("/api/resources").json()["vram"]["used_gb"])

    def models_status(self) -> dict:
        return self.get("/api/models/status").json()

    def sse_chat(self, prompt: str) -> tuple[List[str], bool, str]:
        """POST /api/dev/chat and read the SSE stream. Returns
        (token events, saw_[DONE], assembled answer)."""
        import json

        tokens: List[str] = []
        saw_done = False
        with httpx.stream(
            "POST", f"{self.base_url}/api/dev/chat",
            json={"prompt": prompt}, timeout=self.timeout,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: "):]
                if payload == "[DONE]":
                    saw_done = True
                    break
                event = json.loads(payload)
                if "token" in event:
                    tokens.append(event["token"])
                elif "error" in event:
                    raise RuntimeError(f"stream error event: {event['error']}")
        return tokens, saw_done, "".join(tokens)

    def kb_add(self, filename: str, content_type: str, data: bytes) -> str:
        response = self.post(
            "/api/kb/add", files={"file": (filename, data, content_type)}
        )
        response.raise_for_status()
        return response.json()["document"]["doc_id"]

    def kb_wait(self, doc_id: str, timeout_s: float = INGEST_TIMEOUT_S) -> dict:
        deadline = time.monotonic() + timeout_s
        status: dict = {}
        while time.monotonic() < deadline:
            status = self.get(f"/api/kb/status/{doc_id}").json()
            if status["state"] in ("complete", "error"):
                return status
            time.sleep(0.05)
        return status

    def kb_list(self) -> List[dict]:
        return self.get("/api/kb/list").json()["documents"]


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------
# Each returns a CheckResult. They run in order and share `ctx`; a check that
# needs prior state (a doc id, the baseline reading) reads it from `ctx` and,
# where cheap, re-seeds it so it can still give a real signal in isolation.


def check_offline_environment(api: Api, ctx: Context) -> CheckResult:
    """P0-01 -- the offline switches are set and the whole app import graph
    loads (the same thing verify_offline_install.py's core tier proves)."""
    import importlib

    problems: List[str] = []
    for name, want in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
        got = os.environ.get(name)
        if got != want:
            problems.append(f"{name}={got!r} (want {want!r})")
    if not os.environ.get("HF_HOME"):
        problems.append("HF_HOME unset")
    for module in ("fastapi", "httpx", "PIL", "numpy", "faiss", "psutil",
                   "backend.main"):
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"import {module}: {type(exc).__name__}: {exc}")
    passed = not problems
    detail = ("offline switches set; app import graph (through backend.main) "
              f"loads; EXECUTION_MODE={config.EXECUTION_MODE}"
              if passed else "; ".join(problems))
    return CheckResult(
        "P0-01", "Offline environment + app imports", passed, detail,
        hardware_note="The full offline install from the wheelhouse is "
        "DV-029/DV-030 (run scripts/install_offline.bat + "
        "verify_offline_install.py with the cable out).",
    )


def check_dashboard(api: Api, ctx: Context) -> CheckResult:
    """P0-02 -- the six-tile dashboard renders and every asset is local."""
    index = api.get("/")
    products = api.get("/api/products").json()
    ids = {p["id"] for p in products}
    expected = {"text_hub", "image_studio", "audio_studio", "video_studio",
                "atelier", "knowledge_base"}
    css = api.get("/css/style.css")
    meter_js = api.get("/js/resource_meter.js")
    text = index.text
    checks = {
        "GET / == 200": index.status_code == 200,
        "index is HTML": "text/html" in index.headers.get("content-type", ""),
        "'OFFLINE AI' in page": "OFFLINE AI" in text,
        "tile grid present": "tile-grid" in text,
        "six products": ids == expected,
        "no CDN / external URL": ("cdn." not in text.lower()
                                  and "http://" not in text
                                  and "https://" not in text),
        "css served locally": css.status_code == 200,
        "resource_meter.js served": meter_js.status_code == 200,
    }
    failed = [k for k, ok in checks.items() if not ok]
    passed = not failed
    detail = (f"dashboard renders, {len(ids)} tiles, all assets local"
              if passed else "failed: " + ", ".join(failed))
    return CheckResult(
        "P0-02", "Dashboard renders (six tiles, no CDN)", passed, detail,
        hardware_note="start_offline_ai.bat launching + auto-opening the "
        "browser on Windows is DV-001.",
    )


def check_meters(api: Api, ctx: Context) -> CheckResult:
    """P0-03 -- live VRAM/RAM meters. Captures the VRAM baseline for P0-13."""
    first = api.get("/api/resources").json()
    time.sleep(0.3)
    second = api.get("/api/resources").json()
    shape_ok = all(
        set(first[k]) == {"used_gb", "total_gb"} for k in ("vram", "ram")
    )
    values_ok = (first["vram"]["total_gb"] > 0 and first["ram"]["total_gb"] > 0
                 and first["vram"]["used_gb"] >= 0 and first["ram"]["used_gb"] >= 0)
    ctx.baseline_vram_gb = float(first["vram"]["used_gb"])
    passed = shape_ok and values_ok
    detail = (f"VRAM {first['vram']['used_gb']:.2f}/{first['vram']['total_gb']:.0f}GB, "
              f"RAM {first['ram']['used_gb']:.2f}/{first['ram']['total_gb']:.1f}GB "
              f"(baseline VRAM captured for the Release-VRAM check)"
              if passed else "malformed /api/resources payload")
    return CheckResult(
        "P0-03", "Live VRAM/RAM meters", passed, detail,
        hardware_note="The real pynvml VRAM reading tracking nvidia-smi on "
        "the 16GB card is DV-002.",
    )


def check_vlm_text_streaming(api: Api, ctx: Context) -> CheckResult:
    """P0-04 -- the VLM answers a text prompt, streamed token-by-token (SSE),
    lazy-loading on this first message."""
    tokens, saw_done, answer = api.sse_chat(
        "In one short sentence: what is the capital of France?"
    )
    passed = len(tokens) >= 2 and saw_done and bool(answer.strip())
    if config.component_mode("vlm") == "real":
        passed = passed and "paris" in answer.lower()
    snippet = answer.strip().replace("\n", " ")[:80]
    detail = (f"{len(tokens)} token events + [DONE]; answer: {snippet!r}"
              if passed
              else f"tokens={len(tokens)} saw_done={saw_done} answer={answer!r}")
    return CheckResult(
        "P0-04", "VLM text prompt + SSE streaming", passed, detail,
        hardware_note="A REAL llama.cpp answer naming Paris (text) and the "
        "live typing effect over real tokens are DV-036/DV-014; "
        "stop-on-disconnect is DV-015.",
    )


def check_lazy_load_budget(api: Api, ctx: Context) -> CheckResult:
    """P0-05 -- the VLM lazy-loaded (P0-04's chat) and its estimated footprint
    sits within the 16GB budget; the meter reflects the load."""
    status = api.models_status()
    used = api.vram_used_gb()
    loaded = status.get("loaded_models", [])
    est = float(status.get("estimated_vram_gb", 0.0))
    passed = ("vlm" in loaded and 0 < est <= VRAM_BUDGET_GB
              and used <= VRAM_BUDGET_GB)
    detail = (f"loaded={loaded} active={status.get('active_product')} "
              f"est_vram={est:.2f}GB, meter={used:.2f}GB (<= {VRAM_BUDGET_GB:.0f}GB)"
              if passed
              else f"loaded={loaded} est_vram={est:.2f}GB meter={used:.2f}GB")
    return CheckResult(
        "P0-05", "Lazy-load within the 16GB budget", passed, detail,
        hardware_note="Real PEAK VRAM < 16GB during a text and a 4-image "
        "prompt is DV-012 (measured with nvidia-smi).",
    )


def check_memory_guard(api: Api, ctx: Context) -> CheckResult:
    """P0-06 -- the VLM memory guard (pure Python; identical in mock/real):
    it downscales an oversized image to the long-edge cap and refuses more
    than VLM_MAX_IMAGES_PER_PROMPT images. This is the in-process code path
    that keeps a multimodal prompt inside the 16GB budget."""
    from backend import vlm

    limit = config.VLM_IMAGE_MAX_LONG_EDGE
    big = make_big_png(long_edge=2000)
    data_url = vlm.image_bytes_to_data_url(big, "image/png")

    # (a) downscale: a 2000px image comes back <= the configured long edge.
    guarded = vlm.apply_memory_guard([vlm.make_image_message("what is this?", data_url)])
    from PIL import Image

    part = guarded[0]["content"][1]["image_url"]["url"]
    raw, _ = vlm.data_url_to_image_bytes(part)
    with Image.open(io.BytesIO(raw)) as img:
        long_edge = max(img.size)
    downscaled_ok = long_edge <= limit

    # (b) the per-prompt image cap is enforced.
    too_many = [
        {"type": "text", "text": "too many"},
        *[{"type": "image_url", "image_url": {"url": data_url}}
          for _ in range(config.VLM_MAX_IMAGES_PER_PROMPT + 1)],
    ]
    cap_enforced = False
    try:
        vlm.apply_memory_guard([{"role": "user", "content": too_many}])
    except vlm.TooManyImagesError:
        cap_enforced = True

    passed = downscaled_ok and cap_enforced
    detail = (f"2000px image downscaled to {long_edge}px (cap {limit}); "
              f">{config.VLM_MAX_IMAGES_PER_PROMPT} images refused"
              if passed
              else f"downscaled_ok={downscaled_ok} (->{long_edge}px) "
                   f"cap_enforced={cap_enforced}")
    return CheckResult(
        "P0-06", "VLM memory guard enforced", passed, detail)


def check_kb_ingest_media(api: Api, ctx: Context) -> CheckResult:
    """P0-07 -- ingest one document, image, video, and audio each; every one
    reaches `complete` with at least one indexed chunk."""
    samples = [
        ("document", "capitals.pdf", "application/pdf",
         make_pdf(["Paris is the capital of France and sits on the Seine.",
                   "Berlin is the capital of Germany and its largest city."])),
        ("image", "red_circle.png", "image/png", make_png()),
        ("video", "clip.mp4", "video/mp4", make_mp4()),
        ("audio", "tone.wav", "audio/wav", make_wav(seconds=8.0)),
    ]
    for i, (media, _, _, _) in enumerate(samples):
        given = ctx.media.get(media)
        if given is not None:
            mime = mimetypes.guess_type(given.name)[0] or f"{media}/{given.suffix[1:]}"
            samples[i] = (media, given.name, mime, given.read_bytes())
    results: List[str] = []
    all_ok = True
    for media, filename, content_type, data in samples:
        try:
            doc_id = api.kb_add(filename, content_type, data)
            status = api.kb_wait(doc_id)
            ok = status["state"] == "complete" and status.get("num_chunks", 0) > 0
            if ok:
                ctx.doc_ids[media] = doc_id
            else:
                all_ok = False
            results.append(f"{media}={status['state']}"
                           f"({status.get('num_chunks', 0)}ch)")
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            results.append(f"{media}=EXC:{type(exc).__name__}")
    listed = len(api.kb_list())
    passed = all_ok and listed == len(samples)
    detail = f"{', '.join(results)}; list={listed}"
    return CheckResult(
        "P0-07", "KB ingest: document / image / video / audio", passed, detail,
        hardware_note="Real captions (DV-019), real whisper transcripts "
        "(DV-021), and real video keyframe decode (DV-022) need the models.",
    )


def check_kb_grounded_query(api: Api, ctx: Context) -> CheckResult:
    """P0-08 -- a grounded query returns hits, and an image/keyframe hit's
    ORIGINAL file is served back (so the VLM can answer on the real pixels)."""
    doc_hits = api.post("/api/kb/query",
                        json={"text": "What is the capital of France?", "k": 3}).json()["hits"]
    img_hits = api.post("/api/kb/query",
                        json={"text": "an image of a red shape", "k": 5}).json()["hits"]
    doc_ok = len(doc_hits) >= 1
    # An image/keyframe hit whose original serves back as an image is the
    # "grounded on the actual pixels" evidence (resolve_media path).
    served = ""
    image_id = ctx.doc_ids.get("image")
    file_ok = False
    if image_id:
        resp = api.get(f"/api/kb/file/{image_id}")
        file_ok = resp.status_code == 200 and resp.headers.get(
            "content-type", "").startswith("image/")
        served = f"file/{image_id[:8]}={resp.status_code} " \
                 f"{resp.headers.get('content-type', '')}"
    passed = doc_ok and file_ok
    detail = (f"doc query {len(doc_hits)} hit(s) (top={doc_hits[0]['media_type']}), "
              f"image query {len(img_hits)} hit(s); original served: {served}"
              if passed
              else f"doc_hits={len(doc_hits)} file_ok={file_ok} {served}")
    return CheckResult(
        "P0-08", "Grounded KB query + original media served", passed, detail,
        hardware_note="The image-prompt answer GROUNDED on the real pixels "
        "(names the red circle) is DV-020; semantic (not lexical) retrieval "
        "is DV-018.",
    )


def check_kb_delete(api: Api, ctx: Context) -> CheckResult:
    """P0-09 -- per-item delete removes exactly one document, and deleting a
    gone id 404s."""
    before = api.kb_list()
    if not before:
        # Self-seed so the check still gives a real signal in isolation.
        doc_id = api.kb_add("seed.txt", "text/plain", b"A seed document.")
        api.kb_wait(doc_id)
        before = api.kb_list()
    target = before[0]["doc_id"]
    first = api.delete(f"/api/kb/{target}")
    after = api.kb_list()
    again = api.delete(f"/api/kb/{target}")
    passed = (first.status_code == 200
              and len(after) == len(before) - 1
              and all(d["doc_id"] != target for d in after)
              and again.status_code == 404)
    detail = (f"deleted 1 ({len(before)}->{len(after)}); re-delete -> "
              f"{again.status_code}"
              if passed
              else f"delete={first.status_code} {len(before)}->{len(after)} "
                   f"re-delete={again.status_code}")
    return CheckResult("P0-09", "KB per-item delete", passed, detail)


def check_kb_clear(api: Api, ctx: Context) -> CheckResult:
    """P0-10 -- Clear Knowledge Base empties the store."""
    if not api.kb_list():
        doc_id = api.kb_add("seed.txt", "text/plain", b"Another seed document.")
        api.kb_wait(doc_id)
    before = len(api.kb_list())
    cleared = api.post("/api/kb/clear").json()
    after = len(api.kb_list())
    passed = after == 0 and cleared.get("status") == "ok"
    detail = (f"cleared {cleared.get('removed')} doc(s); list {before}->{after}"
              if passed else f"removed={cleared.get('removed')} list={after}")
    return CheckResult("P0-10", "Clear Knowledge Base", passed, detail)


def check_session_wipe_endpoint(api: Api, ctx: Context) -> CheckResult:
    """P0-11 -- POST /api/session/wipe (what the browser's page-leave beacon
    hits) accepts a product id and a bare call."""
    seed_tokens, _, _ = api.sse_chat("Remember this for the session, please.")
    with_id = api.post("/api/session/wipe", json={"product_id": "text_hub"})
    bare = api.post("/api/session/wipe")
    passed = (with_id.status_code == 200 and with_id.json().get("status") == "ok"
              and bare.status_code == 200 and bare.json().get("status") == "ok")
    detail = (f"seeded a session ({len(seed_tokens)} tokens), wipe(text_hub) & "
              f"wipe(all) both ok"
              if passed
              else f"with_id={with_id.status_code} bare={bare.status_code}")
    return CheckResult(
        "P0-11", "Session wipe endpoint (leaving a product)", passed, detail,
        hardware_note="Leaving a product freeing a service model's REAL VRAM "
        "immediately is DV-008.",
    )


def check_session_wipe_semantics(api: Api, ctx: Context) -> CheckResult:
    """P0-12 -- the session wipe really leaves nothing behind (in-process,
    against the real SessionStore in an isolated temp root): memory cleared,
    the one on-disk foothold -- the temp-uploads folder -- securely deleted."""
    from backend.session import SessionStore

    scratch = Path(tempfile.mkdtemp(prefix="verify_phase0_session_"))
    try:
        store = SessionStore(tmp_root=scratch / "tmp", max_turns=16)
        store.add_turn("text_hub", "user", "sensitive detail")
        store.add_turn("text_hub", "assistant", "noted")
        upload = store.save_upload("text_hub", "secret.txt", b"private bytes")
        had_session = store.has_session("text_hub")
        upload_existed = upload.is_file()
        store.wipe("text_hub")
        gone = not store.has_session("text_hub")
        upload_gone = not upload.exists()
        # After a full wipe_all the temp root itself is removed.
        store.wipe_all()
        root_gone = not store.tmp_root.exists()
        passed = (had_session and upload_existed and gone and upload_gone
                  and root_gone)
        detail = ("session + temp upload created then wiped: memory cleared, "
                  "temp file securely deleted, temp root removed"
                  if passed
                  else f"had={had_session} upload_existed={upload_existed} "
                       f"gone={gone} upload_gone={upload_gone} root_gone={root_gone}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return CheckResult(
        "P0-12", "Session wipe semantics (nothing survives)", passed, detail)


def check_release_vram(api: Api, ctx: Context) -> CheckResult:
    """P0-13 -- Release VRAM returns the meter to baseline: load a model, hit
    POST /api/vram/release, confirm the meter drops back and nothing stays
    resident."""
    # Ensure something is resident (independent of earlier checks).
    api.post("/api/dev/submit",
             json={"product_id": "text_hub", "style": "chatbot",
                   "model_keys": ["vlm"]})
    loaded_before = api.models_status().get("loaded_models", [])
    vram_loaded = api.vram_used_gb()

    release = api.post("/api/vram/release")
    status_after = api.models_status()
    vram_after = api.vram_used_gb()

    baseline = ctx.baseline_vram_gb if ctx.baseline_vram_gb is not None else 0.0
    # Allow a little slack for real-driver overhead; in mock it returns to 0.0.
    returned_to_baseline = vram_after <= baseline + 0.5
    passed = (release.status_code == 200
              and bool(loaded_before)
              and status_after.get("loaded_models") == []
              and status_after.get("estimated_vram_gb", 1.0) == 0.0
              and returned_to_baseline)
    detail = (f"loaded {loaded_before} @ {vram_loaded:.2f}GB -> released -> "
              f"{vram_after:.2f}GB (baseline {baseline:.2f}GB), nothing resident"
              if passed
              else f"loaded_before={loaded_before} vram {vram_loaded:.2f}->"
                   f"{vram_after:.2f} baseline={baseline:.2f} "
                   f"after={status_after}")
    return CheckResult(
        "P0-13", "Release VRAM returns the meter to baseline", passed, detail,
        hardware_note="On the card, Release VRAM dropping real GPU memory to "
        "baseline (llama-server killed) is DV-003/DV-013.",
    )


def check_restart_empties_kb(
    api: Api, ctx: Context, server: Optional[ManagedServer]
) -> CheckResult:
    """P0-14 -- the KB is ephemeral across restarts. Managed-server mode adds a
    document, bounces the real uvicorn process, and confirms the fresh server
    starts empty. External (--base-url) mode proves the wipe LOGIC that runs on
    restart against an isolated temp store (the live restart is the manual
    checklist step)."""
    if server is not None:
        doc_id = api.kb_add("survives_until_restart.txt", "text/plain",
                            b"This must NOT survive a server restart.")
        api.kb_wait(doc_id)
        before = len(api.kb_list())
        server.restart()
        after = len(api.kb_list())
        passed = before >= 1 and after == 0
        detail = (f"added a doc (list={before}), restarted uvicorn, list={after} "
                  f"-- the KB is wiped on server start/stop"
                  if passed else f"before={before} after={after}")
        return CheckResult("P0-14", "Server restart empties the KB", passed, detail)

    # External server: prove the wipe that fires on start/stop, in-process.
    from backend.knowledge_base import lifecycle

    scratch = Path(tempfile.mkdtemp(prefix="verify_phase0_kbwipe_"))
    try:
        (scratch / "README.md").write_text("keep me\n", encoding="utf-8")
        (scratch / "index").mkdir()
        (scratch / "index" / "kb_docs.json").write_text(
            '{"documents": [{"doc_id": "x"}]}', encoding="utf-8")
        originals = scratch / "originals" / "x"
        originals.mkdir(parents=True)
        (originals / "f.txt").write_text("data", encoding="utf-8")
        lifecycle.wipe_store(store_dir=scratch, reason="verify_phase0 restart proof")
        # wipe_store preserves README.md and RECREATES empty index/ and
        # originals/ dirs (so the next add/query has somewhere to write) --
        # so the proof is: the committed README survives, but every scrap of
        # doc data (the manifest + the original) is gone.
        readme_kept = (scratch / "README.md").is_file()
        manifest_gone = not (scratch / "index" / "kb_docs.json").exists()
        original_gone = not (scratch / "originals" / "x").exists()
        index_empty = not any((scratch / "index").iterdir())
        originals_empty = not any((scratch / "originals").iterdir())
        passed = (readme_kept and manifest_gone and original_gone
                  and index_empty and originals_empty)
        detail = ("restart wipe (lifecycle.wipe_store) removed the manifest + "
                  "originals (index/ & originals/ recreated empty), preserved "
                  "README.md -- the exact code the server runs on start/stop"
                  if passed
                  else f"readme_kept={readme_kept} manifest_gone={manifest_gone} "
                       f"original_gone={original_gone} index_empty={index_empty} "
                       f"originals_empty={originals_empty}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return CheckResult(
        "P0-14", "Server restart empties the KB (wipe logic)", passed, detail,
        hardware_note="With --base-url, bouncing the LIVE server and seeing "
        "GET /api/kb/list empty is the manual checklist step §14.",
    )


# The pipeline. Server-restart is last (it bounces the process); everything
# after a load leaves models resident until P0-13 releases them.
HTTP_CHECKS: List[Callable[[Api, Context], CheckResult]] = [
    check_offline_environment,
    check_dashboard,
    check_meters,
    check_vlm_text_streaming,
    check_lazy_load_budget,
    check_memory_guard,
    check_kb_ingest_media,
    check_kb_grounded_query,
    check_kb_delete,
    check_kb_clear,
    check_session_wipe_endpoint,
    check_session_wipe_semantics,
    check_release_vram,
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_checks(api: Api, server: Optional[ManagedServer],
               media: Optional[Dict[str, Path]] = None) -> List[CheckResult]:
    ctx = Context(media=dict(media or {}))
    results: List[CheckResult] = []
    for check in HTTP_CHECKS:
        results.append(_run_one(check, api, ctx))
    # Restart check goes last so its process bounce doesn't disturb the rest.
    results.append(_run_restart(api, ctx, server))
    return results


def _run_one(check: Callable[[Api, Context], CheckResult], api: Api,
             ctx: Context) -> CheckResult:
    try:
        return check(api, ctx)
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a FAIL, not a stop
        name = check.__name__.replace("check_", "").replace("_", " ")
        return CheckResult("P0-??", name, False,
                           f"check raised {type(exc).__name__}: {exc}")


def _run_restart(api: Api, ctx: Context,
                 server: Optional[ManagedServer]) -> CheckResult:
    try:
        return check_restart_empties_kb(api, ctx, server)
    except Exception as exc:  # noqa: BLE001
        return CheckResult("P0-14", "Server restart empties the KB", False,
                           f"check raised {type(exc).__name__}: {exc}")


def print_report(results: List[CheckResult], base_url: str) -> bool:
    print()
    print("=" * 72)
    print("  OFFLINE AI -- Phase 0 offline verification (scripts/verify_phase0.py)")
    print(f"  target: {base_url}   engines: {'real' if REAL else 'mock'}")
    print("=" * 72)
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"  [{mark}] {r.check_id}  {r.name}")
        if r.detail:
            print(f"         {r.detail}")
        if r.passed and r.hardware_note and not REAL:
            print(f"         (real-hardware follow-up: {r.hardware_note})")
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print("-" * 72)
    all_ok = passed == total
    verdict = "PASS" if all_ok else "FAIL"
    print(f"  PHASE 0 OFFLINE VERIFY: {verdict}  ({passed}/{total} checks passed)")
    if not REAL:
        print("  NOTE: mock mode -- plumbing verified. Re-run with "
              "OFFLINE_AI_EXECUTION_MODE=real on the 16GB machine (network")
        print("        cable OUT) to confirm the deferred rows "
              "DV-036..DV-039 + the DV rows each PASS line names above.")
    if not all_ok:
        print("  See the FAIL line(s) above.")
    print("=" * 72)
    return all_ok


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base-url", default=None,
        help="verify an ALREADY-RUNNING server (e.g. http://127.0.0.1:8000 "
        "from start_offline_ai.bat) instead of spawning one",
    )
    parser.add_argument("--host", default="127.0.0.1",
                        help="host for the spawned server (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000,
                        help="preferred port for the spawned server (a free "
                        "port is chosen if it is busy; default 8000)")
    parser.add_argument("--http-timeout", type=float, default=DEFAULT_HTTP_TIMEOUT_S,
                        help=f"per-request timeout, seconds (default "
                        f"{DEFAULT_HTTP_TIMEOUT_S:.0f})")
    parser.add_argument("--video", type=Path, default=None, metavar="FILE",
                        help="P0-07's video, with speech (needed in real mode)")
    parser.add_argument("--audio", type=Path, default=None, metavar="FILE",
                        help="P0-07's recording, with speech (needed in real mode)")
    args = parser.parse_args(argv)
    media = {k: v for k, v in (("video", args.video), ("audio", args.audio)) if v}
    for path in media.values():
        if not path.is_file():
            parser.error(f"no such file: {path}")
    if REAL and len(media) < 2:
        print("[verify_phase0] real mode without both --video and --audio: "
              "P0-07's generated stand-ins hold no frames and no speech")

    if args.base_url:
        api = Api(args.base_url, args.http_timeout)
        print(f"[verify_phase0] verifying already-running server at "
              f"{args.base_url}")
        results = run_checks(api, server=None, media=media)
        return 0 if print_report(results, args.base_url) else 1

    # Default: spawn our own server (like start_offline_ai.bat, minus the browser).
    port = _free_port(args.port, args.host)
    log_path = Path(tempfile.gettempdir()) / f"offline_ai_verify_phase0_{port}.log"
    server = ManagedServer(args.host, port, log_path)
    print(f"[verify_phase0] booting uvicorn backend.main:app on "
          f"{server.base_url} (log: {log_path}) ...")
    try:
        server.start()
    except Exception as exc:  # noqa: BLE001
        print(f"[verify_phase0] FAILED to boot the server: {exc}")
        return 1
    try:
        api = Api(server.base_url, args.http_timeout)
        results = run_checks(api, server=server, media=media)
        all_ok = print_report(results, server.base_url)
        return 0 if all_ok else 1
    finally:
        server.stop()
        print(f"[verify_phase0] server stopped.")


if __name__ == "__main__":
    raise SystemExit(main())
