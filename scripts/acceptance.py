"""Task 9.1 -- the master acceptance suite.

One command drives every API-level check in turn and writes one report:

    python scripts/acceptance.py                    # the sign-off run, network cable out
    python scripts/acceptance.py --allow-network    # a rehearsal where the network can't be cut
    python scripts/acceptance.py --only tour,0      # some steps only
    python scripts/acceptance.py --inputs acceptance_inputs.json

Mock or real comes from the environment, as for every script here
(`OFFLINE_AI_EXECUTION_MODE`, `OFFLINE_AI_COMPONENT_MODES`). `docs/ACCEPTANCE.md`
is the human half: what the script can't judge (how pictures look, the honest
notices, the browser's network tab), and how to read the report.

What it runs, one step at a time (one job on the card at a time):

    A-01  offline: no network route (a SKIP with --allow-network)
    A-02  nothing else holds the card or the app's ports (8000, the chat model's,
          ComfyUI's, the tour's); the run stops here if something does. Up to
          1 GB of the card may be in use already (`--idle-card-gb` for a
          desktop that runs on the same card)
    T-01  the tour: ONE real server (`uvicorn backend.main:app`, port 8100)
          serves the dashboard with its six products and nothing loaded
    T-02  .. T-07  each product in turn: its page opens and loads no model; one
          core task (chat, a picture, a video look, a brand concept, a
          Knowledge Base document and question, speech); once it is done only
          this product's models are resident; leaving it wipes its session
          files and unloads its models (Text Hub's chat model stays for its
          idle window by design, until the next product loads its own)
    T-08  Release VRAM: no model left, the card back at its starting level
    T-09  a server restart: the Knowledge Base document and the session files
          made before it are gone (both are kept only while the server runs)
    P0 .. P7  `verify_phase0.py`, 1, 2, 3, 5, 6, 7 as they are, one after the
          other, each in its own process; their PASS/FAIL/SKIP lines are read
    E-01  the owner's LoRA store is unchanged
    E-02  the files the run left in ComfyUI's input and output folders are
          deleted (only files that weren't there before; real ComfyUI only)
    E-03  no job ran out of the card's memory. Each step reads what it added
          to its own log and to the engines' logs (ComfyUI's, llama-server's).
          An out-of-memory line fails the step when its own checks failed or
          it crashed; when they passed (ComfyUI or the app recovered, as with
          the tiled VAE retry or the Q4_K_M fallback) it is a warning, as the
          owner chose (question CP). E-03 names the steps that warned and
          those that failed, and gives the highest reading, the run's own share
          above the starting level, and a warning (not a failure) when the card
          came within 250 MiB of full (real mode; nvidia-smi read every second)

Card memory is given as the documents give it (`docs/VRAM_MEASURED.md`):
nvidia-smi's MiB divided by 1,000, called GB.

**The owner's data is never touched.** Every process of the run gets its own
Knowledge Base store, session folder (with the picture results under it),
training-runs folder and temp folder under `acceptance_runs/<stamp>/data/`,
through the `OFFLINE_AI_*_DIR` settings. The LoRA store moves there too in
mock mode; with real ComfyUI it can't (ComfyUI reads only the real store), so
it is only read, and E-01 checks that it is unchanged.

**Nothing in the suite downloads anything or contacts the internet**, in any
mode: the servers it starts listen on 127.0.0.1, every request goes there, and
A-01 reads the routing table (`/proc/net/route`) instead of trying a connection.

The report, `acceptance_runs/<stamp>/acceptance_report.md`, has the time and
peak VRAM of each step and every check line of the verify scripts; each
script's whole output is beside it (`verify_phaseN.log`), with the tour
server's log and what the scripts saved to look at (`outputs/`: phase 1's texts, the pictures of
phases 2, 3 and 7).

Exit code: 0 everything passed (SKIPs and warnings allowed), 1 something
failed, 2 the run refused to start (A-01 in the strict mode, or A-02).
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import datetime as dt
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MIB_PER_GB = 1000.0             # the documents' GB: nvidia-smi's MiB / 1,000 (docs/VRAM_MEASURED.md)
APP_PORT = 8000                 # start_offline_ai.sh's port
TOUR_PORT = 8100
IDLE_CARD_GB = 1.0              # A-02: more than this in use means another job holds the card (--idle-card-gb)
IDLE_SLACK_GB = 1.0             # T-08: back within this of the starting level
CARD_MARGIN_GB = 0.25           # E-03: a reading this close to the card's total is a warning
# What CUDA, PyTorch, ComfyUI and llama.cpp print when the card runs out of
# memory. Mock ComfyUI's forced out-of-memory errors (phase 3's fallback
# check) say SIMULATED and are not counted.
OOM_RE = re.compile(r"out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|Got an OOM", re.IGNORECASE)
SERVER_READY_TIMEOUT_S = 120.0
PHASES = ("0", "1", "2", "3", "5", "6", "7")
STEPS = ("tour",) + PHASES
TOUR_ORDER = ("text_hub", "image_studio", "video_studio", "atelier", "knowledge_base", "audio_studio")
# The models each tour task may leave resident; anything else once it is done
# belongs to an earlier product.
TOUR_MODELS: Dict[str, Set[str]] = {
    "text_hub": {"vlm"},
    "image_studio": {"image_primary"},
    "video_studio": set(),
    "atelier": {"vlm"},
    "knowledge_base": {"embeddings"},
    "audio_studio": {"tts"},
}
# Chat-style products keep their model for an idle window after leaving
# (config.CHATBOT_IDLE_UNLOAD_S); the next product's own model replaces it.
LINGERS_AFTER_LEAVING: Dict[str, Set[str]] = {"text_hub": {"vlm"}}

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


# ===========================================================================
# Results
# ===========================================================================


@dataclass
class Check:
    """One line of the verify scripts' reports."""
    check_id: str
    name: str
    mark: str
    detail: List[str] = field(default_factory=list)


@dataclass
class Step:
    step_id: str
    name: str
    result: str = PASS
    seconds: float = 0.0
    peak_gb: Optional[float] = None      # the card, read every second (real mode)
    estimate_gb: Optional[float] = None  # the Model Manager's estimate, or the script's own peak
    detail: List[str] = field(default_factory=list)
    checks: List[Check] = field(default_factory=list)
    log: Optional[str] = None
    oom: List[str] = field(default_factory=list)       # out-of-memory lines found in the step's logs
    warnings: List[str] = field(default_factory=list)  # shown in the report; the step still passes

    def fail(self, line: str) -> None:
        self.result = FAIL
        self.detail.append(line)

    def warn(self, line: str) -> None:
        self.warnings.append(line)


# ===========================================================================
# Before the run: the network and the card
# ===========================================================================


def default_routes(route_file: Path = Path("/proc/net/route"),
                   ipv6_route_file: Path = Path("/proc/net/ipv6_route")) -> Optional[List[str]]:
    """The interfaces with a default route (a way out), read from the kernel's
    routing tables; no connection is tried. None when the tables can't be read."""
    found: List[str] = []
    readable = False
    try:
        lines = route_file.read_text().splitlines()[1:]
        readable = True
        for line in lines:
            parts = line.split()
            if len(parts) > 2 and parts[1] == "00000000" and parts[0] != "lo":
                found.append(parts[0])
    except OSError:
        pass
    try:
        lines = ipv6_route_file.read_text().splitlines()
        readable = True
        for line in lines:
            parts = line.split()
            if len(parts) == 10 and parts[0] == "0" * 32 and parts[1] == "00" and parts[9] != "lo":
                found.append(parts[9])
    except OSError:
        pass
    return sorted(set(found)) if readable else None


def check_offline(allow_network: bool, routes: Optional[List[str]]) -> Step:
    step = Step("A-01", "Offline: no network route")
    if routes is None:
        step.result = SKIP
        step.detail.append("the routing table can't be read here: check by hand that the cable is out and Wi-Fi off")
    elif not routes:
        step.detail.append("no default route: the machine has no way out")
    elif allow_network:
        step.result = SKIP
        step.detail.append(f"network present ({', '.join(routes)}): a rehearsal (--allow-network); "
                           "the sign-off run needs it cut")
    else:
        step.fail(f"network present ({', '.join(routes)}): pull the cable and turn Wi-Fi off, "
                  "or pass --allow-network for a rehearsal")
    return step


def port_busy(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def nvidia_smi(*query: str) -> Optional[List[str]]:
    """Lines of `nvidia-smi --query-...=... --format=csv,noheader,nounits`, or None."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, *query, "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _card_gb(field_name: str) -> Optional[float]:
    """One memory field of the first card, in the documents' GB (MiB / 1,000)."""
    lines = nvidia_smi(f"--query-gpu={field_name}")
    try:
        return float(lines[0]) / MIB_PER_GB if lines else None
    except ValueError:
        return None


def card_used_gb() -> Optional[float]:
    return _card_gb("memory.used")


def card_total_gb() -> Optional[float]:
    return _card_gb("memory.total")


def mib(gb: float) -> str:
    return f"{gb * MIB_PER_GB:,.0f} MiB"


def card_processes() -> List[str]:
    return nvidia_smi("--query-compute-apps=pid,process_name,used_memory") or []


def check_free(ports: Mapping[str, int], *, real: bool,
               used_gb: Optional[float], processes: Sequence[str], idle_gb: float = IDLE_CARD_GB) -> Step:
    step = Step("A-02", "Nothing else holds the card or the app's ports")
    for what, port in ports.items():
        if port_busy(port):
            step.fail(f"port {port} ({what}) is in use: stop the app, or whatever listens there, first")
    if real:
        if used_gb is None:
            step.fail("nvidia-smi can't read the card")
        elif used_gb > idle_gb:
            step.fail(f"{used_gb:.2f} GB of the card is in use before the run (the limit is {idle_gb:.2f} GB): "
                      "stop what uses it, or raise the limit with --idle-card-gb for a desktop on this card")
        for line in processes:
            step.fail(f"a process uses the card: {line}")
        if step.result == PASS:
            step.detail.append(f"the card holds {used_gb:.2f} GB (the limit is {idle_gb:.2f} GB), no process on it; ports "
                               + ", ".join(str(p) for p in ports.values()) + " free")
    elif step.result == PASS:
        step.detail.append("mock mode: the card isn't used; ports " + ", ".join(str(p) for p in ports.values()) + " free")
    return step


class CardSampler:
    """Reads the card every `every_s` seconds and keeps the peak of each step."""

    def __init__(self, read: Callable[[], Optional[float]] = card_used_gb, every_s: float = 1.0) -> None:
        self.read = read
        self.every_s = every_s
        self.label: Optional[str] = None
        self.peaks: Dict[str, float] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="acceptance-card", daemon=True)

    def start(self) -> "CardSampler":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def sample(self) -> None:
        used = self.read()
        if used is not None and self.label is not None:
            self.peaks[self.label] = max(self.peaks.get(self.label, 0.0), used)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.every_s)

    @contextlib.contextmanager
    def during(self, label: str):
        self.label = label
        try:
            yield
        finally:
            self.sample()
            self.label = None


def oom_lines(text: str) -> List[str]:
    """The lines of `text` that report the card running out of memory."""
    return [line.strip()[:300] for line in text.splitlines()
            if OOM_RE.search(line) and "simulated" not in line.lower()]


class LogWatch:
    """What a step adds to the logs it watches: each log is read from where it
    stood when the step began (from its start if it was replaced meanwhile)."""

    def __init__(self, paths: Iterable[Path]) -> None:
        self.start = {Path(p): self._size(Path(p)) for p in paths}

    @staticmethod
    def _size(path: Path) -> int:
        try:
            return path.stat().st_size
        except OSError:
            return 0

    def oom(self) -> List[str]:
        found: List[str] = []
        for path, offset in self.start.items():
            try:
                with open(path, "rb") as log:
                    if self._size(path) >= offset:
                        log.seek(offset)
                    text = log.read().decode("utf-8", errors="replace")
            except OSError:
                continue
            found += [f"{path.name}: {line}" for line in oom_lines(text)]
        return found


def note_oom(step: Step, found: Sequence[str]) -> None:
    """Question CP: an out-of-memory line in a step that failed (its checks,
    or a crash) is part of that failure; in a step whose checks passed,
    ComfyUI or the app recovered (the tiled VAE retry, the Q4_K_M fallback),
    so it is a warning: the result is right, but the card was short."""
    if not found:
        return
    step.oom = list(found)
    lines = f"out of memory ({len(found)} line(s)): " + " | ".join(found[:3])
    if step.result == FAIL:
        step.fail(lines)
    else:
        step.warn(lines + "; the step's checks passed, so it recovered, but the card was short of memory")


# ===========================================================================
# The run's own folders
# ===========================================================================


def run_env(base: Mapping[str, str], data_dir: Path, *, comfy_real: bool) -> Dict[str, str]:
    """The environment of every process the run starts: its own data folders."""
    env = dict(base)
    folders = {
        "OFFLINE_AI_KB_STORE_DIR": data_dir / "kb_store",
        "OFFLINE_AI_SESSION_TMP_DIR": data_dir / "session_tmp",
        "OFFLINE_AI_COMFY_RESULTS_DIR": data_dir / "session_tmp" / "comfy_results",
        "OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR": data_dir / "training_runs",
        "TMPDIR": data_dir / "tmp",
    }
    if not comfy_real:
        folders["OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR"] = data_dir / "loras"
    for key, path in folders.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env["PYTHONUNBUFFERED"] = "1"
    cuda_libs = REPO_ROOT / "engines" / "llama_cpp" / "lib"
    if sys.platform.startswith("linux") and cuda_libs.is_dir():
        # As start_offline_ai.sh does: faster-whisper loads CUDA 12's libcublas by name.
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(cuda_libs)] + [p for p in [env.get("LD_LIBRARY_PATH")] if p])
    return env


def snapshot(root: Path) -> Dict[str, Tuple[int, int]]:
    """Every file under `root`: its relative path -> (size, modified ns)."""
    if not root.is_dir():
        return {}
    out: Dict[str, Tuple[int, int]] = {}
    for path in root.rglob("*"):
        if path.is_file():
            stat = path.stat()
            out[path.relative_to(root).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return out


def remove_new_files(root: Path, before: Mapping[str, Tuple[int, int]]) -> List[str]:
    """Delete the files under `root` that weren't in `before`, and the folders
    that held only them. Nothing that was there before is touched."""
    removed: List[str] = []
    for rel in sorted(set(snapshot(root)) - set(before)):
        (root / rel).unlink(missing_ok=True)
        removed.append(rel)
    kept_dirs = {Path(rel).parent.as_posix() for rel in before}
    for directory in sorted({Path(rel).parent for rel in removed}, key=lambda p: len(p.parts), reverse=True):
        for parent in [directory, *directory.parents]:
            if parent.as_posix() in (".", "") or any(k == parent.as_posix() or k.startswith(parent.as_posix() + "/")
                                                    for k in kept_dirs):
                break
            with contextlib.suppress(OSError):
                (root / parent).rmdir()
    return removed


def shown(path: Path) -> str:
    """A path for the report, which may be committed: relative to the repo, or from ~."""
    path = Path(path)
    with contextlib.suppress(ValueError):
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    with contextlib.suppress(ValueError):
        return "~/" + path.resolve().relative_to(Path.home().resolve()).as_posix()
    return str(path)


def files_under(root: Path) -> List[str]:
    return sorted(snapshot(root))


# ===========================================================================
# The tour: one real server, the six products in turn
# ===========================================================================


class Server:
    """`uvicorn backend.main:app` in its own process, as start_offline_ai.sh starts it."""

    def __init__(self, port: int, env: Mapping[str, str], log_path: Path) -> None:
        self.port = port
        self.env = dict(env)
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        import httpx

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1",
             "--port", str(self.port), "--log-level", "warning"],
            cwd=str(REPO_ROOT), env=self.env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        log.close()
        deadline = time.monotonic() + SERVER_READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server stopped at once (code {self.proc.returncode}); see {self.log_path.name}")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(f"{self.base_url}/api/products", timeout=2.0).status_code == 200:
                    return
            time.sleep(0.25)
        raise RuntimeError(f"the server wasn't ready within {SERVER_READY_TIMEOUT_S:.0f} s; see {self.log_path.name}")

    def stop(self) -> None:
        """A normal stop (SIGTERM), so the app's own shutdown runs: it wipes and stops its engines."""
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        self.proc = None


def drawn_clip(frames: int = 6) -> str:
    """A 6-frame WebP as a data URL: the video look runs on the CPU, any frames do."""
    from PIL import Image

    images = [Image.new("RGB", (320, 240), (i * 30 % 255, 60, 180)) for i in range(frames)]
    buf = io.BytesIO()
    images[0].save(buf, "WEBP", save_all=True, append_images=images[1:], duration=100, loop=0)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


class Tour:
    """The six products in one server, with the Model Manager read between steps."""

    def __init__(self, server: Server, *, real: bool, timeout_s: float, session_dir: Path, kb_dir: Path,
                 sampler: Optional[CardSampler], baseline_gb: Optional[float], brand_module: str,
                 picture_key: str, engine_logs: Sequence[Path] = ()) -> None:
        import httpx

        self.server = server
        self.real = real
        self.timeout_s = timeout_s
        self.session_dir = session_dir
        self.kb_dir = kb_dir
        self.sampler = sampler
        self.baseline_gb = baseline_gb
        self.engine_logs = list(engine_logs)
        self.brand_module = brand_module
        self.models = dict(TOUR_MODELS, image_studio={picture_key})
        self.http = httpx.Client(base_url=server.base_url, timeout=timeout_s)
        self.estimate_peak = 0.0

    # -- the API ------------------------------------------------------------

    def status(self) -> dict:
        body = self.http.get("/api/models/status").json()
        self.estimate_peak = max(self.estimate_peak, float(body.get("estimated_vram_gb") or 0.0))
        return body

    def loaded(self) -> Set[str]:
        return set(self.status()["loaded_models"])

    def job(self, base: str, path: str, payload: dict, step: Step) -> dict:
        response = self.http.post(f"{base}{path}", json=payload)
        if response.status_code >= 400:
            step.fail(f"{base}{path} answered {response.status_code}: {response.text[:300]}")
            return {}
        job_id = response.json()["id"]
        deadline = time.monotonic() + self.timeout_s
        body: dict = {}
        while time.monotonic() < deadline:
            body = self.http.get(f"{base}/job/{job_id}").json()
            self.status()
            if body.get("status") in ("complete", "error", "cancelled"):
                break
            time.sleep(0.5)
        else:
            step.fail(f"{base}{path}: not done within {self.timeout_s:.0f} s (status {body.get('status')})")
            return body
        if body.get("status") != "complete":
            step.fail(f"{base}{path}: {body.get('status')}: {str(body.get('error') or '')[:300]}")
        return body

    def chat(self, step: Step) -> None:
        response = self.http.post("/api/text_hub/chat", json={"message": "Name the capital of France in one word.",
                                                               "persona": None})
        tokens: List[str] = []
        done = False
        for line in response.text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                done = True
            elif data:
                with contextlib.suppress(ValueError):
                    event = json.loads(data)
                    if isinstance(event, dict) and "token" in event:
                        tokens.append(str(event["token"]))
        reply = "".join(tokens).strip()
        if response.status_code != 200 or not done or not reply:
            step.fail(f"the chat answered {response.status_code}, done={done}, reply {reply[:80]!r}")
        else:
            step.detail.append(f"chat reply: {reply[:80]!r}")

    def knowledge_base(self, step: Step) -> None:
        response = self.http.post("/api/kb/add", files={"file": (
            "acceptance_note.txt", b"The acceptance suite's note: Paris is the capital of France.", "text/plain")})
        if response.status_code >= 400:
            step.fail(f"/api/kb/add answered {response.status_code}: {response.text[:300]}")
            return
        doc_id = response.json()["document"]["doc_id"]
        deadline = time.monotonic() + self.timeout_s
        state = ""
        while time.monotonic() < deadline:
            state = self.http.get(f"/api/kb/status/{doc_id}").json().get("state", "")
            self.status()
            if state in ("complete", "error"):
                break
            time.sleep(0.25)
        if state != "complete":
            step.fail(f"the document was not taken in: {state or 'no answer'}")
            return
        hits = self.http.post("/api/kb/query", json={"text": "What is the capital of France?", "k": 3}).json()["hits"]
        if not hits:
            step.fail("a question on the document found nothing")
        else:
            step.detail.append(f"a document taken in, a question on it found {len(hits)} passage(s)")

    def session_files(self) -> List[str]:
        return files_under(self.session_dir)

    # -- the steps ------------------------------------------------------------

    def _timed(self, step: Step, body: Callable[[Step], None]) -> Step:
        start = time.monotonic()
        self.estimate_peak = 0.0
        watch = LogWatch([self.server.log_path, *self.engine_logs])
        context = self.sampler.during(step.step_id) if self.sampler else contextlib.nullcontext()
        with context:
            try:
                body(step)
            except Exception as exc:  # a crash of one step is a FAIL, the run goes on
                step.fail(f"{type(exc).__name__}: {exc}")
        note_oom(step, watch.oom() + [f"the step: {line}" for line in oom_lines("\n".join(step.detail))])
        step.seconds = time.monotonic() - start
        step.estimate_gb = self.estimate_peak
        if self.sampler is not None:
            step.peak_gb = self.sampler.peaks.get(step.step_id)
        return step

    def dashboard(self) -> Step:
        def body(step: Step) -> None:
            page = self.http.get("/")
            products = [p["id"] for p in self.http.get("/api/products").json()]
            if page.status_code != 200 or "<html" not in page.text.lower():
                step.fail(f"the dashboard answered {page.status_code}")
            missing = [p for p in TOUR_ORDER if p not in products]
            if missing:
                step.fail(f"products missing from the dashboard: {missing}")
            loaded = self.loaded()
            if loaded:
                step.fail(f"models loaded before anything was asked: {sorted(loaded)}")
            if step.result == PASS:
                step.detail.append(f"{len(products)} products, no model loaded")
        return self._timed(Step("T-01", "The dashboard: six products, nothing loaded"), body)

    def product(self, number: int, product_id: str, task: Callable[[Step], None], *, leave: bool = True) -> Step:
        def body(step: Step) -> None:
            before = self.loaded()
            page = self.http.get(f"/pages/{product_id}.html")
            if page.status_code != 200:
                step.fail(f"its page answered {page.status_code}")
            self.http.post(f"/api/products/{product_id}/activate").raise_for_status()
            after_open = self.loaded()
            if after_open - before:
                step.fail(f"opening it loaded {sorted(after_open - before)}")
            started = time.monotonic()
            task(step)
            step.detail.append(f"its task took {time.monotonic() - started:.1f} s")
            resident = self.loaded()
            others = resident - self.models[product_id]
            if others:
                step.fail(f"after its task other models are resident: {sorted(others)}")
            step.detail.append(f"resident after its task: {sorted(resident) or 'nothing'}")
            if not leave:
                return
            self.http.post("/api/session/wipe", json={"product_id": product_id}).raise_for_status()
            left_files = self.session_files()
            if left_files:
                step.fail(f"after leaving, session files remain: {left_files[:5]}")
            still = self.loaded() - LINGERS_AFTER_LEAVING.get(product_id, set())
            if still:
                step.fail(f"after leaving, still loaded: {sorted(still)}")
            lingering = self.loaded() & LINGERS_AFTER_LEAVING.get(product_id, set())
            if lingering:
                step.detail.append(f"after leaving, {sorted(lingering)} stays for its idle window, as designed")
        names = {"text_hub": "Text Hub: a chat reply", "image_studio": "Image Studio: a picture",
                 "video_studio": "Video Studio: a video look", "atelier": "Atelier: a brand concept",
                 "knowledge_base": "Knowledge Base: a document and a question",
                 "audio_studio": "Audio Studio: speech"}
        return self._timed(Step(f"T-{number:02d}", names[product_id]), body)

    def release(self) -> Step:
        def body(step: Step) -> None:
            self.http.post("/api/vram/release").raise_for_status()
            status = self.status()
            if status["loaded_models"] or float(status.get("estimated_vram_gb") or 0.0) > 0.0:
                step.fail(f"after Release VRAM: {status}")
            if self.real:
                used = self._card_settles()
                if used is None:
                    step.fail("nvidia-smi can't read the card")
                elif used > (self.baseline_gb or 0.0) + IDLE_SLACK_GB:
                    step.fail(f"the card holds {used:.2f} GB, it started at {self.baseline_gb:.2f}")
                else:
                    step.detail.append(f"the card holds {used:.2f} GB (started at {self.baseline_gb:.2f})")
            if step.result == PASS:
                step.detail.append("no model loaded")
        return self._timed(Step("T-08", "Release VRAM frees everything"), body)

    def _card_settles(self, timeout_s: float = 30.0) -> Optional[float]:
        deadline = time.monotonic() + timeout_s
        used = card_used_gb()
        while used is not None and used > (self.baseline_gb or 0.0) + IDLE_SLACK_GB and time.monotonic() < deadline:
            time.sleep(0.5)
            used = card_used_gb()
        return used

    def restart(self) -> Step:
        def body(step: Step) -> None:
            documents = self.http.get("/api/kb/list").json().get("documents", [])
            files = self.session_files()
            if not documents or not files:
                step.fail(f"nothing to wipe before the restart: {len(documents)} document(s), {len(files)} session file(s)")
            self.http.close()
            self.server.stop()
            self.server.start()
            import httpx

            self.http = httpx.Client(base_url=self.server.base_url, timeout=self.timeout_s)
            after_docs = self.http.get("/api/kb/list").json().get("documents", [])
            after_files = self.session_files()
            kept_data = [f for f in files_under(self.kb_dir) if f != "README.md"]
            if after_docs:
                step.fail(f"after the restart the Knowledge Base lists {len(after_docs)} document(s)")
            if kept_data:
                step.fail(f"after the restart the Knowledge Base store holds {kept_data[:5]}")
            if after_files:
                step.fail(f"after the restart session files remain: {after_files[:5]}")
            if self.loaded():
                step.fail(f"after the restart models are loaded: {sorted(self.loaded())}")
            if step.result == PASS:
                step.detail.append(f"before: {len(documents)} document(s), {len(files)} session file(s); after: none")
        return self._timed(Step("T-09", "A restart empties the Knowledge Base and the session files"), body)

    def run(self) -> List[Step]:
        steps = [self.dashboard()]
        steps.append(self.product(2, "text_hub", self.chat))
        steps.append(self.product(3, "image_studio", lambda s: self.job(
            "/api/image_studio", "/generate",
            {"mode": "t2i", "width": 768, "height": 512, "prompt": "a lighthouse on a cliff at dawn"}, s)))
        steps.append(self.product(4, "video_studio", lambda s: self.job(
            "/api/video_studio", "/style", {"clip": drawn_clip(), "preset": "watercolor", "strength": 0.5}, s)))

        def brand(step: Step) -> None:
            self.http.post("/api/atelier/switch", json={"to_module": self.brand_module, "from_module": None})
            self.job(f"/api/atelier/{self.brand_module}", "/concept",
                     {"product": "small-batch cold brew coffee", "name": "Brewly", "audience": "commuters",
                      "moods": ["natural", "premium"], "style": "symbol"}, step)
            self.http.post("/api/atelier/switch", json={"to_module": None, "from_module": self.brand_module})
        steps.append(self.product(5, "atelier", brand))
        steps.append(self.product(6, "knowledge_base", self.knowledge_base))
        # Audio Studio isn't left: its speech file and the document above are
        # what the restart must wipe (phase 5 checks leaving it).
        steps.append(self.product(7, "audio_studio", lambda s: self.job(
            "/api/audio_studio", "/tts", {"text": "This is the acceptance suite.", "language": "en"}, s), leave=False))
        steps.append(self.release())
        steps.append(self.restart())
        self.http.close()
        return steps


# ===========================================================================
# The verify scripts
# ===========================================================================

_CHECK_RE = re.compile(r"^\s+\[(PASS|FAIL|SKIP)\]\s+(\S+)\s+(.*?)\s*$")
_VERDICT_RE = re.compile(r"PHASE (\d) OFFLINE VERIFY: (\w+)")
_PEAK_RE = re.compile(r"Peak VRAM observed: ([\d.]+)\s*GB")


def parse_verify_output(text: str) -> Tuple[List[Check], Optional[str], Optional[float]]:
    """The check lines, the verdict and the script's own peak from its report."""
    checks: List[Check] = []
    verdict: Optional[str] = None
    peak: Optional[float] = None
    for line in text.splitlines():
        match = _CHECK_RE.match(line)
        if match:
            checks.append(Check(match.group(2), match.group(3), match.group(1)))
            continue
        if checks and line.startswith("         ") and line.strip():
            checks[-1].detail.append(line.strip())
            continue
        if checks and not line.strip():
            continue
        found = _VERDICT_RE.search(line)
        if found:
            verdict = found.group(2)
        found = _PEAK_RE.search(line)
        if found:
            peak = float(found.group(1))
    return checks, verdict, peak


def phase_args(phase: str, inputs: Mapping[str, Mapping[str, str]], *, port: int, outputs: Path) -> List[str]:
    args = ["--port", str(port)] if phase == "0" else ["--out", str(outputs / f"phase{phase}")]
    for key, value in (inputs.get(f"verify_phase{phase}") or {}).items():
        args += [f"--{key.replace('_', '-')}", os.path.expanduser(str(value))]
    return args


# docs/VERIFY_PHASE1.md §0: in real mode one reply can take longer than phase 1's
# own 3-second idle windows, so it gets these unless they are exported already.
REAL_PHASE_ENV: Dict[str, Dict[str, str]] = {
    "1": {"OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S": "30", "OFFLINE_AI_SERVICE_IDLE_UNLOAD_S": "30",
          "OFFLINE_AI_IDLE_SWEEP_INTERVAL_S": "5"},
}


def phase_env(phase: str, env: Mapping[str, str], *, real: bool) -> Dict[str, str]:
    out = dict(env)
    if real:
        for key, value in REAL_PHASE_ENV.get(phase, {}).items():
            out.setdefault(key, value)
    return out


def run_phase(phase: str, *, env: Mapping[str, str], args: Sequence[str], log_path: Path,
              sampler: Optional[CardSampler], timeout_s: float, logs: Sequence[Path] = ()) -> Step:
    """One verify script in its own process. `logs` are the other logs its jobs
    may write to (the engines', phase 0's own server's), read for out-of-memory
    errors with the script's own output."""
    step = Step(f"P{phase}", f"verify_phase{phase}.py")
    step.log = log_path.name
    watch = LogWatch(logs)
    start = time.monotonic()
    context = sampler.during(step.step_id) if sampler else contextlib.nullcontext()
    with context, open(log_path, "wb") as log:
        try:
            code = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / f"verify_phase{phase}.py"), *args],
                                  cwd=str(REPO_ROOT), env=dict(env), stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            code = None
    step.seconds = time.monotonic() - start
    if sampler is not None:
        step.peak_gb = sampler.peaks.get(step.step_id)
    checks, verdict, peak = parse_verify_output(log_path.read_text(errors="replace"))
    step.checks, step.estimate_gb = checks, peak
    counts = {mark: sum(1 for c in checks if c.mark == mark) for mark in (PASS, FAIL, SKIP)}
    step.detail.append(f"{counts[PASS]} passed, {counts[FAIL]} failed, {counts[SKIP]} skipped; verdict {verdict or 'none'}")
    if code is None:
        step.fail(f"stopped after {timeout_s:.0f} s")
    elif verdict is None:
        step.fail(f"ended without its report (exit code {code}); see {log_path.name}")
    elif counts[FAIL] or verdict != "PASS" or code != 0:
        step.fail(f"exit code {code}")
    note_oom(step, [f"{log_path.name}: {line}" for line in oom_lines(log_path.read_text(errors="replace"))]
             + watch.oom())
    return step


# ===========================================================================
# The report
# ===========================================================================


def _gb(value: Optional[float]) -> str:
    return "–" if value is None else f"{value:.2f}"


def write_report(path: Path, *, header: Sequence[Tuple[str, str]], steps: Sequence[Step]) -> str:
    failed = [s for s in steps if s.result == FAIL]
    warned = [s for s in steps if s.warnings]
    verdict = FAIL if failed else PASS
    lines = ["# OFFLINE AI acceptance report", ""]
    lines += [f"- **{key}:** {value}" for key, value in header]
    lines += ["", f"## Verdict: **{verdict}**"
              + (f" ({len(failed)} step(s) failed: " + ", ".join(s.step_id for s in failed) + ")" if failed else "")
              + (f", with {sum(len(s.warnings) for s in warned)} warning(s): " + ", ".join(s.step_id for s in warned)
                 if warned else ""), ""]
    lines += ["| Step | What | Result | Time | Card peak (GB) | Estimate or script's peak (GB) |",
              "|---|---|---|--:|--:|--:|"]
    for s in steps:
        result = s.result + (" (warning)" if s.warnings else "")
        lines.append(f"| {s.step_id} | {s.name} | {result} | {s.seconds:,.0f} s | {_gb(s.peak_gb)} | {_gb(s.estimate_gb)} |")
    lines += ["", "GB is MiB / 1,000, as in `docs/VRAM_MEASURED.md`. The card's peak is nvidia-smi, read every "
              "second. The last column is the Model Manager's estimate (the tour) or the verify script's own "
              "\"Peak VRAM observed\" (its estimates and, on a card, the app's meter, which counts GiB).",
              "", "## Each step", ""]
    for s in steps:
        lines.append(f"### {s.step_id} {s.name}: {s.result}")
        lines.append("")
        lines += [f"- **warning:** {line}" for line in s.warnings]
        lines += [f"- {line}" for line in s.detail]
        if s.oom:
            lines += ["", "Out of memory:", "", "```", *s.oom[:20], "```", ""]
        if s.log:
            lines.append(f"- whole output: `{s.log}`")
        if s.checks:
            lines += ["", "| Check | What | Result |", "|---|---|---|"]
            lines += [f"| {c.check_id} | {c.name} | {c.mark} |" for c in s.checks]
            for c in s.checks:
                if c.mark == FAIL and c.detail:
                    lines += ["", f"{c.check_id} failed:", "", "```", *c.detail[:40], "```"]
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return verdict


def judge_memory(steps: Sequence[Step], *, peaks: Optional[Mapping[str, float]],
                 baseline_gb: Optional[float], total_gb: Optional[float]) -> Step:
    """E-03, as the owner chose (questions CN and CP): an out-of-memory line
    in a step that failed fails E-03 too; in a step that passed it is a
    warning. The highest reading is given with the run's own share above the
    starting level (KI-401: a desktop may hold part of the card); a reading
    within CARD_MARGIN_GB of the card's total is a warning, not a failure
    (ComfyUI fills what is free, KI-351)."""
    step = Step("E-03", "No job ran out of the card's memory")
    failed = [s.step_id for s in steps if s.oom and s.result == FAIL]
    recovered = [s.step_id for s in steps if s.oom and s.result != FAIL]
    if failed:
        step.fail("out of memory in " + ", ".join(failed) + ", which failed (the lines are under each step)")
    if recovered:
        step.warn("out of memory in " + ", ".join(recovered) + ", whose checks passed: ComfyUI or the app recovered, "
                  "but the card was short of memory (the lines are under each step)")
    if not failed and not recovered:
        step.detail.append("no out-of-memory error in the steps' logs or the engines' logs")
    if peaks is None:
        if not failed:
            step.result = SKIP
        step.detail.append("mock mode: the card isn't read")
        return step
    if not peaks:
        step.warn("nvidia-smi gave no reading during the run, so the card's memory isn't reported")
        return step
    where, top = max(peaks.items(), key=lambda item: item[1])
    step.peak_gb = top
    step.detail.append(f"the highest reading: {top:.2f} GB ({mib(top)}), in {where}")
    if baseline_gb is not None:
        step.detail.append(f"the run's own share at its highest: {max(top - baseline_gb, 0.0):.2f} GB above the "
                           f"{baseline_gb:.2f} GB in use when it started")
    if total_gb is None:
        step.detail.append("nvidia-smi didn't give the card's total, so the margin isn't judged")
    else:
        left = total_gb - top
        step.detail.append(f"the card holds {total_gb:.2f} GB ({mib(total_gb)}); {mib(left)} were left at the highest")
        if left < CARD_MARGIN_GB:
            step.warn(f"the card came within {mib(left)} of full (the margin is {mib(CARD_MARGIN_GB)}): a larger "
                      "job, or a desktop on the same card, could run out of memory")
    return step


def card_name() -> str:
    line = (nvidia_smi("--query-gpu=name,driver_version,memory.total") or ["none found"])[0]
    parts = [part.strip() for part in line.split(",")]
    with contextlib.suppress(ValueError):
        if len(parts) == 3:
            return f"{parts[0]}, driver {parts[1]}, {float(parts[2]):,.0f} MiB ({float(parts[2]) / MIB_PER_GB:.2f} GB)"
    return line


def git_commit() -> str:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), capture_output=True,
                             text=True, timeout=10)
        if out.returncode == 0:
            dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(REPO_ROOT),
                                   capture_output=True, text=True, timeout=10).stdout.strip()
            return out.stdout.strip() + (" (with changes not committed)" if dirty else "")
    return "unknown (no git here)"


# ===========================================================================
# Main
# ===========================================================================


def load_inputs(path: Optional[Path]) -> Dict[str, Dict[str, str]]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"--inputs: {path} must hold an object")
    unknown = [k for k in data if not k.startswith("_") and k not in {f"verify_phase{p}" for p in PHASES}]
    if unknown:
        raise SystemExit(f"--inputs: unknown entries {unknown}; use verify_phase0 .. verify_phase7")
    return {k: v for k, v in data.items() if not k.startswith("_")}


def parse_steps(text: str) -> List[str]:
    wanted = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [w for w in wanted if w not in STEPS]
    if unknown:
        raise SystemExit(f"--only: unknown steps {unknown}; choose from {', '.join(STEPS)}")
    return [s for s in STEPS if s in wanted]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The master acceptance suite (Task 9.1).")
    parser.add_argument("--allow-network", action="store_true",
                        help="a rehearsal: a network that is present is a SKIP, not a stop")
    parser.add_argument("--only", default=",".join(STEPS),
                        help=f"the steps to run, comma-separated, from {','.join(STEPS)} (default all)")
    parser.add_argument("--inputs", type=Path, default=None, metavar="JSON",
                        help="the real input files of the verify scripts (scripts/acceptance_inputs.example.json)")
    parser.add_argument("--port", type=int, default=TOUR_PORT,
                        help=f"the port of the tour's server and of verify_phase0's (default {TOUR_PORT})")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "acceptance_runs", metavar="DIR",
                        help="where the run's folder goes (default acceptance_runs/)")
    parser.add_argument("--phase-timeout", type=float, default=3 * 3600.0, metavar="S",
                        help="stop a verify script after this many seconds (default 3 hours)")
    parser.add_argument("--idle-card-gb", type=float, default=IDLE_CARD_GB, metavar="GB",
                        help=f"how much of the card may be in use before the run, such as a desktop on the same "
                             f"card (default {IDLE_CARD_GB:.0f}; GB = MiB / 1,000)")
    return parser.parse_args(argv)


def _say(text: str) -> None:
    print(f"[acceptance] {text}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    steps_wanted = parse_steps(args.only)
    inputs = load_inputs(args.inputs)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from backend import config
    real_engines = sorted(name for name in config.COMPONENT_MODE if config.component_mode(name) == "real")
    real = bool(real_engines)
    comfy_real = config.component_mode("comfy") == "real"

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = args.out_root / stamp
    data_dir = run_dir / "data"
    run_dir.mkdir(parents=True, exist_ok=False)
    env = run_env(os.environ, data_dir, comfy_real=comfy_real)
    # The owner's LoRA store, as this process sees it (the run's own copies use their own one in mock mode).
    lora_store = Path(config.IMAGE_STUDIO_LORAS_DIR)
    comfy_dirs = [Path(config.COMFY_INPUT_DIR), Path(config.COMFY_OUTPUT_DIR)] if comfy_real else []
    _say(f"run folder {run_dir}; mode {'real (' + ', '.join(real_engines) + ')' if real else 'mock'}")

    gpu = card_name() if real else "not used (mock)"
    engine_logs = [Path(config.COMFY_LOG), Path(config.LLAMA_SERVER_LOG)]
    header = [("Date", dt.datetime.now().strftime("%Y-%m-%d %H:%M")), ("Commit", git_commit()),
              ("Mode", "real: " + ", ".join(real_engines) if real else "mock"),
              ("Card", gpu), ("Steps", ", ".join(steps_wanted)),
              ("Run folder", shown(run_dir)),
              ("Data of the run", f"{shown(data_dir)} (Knowledge Base, session files, training runs, temp"
               + ("" if comfy_real else ", LoRA store") + ")")]
    steps: List[Step] = []
    report = run_dir / "acceptance_report.md"

    offline = check_offline(args.allow_network, default_routes())
    steps.append(offline)
    ports = {"the tour": args.port}
    if real:
        ports.update({"the app": APP_PORT, "the chat model": config.VLM_PORT, "ComfyUI": config.COMFY_PORT})
    baseline = card_used_gb() if real else None
    total = card_total_gb() if real else None
    free = check_free(ports, real=real, used_gb=baseline, processes=card_processes() if real else [],
                      idle_gb=args.idle_card_gb)
    steps.append(free)
    for step in steps:
        _say(f"{step.step_id} {step.result}: {'; '.join(step.detail)}")
    if offline.result == FAIL or free.result == FAIL:
        write_report(report, header=header, steps=steps)
        _say(f"refused to start; report {report}")
        return 2

    lora_before = snapshot(lora_store)
    comfy_before = {d: snapshot(d) for d in comfy_dirs}
    sampler = CardSampler().start() if real else None
    timeout_s = 1800.0 if real else 120.0
    try:
        if "tour" in steps_wanted:
            server = Server(args.port, env, run_dir / "tour_server.log")
            _say("the tour: starting the server")
            try:
                server.start()
                tour = Tour(server, real=real, timeout_s=timeout_s, session_dir=Path(env["OFFLINE_AI_SESSION_TMP_DIR"]),
                            kb_dir=Path(env["OFFLINE_AI_KB_STORE_DIR"]), sampler=sampler, baseline_gb=baseline,
                            brand_module=config.BRAND_MODULE_ID, picture_key=config.IMAGE_STUDIO_GEN_PRIMARY_KEY,
                            engine_logs=engine_logs)
                for step in tour.run():
                    steps.append(step)
                    _say(f"{step.step_id} {step.result} ({step.seconds:.0f} s) {step.name}"
                         + ("" if step.result == PASS else ": " + "; ".join(step.detail))
                         + "".join(f"; warning: {line}" for line in step.warnings))
            except Exception as exc:
                failed = Step("T-00", "The tour's server")
                failed.fail(f"{type(exc).__name__}: {exc}")
                steps.append(failed)
                _say(f"T-00 FAIL: {exc}")
            finally:
                server.stop()
        for phase in (p for p in PHASES if p in steps_wanted):
            _say(f"verify_phase{phase}.py running")
            # verify_phase0.py's own server writes its log to the temp folder, the run's data/tmp.
            own_server = [data_dir / "tmp" / f"offline_ai_verify_phase0_{args.port}.log"] if phase == "0" else []
            step = run_phase(phase, env=phase_env(phase, env, real=real), args=phase_args(phase, inputs, port=args.port, outputs=run_dir / "outputs"),
                             log_path=run_dir / f"verify_phase{phase}.log", sampler=sampler, timeout_s=args.phase_timeout,
                             logs=engine_logs + own_server)
            steps.append(step)
            _say(f"{step.step_id} {step.result} ({step.seconds:.0f} s): {'; '.join(step.detail)}"
                 + "".join(f"; warning: {line}" for line in step.warnings))
    finally:
        if sampler is not None:
            sampler.stop()

    lora = Step("E-01", "The owner's LoRA store is unchanged")
    lora_after = snapshot(lora_store)
    if lora_after != lora_before:
        changed = sorted(set(lora_after) ^ set(lora_before)) or sorted(
            k for k in lora_after if lora_after[k] != lora_before.get(k))
        lora.fail(f"{shown(lora_store)}: changed {changed[:10]}")
    else:
        lora.detail.append(f"{shown(lora_store)}: {len(lora_after)} file(s), as before"
                           + ("" if comfy_real else f"; the run used its own, {shown(data_dir / 'loras')}"))
    steps.append(lora)

    cleanup = Step("E-02", "The run's files in ComfyUI's folders are deleted")
    if not comfy_dirs:
        cleanup.result = SKIP
        cleanup.detail.append("mock ComfyUI: its stand-in folders are under the run's session folder")
    for directory in comfy_dirs:
        removed = remove_new_files(directory, comfy_before[directory])
        cleanup.detail.append(f"{shown(directory)}: {len(removed)} file(s) the run made deleted")
    shutil.rmtree(data_dir / "tmp", ignore_errors=True)
    steps.append(cleanup)

    memory = judge_memory(steps, peaks=sampler.peaks if sampler else None, baseline_gb=baseline, total_gb=total)
    steps.append(memory)
    _say(f"E-03 {memory.result}: " + "; ".join(memory.warnings + memory.detail))

    verdict = write_report(report, header=header, steps=steps)
    _say(f"{verdict}; report {report}")
    return 0 if verdict == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
