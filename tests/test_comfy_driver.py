"""Tests for backend/comfy_driver.py (Task 2.1).

Everything here runs for real in the sandbox (dev_phases/01_SANDBOX_WORKFLOW.md
§2): the workflow load/inject/validate helpers are pure Python; the
MockComfyClient is the sandbox behavior mock itself (it validates the workflow,
simulates progress, and returns real Pillow PNGs); the REAL ComfyClient is
exercised against an httpx.MockTransport (HTTP) + a fake WebSocket (progress);
the ComfyUIManager is driven against injected fake processes / health checks /
clocks (no ComfyUI binary, no GPU). Real-engine behavior is deferred to Phase 8
(docs/DEFERRED_VERIFICATION.md rows DV-071..DV-076).
"""

from __future__ import annotations

import io
import json
import queue
import subprocess
import threading

import httpx
import pytest
from PIL import Image

from backend import comfy_driver as cd
from backend import config, model_manager


# ---------------------------------------------------------------------------
# helpers / fixtures
# ---------------------------------------------------------------------------


def png_bytes(width: int = 8, height: int = 8, color="red") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, format="PNG")
    return out.getvalue()


def trivial_workflow() -> dict:
    return {
        "1": {
            "class_type": "EmptyImage",
            "inputs": {"width": 512, "height": 512, "batch_size": 1, "color": 0},
            "_meta": {"title": "Canvas"},
        },
        "2": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "x", "images": ["1", 0]},
            "_meta": {"title": "Save"},
        },
    }


class FakeWS:
    """A stand-in for a websocket-client connection: yields scripted frames."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.closed = False
        self.timeouts = []

    def settimeout(self, value):
        self.timeouts.append(value)

    def recv(self):
        if not self._frames:
            return ""  # connection closed
        return self._frames.pop(0)

    def close(self):
        self.closed = True


class RaisingWS(FakeWS):
    """recv() raises a timeout-named exception forever (deadline test)."""

    class _Timeout(Exception):
        pass

    def recv(self):
        raise self._Timeout("recv timed out")


def frame(mtype, **data):
    return json.dumps({"type": mtype, "data": data})


class FakeProc:
    """A stand-in for subprocess.Popen."""

    def __init__(self, exit_code=None):
        self.pid = 4242
        self._poll = exit_code
        self.terminated = False
        self.killed = False
        self.wait_hangs = False

    def poll(self):
        return self._poll

    def terminate(self):
        self.terminated = True
        if not self.wait_hangs:
            self._poll = 0

    def wait(self, timeout=None):
        if self._poll is None:
            raise subprocess.TimeoutExpired(cmd="comfy", timeout=timeout)
        return self._poll

    def kill(self):
        self.killed = True
        self._poll = -9


@pytest.fixture
def portable_files(tmp_path):
    """Real files standing in for the portable interpreter + main.py so
    ensure_files() passes without a real ComfyUI."""
    py = tmp_path / "python.exe"
    main = tmp_path / "main.py"
    py.write_text("#!fake")
    main.write_text("# fake ComfyUI main")
    return py, main


@pytest.fixture(autouse=True)
def isolate_registry(monkeypatch):
    """Each test gets a fresh progress registry + mock client singleton."""
    monkeypatch.setattr(cd, "_registry", None)
    monkeypatch.setattr(cd, "_mock_client", None)
    yield


# ---------------------------------------------------------------------------
# workflow loading + format
# ---------------------------------------------------------------------------


def test_load_workflow_reads_api_format(tmp_path):
    p = tmp_path / "wf.json"
    p.write_text(json.dumps(trivial_workflow()))
    wf = cd.load_workflow(p)
    assert set(wf) == {"1", "2"}
    assert wf["1"]["class_type"] == "EmptyImage"


def test_load_workflow_unwraps_prompt_wrapper(tmp_path):
    p = tmp_path / "wf.json"
    p.write_text(json.dumps({"prompt": trivial_workflow()}))
    assert set(cd.load_workflow(p)) == {"1", "2"}


def test_load_workflow_rejects_ui_graph_format(tmp_path):
    p = tmp_path / "ui.json"
    p.write_text(json.dumps({"nodes": [{"id": 1}], "links": []}))
    with pytest.raises(cd.ComfyWorkflowError, match="UI-GRAPH"):
        cd.load_workflow(p)


def test_load_workflow_rejects_node_without_class_type(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"1": {"inputs": {}}}))
    with pytest.raises(cd.ComfyWorkflowError, match="class_type"):
        cd.load_workflow(p)


def test_load_workflow_missing_file():
    with pytest.raises(cd.ComfyWorkflowError, match="workflow file not found"):
        cd.load_workflow("/no/such/workflow.json")


def test_load_workflow_bad_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    with pytest.raises(cd.ComfyWorkflowError, match="not valid JSON"):
        cd.load_workflow(p)


def test_bundled_trivial_workflow_is_valid():
    p = config.PRODUCTS_DIR / "image_studio" / "workflows" / "trivial.json"
    wf = cd.load_workflow(p)
    cd.validate_workflow(wf, strict_models=True)  # no model refs -> passes
    assert wf["1"]["class_type"] == "EmptyImage"


# ---------------------------------------------------------------------------
# node resolution + injection
# ---------------------------------------------------------------------------


def test_resolve_node_by_id_and_hash():
    wf = trivial_workflow()
    assert cd.resolve_node(wf, "1") == "1"
    assert cd.resolve_node(wf, "#2") == "2"


def test_resolve_node_by_title_and_class():
    wf = trivial_workflow()
    assert cd.resolve_node(wf, "title:Canvas") == "1"
    assert cd.resolve_node(wf, "class:SaveImage") == "2"
    assert cd.resolve_node(wf, "Save") == "2"  # bare -> title


def test_resolve_node_missing_lists_available():
    with pytest.raises(cd.ComfyWorkflowError, match="Available ids"):
        cd.resolve_node(trivial_workflow(), "title:Nope")


def test_resolve_node_ambiguous_title():
    wf = {
        "1": {"class_type": "A", "inputs": {}, "_meta": {"title": "dup"}},
        "2": {"class_type": "B", "inputs": {}, "_meta": {"title": "dup"}},
    }
    with pytest.raises(cd.ComfyWorkflowError, match="ambiguous"):
        cd.resolve_node(wf, "title:dup")


def test_inject_params_list_form():
    wf = cd.inject_params(
        trivial_workflow(),
        [
            {"title": "Canvas", "inputs": {"width": 256, "height": 128}},
            {"id": "2", "inputs": {"filename_prefix": "hello"}},
        ],
    )
    assert wf["1"]["inputs"]["width"] == 256
    assert wf["1"]["inputs"]["height"] == 128
    assert wf["2"]["inputs"]["filename_prefix"] == "hello"


def test_inject_params_dict_and_dotted_forms():
    wf = cd.inject_params(trivial_workflow(), {"title:Canvas": {"color": 42}})
    assert wf["1"]["inputs"]["color"] == 42
    wf2 = cd.inject_params(trivial_workflow(), {"1.width": 99})
    assert wf2["1"]["inputs"]["width"] == 99


def test_inject_params_field_value_shorthand():
    wf = cd.inject_params(
        trivial_workflow(), [{"node": "1", "field": "width", "value": 300}]
    )
    assert wf["1"]["inputs"]["width"] == 300


def test_inject_params_does_not_mutate_original():
    original = trivial_workflow()
    cd.inject_params(original, {"title:Canvas": {"width": 1}})
    assert original["1"]["inputs"]["width"] == 512


def test_inject_params_unknown_node_raises():
    with pytest.raises(cd.ComfyWorkflowError, match="no node with title 'ghost'"):
        cd.inject_params(trivial_workflow(), {"title:ghost": {"width": 1}})
    # a bare selector reports the id-or-title lookup
    with pytest.raises(cd.ComfyWorkflowError, match="id or title"):
        cd.inject_params(trivial_workflow(), {"ghost.width": 1})


def test_inject_params_unknown_field_raises():
    with pytest.raises(cd.ComfyWorkflowError, match="no input 'bogus'"):
        cd.inject_params(trivial_workflow(), [{"id": "1", "inputs": {"bogus": 1}}])


# ---------------------------------------------------------------------------
# model-file manifest validation
# ---------------------------------------------------------------------------


def test_known_model_files_includes_base_and_aux():
    known = cd.known_model_files()
    assert "flux1-dev-fp8.safetensors" in known  # MODEL_TABLE base
    assert "flux1-dev-Q5_K_S.gguf" in known
    assert "ae.safetensors" in known  # aux manifest


def test_collect_model_references_reads_loader_fields():
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev-fp8.safetensors"}},
        "2": {"class_type": "DualCLIPLoader",
              "inputs": {"clip_name1": "t5xxl_fp16.safetensors", "clip_name2": "clip_l.safetensors"}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 1}},  # not a loader
    }
    refs = {r.filename for r in cd.collect_model_references(wf)}
    assert refs == {"flux1-dev-fp8.safetensors", "t5xxl_fp16.safetensors", "clip_l.safetensors"}


def test_validate_workflow_strict_rejects_unknown_model():
    wf = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ghost.safetensors"}}}
    with pytest.raises(cd.ComfyWorkflowError, match="not in the offline-bundle manifest"):
        cd.validate_workflow(wf, strict_models=True)


def test_validate_workflow_nonstrict_warns_only(caplog):
    wf = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ghost.safetensors"}}}
    report = cd.validate_workflow(wf, strict_models=False)
    assert report.unknown_models and report.unknown_models[0].filename == "ghost.safetensors"


def test_validate_workflow_default_strict_in_mock_mode():
    # component_mode('comfy') is 'mock' in the sandbox -> default strict.
    wf = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ghost.safetensors"}}}
    with pytest.raises(cd.ComfyWorkflowError):
        cd.validate_workflow(wf)


# ---------------------------------------------------------------------------
# extra_known_models -- dynamic (trained/uploaded) filenames the offline
# bundle manifest can never enumerate (Task 2.8: Custom-Subject LoRAs)
# ---------------------------------------------------------------------------


def test_known_model_files_extra_argument_adds_without_polluting_default():
    assert "my-subject-lora.safetensors" not in cd.known_model_files()
    with_extra = cd.known_model_files(["my-subject-lora.safetensors"])
    assert "my-subject-lora.safetensors" in with_extra
    # The base manifest is untouched -- extra is additive per call, not global.
    assert "my-subject-lora.safetensors" not in cd.known_model_files()


def test_validate_workflow_extra_known_models_permits_a_dynamic_lora_filename():
    wf = {
        "1": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["2", 0], "lora_name": "my-subject-lora.safetensors", "strength_model": 0.8}},
    }
    with pytest.raises(cd.ComfyWorkflowError, match="not in the offline-bundle manifest"):
        cd.validate_workflow(wf, strict_models=True)
    # Naming it as extra-known lets the SAME workflow pass strict validation.
    report = cd.validate_workflow(
        wf, strict_models=True, extra_known_models=["my-subject-lora.safetensors"]
    )
    assert not report.unknown_models


def test_run_workflow_extra_known_models_flows_through_to_validation(tmp_path):
    wf = {
        "1": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["2", 0], "lora_name": "my-subject-lora.safetensors", "strength_model": 0.8},
              "_meta": {"title": "Load Subject LoRA"}},
        "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x", "images": ["1", 0]}},
    }
    client = cd.MockComfyClient()
    with pytest.raises(cd.ComfyWorkflowError, match="not in the offline-bundle manifest"):
        cd.run_workflow(wf, client=client, save_dir=tmp_path)
    # The identical workflow round-trips once the dynamic filename is named.
    images = cd.run_workflow(
        wf, client=client, save_dir=tmp_path, extra_known_models=["my-subject-lora.safetensors"]
    )
    assert len(images) == 1


# ---------------------------------------------------------------------------
# MockComfyClient round-trip + progress + placeholders
# ---------------------------------------------------------------------------


def test_mock_run_workflow_round_trip(tmp_path):
    events = []
    images = cd.run_workflow(
        trivial_workflow(),
        {"title:Canvas": {"width": 320, "height": 200}},
        client=cd.MockComfyClient(),
        on_progress=events.append,
        save_dir=tmp_path,
        workflow_name="trivial",
    )
    assert len(images) == 1
    img = images[0]
    assert img.size == (320, 200)  # injected size honored
    assert img.path is not None and img.path.exists()
    assert img.path.with_suffix(".png.json").exists()  # sidecar
    types = [e.type for e in events]
    assert types[0] == "start" and types[-1] == "complete"
    assert types.count("progress") == config.COMFY_MOCK_STEPS
    # progress is monotonic 0..1
    fractions = [e.fraction for e in events if e.type == "progress"]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0


def test_mock_placeholder_is_valid_png(tmp_path):
    images = cd.run_workflow(trivial_workflow(), client=cd.MockComfyClient(), save_dir=tmp_path)
    with Image.open(io.BytesIO(images[0].data)) as im:
        assert im.format == "PNG"


def test_mock_respects_batch_size(tmp_path):
    wf = trivial_workflow()
    wf["1"]["inputs"]["batch_size"] = 3
    images = cd.run_workflow(wf, client=cd.MockComfyClient(), save_dir=tmp_path)
    assert len(images) == 3
    assert len({i.filename for i in images}) == 3  # distinct filenames


def test_mock_records_injected_params(tmp_path):
    client = cd.MockComfyClient()
    cd.run_workflow(
        trivial_workflow(),
        {"title:Canvas": {"width": 128}},
        client=client,
        save_dir=tmp_path,
        workflow_name="wfname",
    )
    call = client.calls[-1]
    assert call["workflow"] == "wfname"
    assert call["params"]["Canvas.width"] == 128


def test_run_workflow_from_path(tmp_path):
    p = config.PRODUCTS_DIR / "image_studio" / "workflows" / "trivial.json"
    images = cd.run_workflow(p, client=cd.MockComfyClient(), save_dir=tmp_path)
    assert len(images) == 1


def test_default_client_is_mock_in_sandbox():
    assert isinstance(cd.get_client(), cd.MockComfyClient)


# ---------------------------------------------------------------------------
# uploads
# ---------------------------------------------------------------------------


def test_mock_upload_image_copies_and_returns_name(tmp_path):
    src = tmp_path / "photo.png"
    src.write_bytes(png_bytes())
    client = cd.MockComfyClient()
    uploaded = cd.upload_image(src, client=client)
    name = cd.app_upload_name(src)  # KI-003: stored under the app's own name
    assert uploaded.name == name
    assert uploaded.type == "input"
    assert client.uploads == [{"name": name, "subfolder": ""}]
    cd.release_upload(uploaded)


def test_mock_upload_missing_file_raises(tmp_path):
    with pytest.raises(cd.ComfyFilesMissingError):
        cd.upload_image(tmp_path / "nope.png", client=cd.MockComfyClient())


def test_run_workflow_uploads_and_injects_input_image(tmp_path):
    wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}, "_meta": {"title": "In"}},
        "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "y", "images": ["1", 0]}},
    }
    src = tmp_path / "input.png"
    src.write_bytes(png_bytes())
    client = cd.MockComfyClient()
    # We can't read the final workflow back, but the upload must have happened
    # and the mock's execute must have seen the injected image name.
    cd.run_workflow(
        wf, input_images={"title:In": src}, client=client, save_dir=tmp_path
    )
    name = cd.app_upload_name(src)  # KI-003: stored under the app's own name
    assert client.uploads and client.uploads[0]["name"] == name
    assert client.calls[-1]["params"].get("In.image") == name


# ---------------------------------------------------------------------------
# OOM + node errors + fallback hook
# ---------------------------------------------------------------------------


def oom_workflow() -> dict:
    return {
        "1": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 8}},
        "2": {"class_type": cd.MOCK_OOM_SENTINEL, "inputs": {}, "_meta": {"title": cd.MOCK_OOM_TITLE}},
    }


def test_mock_oom_sentinel_raises_typed_exception(tmp_path):
    with pytest.raises(cd.ComfyOutOfMemoryError) as excinfo:
        cd.run_workflow(oom_workflow(), client=cd.MockComfyClient(), save_dir=tmp_path)
    exc = excinfo.value
    assert isinstance(exc, cd.ComfyExecutionError)  # OOM is a kind of exec error
    assert exc.node_type == "KSampler"
    assert "OutOfMemory" in (exc.exception_type or "")


def test_mock_force_oom_config_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "COMFY_MOCK_FORCE_OOM", True)
    with pytest.raises(cd.ComfyOutOfMemoryError):
        cd.run_workflow(trivial_workflow(), client=cd.MockComfyClient(), save_dir=tmp_path)


def test_mock_node_error_sentinel_is_not_oom(tmp_path):
    wf = {
        "1": {"class_type": "KSampler", "inputs": {"seed": 1}},
        "2": {"class_type": cd.MOCK_NODE_ERROR_SENTINEL, "inputs": {},
              "_meta": {"title": cd.MOCK_NODE_ERROR_TITLE}},
    }
    with pytest.raises(cd.ComfyExecutionError) as excinfo:
        cd.run_workflow(wf, client=cd.MockComfyClient(), save_dir=tmp_path)
    assert not isinstance(excinfo.value, cd.ComfyOutOfMemoryError)


def test_fallback_retries_lighter_variant_on_oom(tmp_path):
    downgrades = []
    client = cd.MockComfyClient()
    images, variant = cd.run_workflow_with_fallback(
        oom_workflow(),
        trivial_workflow(),
        client=client,
        save_dir=tmp_path,
        on_downgrade=downgrades.append,
    )
    assert variant == "fallback"
    assert len(images) == 1
    assert len(downgrades) == 1
    assert isinstance(downgrades[0], cd.ComfyOutOfMemoryError)


def test_fallback_primary_success_uses_primary(tmp_path):
    images, variant = cd.run_workflow_with_fallback(
        trivial_workflow(), oom_workflow(), client=cd.MockComfyClient(), save_dir=tmp_path
    )
    assert variant == "primary" and len(images) == 1


def test_fallback_does_not_swallow_non_oom_errors(tmp_path):
    # A workflow-addressing error is not an OOM -> must propagate, no fallback.
    with pytest.raises(cd.ComfyWorkflowError):
        cd.run_workflow_with_fallback(
            trivial_workflow(),
            trivial_workflow(),
            {"title:ghost": {"width": 1}},
            client=cd.MockComfyClient(),
            save_dir=tmp_path,
        )


# ---------------------------------------------------------------------------
# ComfyJob + progress registry + pollable submission
# ---------------------------------------------------------------------------


def test_job_updates_and_completes(tmp_path):
    job = cd.get_registry().create("wf")
    cd.run_workflow(trivial_workflow(), client=cd.MockComfyClient(), save_dir=tmp_path, job=job)
    pub = job.to_public()
    assert pub["status"] == "complete"
    assert pub["progress"] == 1.0
    assert len(pub["images"]) == 1
    assert pub["images"][0]["path"]


def test_job_fails_on_error(tmp_path):
    job = cd.get_registry().create("wf")
    with pytest.raises(cd.ComfyOutOfMemoryError):
        cd.run_workflow(oom_workflow(), client=cd.MockComfyClient(), save_dir=tmp_path, job=job)
    pub = job.to_public()
    assert pub["status"] == "error"
    assert pub["error_type"] == "ComfyOutOfMemoryError"
    assert "out of memory" in pub["error"].lower()


def test_job_fails_on_preflight_error(tmp_path):
    # Review finding #1: a PRE-FLIGHT failure (bad selector, before execution)
    # must mark the pollable job ERROR, not leave it stuck at PENDING (else the
    # frontend poll never terminates).
    job = cd.get_registry().create("wf")
    with pytest.raises(cd.ComfyWorkflowError):
        cd.run_workflow(
            trivial_workflow(), {"title:ghost": {"width": 1}},
            client=cd.MockComfyClient(), save_dir=tmp_path, job=job,
        )
    pub = job.to_public()
    assert pub["status"] == "error"
    assert pub["error_type"] == "ComfyWorkflowError"
    assert pub["error"]


def test_submit_workflow_job_preflight_error_ends_terminal(tmp_path):
    # The worker-thread path must also end terminal (not hang) on a pre-flight
    # error -- the frontend polls GET /api/comfy/job/{id} and needs to see it.
    job = cd.submit_workflow_job(
        trivial_workflow(), {"title:ghost": {"width": 1}},
        client=cd.MockComfyClient(), save_dir=tmp_path,
    )
    assert cd.join_job(job.id, timeout=10)
    pub = cd.get_registry().get(job.id).to_public()
    assert pub["status"] == "error"
    assert pub["error_type"] == "ComfyWorkflowError"


def test_registry_evicts_oldest():
    reg = cd.ProgressRegistry(max_jobs=2)
    a = reg.create("a")
    b = reg.create("b")
    c = reg.create("c")
    assert reg.get(a.id) is None  # evicted
    assert reg.get(b.id) is not None and reg.get(c.id) is not None


def test_submit_workflow_job_and_join(tmp_path):
    job = cd.submit_workflow_job(
        trivial_workflow(), client=cd.MockComfyClient(), save_dir=tmp_path, workflow_name="bg"
    )
    assert cd.join_job(job.id, timeout=10)
    assert cd.get_registry().get(job.id).to_public()["status"] == "complete"


def test_apply_event_to_job_progress_mapping():
    job = cd.ComfyJob(id="j", workflow="w")
    cd._apply_event_to_job(job, cd.ProgressEvent(type="progress", value=3, max=6, node="9"))
    pub = job.to_public()
    assert pub["step"] == 3 and pub["total_steps"] == 6 and pub["node"] == "9"
    assert pub["progress"] == 0.5


# ---------------------------------------------------------------------------
# REAL ComfyClient: HTTP (httpx.MockTransport) + WebSocket (FakeWS)
# ---------------------------------------------------------------------------


def make_http_client(handler, ws_factory=None):
    return cd.ComfyClient(
        "http://comfy.test:8188",
        client_id="cid",
        http_transport=httpx.MockTransport(handler),
        ws_factory=ws_factory,
    )


def test_ws_url_scheme():
    assert make_http_client(lambda r: httpx.Response(200)).ws_url == (
        "ws://comfy.test:8188/ws?clientId=cid"
    )
    https = cd.ComfyClient("https://comfy.test:8188", client_id="cid")
    assert https.ws_url.startswith("wss://")


def test_submit_prompt_success():
    def handler(request):
        assert request.url.path == "/prompt"
        body = json.loads(request.content)
        assert body["client_id"] == "cid" and "prompt" in body
        return httpx.Response(200, json={"prompt_id": "abc", "node_errors": {}})

    assert make_http_client(handler).submit_prompt(trivial_workflow()) == "abc"


def test_submit_prompt_node_errors_rejected():
    def handler(request):
        return httpx.Response(200, json={"prompt_id": None, "node_errors": {
            "3": {"class_type": "KSampler", "errors": [{"message": "missing input"}]}}})

    with pytest.raises(cd.ComfyPromptRejectedError, match="missing input"):
        make_http_client(handler).submit_prompt(trivial_workflow())


def test_submit_prompt_http_400_rejected():
    def handler(request):
        return httpx.Response(400, json={"error": "bad", "node_errors": {}})

    with pytest.raises(cd.ComfyPromptRejectedError):
        make_http_client(handler).submit_prompt(trivial_workflow())


def test_submit_prompt_connect_error_is_not_running():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(cd.ComfyNotRunningError):
        make_http_client(handler).submit_prompt(trivial_workflow())


def test_fetch_image_returns_bytes():
    data = png_bytes()

    def handler(request):
        assert request.url.path == "/view"
        assert request.url.params["filename"] == "r.png"
        return httpx.Response(200, content=data)

    assert make_http_client(handler).fetch_image("r.png") == data


def test_free_memory_swallows_connect_error():
    def handler(request):
        raise httpx.ConnectError("down")

    make_http_client(handler).free_memory()  # must NOT raise (safe when down)


def test_free_memory_posts_free():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"prompt_id": "p", "node_errors": {}})

    make_http_client(handler).free_memory()
    assert seen[0] == ("/free", {"unload_models": True, "free_memory": True})


def test_a_free_that_comes_while_comfyui_tidies_up_still_frees_the_card():
    """KI-176: ComfyUI's worker reads the `/free` flag after a prompt, tidies up, then
    sleeps until a prompt comes. Leaving a page stops the prompt and sends `/free` at
    once; the flag landed in that moment, woke nobody, and 10 GB stayed on the card."""
    comfy = {"asleep": False, "flag": False, "vram": 10}

    def wake():
        if comfy["flag"]:
            comfy.update(flag=False, vram=0)

    def handler(request):
        if request.url.path == "/free":
            comfy["flag"] = True
            if comfy["asleep"]:
                wake()
        elif request.url.path == "/prompt":
            wake()
        return httpx.Response(200, json={"prompt_id": "p", "node_errors": {}})

    make_http_client(handler).free_memory()
    assert comfy["vram"] == 0


def test_freeing_comfyui_also_unloads_reactors_face_models():
    """KI-174: ReActor keeps its models outside ComfyUI's own list, so `/free` alone left
    about 2 GB on the card after every face swap."""
    sent = []

    def handler(request):
        sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"prompt_id": f"p{len(sent)}", "node_errors": {}})

    client = make_http_client(handler)
    client.submit_prompt(trivial_workflow())
    client.free_memory()
    assert [path for path, _ in sent] == ["/prompt", "/free", "/prompt"]
    assert "ReActorUnload" not in str(sent[2])  # no ReActor ran

    sent.clear()
    swap = json.loads((config.PRODUCTS_DIR / "video_studio" / "workflows"
                       / "reactor_video_faceswap.json").read_text(encoding="utf-8"))
    client.submit_prompt({k: v for k, v in swap.items() if "class_type" in v})
    client.free_memory()
    client.free_memory()
    assert [path for path, _ in sent] == ["/prompt", "/free", "/prompt", "/free", "/prompt"]
    unload = [node["class_type"] for node in sent[2][1]["prompt"].values()]
    assert "ReActorUnload" in unload and not {"SaveImage", "PreviewImage"} & set(unload)
    assert "ReActorUnload" not in str(sent[4])  # once is enough


@pytest.mark.parametrize("answer, calls", [
    (httpx.ConnectError("down"), ["/free"]),
    (httpx.Response(400, json={"error": {"message": "no such node"}}), ["/free", "/prompt"])])
def test_a_reactor_that_cannot_unload_does_not_stop_the_release(answer, calls):
    sent = []

    def handler(request):
        sent.append(request.url.path)
        if isinstance(answer, Exception):
            raise answer
        return answer if request.url.path == "/prompt" else httpx.Response(200, json={})

    client = make_http_client(handler)
    client._reactor_loaded = True
    client.free_memory()
    assert sent == calls and client._reactor_loaded is False


def test_real_upload_image(tmp_path):
    src = tmp_path / "in.png"
    src.write_bytes(png_bytes())

    def handler(request):
        assert request.url.path == "/upload/image"
        return httpx.Response(200, json={"name": "in.png", "subfolder": "", "type": "input"})

    up = make_http_client(handler).upload_image(src)
    assert up.name == "in.png" and up.type == "input"


def test_classify_execution_error_oom_vs_generic():
    oom = cd.ComfyClient._classify_execution_error(
        {"exception_type": "torch.cuda.OutOfMemoryError",
         "exception_message": "CUDA out of memory", "node_id": "3", "node_type": "KSampler"}
    )
    assert isinstance(oom, cd.ComfyOutOfMemoryError)
    generic = cd.ComfyClient._classify_execution_error(
        {"exception_type": "ValueError", "exception_message": "bad shape",
         "node_id": "4", "node_type": "VAEDecode"}
    )
    assert isinstance(generic, cd.ComfyExecutionError)
    assert not isinstance(generic, cd.ComfyOutOfMemoryError)


def _runtime_error(message: str) -> cd.ComfyExecutionError:
    return cd.ComfyClient._classify_execution_error(
        {"exception_type": "RuntimeError", "exception_message": message,
         "node_id": "3", "node_type": "KSampler"}
    )


def test_classify_execution_error_counts_the_ki112_device_mismatch_as_oom():
    # KI-112: ComfyUI's tiled VAE-encode retry after its own OOM can run with the
    # VAE weights left on the CPU. The DV-145 run B text, verbatim:
    err = _runtime_error(
        "Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type) should be the same"
    )
    assert isinstance(err, cd.ComfyOutOfMemoryError)
    assert "KI-112" in str(err)
    assert err.exception_type == "RuntimeError" and err.node_type == "KSampler"
    # The older torch wording of the same condition (a CUDA input, CPU weights).
    assert isinstance(
        _runtime_error("Input type (torch.cuda.HalfTensor) and weight type "
                       "(torch.HalfTensor) should be the same"),
        cd.ComfyOutOfMemoryError,
    )


def test_classify_execution_error_keeps_other_device_mismatches_generic():
    # Kept narrow: the reverse direction and GPU-only mismatches are other bugs.
    for message in (
        "Input type (CPUBFloat16Type) and weight type (CUDABFloat16Type) should be the same",
        "Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor) "
        "should be the same",
        "Input type (CUDABFloat16Type) and weight type (CUDAFloatType) should be the same",
    ):
        err = _runtime_error(message)
        assert isinstance(err, cd.ComfyExecutionError)
        assert not isinstance(err, cd.ComfyOutOfMemoryError), message


def test_track_collects_outputs_and_progress():
    frames = [
        frame("execution_start", prompt_id="abc"),
        frame("progress", value=1, max=2, prompt_id="abc", node="3"),
        frame("progress", value=2, max=2, prompt_id="abc", node="3"),
        frame("executed", node="9", prompt_id="abc",
              output={"images": [{"filename": "r.png", "subfolder": "", "type": "output"}]}),
        frame("executing", node=None, prompt_id="abc"),
    ]
    client = make_http_client(lambda r: httpx.Response(200), ws_factory=lambda url: FakeWS(frames))
    events = []
    outputs = client._track(FakeWS(frames), "abc", events.append, timeout=5)
    assert outputs["9"][0]["filename"] == "r.png"
    assert [e.type for e in events] == ["start", "progress", "progress", "executed", "executing"]


def test_track_ignores_other_prompt_ids():
    frames = [
        frame("progress", value=1, max=2, prompt_id="OTHER", node="3"),
        frame("executing", node=None, prompt_id="abc"),
    ]
    client = make_http_client(lambda r: httpx.Response(200))
    events = []
    client._track(FakeWS(frames), "abc", events.append, timeout=5)
    assert [e.type for e in events] == ["executing"]  # the OTHER progress skipped


def test_track_execution_error_oom_raises_typed():
    frames = [
        frame("execution_error", prompt_id="abc", node_id="3", node_type="KSampler",
              exception_type="torch.cuda.OutOfMemoryError",
              exception_message="CUDA out of memory"),
    ]
    client = make_http_client(lambda r: httpx.Response(200))
    with pytest.raises(cd.ComfyOutOfMemoryError):
        client._track(FakeWS(frames), "abc", None, timeout=5)


def test_track_execution_error_generic_raises_execution_error():
    frames = [
        frame("execution_error", prompt_id="abc", node_id="4", node_type="VAEDecode",
              exception_type="RuntimeError", exception_message="boom"),
    ]
    client = make_http_client(lambda r: httpx.Response(200))
    with pytest.raises(cd.ComfyExecutionError) as excinfo:
        client._track(FakeWS(frames), "abc", None, timeout=5)
    assert not isinstance(excinfo.value, cd.ComfyOutOfMemoryError)


def test_track_timeout():
    clock = iter([0.0, 0.5, 1.0, 100.0, 200.0])
    client = cd.ComfyClient("http://comfy.test:8188", clock=lambda: next(clock))
    with pytest.raises(cd.ComfyTimeoutError):
        client._track(RaisingWS([]), "abc", None, timeout=10)


def test_execution_timeout_default_covers_a_cold_2048_job(monkeypatch):
    # KI-103: at 600 s a cold 2048x2048 reference job was cut off at step 21/25
    # on the 16 GB card; the default is 1800 s, and a client built without an
    # explicit timeout uses the config value in force when it is built.
    import os

    if "OFFLINE_AI_COMFY_EXECUTION_TIMEOUT_S" not in os.environ:
        assert config.COMFY_EXECUTION_TIMEOUT_S == 1800
    monkeypatch.setattr(config, "COMFY_EXECUTION_TIMEOUT_S", 2400.0)
    assert cd.ComfyClient("http://comfy.test:8188")._exec_timeout == 2400.0
    assert cd.ComfyClient("http://comfy.test:8188", execution_timeout_s=5)._exec_timeout == 5


def test_execute_workflow_end_to_end(tmp_path):
    data = png_bytes(4, 4)
    frames = [
        frame("execution_start", prompt_id="abc"),
        frame("progress", value=1, max=1, prompt_id="abc", node="3"),
        frame("executed", node="9", prompt_id="abc",
              output={"images": [{"filename": "r.png", "subfolder": "", "type": "output"}]}),
        frame("executing", node=None, prompt_id="abc"),
    ]

    def handler(request):
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "abc", "node_errors": {}})
        if request.url.path == "/view":
            return httpx.Response(200, content=data)
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={"abc": {"outputs": {}}})
        return httpx.Response(404)

    client = make_http_client(handler, ws_factory=lambda url: FakeWS(frames))
    events = []
    images = client.execute_workflow(
        trivial_workflow(), workflow_name="wf", on_event=events.append, save_dir=tmp_path
    )
    assert len(images) == 1
    assert images[0].data == data
    assert images[0].path.exists()
    assert events[-1].type == "complete"


def test_execute_workflow_merges_history_when_ws_missed_output(tmp_path):
    data = png_bytes(4, 4)
    frames = [frame("executing", node=None, prompt_id="abc")]  # no 'executed' seen

    def handler(request):
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "abc"})
        if request.url.path == "/view":
            return httpx.Response(200, content=data)
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={"abc": {"outputs": {
                "9": {"images": [{"filename": "h.png", "subfolder": "", "type": "output"}]}}}})
        return httpx.Response(404)

    client = make_http_client(handler, ws_factory=lambda url: FakeWS(frames))
    images = client.execute_workflow(trivial_workflow(), save_dir=tmp_path)
    assert len(images) == 1 and images[0].filename == "h.png"


def test_track_collects_a_video_combine_clip_reported_under_gifs():
    # KI-040: VHS_VideoCombine reports its mp4 under "gifs", not "images"; reading
    # "images" alone made every video job fail with "recipe produced no clip".
    clip = {"filename": "offline_ai_video_faceswap_00001.mp4", "subfolder": "", "type": "output",
            "format": "video/h264-mp4", "frame_rate": 24.0}
    frames = [
        frame("executed", node="30", prompt_id="abc", output={"gifs": [clip]}),
        frame("executing", node=None, prompt_id="abc"),
    ]
    client = make_http_client(lambda r: httpx.Response(200))
    outputs = client._track(FakeWS(frames), "abc", None, timeout=5)
    assert outputs == {"30": [clip]}


def test_execute_workflow_fetches_the_clip_from_the_history_gifs(tmp_path):
    mp4 = b"\x00\x00\x00\x18ftypmp42fake-clip"
    frames = [frame("executing", node=None, prompt_id="abc")]  # the WS missed 'executed'
    fetched = []

    def handler(request):
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "abc"})
        if request.url.path == "/view":
            fetched.append(dict(request.url.params))
            return httpx.Response(200, content=mp4)
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={"abc": {"outputs": {"30": {"gifs": [
                {"filename": "sweep_00001.mp4", "subfolder": "", "type": "output",
                 "format": "video/h264-mp4"}]}}}})
        return httpx.Response(404)

    client = make_http_client(handler, ws_factory=lambda url: FakeWS(frames))
    clips = client.execute_workflow(trivial_workflow(), save_dir=tmp_path)
    assert [c.filename for c in clips] == ["sweep_00001.mp4"]
    assert clips[0].data == mp4 and clips[0].path.read_bytes() == mp4
    assert fetched == [{"filename": "sweep_00001.mp4", "subfolder": "", "type": "output"}]


def test_output_files_lists_images_before_videos_and_ignores_other_keys():
    out = {"images": [{"filename": "a.png"}], "gifs": [{"filename": "b.mp4"}],
           "text": ["not a file"]}
    assert [f["filename"] for f in cd._output_files(out)] == ["a.png", "b.mp4"]
    assert cd._output_files(None) == [] and cd._output_files({}) == []


def test_execute_workflow_ws_connect_failure_is_not_running():
    # The WS is opened before any HTTP call; a down engine must surface as the
    # typed ComfyNotRunningError, not a bare ConnectionRefusedError (review
    # finding #2 -- otherwise run_workflow can't mark the job failed).
    def bad_ws(url):
        raise ConnectionRefusedError("comfyui is down")

    client = make_http_client(lambda r: httpx.Response(200), ws_factory=bad_ws)
    with pytest.raises(cd.ComfyNotRunningError):
        client.execute_workflow(trivial_workflow())


def test_format_prompt_error_renders_dict_message():
    # Review finding #3: ComfyUI's 400 `error` field is a dict; render its
    # human message, not the raw Python repr.
    assert cd._format_prompt_error(
        {"type": "prompt_outputs_failed_validation", "message": "prompt is bad",
         "details": "node 3"}
    ) == "prompt is bad (node 3)"
    assert cd._format_prompt_error("plain string") == "plain string"
    assert cd._format_prompt_error(None) == ""


def test_submit_prompt_400_dict_error_is_readable():
    def handler(request):
        return httpx.Response(400, json={
            "error": {"type": "x", "message": "your prompt failed validation"},
            "node_errors": {}})

    with pytest.raises(cd.ComfyPromptRejectedError, match="your prompt failed validation"):
        make_http_client(handler).submit_prompt(trivial_workflow())


# ---------------------------------------------------------------------------
# ComfyUIManager -- process lifecycle against injected fakes
# ---------------------------------------------------------------------------


def make_manager(portable_files, **kwargs):
    """A manager on fakes. By default the port answers only while the
    manager's own process runs (nothing else is serving ComfyUI): a health
    check that is true before any spawn means an outside ComfyUI (KI-114)."""
    py, main = portable_files
    holder = {}

    def answers_while_our_process_runs(url):
        proc = holder["mgr"]._process
        return proc is not None and proc.poll() is None

    defaults = dict(
        python_exe=py,
        main_script=main,
        host="127.0.0.1",
        port=8188,
        popen_factory=lambda *a, **k: FakeProc(),
        health_check=answers_while_our_process_runs,
        sleep=lambda s: None,
    )
    defaults.update(kwargs)
    holder["mgr"] = cd.ComfyUIManager(**defaults)
    return holder["mgr"]


def test_build_command_has_listen_and_flags(portable_files):
    mgr = make_manager(portable_files)
    cmd = mgr.build_command()
    assert "--listen" in cmd and "127.0.0.1" in cmd
    assert "--port" in cmd and "8188" in cmd
    assert "--disable-auto-launch" in cmd


def test_ensure_files_missing_raises(tmp_path):
    mgr = cd.ComfyUIManager(python_exe=tmp_path / "nope.exe", main_script=tmp_path / "nope.py")
    with pytest.raises(cd.ComfyFilesMissingError, match="required file"):
        mgr.ensure_files()


def test_start_waits_for_ready_then_running(portable_files):
    proc = FakeProc()
    mgr = make_manager(portable_files, popen_factory=lambda *a, **k: proc)
    mgr.start()
    assert mgr.is_running()


def _fake_venv(root, packs=("cu13", "cudnn")):
    """A ComfyUI venv with pip's CUDA wheels in it (`site-packages/nvidia/<pack>/lib`)."""
    venv = root / "venv"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python"
    py.write_text("#!fake")
    main = root / "main.py"
    main.write_text("# fake ComfyUI main")
    site = venv / "lib" / "python3.12" / "site-packages" / "nvidia"
    for pack in packs:
        (site / pack / "lib").mkdir(parents=True)
    return py, main, site


@pytest.mark.skipif(cd.os.name == "nt", reason="LD_LIBRARY_PATH is Linux's loader path")
def test_comfyui_starts_with_its_venvs_cuda_libraries_on_the_loader_path(tmp_path, monkeypatch):
    # KI-153: onnxruntime-gpu (ReActor) finds CUDA 13's libraries, curand among
    # them, only on the loader path; without them it ran on the CPU silently.
    py, main, site = _fake_venv(tmp_path)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/earlier/lib")
    monkeypatch.setenv("OFFLINE_AI_TEST_PROBE", "kept")
    seen = {}

    def popen(cmd, **kwargs):
        seen.update(kwargs)
        return FakeProc()

    mgr = make_manager((py, main), popen_factory=popen)
    mgr.start()
    paths = seen["env"]["LD_LIBRARY_PATH"].split(":")
    assert paths == [str(site / "cu13" / "lib"), str(site / "cudnn" / "lib"), "/opt/earlier/lib"]
    assert seen["env"]["OFFLINE_AI_TEST_PROBE"] == "kept"  # the rest of the app's environment
    assert cd.os.environ["LD_LIBRARY_PATH"] == "/opt/earlier/lib"  # the app's own is untouched


@pytest.mark.skipif(cd.os.name == "nt", reason="LD_LIBRARY_PATH is Linux's loader path")
def test_cu13_comes_first_and_a_venv_without_cuda_wheels_inherits_the_apps_environment(tmp_path):
    py, main, site = _fake_venv(tmp_path, packs=("cudnn", "cu13", "nccl"))
    assert cd.venv_cuda_lib_dirs(py)[0] == str(site / "cu13" / "lib")
    bare_py, bare_main, _ = _fake_venv(tmp_path / "bare", packs=())
    seen = {}

    def popen(cmd, **kwargs):
        seen.update(kwargs)
        return FakeProc()

    make_manager((bare_py, bare_main), popen_factory=popen).start()
    assert "env" not in seen


def test_start_is_idempotent(portable_files):
    calls = []
    mgr = make_manager(
        portable_files,
        popen_factory=lambda *a, **k: calls.append(1) or FakeProc(),
    )
    mgr.start()
    mgr.start()
    assert len(calls) == 1


def test_start_process_exits_during_startup(portable_files):
    mgr = make_manager(
        portable_files,
        popen_factory=lambda *a, **k: FakeProc(exit_code=1),
        health_check=lambda u: False,
    )
    with pytest.raises(cd.ComfyServerStartupError, match="exited with code 1"):
        mgr.start()


def test_start_timeout_kills_process(portable_files):
    proc = FakeProc()
    clock = iter([0.0, 0.1, 0.2, 100.0, 200.0])
    mgr = make_manager(
        portable_files,
        popen_factory=lambda *a, **k: proc,
        health_check=lambda u: False,  # never ready
        clock=lambda: next(clock),
        startup_timeout_s=1.0,
    )
    with pytest.raises(cd.ComfyServerStartupError, match="did not become ready"):
        mgr.start()
    assert proc.killed


def test_stop_graceful(portable_files):
    proc = FakeProc()
    mgr = make_manager(portable_files, popen_factory=lambda *a, **k: proc)
    mgr.start()
    mgr.stop(timeout_s=5)
    assert proc.terminated and not mgr.is_running()


def test_stop_wedged_raises_backend_timeout(portable_files):
    proc = FakeProc()
    proc.wait_hangs = True
    mgr = make_manager(portable_files, popen_factory=lambda *a, **k: proc)
    mgr.start()
    with pytest.raises(model_manager.BackendStopTimeout):
        mgr.stop(timeout_s=1)


def test_kill(portable_files):
    proc = FakeProc()
    mgr = make_manager(portable_files, popen_factory=lambda *a, **k: proc)
    mgr.start()
    mgr.kill()
    assert proc.killed and not mgr.is_running()


def test_load_starts_when_not_running(portable_files):
    calls = []
    mgr = make_manager(
        portable_files, popen_factory=lambda *a, **k: calls.append(1) or FakeProc()
    )
    mgr.load()
    assert mgr.is_running() and len(calls) == 1
    mgr.load()  # already running -> no second spawn
    assert len(calls) == 1


def test_start_uses_a_comfyui_that_already_answers_instead_of_spawning(portable_files):
    # KI-114: ComfyUI was started outside the app (by hand, or left over from a
    # crashed run). Spawning a copy would only die on "port already in use".
    calls = []
    mgr = make_manager(
        portable_files,
        popen_factory=lambda *a, **k: calls.append(1) or FakeProc(),
        health_check=lambda url: True,
    )
    mgr.load()
    assert calls == [] and mgr.is_running() and mgr._process is None
    mgr.load()  # later loads reuse it too
    mgr.start()
    assert calls == []


def test_stop_kill_and_shutdown_leave_an_outside_comfyui_running(portable_files, monkeypatch):
    mgr = make_manager(
        portable_files,
        popen_factory=lambda *a, **k: pytest.fail("must not spawn"),
        health_check=lambda url: True,
    )
    mgr.start()
    mgr.stop(timeout_s=5)  # nothing to terminate: the app did not start it
    assert not mgr.is_running()
    mgr.start()
    mgr.kill()
    assert not mgr.is_running()
    mgr.start()
    monkeypatch.setattr(cd, "_manager", mgr)
    cd.shutdown()
    assert not mgr.is_running()


def test_outside_comfyui_gone_then_load_starts_our_own(portable_files):
    outside_up = [True]
    spawned = []
    holder = {}

    def health(url):
        proc = holder["mgr"]._process
        return outside_up[0] or (proc is not None and proc.poll() is None)

    def popen(*a, **k):
        spawned.append(FakeProc())
        return spawned[-1]

    holder["mgr"] = mgr = make_manager(portable_files, popen_factory=popen, health_check=health)
    mgr.load()
    assert spawned == [] and mgr.is_running()
    outside_up[0] = False  # the outside ComfyUI was closed
    assert not mgr.is_running()
    mgr.load()
    assert len(spawned) == 1 and mgr._process is spawned[0] and mgr.is_running()
    mgr.stop(timeout_s=5)  # the app's own copy IS stopped
    assert spawned[0].terminated


class _FreeRecordingClient:
    def __init__(self):
        self.freed = 0

    def free_memory(self, **kwargs):
        self.freed += 1


def test_free_memory_delegates_to_client(portable_files):
    client = _FreeRecordingClient()
    mgr = make_manager(portable_files, client=client)
    mgr.free_memory()
    assert client.freed == 1


# ---------------------------------------------------------------------------
# Model Manager integration + backend wiring
# ---------------------------------------------------------------------------


def comfy_table():
    return {
        "img": config.ModelSpec(
            key="img", job="image", model_id="m", format="fp8", engine="comfy",
            vram_gb=14.0, vram_note="",
        )
    }


def test_model_manager_acquire_starts_and_release_frees(portable_files):
    proc = FakeProc()
    client = _FreeRecordingClient()
    backend = make_manager(portable_files, popen_factory=lambda *a, **k: proc, client=client)
    mm = model_manager.ModelManager(
        model_table=comfy_table(),
        llama_server=model_manager.MockLlamaServerBackend(),
        comfyui=backend,
        clear_cuda_cache=lambda: False,
    )
    mm.acquire("image_studio", ["img"])
    assert backend.is_running()  # ComfyUI started via the Model Manager
    mm.release_all()
    assert client.freed >= 1  # release_all -> ComfyUI /free
    # release keeps ComfyUI warm (process not stopped); full stop is separate
    assert backend.is_running()
    backend.stop(timeout_s=5)
    assert not backend.is_running()


def test_default_comfy_backend_real_is_manager(monkeypatch):
    monkeypatch.setitem(config.COMPONENT_MODE, "comfy", "real")
    backend = model_manager._default_comfy_backend()
    assert isinstance(backend, cd.ComfyUIManager)


def test_default_comfy_backend_mock():
    assert isinstance(model_manager._default_comfy_backend(), model_manager.MockComfyUIBackend)


def test_get_client_real_returns_manager_client(monkeypatch):
    monkeypatch.setitem(config.COMPONENT_MODE, "comfy", "real")
    assert isinstance(cd.get_client(), cd.ComfyClient)


def test_shutdown_is_noop_in_mock(monkeypatch):
    monkeypatch.setattr(cd, "_manager", None)
    cd.shutdown()  # nothing started -> must not raise


# ---------------------------------------------------------------------------
# FastAPI poll router
# ---------------------------------------------------------------------------


def test_router_get_job_and_404(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(cd.router)
    job = cd.submit_workflow_job(
        trivial_workflow(), client=cd.MockComfyClient(), save_dir=tmp_path
    )
    cd.join_job(job.id, timeout=10)
    with TestClient(app) as client:
        resp = client.get(f"/api/comfy/job/{job.id}")
        assert resp.status_code == 200 and resp.json()["status"] == "complete"
        assert client.get("/api/comfy/job/missing").status_code == 404
        assert len(client.get("/api/comfy/jobs").json()["jobs"]) >= 1


# ---------------------------------------------------------------------------
# KI-003: the app deletes its own files from ComfyUI's input/ and output/
# ---------------------------------------------------------------------------


@pytest.fixture
def comfy_dirs(tmp_path, monkeypatch):
    """Mock mode's stand-in ComfyUI folders, under a throwaway temp root."""
    monkeypatch.setattr(config, "SESSION_TMP_DIR", tmp_path / "session_tmp")
    monkeypatch.setattr(cd, "_app_files", cd._AppFiles())
    dirs = cd.comfy_file_dirs()
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)
    return dirs


def _files(folder):
    return sorted(p.name for p in folder.rglob("*") if p.is_file())


def test_uploads_are_stored_under_the_apps_name_from_their_bytes(tmp_path, comfy_dirs):
    a = tmp_path / "Person Photo.PNG"
    a.write_bytes(png_bytes(color="red"))
    same = tmp_path / "copy.png"
    same.write_bytes(a.read_bytes())
    other = tmp_path / "other.png"
    other.write_bytes(png_bytes(color="blue"))
    name = cd.app_upload_name(a)
    assert name.startswith(cd.APP_UPLOAD_PREFIX) and name.endswith(".png")
    assert len(name) == len(cd.APP_UPLOAD_PREFIX) + 16 + len(".png")
    assert cd.app_upload_name(same) == name  # same photo, same name: ComfyUI's cache still hits
    assert cd.app_upload_name(other) != name
    client = cd.MockComfyClient()
    uploaded = cd.upload_image(a, client=client)
    assert uploaded.name == name and client.uploads == [{"name": name, "subfolder": ""}]
    assert _files(comfy_dirs["input"]) == [name]  # the user's file name never reaches ComfyUI
    cd.release_upload(uploaded)
    assert _files(comfy_dirs["input"]) == []


def test_a_run_deletes_its_upload_and_its_results_and_leaves_other_files(tmp_path, comfy_dirs):
    (comfy_dirs["input"] / "someone_elses.png").write_bytes(b"x")
    (comfy_dirs["output"] / "ComfyUI_00001_.png").write_bytes(b"x")
    wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}, "_meta": {"title": "In"}},
        "2": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "offline_ai_test", "images": ["1", 0]}},
    }
    src = tmp_path / "face.png"
    src.write_bytes(png_bytes())
    client = cd.MockComfyClient()
    seen = {}

    def peek(event):  # mid-run: the upload is in ComfyUI's input/
        seen.setdefault("input", _files(comfy_dirs["input"]))

    save_dir = tmp_path / "session_result"
    images = cd.run_workflow(wf, input_images={"title:In": src}, client=client,
                             save_dir=save_dir, on_progress=peek)
    assert cd.app_upload_name(src) in seen["input"]
    assert len(images) == 1 and images[0].filename.startswith("offline_ai_test_")
    assert images[0].path.parent == save_dir and images[0].path.is_file()  # the session copy stays
    assert _files(comfy_dirs["input"]) == ["someone_elses.png"]
    assert _files(comfy_dirs["output"]) == ["ComfyUI_00001_.png"]


def test_a_failed_run_still_deletes_its_upload(tmp_path, comfy_dirs):
    wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}, "_meta": {"title": "In"}},
        "2": {"class_type": cd.MOCK_NODE_ERROR_SENTINEL, "inputs": {}},
        "3": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "offline_ai_test", "images": ["1", 0]}},
    }
    src = tmp_path / "room.png"
    src.write_bytes(png_bytes())
    with pytest.raises(cd.ComfyExecutionError):
        cd.run_workflow(wf, input_images={"title:In": src}, client=cd.MockComfyClient(),
                        save_dir=tmp_path / "out", strict_models=False)
    assert _files(comfy_dirs["input"]) == []


def test_an_upload_two_runs_share_stays_until_the_last_lets_go(tmp_path, comfy_dirs):
    src = tmp_path / "garment.png"
    src.write_bytes(png_bytes())
    client = cd.MockComfyClient()
    first = cd.upload_image(src, client=client)
    second = cd.upload_image(src, client=client)
    assert first.name == second.name
    cd.release_upload(first)
    assert _files(comfy_dirs["input"]) == [first.name]  # the other run still reads it
    cd.release_upload(second)
    assert _files(comfy_dirs["input"]) == []


def test_the_sweep_removes_only_the_apps_files_and_waits_for_a_running_job(tmp_path, comfy_dirs):
    held_src = tmp_path / "held.png"
    held_src.write_bytes(png_bytes(color="green"))
    held = cd.upload_image(held_src, client=cd.MockComfyClient())
    (comfy_dirs["input"] / "offline_ai_in_0123456789abcdef.png").write_bytes(b"x")
    (comfy_dirs["input"] / "tryon_person.png").write_bytes(b"x")  # not the app's name: stays
    (comfy_dirs["input"] / "3d").mkdir()
    (comfy_dirs["input"] / "3d" / "offline_ai_in_fedcba9876543210.png").write_bytes(b"x")
    (comfy_dirs["output"] / "offline_ai_staging_fill_00003_.png").write_bytes(b"x")
    (comfy_dirs["output"] / "_output_images_will_be_put_here").write_bytes(b"")

    cd._app_files.begin_run()
    assert cd.sweep_app_files("test") == 0  # a run is in flight: deferred
    assert "offline_ai_staging_fill_00003_.png" in _files(comfy_dirs["output"])
    cd._app_files.end_run()  # the last run ended: the deferred sweep runs now

    assert _files(comfy_dirs["input"]) == sorted([held.name, "tryon_person.png"])
    assert _files(comfy_dirs["output"]) == ["_output_images_will_be_put_here"]
    assert (comfy_dirs["input"] / "3d").is_dir()  # folders stay
    cd.release_upload(held)
    assert _files(comfy_dirs["input"]) == ["tryon_person.png"]


def test_the_stop_sweep_does_not_wait(comfy_dirs):
    (comfy_dirs["output"] / "offline_ai_upscale_00001_.png").write_bytes(b"x")
    cd._app_files.begin_run()
    try:
        assert cd.sweep_app_files("app stop", force=True) == 1
    finally:
        cd._app_files.end_run()
    assert _files(comfy_dirs["output"]) == []


def test_a_name_or_path_that_is_not_the_apps_is_never_deleted(tmp_path, comfy_dirs):
    outside = tmp_path / "offline_ai_in_outside.png"
    outside.write_bytes(b"keep")
    (comfy_dirs["input"] / "offline_ai_in_link.png").symlink_to(outside)
    assert cd._app_file("input", "", "photo.png") is None
    assert cd._app_file("input", "..", "offline_ai_in_outside.png") is None
    assert cd._app_file("input", "", "../offline_ai_in_outside.png") is None
    assert cd._app_file("input", "", "offline_ai_in_link.png") is None  # resolves outside
    assert cd._app_file("temp", "", "offline_ai_x.png") is None
    cd.sweep_app_files("test")
    assert outside.read_bytes() == b"keep"


def test_a_symlink_with_the_apps_name_never_costs_its_target(comfy_dirs):
    """KI-152 (machine 3, 2026-12-15): an `offline_ai_*` symlink in input/ that
    pointed at ComfyUI's own `example.png` beside it made the app-start sweep
    delete `example.png` (the name was resolved through the link) and leave the
    link. Neither may be touched, by the sweep or by a run's cleanup."""
    inp, out = comfy_dirs["input"], comfy_dirs["output"]
    (inp / "example.png").write_bytes(b"comfy's own")
    (inp / "offline_ai_in_link.png").symlink_to(inp / "example.png")
    (out / "ComfyUI_00001_.png").write_bytes(b"the owner's")
    (out / "offline_ai_gen_00001_.png").symlink_to(out / "ComfyUI_00001_.png")
    (out / "offline_ai_gen_00002_.png").write_bytes(b"x")  # a real app file: goes

    assert cd._app_file("input", "", "offline_ai_in_link.png") is None
    assert cd._delete_run_outputs([cd.ComfyImage(filename="offline_ai_gen_00001_.png", type="output")]) == 0
    assert cd.sweep_app_files("test") == 1

    assert (inp / "example.png").read_bytes() == b"comfy's own"
    assert (inp / "offline_ai_in_link.png").is_symlink()
    assert (out / "ComfyUI_00001_.png").read_bytes() == b"the owner's"
    assert (out / "offline_ai_gen_00001_.png").is_symlink()
    assert not (out / "offline_ai_gen_00002_.png").exists()


def test_a_clip_is_deleted_with_the_files_comfyui_wrote_beside_it(comfy_dirs):
    out = comfy_dirs["output"]
    for name in ("offline_ai_video_faceswap_00001.mp4", "offline_ai_video_faceswap_00001.png",
                 "offline_ai_video_faceswap_00001-audio.mp4", "offline_ai_video_faceswap_00002.mp4",
                 "offline_ai_video_faceswap_000010.mp4"):
        (out / name).write_bytes(b"x")
    clip = cd.ComfyImage(filename="offline_ai_video_faceswap_00001.mp4", type="output")
    assert cd._delete_run_outputs([clip]) == 3
    assert _files(out) == ["offline_ai_video_faceswap_000010.mp4", "offline_ai_video_faceswap_00002.mp4"]


def test_a_clip_reported_as_its_audio_copy_takes_the_video_and_frame_with_it(comfy_dirs):
    """KI-155 (machine 3, 2026-12-15, DV-293): a face swap that keeps the audio
    gets `…00001-audio.mp4` back from VHS, which also wrote `…00001.mp4` and
    `…00001.png`. Only the `-audio` copy was deleted; the clip of the swapped
    face and its first frame stayed in output/ until the next sweep."""
    out = comfy_dirs["output"]
    for name in ("offline_ai_video_faceswap_00001.mp4", "offline_ai_video_faceswap_00001.png",
                 "offline_ai_video_faceswap_00001-audio.mp4", "offline_ai_video_faceswap_00002.mp4",
                 "offline_ai_video_faceswap_000011.mp4"):
        (out / name).write_bytes(b"x")
    clip = cd.ComfyImage(filename="offline_ai_video_faceswap_00001-audio.mp4", type="output")
    assert cd._delete_run_outputs([clip]) == 3
    assert _files(out) == ["offline_ai_video_faceswap_000011.mp4", "offline_ai_video_faceswap_00002.mp4"]


def _photo_recipe():
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}, "_meta": {"title": "In"}},
        "2": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "offline_ai_test", "images": ["1", 0]}},
    }


def test_the_mock_answers_a_repeated_request_from_memory_like_comfyui(tmp_path, comfy_dirs, monkeypatch):
    """What ComfyUI does, and why the second of two identical requests failed
    (KI-243): it names the file of the first run, which the app has deleted."""
    monkeypatch.setattr(cd, "give_outputs_their_own_names", lambda wf: "")  # as before the fix
    client = cd.MockComfyClient()
    cd.run_workflow(_photo_recipe(), client=client, save_dir=tmp_path / "a")
    with pytest.raises(cd.ComfyError, match="no longer there"):
        cd.run_workflow(_photo_recipe(), client=client, save_dir=tmp_path / "b")
    # Another picture in between, or ComfyUI's memory emptied, and it works again.
    other = _photo_recipe()
    other["1"]["inputs"]["image"] = "another.png"
    cd.run_workflow(other, client=client, save_dir=tmp_path / "c")
    assert cd.run_workflow(_photo_recipe(), client=client, save_dir=tmp_path / "d")
    client.free_memory()
    assert cd.run_workflow(_photo_recipe(), client=client, save_dir=tmp_path / "e")


def test_the_same_request_twice_gives_two_pictures(tmp_path, comfy_dirs):
    """KI-243: every run's files have a name of their own, begin with the app's
    prefix, and all go from ComfyUI's folder when the run has them."""
    src = tmp_path / "face.png"
    src.write_bytes(png_bytes())
    client = cd.MockComfyClient()
    names = []
    for turn in range(3):
        images = cd.run_workflow(_photo_recipe(), input_images={"title:In": src}, client=client,
                                 save_dir=tmp_path / f"turn{turn}")
        assert len(images) == 1 and images[0].path.is_file()
        names.append(images[0].filename)
        assert _files(comfy_dirs["output"]) == [] == _files(comfy_dirs["input"])
    assert len(set(names)) == 3
    assert all(name.startswith("offline_ai_test_") for name in names)
    assert {call["action"] for call in client.calls} == {"execute"}


def test_every_bundled_recipe_gets_names_of_its_own_that_the_sweep_knows(comfy_dirs):
    recipes = [p for p in sorted(config.PRODUCTS_DIR.rglob("workflows/*.json"))]
    checked = 0
    for path in recipes:
        wf = cd.load_workflow(path)
        before = {i: n["inputs"]["filename_prefix"] for i, n in wf.items()
                  if "filename_prefix" in n.get("inputs", {})}
        token = cd.give_outputs_their_own_names(wf)
        assert before, path.name
        for node_id, prefix in before.items():
            assert wf[node_id]["inputs"]["filename_prefix"] == f"{prefix}_{token}", path.name
            (comfy_dirs["output"] / f"{prefix}_{token}_00001_.png").write_bytes(b"x")
            checked += 1
    assert checked >= 30
    cd.sweep_app_files("test")
    assert _files(comfy_dirs["output"]) == []


def test_a_clip_with_a_name_of_its_own_still_takes_its_siblings_with_it(comfy_dirs):
    """KI-155's rule on KI-243's names: the clip, its first frame and the copy with
    the sound all go, another run's clip stays."""
    out = comfy_dirs["output"]
    mine, theirs = "offline_ai_video_faceswap_3f9a01c2_00001", "offline_ai_video_faceswap_77aa01c2_00001"
    for name in (f"{mine}.mp4", f"{mine}.png", f"{mine}-audio.mp4", f"{theirs}.mp4"):
        (out / name).write_bytes(b"x")
    assert cd._delete_run_outputs([cd.ComfyImage(filename=f"{mine}-audio.mp4", type="output")]) == 3
    assert _files(out) == [f"{theirs}.mp4"]


def test_a_result_comfyui_no_longer_has_is_said_in_plain_words():
    def handler(request):
        return httpx.Response(404)

    with pytest.raises(cd.ComfyError) as caught:
        make_http_client(handler).fetch_image("offline_ai_upscale_00001_.png")
    assert str(caught.value) == cd.RESULT_GONE_MSG
    assert "404" not in str(caught.value) and "http" not in str(caught.value)


def test_real_mode_cleans_comfyuis_own_folders(tmp_path, monkeypatch):
    monkeypatch.setitem(config.COMPONENT_MODE, "comfy", "real")
    monkeypatch.setattr(config, "COMFY_INPUT_DIR", tmp_path / "ComfyUI" / "input")
    monkeypatch.setattr(config, "COMFY_OUTPUT_DIR", tmp_path / "ComfyUI" / "output")
    monkeypatch.setattr(cd, "_app_files", cd._AppFiles())
    assert cd.comfy_file_dirs() == {"input": config.COMFY_INPUT_DIR, "output": config.COMFY_OUTPUT_DIR}
    for folder in (config.COMFY_INPUT_DIR, config.COMFY_OUTPUT_DIR):
        folder.mkdir(parents=True)
        (folder / "offline_ai_x.png").write_bytes(b"x")
        (folder / "mine.png").write_bytes(b"x")
    assert cd.sweep_app_files("test") == 2
    assert _files(config.COMFY_INPUT_DIR) == ["mine.png"]
    assert _files(config.COMFY_OUTPUT_DIR) == ["mine.png"]


def test_real_upload_sends_the_apps_name(tmp_path):
    src = tmp_path / "face.png"
    src.write_bytes(png_bytes())
    sent = {}

    def handler(request):
        sent["body"] = request.content
        return httpx.Response(200, json={"name": "offline_ai_in_x.png", "subfolder": "", "type": "input"})

    up = make_http_client(handler).upload_image(src, name="offline_ai_in_x.png")
    assert up.name == "offline_ai_in_x.png"
    assert b'filename="offline_ai_in_x.png"' in sent["body"] and b"face.png" not in sent["body"]


def test_every_bundled_recipe_writes_under_the_apps_prefix():
    # The per-run delete and the sweep know the app's results by this prefix;
    # a recipe without it would leave its results in ComfyUI's output/.
    recipes = sorted(config.PRODUCTS_DIR.rglob("workflows/*.json"))
    assert len(recipes) >= 30
    prefixes = []
    for path in recipes:
        for node in cd.load_workflow(path).values():
            prefix = (node.get("inputs") or {}).get("filename_prefix")
            if prefix is not None:
                prefixes.append((path.name, prefix))
    assert prefixes
    assert [p for p in prefixes if not str(p[1]).startswith(cd.APP_FILE_PREFIX)] == []


# ---------------------------------------------------------------------------
# KI-041: each run has its own WebSocket clientId
# ---------------------------------------------------------------------------


class _QueueWS:
    """A WebSocket fed by the fake ComfyUI below."""

    class _Timeout(Exception):
        pass

    def __init__(self, inbox):
        self.inbox = inbox
        self.wait = 5.0
        self.closed = False

    def settimeout(self, value):
        self.wait = value

    def recv(self):
        try:
            return self.inbox.get(timeout=min(self.wait, 0.2))
        except queue.Empty:
            raise self._Timeout("recv timed out") from None

    def close(self):
        self.closed = True


class _FakeComfyRouting:
    """ComfyUI's routing, as KI-041 is about: one socket per clientId (a newer
    connection under the same id replaces the older one), and a prompt's
    events go to the socket of the client_id it was submitted with. Each
    prompt finishes once two sockets have connected, so the runs overlap."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sockets = {}
        self.connections = 0
        self.prompts = []
        self.both_connected = threading.Event()

    def ws_factory(self, url):
        client_id = url.split("clientId=", 1)[1]
        inbox = queue.Queue()
        with self.lock:
            self.sockets[client_id] = inbox
            self.connections += 1
            if self.connections >= 2:
                self.both_connected.set()
        return _QueueWS(inbox)

    def handler(self, request):
        if request.url.path == "/prompt":
            body = json.loads(request.content)
            with self.lock:
                prompt_id = f"p{len(self.prompts) + 1}"
                self.prompts.append((prompt_id, body["client_id"]))
            threading.Thread(target=self._finish, args=(prompt_id, body["client_id"]),
                             daemon=True).start()
            return httpx.Response(200, json={"prompt_id": prompt_id, "node_errors": {}})
        if request.url.path == "/view":
            return httpx.Response(200, content=png_bytes(4, 4))
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={})
        return httpx.Response(404)

    def _finish(self, prompt_id, client_id):
        self.both_connected.wait(5)
        with self.lock:
            inbox = self.sockets[client_id]
        inbox.put(frame("executed", node="9", prompt_id=prompt_id, output={
            "images": [{"filename": f"{prompt_id}.png", "subfolder": "", "type": "output"}]}))
        inbox.put(frame("executing", node=None, prompt_id=prompt_id))


def test_two_runs_at_once_each_hear_their_own_progress(tmp_path):
    comfy = _FakeComfyRouting()
    client = cd.ComfyClient(
        "http://comfy.test:8188", client_id="cid", http_transport=httpx.MockTransport(comfy.handler),
        ws_factory=comfy.ws_factory, execution_timeout_s=3,
    )
    results, errors = {}, {}

    def run(name):
        try:
            results[name] = client.execute_workflow(trivial_workflow(), save_dir=tmp_path / name)
        except Exception as exc:  # noqa: BLE001 -- recorded for the assert
            errors[name] = exc

    threads = [threading.Thread(target=run, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert errors == {}  # before KI-041 one of them timed out
    assert sorted(len(images) for images in results.values()) == [1, 1]
    client_ids = [client_id for _, client_id in comfy.prompts]
    assert len(set(client_ids)) == 2 and "cid" not in client_ids
    assert set(client_ids) == set(comfy.sockets)  # each prompt named its own socket


# ---------------------------------------------------------------------------
# KI-160 (the owner's decision J): a prompt that sits in ComfyUI's queue with
# nothing running and no progress for COMFY_STALL_S is stalled -- the job fails
# with a plain message, the app's own ComfyUI is restarted, an outside one is
# left alone, and nothing retries the job.
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class _TimedWS:
    """recv() waits on the fake clock up to the timeout last set, returning
    the next scripted frame due by then; otherwise it times out."""

    class _Timeout(Exception):
        pass

    def __init__(self, clock, frames=()):
        self.clock = clock
        self.frames = sorted(frames, key=lambda f: f[0])
        self.timeout = 5.0
        self.closed = False

    def settimeout(self, value):
        self.timeout = value

    def recv(self):
        limit = self.clock.t + self.timeout
        if self.frames and self.frames[0][0] <= limit:
            at, data = self.frames.pop(0)
            self.clock.t = max(self.clock.t, at)
            return data
        self.clock.t = limit
        raise self._Timeout("recv timed out")

    def close(self):
        self.closed = True


def _comfy_queue(state, calls):
    """A fake ComfyUI HTTP API whose /queue reports `state['running']` and
    `state['pending']` (prompt ids); records every call."""
    def entries(ids):
        return [[n, pid, {}, {}, []] for n, pid in enumerate(ids)]

    def handler(request):
        path, method = request.url.path, request.method
        calls.append((method, path, request.content.decode() if request.content else ""))
        if path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1", "number": 1, "node_errors": {}})
        if path == "/queue" and method == "GET":
            return httpx.Response(200, json={"queue_running": entries(state["running"]),
                                             "queue_pending": entries(state["pending"])})
        if path == "/history/p1":
            return httpx.Response(200, json={})
        return httpx.Response(200, json={})

    return handler


def _stall_client(state, calls, clock, ws, **kwargs):
    return cd.ComfyClient(
        "http://comfy.test:8188", client_id="cid",
        http_transport=httpx.MockTransport(_comfy_queue(state, calls)),
        ws_factory=lambda url: ws, clock=clock,
        stall_s=kwargs.pop("stall_s", 120.0), stall_check_s=5.0, **kwargs,
    )


def test_a_prompt_waiting_with_nothing_running_is_stalled_after_the_limit():
    clock = _Clock()
    state, calls = {"running": [], "pending": ["p1"]}, []
    client = _stall_client(state, calls, clock, _TimedWS(clock))
    with pytest.raises(cd.ComfyStalledError) as excinfo:
        client._track(_TimedWS(clock), "p1", None, timeout=1800)
    assert 120 <= clock.t < 130  # within one check of the limit, far short of 1800 s
    assert excinfo.value.prompt_id == "p1" and excinfo.value.waited_s >= 120
    assert "nothing running" in excinfo.value.detail


def test_a_prompt_queued_behind_a_running_one_is_not_stalled():
    clock = _Clock()
    state, calls = {"running": ["other"], "pending": ["p1"]}, []
    client = _stall_client(state, calls, clock, None)
    with pytest.raises(cd.ComfyTimeoutError):  # only the execution timeout ends the wait
        client._track(_TimedWS(clock), "p1", None, timeout=600)
    assert clock.t >= 600


def test_a_running_prompt_without_progress_events_is_not_stalled():
    # Loading a model or a long node: ComfyUI lists the prompt as running.
    clock = _Clock()
    state, calls = {"running": ["p1"], "pending": []}, []
    client = _stall_client(state, calls, clock, None)
    with pytest.raises(cd.ComfyTimeoutError):
        client._track(_TimedWS(clock), "p1", None, timeout=600)


def test_slow_progress_keeps_a_prompt_alive():
    # A step every 100 s (under the 120 s limit) while /queue shows nothing
    # running: each event for the prompt is a sign of life, so it finishes.
    clock = _Clock()
    state, calls = {"running": [], "pending": ["p1"]}, []
    frames = [(100.0 * i, frame("progress", prompt_id="p1", node="3", value=i, max=5)) for i in range(1, 6)]
    frames.append((550.0, frame("executing", prompt_id="p1", node=None)))
    client = _stall_client(state, calls, clock, None)
    assert client._track(_TimedWS(clock, frames), "p1", None, timeout=1800) == {}
    assert clock.t == 550.0


def test_the_stall_check_is_off_at_zero():
    clock = _Clock()
    state, calls = {"running": [], "pending": ["p1"]}, []
    client = _stall_client(state, calls, clock, None, stall_s=0)
    with pytest.raises(cd.ComfyTimeoutError):
        client._track(_TimedWS(clock), "p1", None, timeout=300)
    assert not [c for c in calls if c[1] == "/queue"]  # never even looked


def test_the_stall_limit_comes_from_the_config(monkeypatch):
    import os

    if "OFFLINE_AI_COMFY_STALL_S" not in os.environ:
        assert config.COMFY_STALL_S == 120
    monkeypatch.setattr(config, "COMFY_STALL_S", 45.0)
    assert cd.ComfyClient("http://comfy.test:8188")._stall_s == 45.0


def _stalling_manager(portable_files, monkeypatch, *, outside):
    """A manager whose client is a stalling ComfyUI, registered as the app's
    singleton; `outside` makes it a ComfyUI the app did not start (KI-114)."""
    clock = _Clock()
    state, calls = {"running": [], "pending": ["p1"]}, []
    procs = []

    def popen(*a, **k):
        procs.append(FakeProc())
        return procs[-1]

    if outside:
        mgr = make_manager(portable_files, health_check=lambda url: True)
    else:
        mgr = make_manager(portable_files, popen_factory=popen)
    mgr.start()
    mgr._client = _stall_client(state, calls, clock, _TimedWS(clock))
    monkeypatch.setattr(cd, "_manager", mgr)
    return mgr, procs, calls


def _prompts_stopped(calls):
    """The prompts taken off the queue, and whether the running one was interrupted."""
    deleted = [json.loads(body)["delete"] for method, path, body in calls
               if (method, path) == ("POST", "/queue")]
    return deleted, [c for c in calls if c[:2] == ("POST", "/interrupt")]


def test_a_timeout_interrupts_the_prompt_it_gave_up_on():
    # KI-043: it kept rendering, and the next job waited behind it.
    clock = _Clock()
    state, calls = {"running": ["p1"], "pending": []}, []
    client = _stall_client(state, calls, clock, _TimedWS(clock))
    with pytest.raises(cd.ComfyTimeoutError):
        client.execute_workflow(trivial_workflow(), timeout_s=600)
    deleted, interrupts = _prompts_stopped(calls)
    assert deleted == [["p1"]] and len(interrupts) == 1


def test_a_timeout_in_the_queue_takes_the_prompt_off_it_and_leaves_the_running_one():
    clock = _Clock()
    state, calls = {"running": ["other"], "pending": ["p1"]}, []
    client = _stall_client(state, calls, clock, _TimedWS(clock))
    with pytest.raises(cd.ComfyTimeoutError):
        client.execute_workflow(trivial_workflow(), timeout_s=600)
    deleted, interrupts = _prompts_stopped(calls)
    assert deleted == [["p1"]] and interrupts == []


def test_a_stall_restarts_the_apps_own_comfyui_and_fails_the_job_plainly(portable_files, monkeypatch):
    mgr, procs, calls = _stalling_manager(portable_files, monkeypatch, outside=False)
    first = procs[0]
    job = cd.ComfyJob(id="j1", workflow="w")
    with pytest.raises(cd.ComfyStalledError) as excinfo:
        cd.run_workflow(trivial_workflow(), client=mgr._client, job=job)
    assert str(excinfo.value) == cd.STALL_MSG_RESTARTED
    assert excinfo.value.restarted is True
    assert first.terminated and len(procs) == 2 and mgr.is_running()  # a fresh ComfyUI
    assert job.status == "error" and job.error == cd.STALL_MSG_RESTARTED
    # The stalled prompt was taken off the queue, and the job was not re-sent.
    assert ("POST", "/queue", json.dumps({"delete": ["p1"]})) in calls or any(
        c[:2] == ("POST", "/queue") and '"p1"' in c[2] for c in calls)
    assert len([c for c in calls if c[1] == "/prompt"]) == 1


def test_a_stall_on_an_outside_comfyui_leaves_it_running(portable_files, monkeypatch):
    mgr, procs, calls = _stalling_manager(portable_files, monkeypatch, outside=True)
    assert mgr._outside and not procs
    job = cd.ComfyJob(id="j1", workflow="w")
    with pytest.raises(cd.ComfyStalledError) as excinfo:
        cd.run_workflow(trivial_workflow(), client=mgr._client, job=job)
    assert str(excinfo.value) == cd.STALL_MSG_OUTSIDE
    assert excinfo.value.restarted is False
    assert not procs and mgr._outside  # nothing spawned, nothing stopped
    assert job.error == cd.STALL_MSG_OUTSIDE
    assert len([c for c in calls if c[1] == "/prompt"]) == 1


def test_a_failed_restart_says_so(portable_files, monkeypatch):
    mgr, procs, calls = _stalling_manager(portable_files, monkeypatch, outside=False)

    def broken_start(spec=None):
        raise cd.ComfyServerStartupError("ComfyUI exited with code 1 during startup")

    monkeypatch.setattr(mgr, "start", broken_start)
    with pytest.raises(cd.ComfyStalledError) as excinfo:
        cd.run_workflow(trivial_workflow(), client=mgr._client)
    assert str(excinfo.value) == cd.STALL_MSG_RESTART_FAILED
    assert excinfo.value.restarted is None
