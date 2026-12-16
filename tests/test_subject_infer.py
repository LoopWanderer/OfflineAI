"""Tests for Custom-Subject INFERENCE (Task 2.8 -- LoRA upload + generate).

`01_PROJECT_DESIGN.md` §4.2b row "Custom Subject -- inference" via
`backend/products/image_studio/subject_infer.py`: a deliberately small delta
on Task 2.3's Generate T2I plumbing -- the same fp8 recipe, plus (only when a
LoRA is picked) a `LoraLoaderModelOnly` node.

Covers the pure/file-level pieces (mirrors `tests/test_subject_train.py`'s
split from the HTTP-endpoint level, which lives in `tests/test_image_studio.py`):
LoRA resolution against the shared store (Task 2.7's `subject_train.py`),
the safetensors header sniff (real, engine-independent structural validation
-- no mock needed), the upload-and-publish path (id collision handling,
sidecar shape, size/extension/content rejection), and `build_plan`'s pure
param-shaping (with vs. without a LoRA, and that two different strengths
produce two different injected values -- the plumbing-level proof behind
"the strength slider visibly changes influence").
"""

from __future__ import annotations

import io
import json
import struct
import tempfile
from pathlib import Path

import pytest

from backend import comfy_driver as cd
from backend import config
from backend.products.image_studio import subject_infer as si
from backend.products.image_studio import subject_train
from scripts.mock_fluxgym import write_minimal_safetensors


@pytest.fixture()
def infer_env(monkeypatch, tmp_path):
    """Isolated shared LoRA store (mirrors `test_subject_train.py`'s `train_env`)."""
    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", tmp_path / "loras")
    yield tmp_path


def _write_store_lora(store: Path, lora_id: str, *, trigger="mrc0", label="Marco", kind="person"):
    store.mkdir(parents=True, exist_ok=True)
    write_minimal_safetensors(store / f"{lora_id}.safetensors", lora_id, 16)
    (store / f"{lora_id}.json").write_text(
        json.dumps({"label": label, "trigger_word": trigger, "kind": kind}), encoding="utf-8"
    )


def _valid_safetensors_bytes(name="x", dim=16) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.safetensors"
        write_minimal_safetensors(p, name, dim)
        return p.read_bytes()


# ---------------------------------------------------------------------------
# The safetensors header sniff -- real structural validation, no mock needed
# ---------------------------------------------------------------------------


def test_looks_like_safetensors_accepts_the_mock_trainers_own_output():
    assert si._looks_like_safetensors(io.BytesIO(_valid_safetensors_bytes())) is True


def test_looks_like_safetensors_rejects_garbage():
    assert si._looks_like_safetensors(io.BytesIO(b"not a safetensors file at all")) is False


def test_looks_like_safetensors_rejects_too_short():
    assert si._looks_like_safetensors(io.BytesIO(b"\x01\x02\x03")) is False


def test_looks_like_safetensors_rejects_an_overrunning_header_length():
    # header_len claims far more bytes than the buffer actually holds.
    bogus = struct.pack("<Q", 10_000) + b"{}"
    assert si._looks_like_safetensors(io.BytesIO(bogus)) is False


def test_looks_like_safetensors_rejects_metadata_only_with_no_tensors():
    header = json.dumps({"__metadata__": {"note": "no real tensors here"}}).encode("utf-8")
    data = struct.pack("<Q", len(header)) + header
    assert si._looks_like_safetensors(io.BytesIO(data)) is False


def test_looks_like_safetensors_rejects_a_malformed_tensor_entry():
    header = json.dumps({"some.tensor": {"dtype": "F32"}}).encode("utf-8")  # missing shape/data_offsets
    data = struct.pack("<Q", len(header)) + header
    assert si._looks_like_safetensors(io.BytesIO(data)) is False


def test_looks_like_safetensors_rejects_invalid_json_header():
    bogus_json = b"{not json"
    data = struct.pack("<Q", len(bogus_json)) + bogus_json
    assert si._looks_like_safetensors(io.BytesIO(data)) is False


# ---------------------------------------------------------------------------
# resolve_lora -- the shared store (Task 2.7), None means "no LoRA"
# ---------------------------------------------------------------------------


def test_resolve_lora_none_and_blank_mean_no_lora(infer_env):
    assert si.resolve_lora(None) is None
    assert si.resolve_lora("") is None
    assert si.resolve_lora("   ") is None


def test_resolve_lora_unknown_id_raises(infer_env):
    with pytest.raises(subject_train.UnknownLoraError):
        si.resolve_lora("does-not-exist")


def test_resolve_lora_reads_the_sidecar(infer_env):
    _write_store_lora(infer_env / "loras", "marco-ab12", trigger="mrc0person", label="Marco")
    ref = si.resolve_lora("marco-ab12")
    assert ref.id == "marco-ab12"
    assert ref.filename == "marco-ab12.safetensors"
    assert ref.trigger_word == "mrc0person"
    assert ref.label == "Marco"


def test_resolve_lora_tolerates_a_manually_imported_file_with_no_sidecar(infer_env):
    store = infer_env / "loras"
    store.mkdir(parents=True, exist_ok=True)
    write_minimal_safetensors(store / "manual-import.safetensors", "manual-import", 8)
    ref = si.resolve_lora("manual-import")
    assert ref.filename == "manual-import.safetensors"
    assert ref.trigger_word is None


# ---------------------------------------------------------------------------
# publish_uploaded_lora -- the upload slot, writing into the SAME shared store
# ---------------------------------------------------------------------------

_ONE_MB = 1024 * 1024


def test_publish_uploaded_lora_rejects_a_non_safetensors_extension(infer_env):
    with pytest.raises(si.InvalidLoraFileError):
        si.publish_uploaded_lora(
            b"whatever", filename="model.ckpt", max_bytes=_ONE_MB
        )


def test_publish_uploaded_lora_rejects_empty_content(infer_env):
    with pytest.raises(si.InvalidLoraFileError):
        si.publish_uploaded_lora(b"", filename="empty.safetensors", max_bytes=_ONE_MB)


def test_publish_uploaded_lora_rejects_oversize(infer_env):
    data = _valid_safetensors_bytes()
    with pytest.raises(si.LoraTooLargeError):
        si.publish_uploaded_lora(data, filename="big.safetensors", max_bytes=len(data) - 1)


def test_publish_uploaded_lora_rejects_a_bad_header(infer_env):
    with pytest.raises(si.InvalidLoraFileError):
        si.publish_uploaded_lora(
            b"not a real safetensors payload", filename="fake.safetensors", max_bytes=_ONE_MB
        )


def test_publish_uploaded_lora_stores_and_lists_like_a_trained_one(infer_env):
    data = _valid_safetensors_bytes(name="uploaded", dim=16)
    entry = si.publish_uploaded_lora(
        data, filename="my_subject.safetensors", max_bytes=_ONE_MB,
        label="My Subject", trigger_word="mysubj01", kind="object",
    )
    assert entry["label"] == "My Subject"
    assert entry["trigger_word"] == "mysubj01"
    assert entry["kind"] == "object"
    assert entry["size_bytes"] == len(data)

    stored = subject_train.lora_path(entry["id"])
    assert stored.read_bytes() == data
    sidecar = subject_train.lora_sidecar(entry["id"])
    assert sidecar["source"] == "uploaded"
    assert sidecar["trigger_word"] == "mysubj01"

    listed = {e["id"]: e for e in subject_train.list_loras()}
    assert entry["id"] in listed
    assert listed[entry["id"]]["trigger_word"] == "mysubj01"

    # And it resolves through the SAME path Infer uses for a trained LoRA.
    ref = si.resolve_lora(entry["id"])
    assert ref.filename == entry["filename"]
    assert ref.trigger_word == "mysubj01"


def test_publish_uploaded_lora_copies_a_file_in_pieces(infer_env):
    # KI-048: from an open file it reads the header and then one piece at a time.
    data = _valid_safetensors_bytes() + b"\0" * (3 * _ONE_MB)

    class Recorder(io.BytesIO):
        largest = 0

        def read(self, size=-1):
            piece = super().read(size)
            Recorder.largest = max(Recorder.largest, len(piece))
            return piece

    entry = si.publish_uploaded_lora(
        Recorder(data), filename="f.safetensors", max_bytes=10 * _ONE_MB)
    store = si.subject_train.loras_dir()
    assert (store / entry["filename"]).read_bytes() == data
    assert Recorder.largest <= _ONE_MB
    assert not list(store.glob("*.part"))


def test_a_failed_copy_leaves_nothing_in_the_store(infer_env, monkeypatch):
    def full_disk(source, dest, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(si.uploads, "save_stream", full_disk)
    with pytest.raises(OSError):
        si.publish_uploaded_lora(_valid_safetensors_bytes(), filename="f.safetensors", max_bytes=_ONE_MB)
    store = si.subject_train.loras_dir()
    assert [p for p in store.iterdir() if p.suffix in (".safetensors", ".part")] == []
    assert si.subject_train.list_loras() == []


def test_publish_uploaded_lora_defaults_label_to_the_filename_stem(infer_env):
    data = _valid_safetensors_bytes()
    entry = si.publish_uploaded_lora(data, filename="my_cool_lora.safetensors", max_bytes=_ONE_MB)
    assert entry["label"] == "my_cool_lora"
    assert entry["trigger_word"] is None


def test_publish_uploaded_lora_disambiguates_id_collisions(infer_env):
    data = _valid_safetensors_bytes()
    first = si.publish_uploaded_lora(data, filename="dup.safetensors", max_bytes=_ONE_MB, label="Dup")
    second = si.publish_uploaded_lora(data, filename="dup.safetensors", max_bytes=_ONE_MB, label="Dup")
    assert first["id"] != second["id"]
    assert subject_train.lora_path(first["id"]).is_file()
    assert subject_train.lora_path(second["id"]).is_file()


# ---------------------------------------------------------------------------
# build_plan -- pure param-shaping (mirrors service._generate_params)
# ---------------------------------------------------------------------------


def _plan_kwargs(**overrides):
    base = dict(
        prompt="a photo of a subject", width=1024, height=1024, steps=25,
        guidance=3.5, seed=42, batch=1, strength=0.8, lora=None,
    )
    base.update(overrides)
    return base


def test_build_plan_with_no_lora_targets_the_generate_t2i_recipe():
    plan = si.build_plan(**_plan_kwargs(lora=None))
    assert plan.workflow_path == si.T2I_WORKFLOW
    assert plan.lora is None
    assert plan.extra_known_models == []
    assert si.LORA_NODE_TITLE not in plan.params
    assert plan.params["title:Positive Prompt"]["text"] == "a photo of a subject"
    assert plan.params["title:Empty Latent"] == {"width": 1024, "height": 1024, "batch_size": 1}


def test_build_plan_with_a_lora_targets_the_subject_infer_recipe_and_injects_it():
    ref = si.LoraRef(id="marco-ab12", filename="marco-ab12.safetensors", trigger_word="mrc0")
    plan = si.build_plan(**_plan_kwargs(lora=ref, strength=0.65))
    assert plan.workflow_path == si.LORA_WORKFLOW
    assert plan.lora is ref
    assert plan.extra_known_models == ["marco-ab12.safetensors"]
    assert plan.params[si.LORA_NODE_TITLE] == {
        "lora_name": "marco-ab12.safetensors", "strength_model": 0.65,
    }


def test_build_plan_strength_differs_between_two_requests():
    """The plumbing-level proof of 'the strength slider visibly changes
    influence': two requests differing ONLY in strength inject two different
    `strength_model` values into the exact same LoRA node."""
    ref = si.LoraRef(id="marco-ab12", filename="marco-ab12.safetensors", trigger_word="mrc0")
    low = si.build_plan(**_plan_kwargs(lora=ref, strength=0.2))
    high = si.build_plan(**_plan_kwargs(lora=ref, strength=1.2))
    assert low.params[si.LORA_NODE_TITLE]["strength_model"] == 0.2
    assert high.params[si.LORA_NODE_TITLE]["strength_model"] == 1.2
    assert low.params[si.LORA_NODE_TITLE]["strength_model"] != high.params[si.LORA_NODE_TITLE]["strength_model"]


def test_build_plan_prompt_and_sampler_params_pass_through():
    plan = si.build_plan(**_plan_kwargs(prompt="mrc0 in a garden", seed=777, steps=30, guidance=4.0))
    assert plan.params["title:Positive Prompt"]["text"] == "mrc0 in a garden"
    assert plan.params["title:Sampler"] == {"seed": 777, "steps": 30, "denoise": 1.0}
    assert plan.params["title:Flux Guidance"]["guidance"] == 4.0


# ---------------------------------------------------------------------------
# The recipe itself -- parses, validates, and is injectable (mirrors
# test_image_studio.py's test_every_generate_recipe_parses_validates_and_is_injectable)
# ---------------------------------------------------------------------------


def test_subject_infer_recipe_parses_and_is_injectable_with_a_lora():
    ref = si.LoraRef(id="marco-ab12", filename="marco-ab12.safetensors", trigger_word="mrc0")
    plan = si.build_plan(**_plan_kwargs(lora=ref))
    workflow = cd.load_workflow(plan.workflow_path)
    injected = cd.inject_params(workflow, plan.params)
    # Strict validation needs the LoRA filename named as extra-known -- it is
    # legitimately NOT in the offline-bundle manifest (trained/uploaded state).
    cd.validate_workflow(injected, strict_models=True, extra_known_models=plan.extra_known_models)


def test_subject_infer_recipe_fails_strict_validation_without_extra_known_models():
    ref = si.LoraRef(id="marco-ab12", filename="marco-ab12.safetensors", trigger_word="mrc0")
    plan = si.build_plan(**_plan_kwargs(lora=ref))
    workflow = cd.load_workflow(plan.workflow_path)
    injected = cd.inject_params(workflow, plan.params)
    with pytest.raises(cd.ComfyWorkflowError):
        cd.validate_workflow(injected, strict_models=True)


def test_generate_t2i_recipe_still_parses_and_validates_for_the_no_lora_path():
    plan = si.build_plan(**_plan_kwargs(lora=None))
    workflow = cd.load_workflow(plan.workflow_path)
    injected = cd.inject_params(workflow, plan.params)
    cd.validate_workflow(injected, strict_models=True)


def test_subject_infer_recipe_lora_node_feeds_the_sampler():
    """The LoRA node must actually sit between the base loader and the
    sampler (not merely exist unwired) -- KSampler's `model` input must
    resolve to the LoraLoaderModelOnly node's output, not the raw UNETLoader."""
    workflow = cd.load_workflow(si.LORA_WORKFLOW)
    lora_node_id = cd.resolve_node(workflow, si.LORA_NODE_TITLE)
    sampler_id = cd.resolve_node(workflow, "title:Sampler")
    assert workflow[lora_node_id]["class_type"] == "LoraLoaderModelOnly"
    assert workflow[sampler_id]["inputs"]["model"] == [lora_node_id, 0]
    loader_id = cd.resolve_node(workflow, "title:Load Diffusion Model (fp8)")
    assert workflow[lora_node_id]["inputs"]["model"] == [loader_id, 0]
