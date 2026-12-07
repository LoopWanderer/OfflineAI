"""scripts/check_workflows.py -- static recipe validation against /object_info."""

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "check_workflows", Path(__file__).resolve().parent.parent / "scripts" / "check_workflows.py"
)
cw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cw)

INFO = {
    "LoadImage": {"input": {"required": {"image": [["example.png"], {}]}}, "output": ["IMAGE", "MASK"]},
    "VAELoader": {"input": {"required": {"vae_name": ["COMBO", {"options": ["ae.safetensors"]}]}},
                  "output": ["VAE"]},
    "Concat": {"input": {"required": {"image1": ["COMFY_MATCHTYPE_V3"], "image2": ["IMAGE,MASK"]}},
               "output": ["IMAGE"]},
    "Save": {"input": {"required": {"images": ["IMAGE"]}, "hidden": {"prompt": "PROMPT"}}, "output": []},
}


def _wf(**nodes):
    return {k: {"class_type": c, "inputs": i} for k, (c, i) in nodes.items()}


def test_valid_workflow_has_no_errors_and_runtime_image_is_only_a_warning():
    wf = _wf(
        **{"1": ("LoadImage", {"image": "input.png"}),
           "2": ("Concat", {"image1": ["1", 0], "image2": ["1", 1]}),
           "3": ("Save", {"images": ["2", 0]})}
    )
    errors, warnings = cw.check_workflow(wf, INFO)
    assert errors == []
    assert any("replaced at run time" in w for w in warnings)


def test_reports_unknown_node_missing_input_bad_option_and_type_mismatch():
    wf = _wf(
        **{"1": ("NoSuchNode", {}),
           "2": ("VAELoader", {"vae_name": "missing.safetensors"}),
           "3": ("Save", {}),
           "4": ("Save", {"images": ["2", 0]}),
           "5": ("Save", {"images": ["9", 0]})}
    )
    errors, _ = cw.check_workflow(wf, INFO)
    text = "\n".join(errors)
    assert "unknown node type" in text
    assert "'missing.safetensors' not in options" in text
    assert "missing required input 'images'" in text
    assert "expects IMAGE but node 2 (VAELoader) output 0 is VAE" in text
    assert "links to missing node 9" in text


def test_type_compatibility_rules():
    assert cw._types_compatible("IMAGE", "IMAGE")
    assert cw._types_compatible("*", "VAE")
    assert cw._types_compatible("COMFY_MATCHTYPE_V3", "IMAGE")
    assert cw._types_compatible("IMAGE,MASK", "MASK")
    assert cw._types_compatible("COMBO", "STRING")
    assert not cw._types_compatible("IMAGE", "VAE")
