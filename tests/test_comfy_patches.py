"""The local fixes to upstream ComfyUI node packs (`scripts/patches/<pack>-*.patch`).

`scripts/setup_comfyui_linux.sh` applies every `<pack>-*.patch` to the pack it
names after checking the pack out at its pinned commit; on Windows they are
applied by hand (`docs/COMFYUI_CUSTOM_NODES.md`). KI-088 (x-flux) and KI-118 /
KI-119 (PuLID-Flux): packs that replace FLUX's forward code break when ComfyUI
passes new arguments.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PATCHES = REPO / "scripts" / "patches"
SETUP = REPO / "scripts" / "setup_comfyui_linux.sh"
COMFY = REPO / "engines" / "comfyui" / "ComfyUI"
PULID_PATCH = PATCHES / "ComfyUI-PuLID-Flux-comfy047.patch"


def _setup_nodes() -> list:
    text = SETUP.read_text(encoding="utf-8")
    return re.search(r'^DEFAULT_NODES="([^"]+)"', text, re.M).group(1).split()


def _pack_of(patch: Path, nodes: list) -> str:
    """The pack a patch belongs to, as setup's `$node-*.patch` glob matches it."""
    matches = [n for n in nodes if patch.name.startswith(f"{n}-")]
    assert len(matches) == 1, (patch.name, matches)
    return matches[0]


def test_every_patch_names_a_pack_setup_installs():
    nodes = _setup_nodes()
    patches = sorted(PATCHES.glob("*.patch"))
    assert {p.name for p in patches} >= {"x-flux-comfyui-attn-mask.patch", PULID_PATCH.name}
    for patch in patches:
        _pack_of(patch, nodes)


def test_pulid_patch_accepts_what_comfyui_047_passes_and_refuses_what_it_cannot_honour():
    # KI-118: every child-face job failed in KSampler with "forward_orig() got an
    # unexpected keyword argument 'timestep_zero_index'".
    added = [line[1:].strip() for line in PULID_PATCH.read_text(encoding="utf-8").splitlines()
             if line.startswith("+") and not line.startswith("+++")]
    for arg in ("timestep_zero_index=None,", "transformer_options={},", "attn_mask=None,",
                "**kwargs,"):
        assert arg in added, arg
    assert ("if timestep_zero_index is not None or attn_mask is not None:" in added)


def test_pulid_patch_covers_the_keywords_the_installed_comfyui_passes():
    flux = COMFY / "comfy" / "ldm" / "flux" / "model.py"
    if not flux.is_file():
        pytest.skip("ComfyUI is not installed here")
    call = re.search(r"self\.forward_orig\((.*?)\)\n", flux.read_text(encoding="utf-8"), re.S)
    passed = set(re.findall(r"(\w+)=", call.group(1)))
    patch = PULID_PATCH.read_text(encoding="utf-8")
    for name in passed:
        assert f"+    {name}=" in patch, f"ComfyUI passes {name}= that the PuLID patch does not name"


@pytest.mark.parametrize("patch", sorted(PATCHES.glob("*.patch")), ids=lambda p: p.name)
def test_installed_packs_carry_their_patch(patch):
    pack = COMFY / "custom_nodes" / _pack_of(patch, _setup_nodes())
    if not (pack / ".git").exists() or shutil.which("git") is None:
        pytest.skip(f"{pack.name} is not installed here")
    check = subprocess.run(["git", "-C", str(pack), "apply", "--reverse", "--check", str(patch)],
                           capture_output=True, text=True)
    assert check.returncode == 0, f"{patch.name} is not applied in {pack}: {check.stderr}"
