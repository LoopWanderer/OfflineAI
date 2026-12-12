"""The local fixes to upstream ComfyUI node packs (`scripts/patches/<pack>-*.patch`).

`scripts/setup_comfyui_linux.sh` applies every `<pack>-*.patch` to the pack it
names after checking the pack out at its pinned commit; on Windows they are
applied by hand (`docs/COMFYUI_CUSTOM_NODES.md`). KI-088 (x-flux): packs that
replace FLUX's forward code break when ComfyUI passes new arguments. (The PuLID-Flux
patch for KI-118 / KI-119 went with the child-face mode, removed on 2026-12-12.)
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
    assert {p.name for p in patches} >= {"x-flux-comfyui-attn-mask.patch"}
    for patch in patches:
        _pack_of(patch, nodes)


def test_pulid_flux_is_no_longer_installed_or_patched():
    # The child-face mode, PuLID-Flux's only user, was removed on 2026-12-12.
    assert "ComfyUI-PuLID-Flux" not in _setup_nodes()
    assert "PuLID" not in SETUP.read_text(encoding="utf-8")
    assert not list(PATCHES.glob("ComfyUI-PuLID-Flux-*.patch"))


@pytest.mark.parametrize("patch", sorted(PATCHES.glob("*.patch")), ids=lambda p: p.name)
def test_installed_packs_carry_their_patch(patch):
    pack = COMFY / "custom_nodes" / _pack_of(patch, _setup_nodes())
    if not (pack / ".git").exists() or shutil.which("git") is None:
        pytest.skip(f"{pack.name} is not installed here")
    check = subprocess.run(["git", "-C", str(pack), "apply", "--reverse", "--check", str(patch)],
                           capture_output=True, text=True)
    assert check.returncode == 0, f"{patch.name} is not applied in {pack}: {check.stderr}"
