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


# --- ComfyUI itself (scripts/patches/core/ComfyUI-*.patch) -------------------
#
# KI-159: in ComfyUI 0.47's dynamic-VRAM patcher, `ModelPatcherDynamic.unpatch_model`
# put the object patches back before it restored the loaded weights' backups. The
# x-flux IP-Adapter (Generate reference, Style transfer, Place My Furniture) sets its
# processors, weights and all, on FLUX's double blocks as object patches, so after
# such a job a `/free` raised `AttributeError: 'DoubleStreamBlockProcessor' object
# has no attribute 'ip_adapters'` in ComfyUI's prompt worker thread, which died:
# every later prompt sat in the queue (seen on machine 3, 2026-12-15).

CORE = PATCHES / "core"
DYNAMIC_FIX = CORE / "ComfyUI-dynamic-unpatch-order.patch"


def _core_patches() -> list:
    return sorted(CORE.glob("ComfyUI-*.patch"))


def _comfy_installed() -> bool:
    return (COMFY / ".git").exists() and shutil.which("git") is not None


def _setup_patch_functions() -> str:
    """`local_patches` and `apply_local_patches`, cut out of the setup script."""
    text = SETUP.read_text(encoding="utf-8")
    return "\n".join(re.search(rf"^{name}\(\) {{.*?^}}", text, re.M | re.S).group(0)
                     for name in ("local_patches", "apply_local_patches"))


def _unpatch_model_source(model_patcher: str) -> str:
    dynamic = model_patcher[model_patcher.index("class ModelPatcherDynamic("):]
    start = dynamic.index("    def unpatch_model(")
    end = dynamic.index("\n    def ", start + 1)
    return dynamic[start:end]


def test_the_core_patch_restores_weights_before_object_patches():
    assert DYNAMIC_FIX in _core_patches()
    text = DYNAMIC_FIX.read_text(encoding="utf-8")
    assert "+++ b/comfy/model_patcher.py" in text
    added = [line[1:].strip() for line in text.splitlines() if line.startswith("+") and not line.startswith("+++")]
    removed = [line[1:].strip() for line in text.splitlines() if line.startswith("-") and not line.startswith("---")]
    assert "self.partially_unload(None, 1e32)" in added
    assert removed == ["self.partially_unload(None, 1e32)"]


def test_setup_applies_the_core_patches_to_comfyui_itself():
    text = SETUP.read_text(encoding="utf-8")
    clone = text.index('clone_or_update "$COMFY" ')
    assert text.index('apply_local_patches "$COMFY"', clone) < text.index("# --- venv", clone)
    assert 'apply_local_patches "$COMFY/custom_nodes/$node"' in text
    # A pack's `<pack>-*.patch` glob never picks up a core patch, nor the reverse.
    assert not any(p.parent == PATCHES for p in _core_patches())


@pytest.mark.parametrize("patch", _core_patches(), ids=lambda p: p.name)
def test_installed_comfyui_carries_its_core_patch(patch):
    if not _comfy_installed():
        pytest.skip("ComfyUI is not installed here")
    check = subprocess.run(["git", "-C", str(COMFY), "apply", "--reverse", "--check", str(patch)],
                           capture_output=True, text=True)
    assert check.returncode == 0, f"{patch.name} is not applied in {COMFY}: {check.stderr}"


def test_installed_dynamic_patcher_restores_weights_before_object_patches():
    if not _comfy_installed():
        pytest.skip("ComfyUI is not installed here")
    source = _unpatch_model_source((COMFY / "comfy" / "model_patcher.py").read_text(encoding="utf-8"))
    assert source.index("self.partially_unload(None, 1e32)") < source.index("super().unpatch_model(")


def test_setup_applies_the_core_patch_to_a_fresh_comfyui_checkout(tmp_path):
    """The setup script's own functions, on ComfyUI's file as pinned upstream."""
    if not _comfy_installed() or shutil.which("bash") is None:
        pytest.skip("ComfyUI is not installed here")
    upstream = subprocess.run(["git", "-C", str(COMFY), "show", "HEAD:comfy/model_patcher.py"],
                              capture_output=True, text=True, check=True).stdout
    fresh = tmp_path / "ComfyUI"
    (fresh / "comfy").mkdir(parents=True)
    (fresh / "comfy" / "model_patcher.py").write_text(upstream, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(fresh)], check=True)
    script = f"set -euo pipefail\n{_setup_patch_functions()}\napply_local_patches \"$COMFY\"\napply_local_patches \"$COMFY\"\n"
    run = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "REPO_ROOT": str(REPO), "COMFY": str(fresh)})
    assert run.returncode == 0, run.stderr
    assert f"ComfyUI: applied {DYNAMIC_FIX.name}" in run.stdout
    assert f"ComfyUI: {DYNAMIC_FIX.name} already applied" in run.stdout
    source = _unpatch_model_source((fresh / "comfy" / "model_patcher.py").read_text(encoding="utf-8"))
    assert source.index("self.partially_unload(None, 1e32)") < source.index("super().unpatch_model(")
    # The upstream order, which this fixes:
    old = _unpatch_model_source(upstream)
    assert old.index("super().unpatch_model(") < old.index("self.partially_unload(None, 1e32)")


def test_setup_installs_cuda_13_curand_for_reactor_after_the_packs():
    # KI-153: onnxruntime-gpu fell back to the CPU for want of libcurand.so.10.
    text = SETUP.read_text(encoding="utf-8")
    pin = re.search(r'^CURAND_PIN="nvidia-curand==([0-9.]+)"', text, re.M)
    assert pin and pin.group(1).startswith("10.")  # curand 10.x is CUDA 13's
    assert text.index('apply_local_patches "$COMFY/custom_nodes/$node"') < text.index('"${PIP[@]}" "$CURAND_PIN"')
