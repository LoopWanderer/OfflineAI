"""triposr.py -- Image-to-3D reconstruction engine (TripoSR), Task 4.1.

`01_PROJECT_DESIGN.md` §4.2 "Image-to-3D (TripoSR) -- single image -> mesh +
turntable (single objects)" and the risk row "TRELLIS needs >=24GB -- cut. Use
TripoSR". This module is the ENGINE touchpoint: a single object photo (already
background-removed with BiRefNet -- see `service.py`) -> a triangle mesh, exported
as `.glb` (+ `.obj`), plus a still poster for the turntable viewer.

**How it is served (`01_PROJECT_DESIGN.md` "How models are served").** TripoSR is
an ``inprocess`` model (MODEL_TABLE key ``image_to_3d``, engine ``triposr``,
~6GB): it loads directly in Python, NOT through llama-server or ComfyUI. So the
loader/unloader pair below is registered with the Model Manager via
`register_inprocess()` (`register_with_manager`), exactly like whisper (Task
0.10) and the FluxGym trainer (Task 2.7). Acquiring ``image_to_3d`` runs
`TripoSRReconstructor.load()`; the one-product-at-a-time rule guarantees nothing
else is resident during reconstruction (the Task-4.1 "service policy; ~6GB --
nothing else may be resident"), and Release VRAM / leaving Image Studio runs
`unload()`.

**Mock / real split (`dev_phases/01_SANDBOX_WORKFLOW.md` §2).** Behind the
`component_mode("triposr")` switch:

  * ``RealTripoSR`` (written now, executed only in Phase 8): loads
    ``stabilityai/TripoSR`` via the ``tsr`` package on CUDA, runs the image
    through the model, extracts the mesh (marching cubes), and exports it with
    ``trimesh``. Import-lazy so the sandbox never needs torch/tsr; a missing
    package/weights raises a clear `TripoSRModelMissingError`.
  * ``MockTripoSR`` (the sandbox default): NO torch, NO weights. Builds a VALID
    mesh -- a UV-sphere "blob" sized to the source photo's aspect ratio and
    vertex-coloured by sampling the cutout -- and exports a real `.glb` + `.obj`
    + a poster PNG via `mesh_export.py` (pure numpy + Pillow), writing a sidecar
    JSON recording the inputs received. So the WHOLE pipeline (removal ->
    reconstruction -> export -> the three.js turntable -> download) runs end to
    end in the sandbox; only mesh QUALITY is a Phase-8 ledger row.

Both implementations honour the SAME `reconstruct()` contract, frozen here so
Phase 8 is a config flip plus debugging, not a rewrite. All Python is
OS-agnostic (`pathlib`, no shell-outs) so it behaves identically on the Linux
sandbox and the Windows production box.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional

from backend import config
from backend.config import ModelSpec

from . import mesh_export

log = logging.getLogger("offline_ai.image_studio.image_3d")

# A reconstruction progress callback: (fraction 0..1, phase label).
ProgressCb = Callable[[float, str], None]


class TripoSRError(RuntimeError):
    """Base class for everything this module raises."""


class TripoSRModelMissingError(TripoSRError):
    """The real TripoSR package/weights are not installed/available. Only the
    REAL path raises this (Phase 8); the sandbox mock never needs them."""


@dataclass
class MeshResult:
    """The output of one reconstruction: the exported mesh files + a poster and
    the counts the UI/tests read. Paths live under a per-job results dir in the
    session temp tree (wiped on leaving Image Studio)."""

    glb_path: Path
    obj_path: Path
    preview_path: Path
    vertex_count: int
    face_count: int
    backend: str  # "mock" | "real"
    source_size: tuple = (0, 0)
    meta: Dict[str, object] = field(default_factory=dict)

    def to_public(self) -> Dict[str, object]:
        return {
            "glb_filename": self.glb_path.name,
            "obj_filename": self.obj_path.name,
            "preview_filename": self.preview_path.name,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "backend": self.backend,
            "source_width": int(self.source_size[0]),
            "source_height": int(self.source_size[1]),
        }


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


# ---------------------------------------------------------------------------
# The reconstructor contract (mock + real share it)
# ---------------------------------------------------------------------------


class TripoSRReconstructor(ABC):
    """The frozen interface the Model Manager drives and `service.py` calls.

    `load`/`unload` are the Model-Manager loader/unloader hooks; `reconstruct`
    is the one operation. Thread-safety: `service.py` runs one reconstruction at
    a time inside a background job under the Model Manager's product lock, but
    `load()`/`unload()` may be called from the Release-VRAM path on another
    thread, so the loaded flag is guarded."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._do_load()
            self._loaded = True

    def unload(self) -> None:
        with self._lock:
            if not self._loaded:
                return
            self._do_unload()
            self._loaded = False

    @abstractmethod
    def _do_load(self) -> None: ...

    @abstractmethod
    def _do_unload(self) -> None: ...

    @abstractmethod
    def reconstruct(
        self,
        image_path: Path,
        out_dir: Path,
        *,
        foreground_ratio: float,
        mc_resolution: int,
        on_progress: Optional[ProgressCb] = None,
    ) -> MeshResult:
        """Reconstruct a mesh from `image_path` (the background-removed object
        photo) into `out_dir`, returning a `MeshResult`. Emits progress via
        `on_progress(fraction, phase)`."""


# ---------------------------------------------------------------------------
# Mock reconstructor (sandbox / EXECUTION_MODE="mock")
# ---------------------------------------------------------------------------


class MockTripoSR(TripoSRReconstructor):
    """Sandbox stand-in: no torch, no weights, no GPU. Builds a valid, coloured
    UV-sphere mesh sized to the source photo's aspect and exports real
    `.glb`/`.obj` + a poster PNG, plus a sidecar JSON of the inputs. The mesh is
    a placeholder, but every downstream step -- export, the three.js turntable,
    download, the VRAM bookkeeping -- runs FOR REAL."""

    def _do_load(self) -> None:
        log.info("[mock triposr] 'loaded' TripoSR (no real weights in mock mode; "
                 "est ~%.1fGB reserved on the meter)",
                 config.MODEL_TABLE[config.IMAGE_STUDIO_3D_KEY].vram_gb)

    def _do_unload(self) -> None:
        log.info("[mock triposr] 'unloaded' TripoSR")

    def reconstruct(
        self,
        image_path: Path,
        out_dir: Path,
        *,
        foreground_ratio: float,
        mc_resolution: int,
        on_progress: Optional[ProgressCb] = None,
    ) -> MeshResult:
        progress = on_progress or _noop_progress
        # The Model Manager acquire() already loaded us; be defensive so a
        # direct call still works.
        self.load()
        out_dir.mkdir(parents=True, exist_ok=True)

        progress(0.05, "Analyzing object silhouette…")
        source_size, avg_rgb, sampler = self._read_source(image_path)
        self._stage_pause()

        progress(0.35, "Reconstructing 3D volume…")
        mesh = self._build_mesh(source_size, avg_rgb, sampler)
        self._stage_pause()

        progress(0.70, "Meshing surface (marching cubes)…")
        glb_path = mesh_export.write_glb(mesh, out_dir / "model.glb")
        obj_path = mesh_export.write_obj(mesh, out_dir / "model.obj")
        self._stage_pause()

        progress(0.88, "Rendering turntable preview…")
        preview_bytes = mesh_export.render_preview_png(
            mesh,
            size=config.IMAGE_STUDIO_3D_PREVIEW_SIZE,
            elev_deg=config.IMAGE_STUDIO_3D_PREVIEW_ELEV_DEG,
            azim_deg=config.IMAGE_STUDIO_3D_PREVIEW_AZIM_DEG,
        )
        preview_path = out_dir / "preview.png"
        preview_path.write_bytes(preview_bytes)

        # Sidecar recording what the mock received (the §2 "sidecar recording
        # the inputs received"), so a Phase-8 diff / a test can inspect it.
        sidecar = {
            "backend": "mock",
            "source_image": image_path.name,
            "source_size": list(source_size),
            "foreground_ratio": foreground_ratio,
            "mc_resolution": mc_resolution,
            "vertex_count": mesh.vertex_count,
            "face_count": mesh.face_count,
            "note": "mock TripoSR -- placeholder UV-sphere blob; mesh quality is a "
                    "Phase-8 ledger row (see docs/DEFERRED_VERIFICATION.md)",
        }
        (out_dir / "model.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

        progress(1.0, "Done")
        log.info("[mock triposr] reconstructed %d-vertex / %d-face mesh from '%s' "
                 "(%dx%d) -> %s + %s", mesh.vertex_count, mesh.face_count,
                 image_path.name, source_size[0], source_size[1],
                 glb_path.name, obj_path.name)
        return MeshResult(
            glb_path=glb_path, obj_path=obj_path, preview_path=preview_path,
            vertex_count=mesh.vertex_count, face_count=mesh.face_count,
            backend="mock", source_size=source_size,
            meta={"foreground_ratio": foreground_ratio, "mc_resolution": mc_resolution},
        )

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _stage_pause() -> None:
        """A small artificial pause so a MOCK sandbox reconstruction visibly
        advances its progress bar (no-op in the pytest default; the demo dials
        it up). Read dynamically so a caller can override it."""
        delay = getattr(config, "IMAGE_STUDIO_3D_MOCK_STAGE_DELAY_S", 0.0)
        if delay > 0:
            time.sleep(delay)

    @staticmethod
    def _read_source(image_path: Path):
        """Return (size, average_rgb, sampler). `sampler(u, v)` reads a colour
        from the image at normalized coords so the mock mesh carries the object's
        palette (front-projected). A cutout with alpha is composited over grey so
        transparent pixels don't bleed to black."""
        from PIL import Image

        with Image.open(image_path) as opened:
            img = opened.convert("RGBA")
            width, height = img.size
            # Composite alpha over a neutral grey so the sampled colours are the
            # object's, not the transparent background.
            bg = Image.new("RGBA", img.size, (200, 200, 200, 255))
            flat = Image.alpha_composite(bg, img).convert("RGB")

        pixels = flat.load()
        # Average colour from a coarse grid (cheap, deterministic).
        step_x = max(1, width // 24)
        step_y = max(1, height // 24)
        total = [0, 0, 0]
        count = 0
        for y in range(0, height, step_y):
            for x in range(0, width, step_x):
                r, g, b = pixels[x, y]
                total[0] += r
                total[1] += g
                total[2] += b
                count += 1
        avg = tuple(c // max(1, count) for c in total)

        def sampler(u: float, v: float):
            px = min(width - 1, max(0, int(u * (width - 1))))
            py = min(height - 1, max(0, int(v * (height - 1))))
            return pixels[px, py]

        return (width, height), avg, sampler

    def _build_mesh(self, source_size, avg_rgb, sampler) -> mesh_export.Mesh:
        """A UV-sphere ellipsoid whose height:width echoes the photo's aspect,
        vertex-coloured by front-projecting each vertex onto the source image
        (falling back to the average colour for back faces)."""
        import numpy as np

        width, height = source_size
        aspect = (height / width) if width else 1.0
        aspect = max(0.6, min(1.7, aspect))  # keep the blob sensible
        mesh = mesh_export.uv_sphere(
            rings=config.IMAGE_STUDIO_3D_MOCK_SPHERE_RINGS,
            segments=config.IMAGE_STUDIO_3D_MOCK_SPHERE_SEGMENTS,
            radius=(1.0, aspect, 1.0),
        )
        verts = mesh.vertices
        colors = np.empty((len(verts), 3), dtype=np.uint8)
        avg = np.array(avg_rgb, dtype=np.uint8)
        for i, (x, y, z) in enumerate(verts):
            if z > 0:  # front-facing toward the camera -> sample the image
                u = 0.5 + 0.5 * float(x)
                v = 0.5 - 0.5 * (float(y) / aspect)
                colors[i] = np.array(sampler(u, v)[:3], dtype=np.uint8)
            else:
                colors[i] = avg
        mesh.colors = colors
        return mesh


# ---------------------------------------------------------------------------
# Real reconstructor (written now, executed in Phase 8)
# ---------------------------------------------------------------------------


class RealTripoSR(TripoSRReconstructor):
    """The real stabilityai/TripoSR path. Import-lazy so the sandbox never needs
    torch/tsr; blind-authored from TripoSR's reference `run.py` and reconciled in
    Phase 8 (docs/DEFERRED_VERIFICATION.md). A missing package/weights raises a
    clear `TripoSRModelMissingError`."""

    def __init__(self) -> None:
        super().__init__()
        self._model = None
        self._device = config.IMAGE_STUDIO_3D_RENDER_DEVICE

    def _do_load(self) -> None:  # pragma: no cover - real path, Phase 8
        try:
            import torch  # noqa: F401
            from tsr.system import TSR
        except Exception as exc:  # noqa: BLE001
            raise TripoSRModelMissingError(
                "TripoSR is not installed. Install `tsr` + a CUDA torch build and "
                "fetch the weights (scripts/download_all.py) before flipping "
                "COMPONENT_MODE['triposr'] to 'real'. Underlying error: "
                f"{exc}"
            ) from exc
        try:
            model = TSR.from_pretrained(
                config.IMAGE_STUDIO_3D_MODEL_ID,
                config_name="config.yaml",
                weight_name="model.ckpt",
            )
            model.renderer.set_chunk_size(config.IMAGE_STUDIO_3D_CHUNK_SIZE)
            model.to(self._device)
        except Exception as exc:  # noqa: BLE001
            raise TripoSRModelMissingError(
                f"could not load TripoSR weights '{config.IMAGE_STUDIO_3D_MODEL_ID}' "
                f"onto {self._device}: {exc}"
            ) from exc
        self._model = model
        log.info("TripoSR loaded onto %s (chunk_size=%d)",
                 self._device, config.IMAGE_STUDIO_3D_CHUNK_SIZE)

    def _do_unload(self) -> None:  # pragma: no cover - real path, Phase 8
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            log.debug("torch cache clear on TripoSR unload skipped", exc_info=True)
        log.info("TripoSR unloaded")

    def reconstruct(  # pragma: no cover - real path, Phase 8
        self,
        image_path: Path,
        out_dir: Path,
        *,
        foreground_ratio: float,
        mc_resolution: int,
        on_progress: Optional[ProgressCb] = None,
    ) -> MeshResult:
        progress = on_progress or _noop_progress
        self.load()
        out_dir.mkdir(parents=True, exist_ok=True)
        import numpy as np
        import torch
        from PIL import Image

        progress(0.10, "Preparing image…")
        with Image.open(image_path) as opened:
            image = opened.convert("RGBA")
            source_size = image.size
        # TripoSR expects the object centred on a neutral field; its own helper
        # (tsr.utils.resize_foreground) recentres to `foreground_ratio`.
        from tsr.utils import resize_foreground

        image = resize_foreground(image, foreground_ratio)
        arr = np.array(image).astype(np.float32) / 255.0
        arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        image = Image.fromarray((arr * 255.0).astype(np.uint8))

        progress(0.35, "Running TripoSR…")
        with torch.no_grad():
            scene_codes = self._model([image], device=self._device)

        progress(0.70, "Extracting mesh (marching cubes)…")
        meshes = self._model.extract_mesh(scene_codes, resolution=mc_resolution)
        tri = meshes[0]  # a trimesh.Trimesh

        progress(0.90, "Exporting mesh…")
        glb_path = out_dir / "model.glb"
        obj_path = out_dir / "model.obj"
        tri.export(str(glb_path))
        tri.export(str(obj_path))

        # Poster: reuse the pure-Python renderer on the trimesh vertices/faces so
        # the viewer has a poster even before three.js parses the GLB.
        colors = None
        if getattr(tri.visual, "vertex_colors", None) is not None:
            colors = np.asarray(tri.visual.vertex_colors)[:, :3]
        mm = mesh_export.Mesh(vertices=np.asarray(tri.vertices),
                              faces=np.asarray(tri.faces), colors=colors)
        preview_path = out_dir / "preview.png"
        preview_path.write_bytes(mesh_export.render_preview_png(
            mm, size=config.IMAGE_STUDIO_3D_PREVIEW_SIZE,
            elev_deg=config.IMAGE_STUDIO_3D_PREVIEW_ELEV_DEG,
            azim_deg=config.IMAGE_STUDIO_3D_PREVIEW_AZIM_DEG))

        progress(1.0, "Done")
        return MeshResult(
            glb_path=glb_path, obj_path=obj_path, preview_path=preview_path,
            vertex_count=int(len(tri.vertices)), face_count=int(len(tri.faces)),
            backend="real", source_size=source_size,
            meta={"foreground_ratio": foreground_ratio, "mc_resolution": mc_resolution},
        )


# ---------------------------------------------------------------------------
# Singleton + Model-Manager registration
# ---------------------------------------------------------------------------

_reconstructor: Optional[TripoSRReconstructor] = None
_guard = threading.Lock()


def build_reconstructor() -> TripoSRReconstructor:
    """Construct the mock or real reconstructor per `component_mode('triposr')`.
    (Public so a Phase-8 check / a test can build one directly.)"""
    if config.component_mode("triposr") == "real":
        return RealTripoSR()
    return MockTripoSR()


def get_reconstructor() -> TripoSRReconstructor:
    """The app-wide TripoSR reconstructor (created lazily, thread-safe)."""
    global _reconstructor
    with _guard:
        if _reconstructor is None:
            _reconstructor = build_reconstructor()
        return _reconstructor


def reset_reconstructor() -> None:
    """Drop the singleton (tests use this to flip modes cleanly)."""
    global _reconstructor
    with _guard:
        if _reconstructor is not None:
            try:
                _reconstructor.unload()
            except Exception:  # noqa: BLE001
                log.debug("reset_reconstructor: unload failed (ignored)", exc_info=True)
        _reconstructor = None


def register_with_manager(manager) -> None:
    """Register the TripoSR (`image_to_3d`) in-process loader/unloader pair so the
    Model Manager owns its lifecycle (mirrors `ingest.register_whisper_with_manager`).
    Idempotent -- `register_inprocess` just (re)sets the callable pair, which
    drives the shared reconstructor singleton (mock or real)."""
    manager.register_inprocess(
        config.IMAGE_STUDIO_3D_KEY,
        loader=lambda spec: get_reconstructor().load(),
        unloader=lambda spec: get_reconstructor().unload(),
    )
