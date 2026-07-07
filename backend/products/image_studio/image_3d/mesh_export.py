"""mesh_export.py -- pure-Python 3D mesh serialization + a software preview render.

The dependency-free half of Image-to-3D (Task 4.1): everything that turns a
triangle mesh into the files the mode ships (`.glb` + `.obj`) and into a still
poster image, with NO 3D engine, NO OpenGL, and NO torch -- just numpy + Pillow.
This is what lets the WHOLE Image-to-3D pipeline run for real in the sandbox
(`dev_phases/01_SANDBOX_WORKFLOW.md` §2): the mock TripoSR reconstructor
(`triposr.py`) builds a `Mesh` and hands it here to write a VALID binary glTF and
a valid Wavefront OBJ, and to render the poster the results grid shows.

Why these formats (`01_PROJECT_DESIGN.md` §4.2 "single image -> mesh"):

  * **`.glb`** (binary glTF 2.0) is the primary download AND what the in-browser
    three.js turntable viewer loads -- one self-contained binary file (JSON +
    geometry in one blob), the format `GLTFLoader` reads natively.
  * **`.obj`** (Wavefront) is the ubiquitous interchange alternative every DCC
    tool (Blender, etc.) imports -- the "and `.obj` alternative" the task asks
    for.

Everything here is OS-agnostic (`pathlib`, `struct`, little-endian per the glTF
spec) so it behaves identically on the Linux sandbox and the Windows production
box. The real TripoSR path (`triposr.py`) exports via `trimesh` directly; these
writers back the mock AND double as a dependency-free fallback, and `parse_glb`
lets the tests validate the emitted GLB structurally without a glTF library.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# glTF 2.0 constants (only the handful this writer needs).
_GLB_MAGIC = 0x46546C67  # b"glTF"
_GLB_VERSION = 2
_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_CHUNK_BIN = 0x004E4942  # b"BIN\0"

_COMPONENT_FLOAT = 5126  # GL_FLOAT
_COMPONENT_UINT = 5125  # GL_UNSIGNED_INT
_TARGET_ARRAY_BUFFER = 34962  # vertex attributes
_TARGET_ELEMENT_ARRAY_BUFFER = 34963  # indices
_MODE_TRIANGLES = 4


@dataclass
class Mesh:
    """A triangle mesh: `vertices` (N,3) float, `faces` (M,3) int (triangles),
    and OPTIONAL per-vertex `colors` (N,3) in 0..255. All the pipeline ever
    produces is a watertight-ish triangle soup, so this is deliberately minimal
    (no normals -- glTF/three.js derive flat normals when they are absent, and
    the OBJ writer emits positions + faces only)."""

    vertices: np.ndarray
    faces: np.ndarray
    colors: Optional[np.ndarray] = None
    meta: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float32).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.uint32).reshape(-1, 3)
        if self.colors is not None:
            self.colors = np.asarray(self.colors, dtype=np.uint8).reshape(-1, 3)
            if len(self.colors) != len(self.vertices):
                raise ValueError(
                    f"colors ({len(self.colors)}) must match vertices "
                    f"({len(self.vertices)})"
                )

    @property
    def vertex_count(self) -> int:
        return int(len(self.vertices))

    @property
    def face_count(self) -> int:
        return int(len(self.faces))

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """(min_xyz, max_xyz) as float arrays -- glTF accessors require the
        POSITION min/max, and the preview renderer uses them to frame the mesh."""
        if self.vertex_count == 0:
            zero = np.zeros(3, dtype=np.float32)
            return zero, zero
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


# ---------------------------------------------------------------------------
# OBJ (Wavefront) -- the interchange alternative
# ---------------------------------------------------------------------------


def write_obj(mesh: Mesh, path: Union[str, Path]) -> Path:
    """Write `mesh` as a Wavefront `.obj` (positions + triangle faces; OBJ face
    indices are 1-based). Per-vertex colours are emitted as the widely-supported
    `v x y z r g b` extension (0..1 floats) so a viewer that understands it shows
    the colour and one that does not still reads the geometry."""
    path = Path(path)
    lines: List[str] = [
        "# OFFLINE AI -- Image-to-3D (TripoSR) export",
        f"# {mesh.vertex_count} vertices, {mesh.face_count} triangles",
        "o offline_ai_mesh",
    ]
    colors = mesh.colors
    for i, (x, y, z) in enumerate(mesh.vertices):
        if colors is not None:
            r, g, b = (colors[i] / 255.0)
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f} {r:.4f} {g:.4f} {b:.4f}")
        else:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for a, b, c in mesh.faces:
        # OBJ is 1-indexed.
        lines.append(f"f {a + 1} {b + 1} {c + 1}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# GLB (binary glTF 2.0) -- the primary mesh + what three.js loads
# ---------------------------------------------------------------------------


def _pad4(buf: bytearray, pad_byte: int = 0x00) -> None:
    """Pad a bytearray to a 4-byte boundary in place (glTF requires 4-byte
    alignment for chunks and buffer views)."""
    while len(buf) % 4 != 0:
        buf.append(pad_byte)


def build_glb(mesh: Mesh) -> bytes:
    """Serialize `mesh` to an in-memory binary glTF 2.0 (GLB) blob: one buffer
    (indices + positions [+ colours]), one mesh/node/scene. Returns the raw
    bytes. Indices are UINT32, positions are FLOAT vec3, colours (if present) are
    normalized UNSIGNED_BYTE vec3 mapped to COLOR_0."""
    if mesh.face_count == 0:
        raise ValueError("cannot export an empty mesh (no faces)")

    bin_blob = bytearray()
    buffer_views: List[dict] = []
    accessors: List[dict] = []

    # -- indices --
    indices = mesh.faces.reshape(-1).astype("<u4")
    idx_offset = len(bin_blob)
    bin_blob += indices.tobytes()
    _pad4(bin_blob)
    buffer_views.append({
        "buffer": 0, "byteOffset": idx_offset,
        "byteLength": int(indices.nbytes), "target": _TARGET_ELEMENT_ARRAY_BUFFER,
    })
    accessors.append({
        "bufferView": 0, "componentType": _COMPONENT_UINT,
        "count": int(indices.size), "type": "SCALAR",
        "min": [int(indices.min())], "max": [int(indices.max())],
    })

    # -- positions --
    positions = mesh.vertices.astype("<f4")
    pos_offset = len(bin_blob)
    bin_blob += positions.tobytes()
    _pad4(bin_blob)
    lo, hi = mesh.bounds()
    buffer_views.append({
        "buffer": 0, "byteOffset": pos_offset,
        "byteLength": int(positions.nbytes), "target": _TARGET_ARRAY_BUFFER,
    })
    accessors.append({
        "bufferView": 1, "componentType": _COMPONENT_FLOAT,
        "count": mesh.vertex_count, "type": "VEC3",
        "min": [float(v) for v in lo], "max": [float(v) for v in hi],
    })

    attributes = {"POSITION": 1}

    # -- colours (optional) --
    if mesh.colors is not None:
        # COLOR_0 as normalized ubyte VEC4 (RGBA, alpha=255). The glTF spec
        # REQUIRES each vertex-attribute element to be 4-byte aligned -- a VEC3
        # ubyte (3-byte stride) violates that and strict validators reject it, so
        # colours are widened to RGBA (4 bytes/vertex, naturally aligned).
        rgb = mesh.colors.astype("<u1")
        rgba = np.empty((len(rgb), 4), dtype="<u1")
        rgba[:, :3] = rgb
        rgba[:, 3] = 255
        col_offset = len(bin_blob)
        bin_blob += rgba.tobytes()
        _pad4(bin_blob)
        buffer_views.append({
            "buffer": 0, "byteOffset": col_offset,
            "byteLength": int(rgba.nbytes), "target": _TARGET_ARRAY_BUFFER,
        })
        accessors.append({
            "bufferView": 2, "componentType": 5121,  # GL_UNSIGNED_BYTE
            "normalized": True, "count": mesh.vertex_count, "type": "VEC4",
        })
        attributes["COLOR_0"] = 2

    gltf = {
        "asset": {"version": "2.0", "generator": "OFFLINE AI Image-to-3D (TripoSR)"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "offline_ai_mesh"}],
        "meshes": [{
            "name": "offline_ai_mesh",
            "primitives": [{
                "attributes": attributes, "indices": 0, "mode": _MODE_TRIANGLES,
            }],
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_blob = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    _pad4(json_blob, pad_byte=0x20)  # JSON chunk padded with spaces
    _pad4(bin_blob, pad_byte=0x00)

    total = 12 + 8 + len(json_blob) + 8 + len(bin_blob)
    out = bytearray()
    out += struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, total)
    out += struct.pack("<II", len(json_blob), _CHUNK_JSON)
    out += json_blob
    out += struct.pack("<II", len(bin_blob), _CHUNK_BIN)
    out += bin_blob
    return bytes(out)


def write_glb(mesh: Mesh, path: Union[str, Path]) -> Path:
    """Write `mesh` as a `.glb` (binary glTF 2.0) file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_glb(mesh))
    return path


def parse_glb(data: Union[bytes, str, Path]) -> Dict[str, object]:
    """Minimal GLB reader -- returns `{"json": <gltf dict>, "bin_length": int}`.

    Validates the 12-byte header and the JSON/BIN chunk framing so the tests can
    assert the emitted file is a well-formed GLB (magic, version, chunk lengths,
    a mesh primitive) WITHOUT depending on a glTF library. Raises `ValueError`
    on any structural problem."""
    if isinstance(data, (str, Path)):
        data = Path(data).read_bytes()
    if len(data) < 12:
        raise ValueError("not a GLB: shorter than the 12-byte header")
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC:
        raise ValueError("not a GLB: bad magic (expected b'glTF')")
    if version != _GLB_VERSION:
        raise ValueError(f"unsupported GLB version {version} (expected 2)")
    if total != len(data):
        raise ValueError(f"GLB length header {total} != actual {len(data)}")

    offset = 12
    json_obj: Optional[dict] = None
    bin_length = 0
    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset:offset + chunk_len]
        if len(chunk) != chunk_len:
            raise ValueError("GLB chunk truncated")
        if chunk_type == _CHUNK_JSON:
            json_obj = json.loads(chunk.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_length = chunk_len
        offset += chunk_len
    if json_obj is None:
        raise ValueError("GLB has no JSON chunk")
    return {"json": json_obj, "bin_length": bin_length}


# ---------------------------------------------------------------------------
# Software preview render (poster / thumbnail) -- numpy + Pillow, no OpenGL
# ---------------------------------------------------------------------------


def _rotation_matrix(elev_deg: float, azim_deg: float) -> np.ndarray:
    """A view rotation: yaw by `azim` about +Y then pitch by `elev` about +X."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    ry = np.array([
        [math.cos(az), 0.0, math.sin(az)],
        [0.0, 1.0, 0.0],
        [-math.sin(az), 0.0, math.cos(az)],
    ], dtype=np.float64)
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(el), -math.sin(el)],
        [0.0, math.sin(el), math.cos(el)],
    ], dtype=np.float64)
    return rx @ ry


def render_preview_png(
    mesh: Mesh,
    *,
    size: int = 512,
    elev_deg: float = 20.0,
    azim_deg: float = 30.0,
    background: Tuple[int, int, int] = (24, 26, 32),
) -> bytes:
    """Render `mesh` to a PNG poster with a tiny software rasterizer.

    Orthographic projection + painter's algorithm (faces sorted back-to-front) +
    flat lambertian shading from a fixed key light -- pure numpy + Pillow, NO
    OpenGL, so it runs on the headless sandbox and on Windows alike. This is the
    still POSTER (thumbnail + the <canvas> placeholder while three.js parses the
    GLB), NOT the interactive turntable (that is the client-side three.js
    viewer). Deterministic for a given mesh + angles."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (size, size), background)
    if mesh.face_count == 0:
        return _png_bytes(img)
    draw = ImageDraw.Draw(img)

    rot = _rotation_matrix(elev_deg, azim_deg)
    verts = mesh.vertices.astype(np.float64)
    centre = (verts.min(axis=0) + verts.max(axis=0)) / 2.0
    rotated = (verts - centre) @ rot.T  # (N,3): x right, y up, z toward viewer

    extent = float(np.abs(rotated[:, :2]).max()) or 1.0
    margin = 0.12 * size
    scale = (size - 2 * margin) / (2 * extent)
    cx = cy = size / 2.0
    screen_x = cx + rotated[:, 0] * scale
    screen_y = cy - rotated[:, 1] * scale  # image y grows downward

    faces = mesh.faces
    # Per-face mean depth (larger z = nearer the viewer) -> draw far faces first.
    face_z = rotated[faces, 2].mean(axis=1)
    order = np.argsort(face_z)  # ascending: farthest (smallest z) first

    # Flat shading: lambertian on the face normal against a fixed key light,
    # with a floor so back faces are dim-not-black.
    light = np.array([0.4, 0.6, 0.7], dtype=np.float64)
    light /= np.linalg.norm(light)
    base_color = np.array([180, 190, 205], dtype=np.float64)

    has_colors = mesh.colors is not None
    for fi in order:
        a, b, c = faces[fi]
        p3 = rotated[[a, b, c]]
        normal = np.cross(p3[1] - p3[0], p3[2] - p3[0])
        norm_len = np.linalg.norm(normal)
        if norm_len < 1e-9:
            continue
        normal /= norm_len
        shade = 0.25 + 0.75 * max(0.0, float(np.dot(normal, light)))
        if has_colors:
            col = mesh.colors[[a, b, c]].astype(np.float64).mean(axis=0)
        else:
            col = base_color
        rgb = tuple(int(max(0, min(255, v * shade))) for v in col)
        poly = [
            (float(screen_x[a]), float(screen_y[a])),
            (float(screen_x[b]), float(screen_y[b])),
            (float(screen_x[c]), float(screen_y[c])),
        ]
        draw.polygon(poly, fill=rgb)
    return _png_bytes(img)


def _png_bytes(img) -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# UV sphere generator (the mock reconstructor's "blob")
# ---------------------------------------------------------------------------


def uv_sphere(
    *,
    rings: int = 24,
    segments: int = 32,
    radius: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Mesh:
    """A UV (lat/long) sphere as a triangle `Mesh`, optionally scaled per-axis
    (an ellipsoid) so the mock mesh can echo the source photo's aspect ratio.
    Returns positions + faces; the caller adds vertex colours."""
    rings = max(3, int(rings))
    segments = max(3, int(segments))
    rx, ry, rz = radius

    verts: List[Tuple[float, float, float]] = []
    for i in range(rings + 1):
        v = i / rings
        theta = v * math.pi  # 0..pi (pole to pole)
        sin_t, cos_t = math.sin(theta), math.cos(theta)
        for j in range(segments + 1):
            u = j / segments
            phi = u * 2.0 * math.pi
            x = sin_t * math.cos(phi)
            y = cos_t
            z = sin_t * math.sin(phi)
            verts.append((x * rx, y * ry, z * rz))

    faces: List[Tuple[int, int, int]] = []
    row = segments + 1
    for i in range(rings):
        for j in range(segments):
            a = i * row + j
            b = a + row
            faces.append((a, b, a + 1))
            faces.append((a + 1, b, b + 1))

    return Mesh(vertices=np.array(verts, dtype=np.float32),
                faces=np.array(faces, dtype=np.uint32))
