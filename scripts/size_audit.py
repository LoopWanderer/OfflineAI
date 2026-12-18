"""Task 9.2 -- what the install takes on disk, and what could go.

    python scripts/size_audit.py
    python scripts/size_audit.py --root ~/OfflineAI --out size_report.md --json size_report.json

A report only: nothing is deleted or changed. It reads file sizes, and for big
model files of the same size the first and last MiB of each, to tell copies
apart. It never opens the Hugging Face token files; it only says they are there.

It walks the install under `--root` (default: this repository): `env/`, the
engines (ComfyUI, FluxGym, llama.cpp), `hf_home/`, `models_gguf/`, the app's
LoRA store and fonts, the runtime folders and the repository itself, and
reports:

  - the size of each part, and the totals against the design's targets
    (`01_PROJECT_DESIGN.md` "Reducing total size": lean core 40-55 GB, full
    suite 150-200 GB);
  - every model file, the downloader entry it comes from, and the
    `config.MODEL_TABLE` job it serves;
  - what is flagged: model files no downloader lists, files nothing in the app
    names, the same weights twice, cache blobs no model points to, the Python
    environments' caches and test folders, runtime leftovers, and caches outside
    the install;
  - one list of what could go, with sizes, for the owner to decide.

GB here is 1,000,000,000 bytes (`du --apparent-size` counts the same bytes).
Exit code: 0 the report was written, 2 `--root` is not an install of the app.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GB = 1_000_000_000
MIB = 1 << 20
LEAN_TARGET = (40, 55)
FULL_TARGET = (150, 200)

COMFY = "engines/comfyui/ComfyUI"
COMFY_MODELS = f"{COMFY}/models"
LORA_STORE = "backend/products/image_studio/loras"
HUB = "hf_home/hub"

# The parts of an install, most specific first: a file belongs to the first
# whose folder holds it. "" is the rest of the repository.
COMPONENTS: Tuple[Tuple[str, str], ...] = (
    ("ComfyUI: model files", COMFY_MODELS),
    ("ComfyUI: node packs", f"{COMFY}/custom_nodes"),
    ("ComfyUI: its Python (venv)", "engines/comfyui/venv"),
    ("ComfyUI: code, log, inputs and outputs", "engines/comfyui"),
    ("FluxGym: model files", "engines/fluxgym/models"),
    ("FluxGym: its Python (env)", "engines/fluxgym/env"),
    ("FluxGym: code", "engines/fluxgym"),
    ("llama.cpp", "engines/llama_cpp"),
    ("Other engines", "engines"),
    ("The app's Python (env)", "env"),
    ("Hugging Face cache (hf_home)", "hf_home"),
    ("VLM files (models_gguf)", "models_gguf"),
    ("Offline installers (wheelhouse)", "wheelhouse"),
    ("The app's LoRA store", LORA_STORE),
    ("Custom Subject training runs", "training_runs"),
    ("Acceptance runs", "acceptance_runs"),
    ("App data (data)", "data"),
    ("Session files (session_tmp)", "session_tmp"),
    ("Product hand-overs (exports)", "exports"),
    ("Git history (.git)", ".git"),
    ("The repository: code, pages, docs, fonts", ""),
)
# Where model weights live.
MODEL_PLACES = (COMFY_MODELS, f"{COMFY}/custom_nodes", "engines/fluxgym/models", HUB, "models_gguf", LORA_STORE)
WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".pth", ".pt", ".bin", ".ckpt", ".onnx", ".onnx_data", ".pkl",
                   ".npz", ".h5", ".msgpack", ".tflite")
# Runtime folders whose contents the app or ComfyUI makes while working.
RUNTIME = ("training_runs", "acceptance_runs", "data", "session_tmp", "exports", f"{COMFY}/output",
           f"{COMFY}/input", f"{COMFY}/temp", f"{COMFY}/user")
# Python environments, and where their packages are.
ENVS = (("the app", "env"), ("ComfyUI", "engines/comfyui/venv"), ("FluxGym", "engines/fluxgym/env"))
# Caches outside the install, in the home folder of whoever runs the app.
HOME_CACHES = (".cache/huggingface", ".cache/torch", ".cache/pip", ".cache/uv", ".u2net", ".insightface")
# Folders only a build uses: the app never runs from them.
BUILD_ONLY: Dict[str, str] = {
    "engines/llama_cpp/src": "llama.cpp's source, its git history and its build tree; only "
                             "scripts/build_llama_cpp_linux.sh uses it",
}
# Files that hold a login: named, never opened.
SECRETS = ("hf_home/token", "hf_home/stored_tokens")

# The job of a ComfyUI file that MODEL_TABLE doesn't list and no recipe with a
# MODEL_TABLE base names, by its downloader group (download_comfy_models.py).
GROUP_JOBS: Dict[str, Tuple[str, ...]] = {
    "core": ("image_primary", "image_control"),
    "fill": ("image_inpaint", "image_place"),
    "tryon": ("image_inpaint",),
    "styles": ("image_control",),
    "control": ("image_control",),
    "reference": ("image_place",),
    "tools": ("image_facerestore",),
    "faces": ("image_faceswap", "video_faceswap"),
    "preproc": ("image_structure", "image_control"),
}
# ComfyUI files a node pack loads from its own folder, by no name the app gives
# (download_comfy_models.py fetches them because the pack's first-use download
# fails offline).
OWN_PATH: Dict[str, str] = {
    f"{COMFY_MODELS}/facedetection": "ReActorRestoreFace (by its own path)",
    f"{COMFY_MODELS}/nsfw_detector": "ReActor's image check (by its own path)",
    f"{COMFY_MODELS}/insightface/models": "ReActor (by its own path)",
}
# download_all.py entries whose key or repository isn't a MODEL_TABLE key or model.
HUB_JOBS: Dict[str, Tuple[str, ...]] = {
    "fluxgym_t5": ("lora_train",),
    "fluxgym_clip_tokenizer": ("lora_train",),
    "fluxgym_t5_tokenizer": ("lora_train",),
    "colqwen_base": ("colqwen",),
    "invitation_fonts": (),
}
# The lean core: chat, documents and pictures. The app's Python, llama.cpp and
# the VLM, bge-m3 and faster-whisper, ComfyUI with its Python and node packs,
# and the ComfyUI `core` group (FLUX.1-dev fp8 and Q5_K_S, the Q4_K_M fallback,
# the text encoders and the VAE): the compact formats the design names.
LEAN_COMPONENTS = ("The app's Python (env)", "llama.cpp", "VLM files (models_gguf)", "ComfyUI: its Python (venv)",
                   "ComfyUI: node packs", "ComfyUI: code, log, inputs and outputs",
                   "The repository: code, pages, docs, fonts")
LEAN_HUB = ("embeddings", "stt")
LEAN_COMFY_GROUPS = ("core",)


def _say(text: str) -> None:
    print(f"[size] {text}", flush=True)


def gb(n: float) -> str:
    return f"{n / GB:,.2f}"


# ===========================================================================
# Walking the install
# ===========================================================================


@dataclass
class File:
    path: str          # where the app sees it, relative to the root
    size: int
    ident: Tuple[int, int]
    component: str
    real: str = ""     # where its bytes are, when that differs (a cache blob, a link)


def component_of(rel: str) -> str:
    for name, folder in COMPONENTS:
        if not folder or rel == folder or rel.startswith(folder + "/"):
            return name
    return COMPONENTS[-1][0]


def under(rel: str, folders: Iterable[str]) -> bool:
    return any(rel == f or rel.startswith(f + "/") for f in folders)


def walk(root: Path) -> Tuple[List[File], List[Tuple[str, int]]]:
    """Every file once (hard links and links counted once), and the cache blobs no model points to.

    A link to a file inside the root counts where its bytes are, except in the
    Hugging Face cache, where a model's snapshot links count under that model.
    A link that leaves the root (a model store on another disk) counts where it is.
    """
    real: Dict[Tuple[int, int], File] = {}
    links: List[Tuple[str, Path]] = []
    stack = [root]
    while stack:
        top = stack.pop()
        try:
            entries = list(os.scandir(top))
        except OSError:
            continue
        for entry in entries:
            rel = Path(entry.path).relative_to(root).as_posix()
            if entry.is_symlink():
                links.append((rel, Path(entry.path)))
            elif entry.is_dir(follow_symlinks=False):
                stack.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                st = entry.stat(follow_symlinks=False)
                ident = (st.st_dev, st.st_ino)
                if ident not in real:
                    real[ident] = File(rel, st.st_size, ident, component_of(rel))
    files = dict(real)
    claimed: Set[Tuple[int, int]] = set()
    for rel, path in sorted(links):
        try:
            target = path.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        inside = target == root or root in target.parents
        if target.is_dir():
            if not inside:  # a folder kept on another disk
                for sub in target.rglob("*"):
                    if sub.is_file() and not sub.is_symlink():
                        st = sub.stat()
                        ident = (st.st_dev, st.st_ino)
                        if ident not in files:
                            sub_rel = f"{rel}/{sub.relative_to(target).as_posix()}"
                            files[ident] = File(sub_rel, st.st_size, ident, component_of(sub_rel), str(sub))
            continue
        st = target.stat()
        ident = (st.st_dev, st.st_ino)
        if rel.startswith(HUB + "/models--") and "/snapshots/" in rel and ident not in claimed:
            # the cache's blob, counted under the model that uses it
            blob = files.get(ident)
            files[ident] = File(rel, st.st_size, ident, component_of(rel), blob.path if blob else str(target))
            claimed.add(ident)
        elif not inside and ident not in files:
            files[ident] = File(rel, st.st_size, ident, component_of(rel), str(target))
    orphans = [(f.path, f.size) for ident, f in files.items()
               if f.path.startswith(HUB + "/") and "/blobs/" in f.path and f.size >= MIB and ident not in claimed]
    return sorted(files.values(), key=lambda f: f.path), sorted(orphans)


def folder_size(path: Path) -> int:
    total = 0
    seen: Set[Tuple[int, int]] = set()
    for dirpath, _dirs, names in os.walk(path):
        for name in names:
            try:
                st = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += st.st_size
    return total


# ===========================================================================
# What the downloaders and the app say
# ===========================================================================


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_size_{name}", REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def load_config():
    with contextlib.redirect_stdout(io.StringIO()):
        from backend import config
    return config


@dataclass
class Entry:
    source: str                   # "comfy" | "hub"
    key: str
    group: str
    where: str                    # its path (a file) or folder (a snapshot, an unzipped pack) under the root
    folder: bool
    approx_bytes: int
    licence: str
    jobs: Tuple[str, ...] = ()
    pack: bool = False
    named_by: List[str] = field(default_factory=list)  # what in the app names it
    patterns: Tuple[Tuple[str, ...], Tuple[str, ...]] = ((), ())  # a snapshot's allow / ignore patterns
    repo: str = ""


def _rel(path: Path) -> str:
    """A downloader's path (made from this repository) as a path under any root."""
    return os.path.normpath(str(path.relative_to(REPO_ROOT) if path.is_absolute() else path)).replace(os.sep, "/")


def comfy_entries(config) -> List[Entry]:
    module = load_script("download_comfy_models")
    out = []
    for m in module.MANIFEST:
        if m.app_loras:
            where, folder = f"{LORA_STORE}/{m.name}", False
        elif m.unzip:
            where, folder = os.path.normpath(f"{COMFY_MODELS}/{m.unzip_root or m.folder}"), True
        else:
            where, folder = os.path.normpath(f"{COMFY_MODELS}/{m.folder}/{m.name}"), False
        out.append(Entry("comfy", m.key, m.group, where.replace(os.sep, "/"), folder, int(m.approx_gb * GB),
                         m.license))
    return out


def hub_entries(config) -> List[Entry]:
    module = load_script("download_all")
    with contextlib.redirect_stdout(io.StringIO()):
        rows = list(module.build_manifest()) + list(module.build_packs_manifest())
    out = []
    for e in rows:
        if e.scaffold:  # listed for its licence; the files come from download_comfy_models.py
            continue
        if e.kind == "gguf_files":
            for g in e.gguf_files:
                out.append(Entry("hub", e.key, f"phase {e.phase_introduced}",
                                 f"models_gguf/{g.local_name}", False, int(getattr(g, "approx_bytes", 0) or 0),
                                 e.license, pack=e.pack, repo=e.repo_id))
        elif e.kind == "repo_files":
            for f in e.files:
                out.append(Entry("hub", e.key, f"phase {e.phase_introduced}", _rel(f.dest), False,
                                 int(f.approx_bytes or 0), e.license, pack=e.pack, repo=e.repo_id))
        else:
            approx = sum(s.approx_bytes for s in e.sentinels)
            out.append(Entry("hub", e.key, "pack" if e.pack else f"phase {e.phase_introduced}",
                             f"{HUB}/models--{e.repo_id.replace('/', '--')}", True, approx, e.license, pack=e.pack,
                             patterns=(tuple(e.allow_patterns or ()), tuple(e.ignore_patterns or ())),
                             repo=e.repo_id))
    return out


def recipes() -> Dict[str, Set[str]]:
    """Each recipe's name -> the strings its nodes' inputs hold."""
    out = {}
    for path in sorted((REPO_ROOT / "backend").rglob("workflows/*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        strings: Set[str] = set()
        for node in data.values() if isinstance(data, dict) else []:
            if isinstance(node, dict):
                strings |= {v for v in (node.get("inputs") or {}).values() if isinstance(v, str)}
        out[path.name] = strings
    return out


def backend_text() -> str:
    """The app's Python source, to find a file named anywhere in it."""
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (REPO_ROOT / "backend").rglob("*.py"))


def assign_jobs(entries: List[Entry], config) -> None:
    """Each entry's MODEL_TABLE jobs, and what in the app names it."""
    table = config.MODEL_TABLE
    by_file: Dict[str, Set[str]] = {}
    for key, spec in table.items():
        for f in spec.files or ():
            by_file.setdefault(f, set()).add(key)
    preprocessors = load_script("export_product").PREPROCESSOR_FILES
    bases = {Path(e.where).name for e in entries if e.source == "comfy" and e.group in ("core", "fill")}
    named_in: Dict[str, Set[str]] = {}
    recipe_jobs: Dict[str, Set[str]] = {}
    for recipe, strings in recipes().items():
        files = set(strings)
        for value in strings:
            files |= set(preprocessors.get(value, ()))
        for f in files:
            named_in.setdefault(f, set()).add(recipe)
        # a recipe serves the job of the Flux base it loads; without one, those of its other files
        base_jobs = [by_file[f] for f in files & bases if f in by_file]
        other_jobs = [by_file[f] for f in files if f in by_file]
        recipe_jobs[recipe] = set().union(*(base_jobs or other_jobs)) if (base_jobs or other_jobs) else set()
    source = backend_text()
    by_preprocessor = {f: name for name, names in preprocessors.items() for f in names if name in source}
    for e in entries:
        name = Path(e.where).name
        if e.source == "comfy":
            jobs = set(by_file.get(name, ()))
            if not jobs:
                jobs = set().union(*(recipe_jobs[r] for r in named_in.get(name, ()))) if named_in.get(name) else set()
            if not jobs:
                jobs = set(GROUP_JOBS.get(e.group, ()))
            e.jobs = tuple(sorted(jobs))
            if name in by_file:
                e.named_by.append("MODEL_TABLE")
            if named_in.get(name):
                e.named_by.append(f"{len(named_in[name])} recipe(s)")
            if name in source and not e.named_by:
                e.named_by.append("the code")
            if name in by_preprocessor and not e.named_by:
                e.named_by.append(f"the code ({by_preprocessor[name]})")
            for folder, user in OWN_PATH.items():
                if (e.where + "/").startswith(folder + "/") and not e.named_by:
                    e.named_by.append(user)
        else:
            if e.key in HUB_JOBS:
                e.jobs = HUB_JOBS[e.key]
            elif e.key in table:
                e.jobs = (e.key,)
            else:  # by its repository: "tts-hub/XTTS-v2", or one of "model + tokenizer"
                e.jobs = tuple(sorted(k for k, s in table.items()
                                      if e.repo in {part.strip() for part in s.model_id.split("+")}))
            e.named_by.append("download_all.py")


def match(entries: List[Entry], path: str) -> Optional[Entry]:
    for e in entries:
        if path == e.where or (e.folder and path.startswith(e.where + "/")):
            return e
    return None


# ===========================================================================
# The audit
# ===========================================================================


def partial_hash(path: Path, size: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read(MIB))
        if size > 2 * MIB:
            fh.seek(-MIB, os.SEEK_END)
            h.update(fh.read(MIB))
    return h.hexdigest()


def git_commit(root: Path) -> str:
    """The commit the measured install is checked out at ("?" if it isn't a git checkout)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(root), capture_output=True,
                              text=True, timeout=10).stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


def env_report(root: Path, files: List[File]) -> List[dict]:
    out = []
    for name, folder in ENVS:
        base = root / folder
        if not base.is_dir():
            continue
        sites = sorted(base.glob("lib/python3*/site-packages"))
        site = sites[0] if sites else None
        rel_site = site.relative_to(root).as_posix() if site else ""
        mine = [f for f in files if f.path.startswith(folder + "/")]
        cuda = "?"
        if site and (site / "torch" / "version.py").is_file():
            m = re.search(r"^cuda[^=]*=\s*(.+)$", (site / "torch" / "version.py").read_text(encoding="utf-8"), re.M)
            cuda = m.group(1).strip().strip("'\"") if m else "?"
        elif site:
            cuda = "no torch"
        out.append({
            "env": name, "folder": folder, "bytes": sum(f.size for f in mine),
            "torch_cuda": cuda,
            "torch_bytes": sum(f.size for f in mine if rel_site and f.path.startswith(rel_site + "/torch/")),
            "nvidia_bytes": sum(f.size for f in mine if rel_site and f.path.startswith(rel_site + "/nvidia/")),
            "pycache_bytes": sum(f.size for f in mine if "/__pycache__/" in f.path),
            "tests_bytes": sum(f.size for f in mine if rel_site and f.path.startswith(rel_site + "/")
                               and re.search(r"/(tests?|testing)/", f.path[len(rel_site):])
                               and "/torch/testing/" not in f.path),
            "pip_cache_bytes": sum(f.size for f in mine if "/.cache/" in f.path or "/pip-cache/" in f.path),
        })
    return out


def shared_between_envs(root: Path) -> List[dict]:
    """Files of 10 MB or more that several Python environments hold at the same place in
    site-packages with the same size, first and last MiB: the same wheel installed again.
    One row per set of environments; `bytes` is what one copy each would save."""
    sites = {}
    for name, folder in ENVS:
        found = sorted((root / folder).glob("lib/python3*/site-packages"))
        if found:
            sites[name] = found[0]
    copies: Dict[str, List[Tuple[str, Path]]] = {}
    for name, site in sites.items():
        for path in site.rglob("*"):
            if not path.is_symlink() and path.is_file() and path.stat().st_size >= 10 * 1_000_000:
                copies.setdefault(path.relative_to(site).as_posix(), []).append((name, path))
    rows: Dict[Tuple[str, ...], dict] = {}
    for rel, found in copies.items():
        if len(found) < 2:
            continue
        clusters: Dict[Tuple[int, str], List[str]] = {}
        for name, path in found:
            size = path.stat().st_size
            clusters.setdefault((size, partial_hash(path, size)), []).append(name)
        for (size, _), names in clusters.items():
            if len(names) > 1:
                row = rows.setdefault(tuple(names), {"envs": list(names), "bytes": 0, "packages": set()})
                row["bytes"] += size * (len(names) - 1)
                row["packages"].add(rel.split("/")[0])
    return [{"envs": r["envs"], "bytes": r["bytes"], "packages": sorted(r["packages"])}
            for r in sorted(rows.values(), key=lambda r: -r["bytes"])]


def audit(root: Path, home: Optional[Path]) -> dict:
    config = load_config()
    files, orphan_blobs = walk(root)
    entries = comfy_entries(config) + hub_entries(config)
    assign_jobs(entries, config)

    components: Dict[str, int] = {name: 0 for name, _ in COMPONENTS}
    for f in files:
        components[f.component] += f.size
    total = sum(components.values())

    weights = [f for f in files if under(f.path, MODEL_PLACES) and "/blobs/" not in f.path
               and (f.path.endswith(WEIGHT_SUFFIXES) or f.size >= 50 * MIB)]
    found: Dict[str, int] = {}
    model_rows = []
    not_listed = []
    for f in weights:
        e = match(entries, f.path)
        if e is None:
            if f.size >= 10 * MIB:  # smaller ones are a node pack's own data
                not_listed.append({"path": f.path, "bytes": f.size})
            continue
        found[e.where] = found.get(e.where, 0) + f.size
    for e in entries:
        model_rows.append({"source": e.source, "key": e.key, "group": e.group, "where": e.where,
                           "on_disk_bytes": found.get(e.where, 0), "approx_bytes": e.approx_bytes,
                           "present": e.where in found, "jobs": list(e.jobs), "pack": e.pack,
                           "licence": e.licence, "named_by": list(e.named_by)})

    # the same weights twice
    by_size: Dict[int, List[File]] = {}
    for f in weights:
        if f.size >= 50 * MIB:
            by_size.setdefault(f.size, []).append(f)
    copies = []
    for size, group in by_size.items():
        if len(group) > 1:
            by_hash: Dict[str, List[str]] = {}
            for f in group:
                try:
                    by_hash.setdefault(partial_hash(root / f.path, size), []).append(f.path)
                except OSError:
                    continue
            copies += [{"paths": sorted(p), "bytes": size} for p in by_hash.values() if len(p) > 1]
    # a snapshot holding two formats of the same weights, or files outside its download patterns
    second_formats = []
    for e in entries:
        if not (e.folder and e.source == "hub"):
            continue
        mine = [f for f in files if f.path.startswith(e.where + "/") and f.size >= 50 * MIB]
        snap = [f for f in mine if "/snapshots/" in f.path]
        pt = [f for f in snap if f.path.endswith((".bin", ".safetensors", ".pth", ".pt"))]
        onnx = [f for f in snap if "/onnx/" in f.path or ".onnx" in f.path]
        if pt and onnx:
            second_formats.append({"entry": e.key, "paths": [f.path for f in onnx], "bytes": sum(f.size for f in onnx),
                                   "why": "an ONNX copy beside the PyTorch weights the app loads"})
        stems: Dict[str, List[File]] = {}
        for f in pt:
            stems.setdefault(str(Path(f.path).parent), []).append(f)
        for folder, group in stems.items():
            names = {Path(f.path).name for f in group}
            if {"pytorch_model.bin", "model.safetensors"} <= names:
                extra = [f for f in group if f.path.endswith("pytorch_model.bin")]
                second_formats.append({"entry": e.key, "paths": [f.path for f in extra],
                                       "bytes": sum(f.size for f in extra),
                                       "why": "pytorch_model.bin beside model.safetensors (the same weights)"})
        allow, ignore = e.patterns
        outside = [f for f in snap if (allow and not any(fnmatch(f.path.split("/snapshots/")[1].split("/", 1)[1], p)
                                                         for p in allow))
                   or any(fnmatch(f.path.split("/snapshots/")[1].split("/", 1)[1], p) for p in ignore)]
        if outside:
            second_formats.append({"entry": e.key, "paths": [f.path for f in outside],
                                   "bytes": sum(f.size for f in outside),
                                   "why": "outside what download_all.py fetches now (left by an earlier download)"})
        revisions = {f.path.split("/snapshots/")[1].split("/")[0] for f in snap}
        if len(revisions) > 1:
            second_formats.append({"entry": e.key, "paths": sorted(revisions), "bytes": 0,
                                   "why": f"{len(revisions)} revisions of the repository in the cache"})

    unnamed = [r for r in model_rows if r["present"] and not r["named_by"]]
    runtime = [{"path": p, "bytes": folder_size(root / p)} for p in RUNTIME if (root / p).is_dir()]
    logs = [{"path": f.path, "bytes": f.size} for f in files
            if f.path.endswith(".log") and f.size >= MIB and not under(f.path, RUNTIME)]
    outside = []
    if home:
        outside = [{"path": f"~/{p}", "bytes": folder_size(home / p)} for p in HOME_CACHES if (home / p).is_dir()]
    secrets = [p for p in SECRETS if (root / p).exists()]

    # totals
    by_key = {r["where"]: r for r in model_rows}
    hub_lean = sum(r["on_disk_bytes"] for r in model_rows if r["source"] == "hub" and r["key"] in LEAN_HUB)
    comfy_lean = sum(r["on_disk_bytes"] for r in model_rows if r["source"] == "comfy" and r["group"] in LEAN_COMFY_GROUPS)
    lean_parts = [{"part": c, "bytes": components[c]} for c in LEAN_COMPONENTS]
    lean_parts += [{"part": f"{r['key']}: `{Path(r['where']).name}`", "bytes": r["on_disk_bytes"]} for r in model_rows
                   if r["present"] and ((r["source"] == "hub" and r["key"] in LEAN_HUB)
                                        or (r["source"] == "comfy" and r["group"] in LEAN_COMFY_GROUPS))]
    lean = sum(components[c] for c in LEAN_COMPONENTS) + hub_lean + comfy_lean
    runtime_bytes = sum(r["bytes"] for r in runtime)
    packs_missing = sum(r["approx_bytes"] for r in model_rows if r["pack"] and not r["present"])
    full = total - runtime_bytes - components["Offline installers (wheelhouse)"] + packs_missing
    jobs: Dict[str, Dict[str, object]] = {}
    for r in model_rows:
        if not r["present"]:
            continue
        for job in r["jobs"] or ["(no job)"]:
            row = jobs.setdefault(job, {"bytes": 0, "files": []})
            row["bytes"] += r["on_disk_bytes"]
            row["files"].append(Path(r["where"]).name)
    del by_key
    return {
        "root": root.name, "made": dt.date.today().isoformat(), "commit": git_commit(root),
        "total_bytes": total,
        "components": [{"component": c, "bytes": b} for c, b in components.items() if b],
        "lean_core_bytes": lean, "lean_parts": sorted(lean_parts, key=lambda x: -x["bytes"]), "full_suite_bytes": full, "packs_not_installed_bytes": packs_missing,
        "runtime_bytes": runtime_bytes,
        "models": model_rows,
        "jobs": [{"job": j, "bytes": v["bytes"], "files": sorted(set(v["files"]))} for j, v in sorted(jobs.items())],
        "not_listed": not_listed,
        "copies": copies,
        "second_formats": second_formats,
        "orphan_blobs": [{"path": p, "bytes": b} for p, b in orphan_blobs],
        "unnamed": unnamed,
        "envs": env_report(root, files),
        "shared_envs": shared_between_envs(root),
        "build_only": [{"path": p, "bytes": folder_size(root / p), "why": why}
                       for p, why in BUILD_ONLY.items() if (root / p).is_dir()],
        "runtime": runtime, "logs": logs, "outside": outside, "secrets": secrets,
    }


# ===========================================================================
# The report
# ===========================================================================


def candidates(r: dict) -> List[dict]:
    """What could go, for the owner: each with its size, why, and what it costs."""
    out = []
    for x in r["not_listed"]:
        out.append({"what": x["path"], "bytes": x["bytes"], "why": "a model file no downloader lists",
                    "cost": "check nothing loads it by hand first"})
    for x in r["copies"]:
        out.append({"what": " = ".join(x["paths"]), "bytes": x["bytes"] * (len(x["paths"]) - 1),
                    "why": "the same weights twice (first and last MiB and size match)",
                    "cost": "keep one; a link can stand for the other"})
    for x in r["second_formats"]:
        if x["bytes"]:
            out.append({"what": ", ".join(x["paths"]), "bytes": x["bytes"], "why": f"{x['entry']}: {x['why']}",
                        "cost": "the downloader fetches it again unless its patterns change"})
    for x in r["orphan_blobs"]:
        out.append({"what": x["path"], "bytes": x["bytes"], "why": "a cache blob no model points to",
                    "cost": "none known"})
    for x in r["unnamed"]:
        out.append({"what": x["where"], "bytes": x["on_disk_bytes"], "why": f"{x['key']}: nothing in the app names it",
                    "cost": "check its note in the downloader"})
    for x in r["shared_envs"]:
        out.append({"what": f"the same libraries in {' and '.join(x['envs'])}'s Python "
                            f"({', '.join(x['packages'][:6])})",
                    "bytes": x["bytes"], "why": "the same wheels installed twice",
                    "cost": "a hard link per file keeps both working; a package update in one undoes it for that file"})
    for x in r["build_only"]:
        out.append({"what": x["path"], "bytes": x["bytes"], "why": x["why"],
                    "cost": "a rebuild needs the source again, from the network"})
    for e in r["envs"]:
        if e["tests_bytes"] >= 10 * 1_000_000:
            out.append({"what": f"{e['folder']}: the packages' test folders", "bytes": e["tests_bytes"],
                        "why": "tests of the installed packages; the app never runs them",
                        "cost": "a package update brings them back"})
        if e["pip_cache_bytes"]:
            out.append({"what": f"{e['folder']}: pip cache", "bytes": e["pip_cache_bytes"], "why": "a download cache",
                        "cost": "none"})
    for x in r["runtime"]:
        if x["bytes"] >= 10 * 1_000_000:
            out.append({"what": x["path"], "bytes": x["bytes"], "why": "made while working (runs, outputs, temp files)",
                        "cost": "the runs' reports and pictures go with it"})
    for x in r["logs"]:
        out.append({"what": x["path"], "bytes": x["bytes"], "why": "a log", "cost": "its history goes"})
    for x in r["outside"]:
        if x["bytes"] >= 10 * 1_000_000:
            out.append({"what": x["path"], "bytes": x["bytes"], "why": "a cache outside the install",
                        "cost": "refilled on the next download"})
    return sorted(out, key=lambda x: -x["bytes"])


def markdown(r: dict) -> str:
    L: List[str] = []
    lo, hi = LEAN_TARGET
    flo, fhi = FULL_TARGET
    L += [f"# Size audit of `{r['root']}`", "",
          f"Made {r['made']} by `scripts/size_audit.py`; the install is at commit `{r['commit']}`. A report only: nothing was deleted. "
          "GB = 1,000,000,000 bytes; each file is counted once.", "",
          "## Totals", "",
          "| What | GB | Target |", "|---|--:|---|",
          f"| The whole install, as it is | {gb(r['total_bytes'])} | |",
          f"| Lean core: chat, documents and pictures | {gb(r['lean_core_bytes'])} | {lo}–{hi} GB |",
          f"| Full suite: every product, plus the optional packs not installed ({gb(r['packs_not_installed_bytes'])} GB, "
          f"estimated), without runtime data | {gb(r['full_suite_bytes'])} | {flo}–{fhi} GB |",
          f"| Runtime data (runs, outputs, sessions) | {gb(r['runtime_bytes'])} | |", "",
          "The lean core is the app's Python, llama.cpp with the VLM, bge-m3 and faster-whisper, ComfyUI with its "
          "Python and node packs, and the ComfyUI `core` group (FLUX.1-dev fp8 and Q5_K_S, the Q4_K_M fallback, the "
          "text encoders and the VAE), plus the repository.", "",
          "| Lean core part | GB |", "|---|--:|"]
    L += [f"| {x['part']} | {gb(x['bytes'])} |" for x in r["lean_parts"]]
    L += ["", "## By part", "", "| Part | GB |", "|---|--:|"]
    L += [f"| {c['component']} | {gb(c['bytes'])} |" for c in sorted(r["components"], key=lambda c: -c["bytes"])]
    L += ["", "## By job (`config.MODEL_TABLE`)", "",
          "A file that serves several jobs counts under each, so the rows add up to more than the files.", "",
          "| Job | GB | Files |", "|---|--:|---|"]
    L += [f"| `{j['job']}` | {gb(j['bytes'])} | {', '.join(f'`{f}`' for f in j['files'])} |" for j in r["jobs"]]
    L += ["", "## Model files", "", "| File | Downloader (group) | GB on disk | Jobs | Named by | Licence |",
          "|---|---|--:|---|---|---|"]
    for m in sorted(r["models"], key=lambda m: -m["on_disk_bytes"]):
        if m["present"]:
            L.append(f"| `{m['where']}` | {m['source']}: `{m['key']}` ({m['group']}) | {gb(m['on_disk_bytes'])} | "
                     f"{', '.join(m['jobs']) or '—'} | {', '.join(m['named_by']) or '**nothing**'} | {m['licence']} |")
    missing = [m for m in r["models"] if not m["present"]]
    if missing:
        L += ["", "Listed by a downloader but not on disk (estimated sizes):", ""]
        L += [f"- `{m['where']}` ({m['source']}: `{m['key']}`{', optional pack' if m['pack'] else ''}): "
              f"about {gb(m['approx_bytes'])} GB" for m in missing]
    L += ["", "## Flagged", "", "### Model files no downloader lists", ""]
    L += [f"- `{x['path']}`: {gb(x['bytes'])} GB" for x in r["not_listed"]] or ["- none"]
    L += ["", "### The same weights twice", ""]
    L += [f"- {' and '.join(f'`{p}`' for p in x['paths'])}: {gb(x['bytes'])} GB each" for x in r["copies"]] or ["- none"]
    L += ["", "### Inside the Hugging Face cache", ""]
    rows = [f"- `{x['entry']}`: {x['why']}: {gb(x['bytes'])} GB ({', '.join(f'`{p}`' for p in x['paths'][:3])})"
            for x in r["second_formats"]]
    rows += [f"- `{x['path']}`: a blob no model points to, {gb(x['bytes'])} GB" for x in r["orphan_blobs"]]
    L += rows or ["- nothing"]
    L += ["", "### Downloaded, but nothing in the app names it", ""]
    L += [f"- `{x['where']}` ({x['key']}): {gb(x['on_disk_bytes'])} GB" for x in r["unnamed"]] or ["- none"]
    L += ["", "### The Python environments", "",
          "| Python | GB | torch built for CUDA | torch GB | NVIDIA libraries GB | `__pycache__` GB | package tests GB |",
          "|---|--:|---|--:|--:|--:|--:|"]
    L += [f"| {e['env']} (`{e['folder']}`) | {gb(e['bytes'])} | {e['torch_cuda']} | {gb(e['torch_bytes'])} | "
          f"{gb(e['nvidia_bytes'])} | {gb(e['pycache_bytes'])} | {gb(e['tests_bytes'])} |" for e in r["envs"]]
    L += ["", "Each environment keeps its own torch and NVIDIA libraries; `__pycache__` comes back on the next start."]
    L += [f"- {' and '.join(x['envs'])} hold the same files (10 MB or more, same place, size, first and last MiB); "
          f"one copy would save {gb(x['bytes'])} GB, in {', '.join(f'`{p}`' for p in x['packages'])}."
          for x in r["shared_envs"]]
    if r["build_only"]:
        L += ["", "### Only a build uses these", ""]
        L += [f"- `{x['path']}`: {gb(x['bytes'])} GB, {x['why']}." for x in r["build_only"]]
    L += ["", "### Runtime data, logs, caches outside the install", ""]
    L += [f"- `{x['path']}`: {gb(x['bytes'])} GB" for x in r["runtime"] + r["logs"]]
    L += [f"- `{x['path']}` (outside the install, not in the totals): {gb(x['bytes'])} GB" for x in r["outside"]]
    if r["secrets"]:
        L += ["", "### A login on disk", "",
              "The Hugging Face login is stored in " + ", ".join(f"`{s}`" for s in r["secrets"])
              + " (not opened). It is needed only to download the gated models."]
    L += ["", "## What could go: for the owner to decide", "",
          "Nothing was deleted. Largest first; sizes are what each frees.", "",
          "| What | GB | Why | What it costs |", "|---|--:|---|---|"]
    L += [f"| `{c['what']}` | {gb(c['bytes'])} | {c['why']} | {c['cost']} |" for c in candidates(r)] or ["| none | | | |"]
    return "\n".join(L) + "\n"


# ===========================================================================
# Main
# ===========================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="What the install takes on disk (Task 9.2). Deletes nothing.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="the install to measure (default: this repository)")
    parser.add_argument("--out", type=Path, help="write the report here (default: print it)")
    parser.add_argument("--json", type=Path, help="also write the figures as JSON here")
    parser.add_argument("--no-home", action="store_true", help="don't measure the caches in the home folder")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    if not (root / "backend" / "config.py").is_file():
        _say(f"{root} is not an install of the app (no backend/config.py)")
        return 2
    report = audit(root, None if args.no_home else Path.home())
    text = markdown(report)
    try:
        if args.out:
            args.out.expanduser().write_text(text, encoding="utf-8")
            _say(f"report: {args.out}")
        else:
            print(text, end="")
        if args.json:
            args.json.expanduser().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        _say(f"can't write the report: {exc}")
        return 2
    _say(f"the whole install: {gb(report['total_bytes'])} GB; lean core {gb(report['lean_core_bytes'])} GB; "
         f"full suite {gb(report['full_suite_bytes'])} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
