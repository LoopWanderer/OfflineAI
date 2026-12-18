"""Task 9.3 -- hand over one product as one plain zip.

    python scripts/export_product.py virtual_staging
    python scripts/export_product.py atelier --out ~/handover
    python scripts/export_product.py --list

Each product lives in its own folder (`01_PROJECT_DESIGN.md`, "Project Folder
Structure"), so handing one over is: its folder, its page, and a description
of what it needs from the rest of the app. The zip,
`exports/<product>_<date>_<commit>.zip`, holds under one top folder:

  - the product's own files as they are committed (`git ls-files`), at their
    paths in the repository. Nothing that isn't committed goes in: no LoRA
    weights from the LoRA store, no session files, no caches;
  - its page and the page's own scripts (an Atelier module or Virtual Staging
    comes with the page it is part of);
  - `MANIFEST.md` and `manifest.json`: what the product is, its API routes,
    the shared backend modules and frontend files it needs from the same
    commit, the models (`config.MODEL_TABLE`) and ComfyUI model files it
    loads with their sizes and licences, the node packs its recipes use, and
    the engines to install.

A plain zip, not encrypted (the owner's answer CC). Nothing is downloaded and
nothing in the repository changes; the zip goes to `exports/` (gitignored) or
`--out`.

Exit code: 0 written, 2 an unknown product, a file that isn't committed, or an
`--out` folder that can't be written.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import datetime as dt
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PAGES = "frontend/pages"
JS = "frontend/js"
THREE = (f"{JS}/vendor/three/three.min.js", f"{JS}/vendor/three/README.md")
ATELIER_PAGE = f"{PAGES}/atelier.html"


@dataclass(frozen=True)
class Product:
    key: str
    name: str
    folder: str                    # its backend folder
    pages: Tuple[str, ...]         # its page (an Atelier module or Virtual Staging: the page it is part of)
    scripts: Tuple[str, ...]       # the page's own scripts and files
    note: str = ""


PRODUCTS: Dict[str, Product] = {p.key: p for p in (
    Product("text_hub", "Text Hub", "backend/products/text_hub",
            (f"{PAGES}/text_hub.html",), (f"{JS}/text_hub.js", f"{JS}/stream.js")),
    Product("image_studio", "Image Studio (with Virtual Staging)", "backend/products/image_studio",
            (f"{PAGES}/image_studio.html",),
            (f"{JS}/image_studio.js", f"{JS}/mask_brush.js", f"{JS}/lookaround_viewer.js") + THREE),
    Product("virtual_staging", "Virtual Staging", "backend/products/image_studio/virtual_staging",
            (f"{PAGES}/image_studio.html",),
            (f"{JS}/image_studio.js", f"{JS}/mask_brush.js", f"{JS}/lookaround_viewer.js") + THREE,
            "Virtual Staging is a mode of the Image Studio page, so that page and its script come whole, with "
            "Image Studio's other modes. Its backend uses Image Studio's service, jobs and captions "
            "(the shared modules below)."),
    Product("audio_studio", "Audio Studio", "backend/products/audio_studio",
            (f"{PAGES}/audio_studio.html",), (f"{JS}/audio_studio.js", f"{JS}/recorder.js")),
    Product("video_studio", "Video Studio", "backend/products/video_studio",
            (f"{PAGES}/video_studio.html",),
            (f"{JS}/video_studio.js", f"{JS}/video_faceswap.js", f"{JS}/video_upscale.js", f"{JS}/video_style.js")),
    Product("atelier", "Atelier (all four modules)", "backend/products/atelier", (ATELIER_PAGE,),
            (f"{JS}/atelier.js", f"{JS}/atelier_language_teacher.js", f"{JS}/atelier_wedding.js",
             f"{JS}/atelier_brand_designer.js", f"{JS}/atelier_clothes_designer.js", f"{JS}/recorder.js")),
    Product("language_teacher", "Atelier: Language Teacher", "backend/products/atelier/language_teacher",
            (ATELIER_PAGE,), (f"{JS}/atelier.js", f"{JS}/atelier_language_teacher.js", f"{JS}/recorder.js"),
            "A module of the Atelier page, which comes whole with the other modules' cards."),
    Product("wedding", "Atelier: Wedding", "backend/products/atelier/wedding",
            (ATELIER_PAGE,), (f"{JS}/atelier.js", f"{JS}/atelier_wedding.js"),
            "A module of the Atelier page, which comes whole with the other modules' cards."),
    Product("brand_designer", "Atelier: Brand Designer", "backend/products/atelier/brand_designer",
            (ATELIER_PAGE,), (f"{JS}/atelier.js", f"{JS}/atelier_brand_designer.js"),
            "A module of the Atelier page, which comes whole with the other modules' cards."),
    Product("clothes_designer", "Atelier: Clothes Designer", "backend/products/atelier/clothes_designer",
            (ATELIER_PAGE,), (f"{JS}/atelier.js", f"{JS}/atelier_clothes_designer.js"),
            "A module of the Atelier page, which comes whole with the other modules' cards."),
    Product("knowledge_base", "Knowledge Base", "backend/knowledge_base",
            (f"{PAGES}/knowledge_base.html",), (f"{JS}/kb.js",)),
)}

# What each engine of MODEL_TABLE is, and where the install guide sets it up.
ENGINES: Dict[str, str] = {
    "vlm": "llama.cpp's llama-server, `engines/llama_cpp/` (INSTALL_LINUX §3a)",
    "comfy": "ComfyUI with its node packs, `engines/comfyui/` (INSTALL_LINUX §4a)",
    "fluxgym": "FluxGym, the LoRA trainer, in its own venv `engines/fluxgym/` (INSTALL_LINUX §5c)",
    "tts": "coqui-tts in `env/` (INSTALL_LINUX §5a)",
    "whisper": "faster-whisper in `env/` (`requirements.txt`; its model INSTALL_LINUX §3b)",
    "music": "ACE-Step in `env/` (INSTALL_LINUX §5b)",
    "embeddings": "sentence-transformers and FAISS in `env/` (`requirements.txt`; its model INSTALL_LINUX §3b)",
    "siglip": "an optional pack, off in 1.0 (`OWNER_DECISIONS.md` CA)",
    "colqwen": "an optional pack, off in 1.0 (`OWNER_DECISIONS.md` CA)",
}
# controlnet_aux's preprocessors load their checkpoints by themselves, so a
# recipe or the settings name the preprocessor, not the file
# (download_comfy_models.py, group preproc; Canny and Scribble need none).
PREPROCESSOR_FILES: Dict[str, Tuple[str, ...]] = {
    "DepthAnythingV2Preprocessor": ("depth_anything_v2_vitl.pth",),
    "HEDPreprocessor": ("ControlNetHED.pth",),
    "M-LSDPreprocessor": ("mlsd_large_512_fp32.pth",),
    "LineArtPreprocessor": ("sk_model.pth", "sk_model2.pth"),
    "OpenposePreprocessor": ("body_pose_model.pth", "hand_pose_model.pth", "facenet.pth"),
}
# "base terms apply": ColQwen2.5, whose base model is under the Qwen Research
# License (docs/LICENSES.md).
NON_COMMERCIAL = re.compile(r"non-commercial|non commercial|research|\bNC\b|-NC-|none stated|Community License"
                            r"|base terms apply", re.IGNORECASE)


def _say(text: str) -> None:
    print(f"[export] {text}", flush=True)


# ===========================================================================
# The files
# ===========================================================================


def git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout


def tracked(paths: Iterable[str]) -> List[str]:
    """The committed files under `paths`, as `git ls-files` lists them."""
    return sorted(set(line for line in git("ls-files", "--", *paths).splitlines() if line))


def commit() -> Tuple[str, bool]:
    """The short commit, and whether committed files have changes not committed."""
    short = git("rev-parse", "--short", "HEAD").strip()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    return short, dirty


def own_files(product: Product) -> List[str]:
    """The product's folder as committed, plus its page and the page's own files."""
    files = tracked([product.folder])
    pages = list(product.pages) + list(product.scripts)
    missing = [p for p in pages if p not in tracked(pages)]
    if missing:
        raise SystemExit(f"{product.key}: not committed: {missing}")
    return sorted(set(files) | set(pages))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ===========================================================================
# What it needs from the rest of the app
# ===========================================================================


def module_file(module: str) -> Optional[str]:
    """`backend.x.y` -> its file in the repository, or None if it isn't one."""
    base = module.replace(".", "/")
    for candidate in (f"{base}.py", f"{base}/__init__.py"):
        if (REPO_ROOT / candidate).is_file():
            return candidate
    return None


def backend_imports(files: Sequence[str]) -> Set[str]:
    """The `backend.*` modules the Python files import (a `from backend.x import y` counts y
    when y is a module, else x)."""
    found: Set[str] = set()
    for rel in files:
        if not rel.endswith(".py"):
            continue
        for node in ast.walk(ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found |= {a.name for a in node.names if a.name.split(".")[0] == "backend"}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module \
                    and node.module.split(".")[0] == "backend":
                for alias in node.names:
                    sub = f"{node.module}.{alias.name}"
                    found.add(sub if module_file(sub) else node.module)
    return found


def shared_backend(product: Product, files: Sequence[str]) -> List[str]:
    own = set(files)
    out = {module_file(m) for m in backend_imports(files)}
    return sorted(f for f in out if f and f not in own)


def page_includes(page: str) -> List[str]:
    """The scripts and stylesheets a page loads, as repository paths."""
    text = (REPO_ROOT / page).read_text(encoding="utf-8")
    return [f"frontend{src}" for src in re.findall(r'(?:src|href)="(/[^"]+\.(?:js|css))"', text)]


def shared_frontend(product: Product) -> List[str]:
    own = set(product.scripts) | set(product.pages)
    return sorted({f for page in product.pages for f in page_includes(page)} - own)


def load_config():
    with contextlib.redirect_stdout(io.StringIO()):
        from backend import config
    return config


def model_keys(files: Sequence[str], config) -> Set[str]:
    """The MODEL_TABLE keys the code names: a `config.X` whose value is a key (or a tuple of
    keys), or a key written out in a call, such as `acquire(PRODUCT_ID, ["vlm"])` or
    `component_mode("embeddings")`."""
    table = config.MODEL_TABLE
    keys: Set[str] = set()
    for rel in files:
        if not rel.endswith(".py"):
            continue
        for node in ast.walk(ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "config":
                value = getattr(config, node.attr, None)
                values = [value] if isinstance(value, str) else list(value) if isinstance(value, (tuple, list)) else []
                keys |= {v for v in values if isinstance(v, str) and v in table}
            elif isinstance(node, ast.Call):
                for arg in node.args:
                    keys |= {c.value for c in ast.walk(arg)
                             if isinstance(c, ast.Constant) and isinstance(c.value, str) and c.value in table}
    return keys


def _strings(value, depth: int = 0) -> Set[str]:
    if isinstance(value, str):
        return {value}
    if depth > 3:
        return set()
    if isinstance(value, Mapping):
        return set().union(*(_strings(v, depth + 1) for v in value.values())) if value else set()
    if isinstance(value, (tuple, list, set, frozenset)):
        return set().union(*(_strings(v, depth + 1) for v in value)) if value else set()
    return set()


def config_strings(files: Sequence[str], config) -> Set[str]:
    """The strings in every `config.X` the code reads, nested ones included (to find model
    files and preprocessors named there, such as the Q4_K_M fallback)."""
    found: Set[str] = set()
    for rel in files:
        if rel.endswith(".py"):
            for node in ast.walk(ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "config":
                    found |= _strings(getattr(config, node.attr, None))
    return found


def files_named(strings: Iterable[str]) -> Set[str]:
    """Model file names in `strings`, a preprocessor's name counting as its checkpoints."""
    out: Set[str] = set()
    for value in strings:
        out |= set(PREPROCESSOR_FILES.get(value, (value,)))
    return out


def merge_licences(names: Iterable[str]) -> List[str]:
    """The licence names, one dropped when another starts with it ("FLUX.1-dev
    Non-Commercial" in "FLUX.1-dev Non-Commercial License")."""
    names = {n.strip() for n in names if n and n.strip()}
    return sorted(n for n in names if not any(o != n and o.startswith(n) for o in names))


def load_script(name: str):
    """One of the download scripts, as a module (they are scripts, not a package)."""
    spec = importlib.util.spec_from_file_location(f"_export_{name}", REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def comfy_entries() -> List:
    """Every file of download_comfy_models.py."""
    return list(load_script("download_comfy_models").MANIFEST)


def hub_entries() -> List:
    """Every entry of download_all.py: the per-phase models and the optional packs."""
    module = load_script("download_all")
    with contextlib.redirect_stdout(io.StringIO()):
        return list(module.build_manifest()) + list(module.build_packs_manifest())


def recipe_files(files: Sequence[str]) -> List[str]:
    return [f for f in files if f.endswith(".json") and "/workflows/" in f]


def recipe_strings(recipe: str) -> Tuple[Set[str], Set[str]]:
    """The node types of a recipe, and the string values of its inputs."""
    data = json.loads((REPO_ROOT / recipe).read_text(encoding="utf-8"))
    types: Set[str] = set()
    strings: Set[str] = set()
    for node in data.values() if isinstance(data, dict) else []:
        if isinstance(node, dict) and "class_type" in node:
            types.add(node["class_type"])
            strings |= {v for v in (node.get("inputs") or {}).values() if isinstance(v, str)}
    return types, strings


def node_packs() -> Dict[str, str]:
    """Node type -> its pack, from the table in docs/COMFYUI_CUSTOM_NODES.md."""
    packs: Dict[str, str] = {}
    for line in (REPO_ROOT / "docs" / "COMFYUI_CUSTOM_NODES.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0].startswith("`") and not cells[0].startswith("`ComfyUI-PuLID"):
            pack = cells[0].strip("`")
            for node in re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", cells[3]):
                packs[node] = pack
    return packs


def runs_recipes_of(product: Product, shared: Sequence[str]) -> List[str]:
    """The other products whose recipes this one can run: it uses one of their modules, and
    they have recipes besides this product's own."""
    found: Set[str] = set()
    for other in PRODUCTS.values():
        if other.key == product.key or not any(m.startswith(other.folder + "/") for m in shared):
            continue
        if any(not r.startswith(product.folder + "/") for r in recipe_files(tracked([other.folder]))):
            found.add(other.key)
    return sorted(found)


def app_routes(routes, prefix: str = ""):
    """(full path, route) of every API route the app serves. A router included in another
    one keeps its own object (FastAPI 0.165), so the prefixes add up along the way."""
    from fastapi.routing import APIRoute

    for route in routes:
        if isinstance(route, APIRoute):
            yield prefix + route.path, route
        elif getattr(route, "original_router", None) is not None:
            context = getattr(route, "include_context", None)
            yield from app_routes(route.original_router.routes, prefix + (context.prefix if context else ""))


def api_routes(files: Sequence[str]) -> List[Tuple[str, str]]:
    """(methods, path) of every route the app serves from the product's own modules."""
    modules = {rel[:-3].replace("/", ".").removesuffix(".__init__") for rel in files if rel.endswith(".py")}
    with contextlib.redirect_stdout(io.StringIO()):
        from backend.main import app
    found = {(",".join(sorted(route.methods)), path) for path, route in app_routes(app.routes)
             if route.endpoint.__module__ in modules}
    return sorted(found, key=lambda r: (r[1], r[0]))


# ===========================================================================
# The manifest
# ===========================================================================


def build_manifest(product: Product, files: Sequence[str]) -> dict:
    config = load_config()
    short, dirty = commit()
    keys = model_keys(files, config)
    comfy = comfy_entries()
    hub = hub_entries()
    by_name = {e.name: e for e in comfy}

    models = []
    for key in sorted(keys):
        spec = config.MODEL_TABLE[key]
        repos = {part.strip() for part in spec.model_id.split("+")}  # "model + tokenizer"
        entries = [e for e in hub if e.key == key or e.repo_id in repos]
        licences = merge_licences([e.license for e in entries]
                                  + [by_name[f].license for f in (spec.files or ()) if f in by_name])
        optional = any(getattr(e, "pack", False) for e in entries)
        models.append({"key": key, "job": spec.job, "model_id": spec.model_id, "engine": spec.engine,
                       "vram_gb": spec.vram_gb, "files": list(spec.files or ()), "licence": "; ".join(licences),
                       "optional": optional})

    recipes = recipe_files(files)
    packs = node_packs()
    uses: Dict[str, Set[str]] = {}
    nodes: Dict[str, Set[str]] = {}
    for recipe in recipes:
        types, strings = recipe_strings(recipe)
        for node_type in types:
            nodes.setdefault(packs.get(node_type, "ComfyUI (core)"), set()).add(node_type)
        for value in files_named(strings) & set(by_name):
            uses.setdefault(value, set()).add(Path(recipe).name)
    for value in files_named(config_strings(files, config)) & set(by_name):
        uses.setdefault(value, set()).add("the code (config)")
    for model in models:
        for f in model["files"]:
            if f in by_name:
                uses.setdefault(f, set()).add(f"MODEL_TABLE {model['key']}")
    comfy_files = [{"name": e.name, "folder": e.folder or "the app's LoRA store, backend/products/image_studio/loras",
                    "group": e.group, "repo": e.repo, "licence": e.license,
                    "approx_gb": e.approx_gb, "gated": bool(e.gated), "used_by": sorted(uses[e.name])}
                   for e in comfy if e.name in uses]

    shared = shared_backend(product, files)
    elsewhere = runs_recipes_of(product, shared)
    engines = sorted({m["engine"] for m in models} | ({"comfy"} if recipes else set()))
    licences = sorted({m["model_id"] + ": " + m["licence"] for m in models
                       if m["licence"] and NON_COMMERCIAL.search(m["licence"])}
                      | {f["name"] + ": " + f["licence"] for f in comfy_files if NON_COMMERCIAL.search(f["licence"])})
    return {
        "product": product.key, "name": product.name, "note": product.note,
        "made": dt.date.today().isoformat(), "commit": short, "changes_not_committed": dirty,
        "files": [{"path": f, "bytes": (REPO_ROOT / f).stat().st_size, "sha256": sha256(REPO_ROOT / f)} for f in files],
        "api_routes": [{"methods": m, "path": p} for m, p in api_routes(files)],
        "shared_backend": shared,
        "recipes_elsewhere": elsewhere,
        "shared_frontend": shared_frontend(product),
        "models": models,
        "comfyui_files": comfy_files,
        "node_packs": [{"pack": pack, "nodes": sorted(found)} for pack, found in sorted(nodes.items())],
        "engines": [{"engine": e, "what": ENGINES.get(e, e)} for e in engines],
        "non_commercial": licences,
    }


def manifest_markdown(m: Mapping) -> str:
    gb = sum(f["approx_gb"] for f in m["comfyui_files"])
    lines = [f"# {m['name']}: hand-over", "",
             f"Made {m['made']} by `scripts/export_product.py {m['product']}` from commit `{m['commit']}`"
             + (" (with changes not committed)" if m["changes_not_committed"] else "") + ".", ""]
    if m["note"]:
        lines += [m["note"], ""]
    lines += ["## How to put it in place", "",
              f"The files below keep their paths in the OFFLINE AI repository. The product needs the shared parts of "
              f"the same commit (`{m['commit']}`): unzip this folder over a checkout of it, or take the shared files "
              "listed below from it. Then install the engines and models listed here (`docs/INSTALL_LINUX.md`).", "",
              f"## Its files ({len(m['files'])})", "", "| File | Bytes | SHA-256 |", "|---|--:|---|"]
    lines += [f"| `{f['path']}` | {f['bytes']:,} | `{f['sha256'][:16]}…` |" for f in m["files"]]
    lines += ["", f"## Its API routes ({len(m['api_routes'])})", ""]
    lines += [f"- `{r['methods']} {r['path']}`" for r in m["api_routes"]] or ["- none of its own"]
    lines += ["", "## What it needs from the rest of the app", "",
              "Backend modules (the Model Manager, the engine drivers, the session, the settings):", ""]
    lines += [f"- `{f}`" for f in m["shared_backend"]]
    lines += ["", "Frontend files its page loads that are not in this zip (the shared top bar, meters and helpers; "
              "for a mode or module, the rest of its page's scripts):", ""]
    lines += [f"- `{f}`" for f in m["shared_frontend"]]
    lines += ["", "## Models (`config.MODEL_TABLE`)", "",
              "Downloaded by `scripts/download_all.py` (`docs/INSTALL_LINUX.md` §3b, §4b and §5). VRAM is what "
              "the Model Manager counts for each.", "",
              "| Key | Job | Model | Engine | VRAM (GB) | Licence |",
              "|---|---|---|---|--:|---|"]
    lines += [f"| `{x['key']}`{' (optional, off in 1.0)' if x['optional'] else ''} | {x['job']} | `{x['model_id']}` | "
              f"{x['engine']} | {x['vram_gb']:.2f} | {x['licence'] or 'see `docs/LICENSES.md`'} |" for x in m["models"]]
    if m["comfyui_files"] or m["recipes_elsewhere"]:
        lines += ["", f"## ComfyUI model files ({len(m['comfyui_files'])}, about {gb:.1f} GB)", "",
                  "From `scripts/download_comfy_models.py --group <group>`: the files its own recipes and code name."
                  + ("" if not m["recipes_elsewhere"] else
                     " It also runs recipes of " + ", ".join(f"`{k}`" for k in m["recipes_elsewhere"])
                     + " through the shared modules above; their files are in that product's manifest "
                     "(`scripts/export_product.py " + m["recipes_elsewhere"][0] + "`)."), "",
                  "| File | Folder | Group | Source | GB | Licence | Used by |", "|---|---|---|---|--:|---|---|"]
        lines += [f"| `{f['name']}` | `{f['folder']}` | {f['group']} | `{f['repo']}`{' (gated)' if f['gated'] else ''} | "
                  f"{f['approx_gb']:.2f} | {f['licence']} | {', '.join(f['used_by'])} |" for f in m["comfyui_files"]]
    if m["node_packs"]:
        lines += ["", "## ComfyUI node packs its recipes use", "",
                  "Installed by `scripts/setup_comfyui_linux.sh` at the commits in `docs/COMFYUI_CUSTOM_NODES.md`.", ""]
        lines += [f"- {p['pack']}: " + ", ".join(f"`{n}`" for n in p["nodes"]) for p in m["node_packs"]]
    lines += ["", "## Engines", ""]
    lines += [f"- `{e['engine']}`: {e['what']}" for e in m["engines"]] or ["- none"]
    lines += ["", "## Licences", ""]
    if m["non_commercial"]:
        lines += ["Non-commercial or restricted, so replace or license them before any commercial use "
                  "(`docs/LICENSES.md`):", ""]
        lines += [f"- {x}" for x in m["non_commercial"]]
    else:
        lines += ["No non-commercial model. The engines' and libraries' licences are in `docs/LICENSES.md`."]
    return "\n".join(lines) + "\n"


# ===========================================================================
# Main
# ===========================================================================


def export(product: Product, out_dir: Path) -> Path:
    files = own_files(product)
    manifest = build_manifest(product, files)
    out_dir.mkdir(parents=True, exist_ok=True)
    top = f"offline_ai_{product.key}"
    path = out_dir / f"{product.key}_{manifest['made']}_{manifest['commit']}.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.write(REPO_ROOT / rel, f"{top}/{rel}")
        zf.writestr(f"{top}/MANIFEST.md", manifest_markdown(manifest))
        zf.writestr(f"{top}/manifest.json", json.dumps(manifest, indent=2) + "\n")
    return path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand over one product as a plain zip (Task 9.3).")
    parser.add_argument("product", nargs="?", help="the product: " + ", ".join(PRODUCTS))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "exports", metavar="DIR",
                        help="where the zip goes (default exports/, gitignored)")
    parser.add_argument("--list", action="store_true", help="list the products and stop")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.list or not args.product:
        for p in PRODUCTS.values():
            print(f"{p.key:18} {p.name} ({p.folder})")
        return 0 if args.list else 2
    product = PRODUCTS.get(args.product)
    if product is None:
        _say(f"unknown product {args.product!r}; choose from {', '.join(PRODUCTS)}")
        return 2
    try:
        path = export(product, args.out.expanduser())
    except SystemExit as exc:
        _say(str(exc))
        return 2
    except OSError as exc:
        _say(f"can't write to {args.out}: {exc}")
        return 2
    _say(f"{product.name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
