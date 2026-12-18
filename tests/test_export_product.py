"""Task 9.3: scripts/export_product.py hands over one product as a plain zip.

The export runs in mock mode here like anywhere: it reads the repository and
writes one zip, so nothing needs the card.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

_SPEC = importlib.util.spec_from_file_location("export_product", _REPO_ROOT / "scripts" / "export_product.py")
export_product = importlib.util.module_from_spec(_SPEC)
sys.modules["export_product"] = export_product
_SPEC.loader.exec_module(export_product)  # type: ignore[union-attr]

PRODUCTS = export_product.PRODUCTS
STAGING = PRODUCTS["virtual_staging"]
TOP = "offline_ai_virtual_staging"

# What every product page loads from the shared shell.
SHELL = {"frontend/css/style.css", "frontend/js/api.js", "frontend/js/resource_meter.js",
         "frontend/js/release_vram.js", "frontend/js/job_cancel.js", "frontend/js/session_wipe.js"}


def _parent(product):
    """The product whose folder holds this one (Image Studio for Virtual Staging), or None."""
    return next((p for p in PRODUCTS.values()
                 if p.key != product.key and product.folder.startswith(p.folder + "/")), None)


def _status():
    """git status (caches aside), and what the default exports/ folder holds."""
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(_REPO_ROOT),
                            capture_output=True, text=True, check=True).stdout
    exports = _REPO_ROOT / "exports"
    return status, sorted(p.name for p in exports.iterdir()) if exports.is_dir() else None


@pytest.fixture(scope="module")
def staging(tmp_path_factory):
    out = tmp_path_factory.mktemp("exports")
    before = _status()
    assert export_product.main(["virtual_staging", "--out", str(out)]) == 0
    after = _status()
    [path] = list(out.glob("virtual_staging_*.zip"))
    with zipfile.ZipFile(path) as zf:
        data = {name: zf.read(name) for name in zf.namelist()}
    manifest = json.loads(data[f"{TOP}/manifest.json"])
    return {"path": path, "data": data, "manifest": manifest, "status": (before, after),
            "markdown": data[f"{TOP}/MANIFEST.md"].decode("utf-8")}


# ---------------------------------------------------------------------------
# The products
# ---------------------------------------------------------------------------


def test_every_product_s_folder_page_and_scripts_are_committed():
    for product in PRODUCTS.values():
        files = export_product.own_files(product)  # stops on a file that isn't committed
        assert any(f.startswith(product.folder + "/") for f in files), product.key
        assert set(product.pages) | set(product.scripts) <= set(files), product.key


def test_every_product_page_is_exported_and_every_script_it_loads_is_in_an_export():
    pages = {p.name for p in (_REPO_ROOT / "frontend" / "pages").glob("*.html")}
    assert pages - {Path(page).name for p in PRODUCTS.values() for page in p.pages} == {"dev_chat.html"}
    for product in PRODUCTS.values():
        parent = _parent(product)
        allowed = SHELL | (set(parent.scripts) if parent else set())
        assert set(export_product.shared_frontend(product)) <= allowed, product.key
        if parent is None:
            # a whole page: the zip holds every script it loads but the shell
            assert set(export_product.shared_frontend(product)) <= SHELL, product.key


def test_every_engine_of_the_model_table_is_described():
    config = export_product.load_config()
    assert {spec.engine for spec in config.MODEL_TABLE.values()} <= set(export_product.ENGINES)


# ---------------------------------------------------------------------------
# One export: Virtual Staging
# ---------------------------------------------------------------------------


def test_an_export_holds_the_product_s_committed_files_under_one_folder(staging):
    names = set(staging["data"])
    assert all(n.startswith(TOP + "/") for n in names)
    files = {n[len(TOP) + 1:] for n in names} - {"MANIFEST.md", "manifest.json"}
    assert files == set(export_product.own_files(STAGING))
    assert {f for f in files if f.startswith(STAGING.folder + "/")} == set(export_product.tracked([STAGING.folder]))
    assert {"backend/products/image_studio/virtual_staging/service.py",
            "backend/products/image_studio/virtual_staging/workflows/furnish.json",
            "frontend/pages/image_studio.html", "frontend/js/image_studio.js",
            "frontend/js/vendor/three/three.min.js"} <= files
    assert not [f for f in files if f.endswith(".pyc") or "__pycache__" in f]
    assert staging["path"].name.startswith(f"virtual_staging_{staging['manifest']['made']}_")


def test_an_export_changes_nothing_in_the_repository(staging):
    before, after = staging["status"]
    assert before == after


def test_the_manifest_lists_every_file_with_its_size_and_checksum(staging):
    listed = {f["path"]: f for f in staging["manifest"]["files"]}
    assert set(listed) == {n[len(TOP) + 1:] for n in staging["data"]} - {"MANIFEST.md", "manifest.json"}
    for path, entry in listed.items():
        body = staging["data"][f"{TOP}/{path}"]
        assert entry["bytes"] == len(body) and entry["sha256"] == hashlib.sha256(body).hexdigest(), path


def test_the_manifest_says_what_the_product_needs_from_the_rest_of_the_app(staging):
    m = staging["manifest"]
    routes = {(r["methods"], r["path"]) for r in m["api_routes"]}
    assert ("POST", "/api/image_studio/staging/furnish") in routes
    assert all(path.startswith("/api/image_studio/staging/") for _, path in routes)
    assert {"backend/comfy_driver.py", "backend/model_manager.py", "backend/config.py",
            "backend/products/image_studio/service.py"} <= set(m["shared_backend"])
    assert SHELL <= set(m["shared_frontend"])
    assert {"image_inpaint", "image_place", "image_structure", "vlm"} <= {x["key"] for x in m["models"]}
    assert [e["engine"] for e in m["engines"]] == ["comfy", "vlm"]
    comfy = {f["name"]: f for f in m["comfyui_files"]}
    assert "furnish.json" in comfy["flux1-dev-Q5_K_S.gguf"]["used_by"]
    # a preprocessor named in a recipe counts as its checkpoint
    assert comfy["depth_anything_v2_vitl.pth"]["licence"] == "CC-BY-NC-4.0"
    assert "UnetLoaderGGUF" in {n for p in m["node_packs"] if p["pack"] == "ComfyUI-GGUF" for n in p["nodes"]}
    assert m["recipes_elsewhere"] == ["image_studio"]
    assert any("FLUX.1-dev Non-Commercial" in x for x in m["non_commercial"])


def test_the_manifest_reads_on_its_own(staging):
    text = staging["markdown"]
    for heading in ("# Virtual Staging: hand-over", "## How to put it in place", "## Its files (",
                    "## Its API routes (", "## What it needs from the rest of the app", "## Models",
                    "## ComfyUI model files (", "## ComfyUI node packs its recipes use", "## Engines", "## Licences"):
        assert heading in text, heading
    assert f"commit `{staging['manifest']['commit']}`" in text
    assert "a mode of the Image Studio page" in text
    assert "`scripts/export_product.py image_studio`" in text


# ---------------------------------------------------------------------------
# Products without recipes, and the helpers
# ---------------------------------------------------------------------------


def test_a_product_without_recipes_has_no_comfyui_section_and_marks_its_optional_packs():
    kb = PRODUCTS["knowledge_base"]
    m = export_product.build_manifest(kb, export_product.own_files(kb))
    assert m["comfyui_files"] == [] and m["node_packs"] == [] and m["recipes_elsewhere"] == []
    assert "## ComfyUI" not in export_product.manifest_markdown(m)
    optional = {x["key"]: x["optional"] for x in m["models"]}
    assert optional["colqwen"] and optional["siglip"] and not optional["embeddings"]
    assert [x for x in m["non_commercial"] if x.startswith("vidore/colqwen")]
    routes = {(r["methods"], r["path"]) for r in m["api_routes"]}
    # the add and file routers are included in the Knowledge Base's own, so they take its prefix
    assert {("GET", "/api/kb/list"), ("POST", "/api/kb/add"), ("GET", "/api/kb/file/{doc_id:path}")} <= routes


def test_a_model_of_two_repos_gets_its_licence():
    audio = PRODUCTS["audio_studio"]
    m = export_product.build_manifest(audio, export_product.own_files(audio))
    higgs = next(x for x in m["models"] if x["key"] == "tts_emotional")
    assert higgs["licence"] == "Boson Higgs Audio 2 Community License" and higgs["optional"]
    assert any(x.endswith("Coqui Public Model License (non-commercial)") for x in m["non_commercial"])


def test_licence_names_merge_only_when_one_starts_with_the_other():
    assert export_product.merge_licences(
        ["FLUX.1-dev Non-Commercial", "FLUX.1-dev Non-Commercial License", "MIT", ""]) == \
        ["FLUX.1-dev Non-Commercial License", "MIT"]
    assert export_product.merge_licences(["Boson Higgs Audio 2 Community License"]) == \
        ["Boson Higgs Audio 2 Community License"]


def test_a_preprocessor_stands_for_its_checkpoints():
    assert export_product.files_named(["LineArtPreprocessor", "ae.safetensors"]) == \
        {"sk_model.pth", "sk_model2.pth", "ae.safetensors"}
    entries = {e.name for e in export_product.comfy_entries()}
    for files in export_product.PREPROCESSOR_FILES.values():
        assert set(files) <= entries


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def test_list_shows_every_product(capsys):
    assert export_product.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(key in out for key in PRODUCTS)


def test_no_product_or_an_unknown_one_exits_2_and_writes_nothing(tmp_path, capsys):
    assert export_product.main(["--out", str(tmp_path)]) == 2
    assert export_product.main(["pictures", "--out", str(tmp_path)]) == 2
    assert "unknown product 'pictures'" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_a_page_script_that_isn_t_committed_stops_the_export(tmp_path, monkeypatch, capsys):
    text_hub = PRODUCTS["text_hub"]
    broken = export_product.Product("broken", "Broken", text_hub.folder, text_hub.pages,
                                    text_hub.scripts + ("frontend/js/not_committed.js",))
    monkeypatch.setitem(export_product.PRODUCTS, "broken", broken)
    assert export_product.main(["broken", "--out", str(tmp_path)]) == 2
    assert "not committed" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_an_out_folder_that_can_t_be_written_exits_2(tmp_path, capsys):
    blocker = tmp_path / "a_file"
    blocker.write_text("not a folder", encoding="utf-8")
    assert export_product.main(["text_hub", "--out", str(blocker / "exports")]) == 2
    assert "can't write to" in capsys.readouterr().out


def test_exports_are_kept_out_of_git():
    lines = (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "exports/" in lines


# ---------------------------------------------------------------------------
# The product READMEs, checked against the code (Task 9.3)
# ---------------------------------------------------------------------------


def _readmes():
    return sorted(f for f in export_product.tracked(["backend/products", "backend/knowledge_base"])
                  if f.endswith("README.md"))


def test_every_product_readme_names_the_models_its_code_loads():
    config = export_product.load_config()
    for product in PRODUCTS.values():
        text = (_REPO_ROOT / product.folder / "README.md").read_text(encoding="utf-8")
        keys = export_product.model_keys(export_product.own_files(product), config)
        assert keys, product.key
        assert not [k for k in keys if f"`{k}`" not in text], product.key


def test_every_api_path_a_readme_names_is_served():
    import re
    with contextlib.redirect_stdout(io.StringIO()):
        from backend.main import app

    def norm(path):
        return re.sub(r"\{[^}]*\}", "{}", path.rstrip("/"))

    served = {norm(path) for path, _ in export_product.app_routes(app.routes)}
    for readme in _readmes():
        text = (_REPO_ROOT / readme).read_text(encoding="utf-8")
        for path in re.findall(r"/api/[A-Za-z0-9_/.:\-]+(?:\{[^}]*\}[A-Za-z0-9_/.:\-]*)*", text):
            path = norm(path.rstrip(".,;:"))
            # a path may also stand for the routes under it ("/api/kb/...")
            assert path in served or any(s.startswith(path.rstrip(".") + "/") for s in served), (readme, path)
