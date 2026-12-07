#!/usr/bin/env python
"""check_workflows.py -- validate every ComfyUI recipe against a REAL ComfyUI.

Fetches `/object_info` from a running ComfyUI (or reads a saved JSON dump) and,
for every API-format workflow under backend/products/**/workflows/*.json,
checks without executing anything:

  * every `class_type` exists (a node pack is missing otherwise);
  * every REQUIRED input is present (either a literal or a link);
  * every link points at an existing node and an existing output slot, and
    the output type matches the input type;
  * literal values of COMBO inputs (model filenames, sampler names, enums)
    are among the values this ComfyUI offers -- a missing model file shows
    up here as "not in options";
  * unknown input names (typos / wrong node version).

    python scripts/check_workflows.py                       # ComfyUI on 127.0.0.1:8188
    python scripts/check_workflows.py --object-info dump.json
    python scripts/check_workflows.py --save-object-info dump.json
    python scripts/check_workflows.py --only generate_t2i --only upscale

Exit code 1 when any workflow has an error. Values injected at run time (the
service overwrites prompts, seeds, sizes, input image names) are still checked
as authored, so a LoadImage placeholder filename shows up as a warning, not an
error. Part of Phase 8 Task 8.3 (docs/PROJECT_STATUS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_GLOB = "backend/products/**/workflows/*.json"
# Inputs whose literal value is replaced at run time with an uploaded file.
RUNTIME_FILE_INPUTS = {("LoadImage", "image"), ("VHS_LoadVideo", "video"), ("LoadImageMask", "image")}


def load_object_info(args) -> dict:
    if args.object_info:
        return json.loads(Path(args.object_info).read_text())
    url = f"http://{args.host}:{args.port}/object_info"
    with urllib.request.urlopen(url, timeout=60) as resp:  # localhost only
        info = json.load(resp)
    if args.save_object_info:
        Path(args.save_object_info).write_text(json.dumps(info))
    return info


def _spec_options(spec):
    """Return the list of allowed values for a COMBO input spec, else None."""
    if not isinstance(spec, list) or not spec:
        return None
    kind = spec[0]
    if isinstance(kind, list):  # legacy COMBO: [[opt1, opt2, ...], {...}]
        return kind
    if kind == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options")
    return None


def _spec_type(spec):
    if isinstance(spec, list) and spec:
        return "COMBO" if isinstance(spec[0], list) else spec[0]
    return None


def _types_compatible(want, have) -> bool:
    """Link type check. '*' and V3 template types (COMFY_MATCHTYPE_*,
    COMFY_AUTOGROW_*) accept anything; 'A,B' is a union of accepted types."""
    if not want or not have or want == have or "*" in (want, have):
        return True
    if any(str(t).startswith(("COMFY_MATCHTYPE", "COMFY_AUTOGROW")) for t in (want, have)):
        return True
    if want == "COMBO" and have in ("COMBO", "STRING"):
        return True
    wants = {t.strip() for t in str(want).split(",")}
    haves = {t.strip() for t in str(have).split(",")}
    return bool(wants & haves)


def check_workflow(wf: dict, info: dict) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if "prompt" in wf and isinstance(wf["prompt"], dict):
        wf = wf["prompt"]
    for nid, node in wf.items():
        ctype = node.get("class_type")
        title = (node.get("_meta") or {}).get("title", "")
        where = f"node {nid} {ctype} '{title}'"
        if ctype not in info:
            errors.append(f"{where}: unknown node type (node pack missing?)")
            continue
        spec = info[ctype].get("input", {})
        required = spec.get("required", {}) or {}
        optional = spec.get("optional", {}) or {}
        hidden = spec.get("hidden", {}) or {}
        inputs = node.get("inputs", {}) or {}
        for name in required:
            if name not in inputs:
                errors.append(f"{where}: missing required input '{name}'")
        for name, value in inputs.items():
            ispec = required.get(name, optional.get(name))
            if ispec is None:
                if name not in hidden:
                    warnings.append(f"{where}: input '{name}' is not defined by this node version")
                continue
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                src_id, slot = value
                src = wf.get(src_id)
                if src is None:
                    errors.append(f"{where}: input '{name}' links to missing node {src_id}")
                    continue
                src_info = info.get(src.get("class_type"))
                if src_info is None:
                    continue  # reported on the source node
                outs = src_info.get("output", [])
                if not isinstance(slot, int) or slot >= len(outs):
                    errors.append(f"{where}: input '{name}' uses output {slot} of node {src_id} "
                                  f"({src['class_type']} has {len(outs)})")
                    continue
                want, have = _spec_type(ispec), outs[slot]
                if isinstance(have, list):
                    have = "COMBO"
                if not _types_compatible(want, have):
                    errors.append(f"{where}: input '{name}' expects {want} but node {src_id} "
                                  f"({src['class_type']}) output {slot} is {have}")
                continue
            options = _spec_options(ispec)
            if options is not None and value not in options:
                msg = f"{where}: '{name}'={value!r} not in options"
                if len(options) <= 12:
                    msg += f" {options}"
                if (ctype, name) in RUNTIME_FILE_INPUTS or str(value).startswith("placeholder."):
                    warnings.append(msg + " (replaced at run time)")
                else:
                    errors.append(msg)
    return errors, warnings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--object-info", help="read a saved /object_info JSON instead of a live ComfyUI")
    ap.add_argument("--save-object-info", help="save the fetched /object_info JSON here")
    ap.add_argument("--only", action="append", help="workflow file stem(s) to check")
    ap.add_argument("-q", "--quiet", action="store_true", help="hide warnings")
    args = ap.parse_args(argv)

    info = load_object_info(args)
    files = sorted(REPO_ROOT.glob(WORKFLOW_GLOB))
    if args.only:
        files = [f for f in files if f.stem in args.only]
    bad = 0
    for f in files:
        try:
            wf = json.loads(f.read_text())
        except json.JSONDecodeError as exc:
            print(f"FAIL {f.relative_to(REPO_ROOT)}: invalid JSON ({exc})")
            bad += 1
            continue
        errors, warnings = check_workflow(wf, info)
        status = "FAIL" if errors else "ok  "
        bad += bool(errors)
        print(f"{status} {f.relative_to(REPO_ROOT)}")
        for e in errors:
            print(f"     ERROR {e}")
        if not args.quiet:
            for w in warnings:
                print(f"     warn  {w}")
    print(f"\n{len(files) - bad}/{len(files)} workflows pass against {len(info)} node types")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
