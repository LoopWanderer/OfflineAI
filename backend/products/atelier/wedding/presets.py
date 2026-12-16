"""presets.py -- Wedding plan templates, schema, guest-list CSV, catalogs (Task 6.5).

`01_PROJECT_DESIGN.md` §7.2 item 2 + `dev_phases/PHASE_6_ATELIER.md` Task 6.5.
Wedding is thin ORCHESTRATION over engines that already exist, so this module
holds none of the heavy machinery -- it owns the pure-Python *shapes* the rest
of the sub-module fills:

  1. **The plan schema + templates** -- a "plan" is one of three kinds
     (`checklist` / `timeline` / `budget`), each an ordered list of sections of
     typed items. `PLAN_TEMPLATES` is the section skeleton the VLM is asked to
     fill (`planner.py`) AND the deterministic mock builder uses, so the mock
     produces a coherent, schema-valid plan in the sandbox with no VLM call.
     `validate_plan()` returns path-qualified error strings (empty == valid) --
     the same list is the test oracle AND the text fed back to the VLM on a
     retry (the pattern Language Teacher's course author uses).

  2. **Guest-list CSV in/out** (§7.2 "guest-list CSV in/out") -- `guests_from_csv`
     / `guests_to_csv` round-trip a guest list through a plain CSV (stdlib `csv`),
     tolerant of header case/order and missing columns, so a couple can bring
     their spreadsheet in and take the working copy back out.

  3. **The form catalogs** -- `invite_styles()` / `photo_presets()` /
     `music_presets()` surface `config`'s preset dicts as ordered UI data.

Everything here is pure Python (OS-agnostic, no model, no download), so pytest
exercises it fully in the sandbox.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from backend import config
from backend.products.atelier.wedding import budget

log = logging.getLogger("offline_ai.atelier.wedding.presets")

# The one schema version this module writes + accepts.
SCHEMA_VERSION = 1

KIND_CHECKLIST = "checklist"
KIND_TIMELINE = "timeline"
KIND_BUDGET = "budget"
PLAN_KINDS = tuple(config.WEDDING_PLAN_KINDS)  # ("checklist", "timeline", "budget")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class PresetError(RuntimeError):
    """Base class for everything this module raises."""


class PlanParseError(PresetError, ValueError):
    """A VLM reply / imported string could not be parsed into a JSON object."""


class PlanValidationError(PresetError, ValueError):
    """A plan dict violates the schema. `errors` lists every problem."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) or "invalid plan")


class UnknownPlanKindError(PresetError, ValueError):
    """A plan kind outside `config.WEDDING_PLAN_KINDS`."""


class GuestListError(PresetError, ValueError):
    """A guest-list CSV could not be parsed (bad encoding, too many rows, ...)."""


# ===========================================================================
# The plan templates (the section skeleton the VLM fills / the mock builds)
# ===========================================================================
# Each kind names its ITEM columns (for the schema + the table UI) and a default
# set of sections with representative items, so:
#   * `planner._schema_hint()` shows the model the exact shape to emit, and
#   * `build_mock_plan()` produces a coherent, schema-valid plan with no VLM.
PLAN_TEMPLATES: Dict[str, Dict[str, Any]] = {
    KIND_CHECKLIST: {
        "label": "Checklist",
        "columns": ["task", "due", "done"],
        "sections": [
            {
                "title": "12+ months out",
                "items": [
                    {"task": "Set a budget and a rough guest count", "due": "12 months"},
                    {"task": "Choose and book the ceremony & reception venue", "due": "12 months"},
                    {"task": "Draft the guest list", "due": "11 months"},
                ],
            },
            {
                "title": "6-9 months out",
                "items": [
                    {"task": "Book the caterer, photographer, and music", "due": "9 months"},
                    {"task": "Order invitations and save-the-dates", "due": "8 months"},
                    {"task": "Choose the wedding party and outfits", "due": "7 months"},
                ],
            },
            {
                "title": "1-3 months out",
                "items": [
                    {"task": "Finalize the menu and headcount", "due": "2 months"},
                    {"task": "Confirm the timeline with all vendors", "due": "1 month"},
                    {"task": "Send final invitations and collect RSVPs", "due": "6 weeks"},
                ],
            },
            {
                "title": "Final week",
                "items": [
                    {"task": "Confirm final numbers with the caterer", "due": "1 week"},
                    {"task": "Pack for the honeymoon and rehearse", "due": "3 days"},
                ],
            },
        ],
    },
    KIND_TIMELINE: {
        "label": "Day-of timeline",
        "columns": ["time", "activity"],
        "sections": [
            {
                "title": "Morning",
                "items": [
                    {"time": "9:00 AM", "activity": "Hair and makeup begins"},
                    {"time": "11:30 AM", "activity": "Photographer arrives for getting-ready photos"},
                ],
            },
            {
                "title": "Ceremony",
                "items": [
                    {"time": "1:00 PM", "activity": "Guests arrive and are seated"},
                    {"time": "1:30 PM", "activity": "Ceremony begins"},
                    {"time": "2:00 PM", "activity": "Recessional and family photos"},
                ],
            },
            {
                "title": "Reception",
                "items": [
                    {"time": "3:00 PM", "activity": "Cocktail hour"},
                    {"time": "4:30 PM", "activity": "Grand entrance and first dance"},
                    {"time": "5:00 PM", "activity": "Dinner is served"},
                    {"time": "6:30 PM", "activity": "Toasts and cake cutting"},
                    {"time": "7:00 PM", "activity": "Open dancing"},
                    {"time": "10:00 PM", "activity": "Send-off"},
                ],
            },
        ],
    },
    KIND_BUDGET: {
        "label": "Budget table",
        "columns": ["category", "estimate", "actual", "notes"],
        "sections": [
            {
                "title": "Venue & catering",
                "items": [
                    {"category": "Ceremony & reception venue", "estimate": 8000, "notes": "Includes tables and chairs"},
                    {"category": "Catering & bar", "price": 75, "unit": budget.UNIT_GUEST, "quantity": 120,
                     "estimate": 9000, "notes": "Food, drinks and service"},
                ],
            },
            {
                "title": "Attire & beauty",
                "items": [
                    {"category": "Attire", "estimate": 2500, "notes": "Both outfits and alterations"},
                    {"category": "Hair & makeup", "estimate": 600, "notes": ""},
                ],
            },
            {
                "title": "Vendors",
                "items": [
                    {"category": "Photography & video", "estimate": 4000, "notes": ""},
                    {"category": "Music / DJ", "estimate": 1800, "notes": ""},
                    {"category": "Flowers & decor", "estimate": 2500, "notes": ""},
                ],
            },
            {
                "title": "Other",
                "items": [
                    {"category": "Invitations & stationery", "estimate": 700, "notes": ""},
                    {"category": "Cake & desserts", "estimate": 800, "notes": ""},
                    {"category": "Contingency (10%)", "estimate": 3000, "notes": "Buffer for surprises"},
                ],
            },
        ],
    },
}


def plan_columns(kind: str) -> List[str]:
    """The item columns for `kind` (the table header). Raises for an unknown kind."""
    template = PLAN_TEMPLATES.get(kind)
    if template is None:
        raise UnknownPlanKindError(
            f"unknown plan kind '{kind}' -- must be one of {list(PLAN_KINDS)}"
        )
    return list(template["columns"])


# ===========================================================================
# The plan authoring request
# ===========================================================================


@dataclass
class PlanSpec:
    """The `{kind, couple, date, guest_count, notes}` a plan is authored from.

    `couple` is a display string ("Alex & Sam"); `date` / `guest_count` are
    optional context; `notes` are free-text asks ("outdoor, ~120 guests, tight
    budget") that also seed the KB grounding query."""

    kind: str = config.WEDDING_DEFAULT_PLAN_KIND
    couple: str = ""
    date: str = ""
    guest_count: Optional[int] = None
    notes: str = ""

    def normalized(self) -> "PlanSpec":
        kind = (self.kind or "").strip().lower() or config.WEDDING_DEFAULT_PLAN_KIND
        if kind not in PLAN_KINDS:
            raise UnknownPlanKindError(
                f"unknown plan kind '{self.kind}' -- must be one of {list(PLAN_KINDS)}"
            )
        count: Optional[int] = None
        if self.guest_count is not None:
            try:
                count = max(0, int(self.guest_count))
            except (TypeError, ValueError):
                count = None
        return PlanSpec(
            kind=kind,
            couple=(self.couple or "").strip(),
            date=(self.date or "").strip(),
            guest_count=count,
            notes=(self.notes or "").strip(),
        )

    def title(self) -> str:
        label = PLAN_TEMPLATES[self.kind]["label"]
        who = f" for {self.couple}" if self.couple else ""
        return f"Wedding {label.lower()}{who}"

    def grounding_query(self) -> str:
        parts = [PLAN_TEMPLATES[self.kind]["label"], self.notes]
        return " ".join(p for p in parts if p).strip()


# ===========================================================================
# The schema + validation
# ===========================================================================
# `validate_plan()` walks the structure collecting PATH-QUALIFIED error strings
# ("sections[2].items[0].estimate: ...") rather than raising on the first
# problem, because the whole list is what gets fed back to the VLM on a retry.


def _need_str(value: Any, path: str, errors: List[str], *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        errors.append(f"{path}: must be a string (got {type(value).__name__})")
    elif not allow_empty and not value.strip():
        errors.append(f"{path}: must not be empty")


def _need_number(value: Any, path: str, errors: List[str]) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{path}: must be a number (got {type(value).__name__})")
    elif value < 0:
        errors.append(f"{path}: must be >= 0 (got {value})")


def _validate_item(item: Any, path: str, kind: str, errors: List[str]) -> None:
    if not isinstance(item, dict):
        errors.append(f"{path}: each item must be an object (got {type(item).__name__})")
        return
    if kind == KIND_CHECKLIST:
        _need_str(item.get("task"), f"{path}.task", errors)
        if "due" in item and item["due"] is not None:
            _need_str(item.get("due"), f"{path}.due", errors, allow_empty=True)
        if "done" in item and not isinstance(item.get("done"), bool):
            errors.append(f"{path}.done: must be a boolean when present")
    elif kind == KIND_TIMELINE:
        _need_str(item.get("time"), f"{path}.time", errors)
        _need_str(item.get("activity"), f"{path}.activity", errors)
    elif kind == KIND_BUDGET:
        _need_str(item.get("category"), f"{path}.category", errors)
        if item.get("price") is not None:  # a price per unit (`budget.py`)
            _need_number(item.get("price"), f"{path}.price", errors)
            for field in ("quantity", "hours"):
                if item.get(field) is not None:
                    _need_number(item.get(field), f"{path}.{field}", errors)
        _need_number(item.get("estimate"), f"{path}.estimate", errors)
        if item.get("actual") not in (None, ""):
            _need_number(item.get("actual"), f"{path}.actual", errors)
        if "notes" in item and item["notes"] is not None:
            _need_str(item.get("notes"), f"{path}.notes", errors, allow_empty=True)


def validate_plan(plan: Any) -> List[str]:
    """Return a list of human-readable schema errors for `plan` (empty ==
    valid). Used both as the test oracle and as the retry reprompt text."""
    errors: List[str] = []
    if not isinstance(plan, dict):
        return [f"plan: must be a JSON object (got {type(plan).__name__})"]

    version = plan.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        errors.append(f"schema_version: must be {SCHEMA_VERSION} (got {version!r})")

    kind = plan.get("kind")
    if kind not in PLAN_KINDS:
        errors.append(f"kind: must be one of {list(PLAN_KINDS)} (got {kind!r})")
        return errors  # can't validate items without a known kind

    _need_str(plan.get("title"), "title", errors)

    sections = plan.get("sections")
    if not isinstance(sections, list) or not sections:
        errors.append("sections: must be a non-empty list")
        return errors
    for si, section in enumerate(sections):
        spath = f"sections[{si}]"
        if not isinstance(section, dict):
            errors.append(f"{spath}: each section must be an object")
            continue
        _need_str(section.get("title"), f"{spath}.title", errors)
        items = section.get("items")
        if not isinstance(items, list) or not items:
            errors.append(f"{spath}.items: must be a non-empty list")
            continue
        for ii, item in enumerate(items):
            _validate_item(item, f"{spath}.items[{ii}]", kind, errors)
    return errors


# ---------------------------------------------------------------------------
# Normalization + derived summary (ids, budget totals, item counts)
# ---------------------------------------------------------------------------


def normalize_plan(plan: Dict[str, Any], spec: Optional[PlanSpec] = None) -> Dict[str, Any]:
    """Return a copy of `plan` with a `schema_version`, a plan `id`, and stable
    per-section/per-item `index`es baked in, so the frontend + CSV/edit layers
    can address anything. Assumes `plan` already validated. Budget plans also get
    a computed `summary` (totals) that the table footer shows, and lose the sum
    beside a line whose estimate somebody has changed by hand."""
    out = json.loads(json.dumps(plan))  # deep copy, plain JSON only
    out.setdefault("schema_version", SCHEMA_VERSION)
    out["id"] = out.get("id") or f"wplan-{uuid.uuid4().hex[:12]}"
    if spec is not None:
        out.setdefault("couple", spec.couple)
        out.setdefault("date", spec.date)
    kind = out.get("kind")
    for si, section in enumerate(out.get("sections", [])):
        section["index"] = si
        for ii, item in enumerate(section.get("items", [])):
            item["index"] = ii
            if kind == KIND_CHECKLIST:
                item.setdefault("done", False)
            elif kind == KIND_BUDGET and not budget.still_adds_up(item):
                for field in budget.SUM_FIELDS:
                    item.pop(field, None)
    out["summary"] = plan_summary_stats(out)
    return out


def plan_summary_stats(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Derived counts/totals for the plan footer + list card. Budget plans get
    `total_estimate` / `total_actual`; checklists get `done`/`total`."""
    kind = plan.get("kind")
    sections = plan.get("sections", [])
    item_count = sum(len(s.get("items", [])) for s in sections)
    stats: Dict[str, Any] = {"section_count": len(sections), "item_count": item_count}
    if kind == KIND_BUDGET:
        est = 0.0
        actual = 0.0
        for section in sections:
            for item in section.get("items", []):
                est += float(item.get("estimate") or 0)
                actual += float(item.get("actual") or 0)
        stats["total_estimate"] = round(est, 2)
        stats["total_actual"] = round(actual, 2)
    if kind == KIND_CHECKLIST:
        done = 0
        for section in sections:
            for item in section.get("items", []):
                if item.get("done"):
                    done += 1
        stats["done"] = done
    return stats


def plan_summary(plan: Dict[str, Any]) -> Dict[str, Any]:
    """A compact card for the plan-list UI (no section bodies)."""
    return {
        "id": plan.get("id"),
        "kind": plan.get("kind"),
        "title": plan.get("title"),
        "couple": plan.get("couple", ""),
        "date": plan.get("date", ""),
        "summary": plan.get("summary") or plan_summary_stats(plan),
    }


# ---------------------------------------------------------------------------
# Export / import (keep a plan across restarts -- the app stays ephemeral)
# ---------------------------------------------------------------------------


def plan_to_json(plan: Dict[str, Any]) -> str:
    """Serialize a plan to a pretty JSON string for download."""
    return json.dumps(plan, indent=2, ensure_ascii=False)


def plan_from_json(text: str) -> Dict[str, Any]:
    """Parse + VALIDATE an imported plan JSON string, returning a normalized
    plan (fresh id). Raises `PlanParseError` / `PlanValidationError`."""
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise PlanParseError(f"not valid JSON: {exc}") from exc
    if isinstance(raw, dict):
        raw.pop("id", None)  # re-key on import so two imports don't collide
    errors = validate_plan(raw)
    if errors:
        raise PlanValidationError(errors)
    return normalize_plan(raw)


# ===========================================================================
# Reply parsing (tolerant JSON extraction from a VLM reply)
# ===========================================================================

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


def parse_plan_json(text: str) -> Dict[str, Any]:
    """Extract a JSON object from a (possibly fenced or chatty) VLM reply. Tries,
    in order: the whole string, a ```json fenced block, and the span from the
    first '{' to the last '}'. Raises `PlanParseError`."""
    candidates: List[str] = []
    stripped = (text or "").strip()
    if stripped:
        candidates.append(stripped)
    fence = _FENCE_RE.search(text or "")
    if fence:
        candidates.append(fence.group(1).strip())
    start, end = (text or "").find("{"), (text or "").rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    raise PlanParseError(
        "could not find a JSON object in the model reply (the model must return "
        "strict JSON, not prose)"
    )


# ===========================================================================
# The deterministic mock plan (sandbox demo content)
# ===========================================================================


def build_mock_plan(spec: PlanSpec, *, grounded: bool = False) -> Dict[str, Any]:
    """Deterministically build a coherent, schema-valid plan for `spec` from
    `PLAN_TEMPLATES` (sandbox content). Real, couple-specific prose needs the
    real VLM (a Phase-8 ledger row). When `grounded`, a note is folded into the
    title so the grounded path is observable in mock mode too."""
    spec = spec.normalized()
    template = PLAN_TEMPLATES[spec.kind]
    sections = json.loads(json.dumps(template["sections"]))  # deep copy

    if spec.kind == KIND_BUDGET and spec.guest_count:
        for section in sections:
            for item in section["items"]:
                if item.get("unit") == budget.UNIT_GUEST:
                    item["quantity"] = spec.guest_count
                    item["estimate"] = item["price"] * spec.guest_count

    # Weave the couple's notes into the first section title so a caller can see
    # the spec flowed through even in the deterministic mock.
    if spec.notes and sections:
        first = sections[0]
        first["title"] = f"{first['title']} — {spec.notes[:60]}"

    plan = {
        "schema_version": SCHEMA_VERSION,
        "kind": spec.kind,
        "title": spec.title() + (" (grounded)" if grounded else ""),
        "couple": spec.couple,
        "date": spec.date,
        "sections": sections,
    }
    return plan


# ===========================================================================
# Guest-list CSV in/out (§7.2 "guest-list CSV in/out")
# ===========================================================================
# A guest is a dict over these columns; `guests_from_csv` maps the input header
# case-insensitively (tolerant of order + missing columns) and `guests_to_csv`
# writes them back in this order, so a couple's spreadsheet round-trips.
GUEST_COLUMNS = ("name", "email", "party_size", "rsvp", "meal", "table", "notes")
_GUEST_ALIASES = {
    "name": "name", "guest": "name", "full name": "name", "guest name": "name",
    "email": "email", "e-mail": "email", "email address": "email",
    "party_size": "party_size", "party size": "party_size", "party": "party_size",
    "count": "party_size", "seats": "party_size", "# guests": "party_size",
    "rsvp": "rsvp", "response": "rsvp", "status": "rsvp", "attending": "rsvp",
    "meal": "meal", "meal choice": "meal", "menu": "meal", "entree": "meal",
    "table": "table", "table #": "table", "table number": "table", "seat": "table",
    "notes": "notes", "note": "notes", "comments": "notes",
}
_RSVP_VALUES = ("pending", "yes", "no", "maybe")


def _blank_guest() -> Dict[str, Any]:
    return {
        "name": "", "email": "", "party_size": 1,
        "rsvp": "pending", "meal": "", "table": "", "notes": "",
    }


def _coerce_party_size(value: Any) -> int:
    try:
        n = int(str(value).strip() or "1")
    except (TypeError, ValueError):
        return 1
    return max(1, n)


def _coerce_rsvp(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in _RSVP_VALUES:
        return text
    if text in ("attending", "accept", "accepted", "y", "true", "1"):
        return "yes"
    if text in ("declined", "decline", "regrets", "n", "false", "0"):
        return "no"
    return "pending" if not text else text


def guests_from_csv(text: str) -> List[Dict[str, Any]]:
    """Parse a guest-list CSV string into a list of guest dicts. Tolerant of
    header case/order and missing columns; a header row is required. Raises
    `GuestListError` past `config.WEDDING_MAX_GUESTS` rows or on unreadable CSV."""
    if not (text or "").strip():
        return []
    try:
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
    except csv.Error as exc:
        raise GuestListError(f"could not parse the CSV: {exc}") from exc
    if not rows:
        return []
    header = [(_GUEST_ALIASES.get((h or "").strip().lower())) for h in rows[0]]
    if not any(col == "name" for col in header):
        raise GuestListError(
            "the CSV needs a header row with at least a 'name' column "
            f"(recognized columns: {', '.join(GUEST_COLUMNS)})"
        )
    guests: List[Dict[str, Any]] = []
    for row in rows[1:]:
        if not any((cell or "").strip() for cell in row):
            continue  # skip blank lines
        guest = _blank_guest()
        for col_name, cell in zip(header, row):
            if col_name is None:
                continue
            value = (cell or "").strip()
            if col_name == "party_size":
                guest["party_size"] = _coerce_party_size(value)
            elif col_name == "rsvp":
                guest["rsvp"] = _coerce_rsvp(value)
            else:
                guest[col_name] = value
        if not guest["name"]:
            continue  # a row with no name is not a guest
        guests.append(guest)
        if len(guests) > config.WEDDING_MAX_GUESTS:
            raise GuestListError(
                f"the guest list is too large (> {config.WEDDING_MAX_GUESTS} rows)"
            )
    return guests


def guests_to_csv(guests: Sequence[Dict[str, Any]]) -> str:
    """Serialize a guest list back to a CSV string (the canonical column order),
    so the couple can export the working copy."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(GUEST_COLUMNS)
    for guest in guests:
        g = {**_blank_guest(), **(guest if isinstance(guest, dict) else {})}
        writer.writerow([g.get(col, "") for col in GUEST_COLUMNS])
    return buffer.getvalue()


def guest_list_stats(guests: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Headcount summary for the UI: rows + total heads (sum of party sizes) +
    RSVP breakdown."""
    rsvp: Dict[str, int] = {value: 0 for value in _RSVP_VALUES}
    heads = 0
    for guest in guests:
        if not isinstance(guest, dict):
            continue
        heads += _coerce_party_size(guest.get("party_size", 1))
        status = _coerce_rsvp(guest.get("rsvp", "pending"))
        rsvp[status] = rsvp.get(status, 0) + 1
    return {"rows": len(guests), "heads": heads, "rsvp": rsvp}


# ===========================================================================
# Form catalogs (surface config's preset dicts as ordered UI data)
# ===========================================================================


def invite_styles() -> List[Dict[str, Any]]:
    """The invitation style catalog for the form (pure data)."""
    return [
        {"id": sid, "name": s["name"], "overlay": s["overlay"]}
        for sid, s in config.WEDDING_INVITE_STYLES.items()
    ]


def photo_presets() -> List[Dict[str, Any]]:
    """The photo-tool preset catalog for the form (pure data)."""
    return [
        {
            "id": pid,
            "name": p["name"],
            "description": p["description"],
            "base_independent": p["base_independent"],
        }
        for pid, p in config.WEDDING_PHOTO_PRESETS.items()
    ]


def music_presets() -> List[Dict[str, Any]]:
    """The music preset catalog for the form (pure data)."""
    return [
        {
            "id": mid,
            "name": m["name"],
            "instrumental": m["instrumental"],
            "duration_s": m["duration_s"],
        }
        for mid, m in config.WEDDING_MUSIC_PRESETS.items()
    ]


def plan_kinds() -> List[Dict[str, Any]]:
    """The plan-kind catalog for the form (pure data)."""
    return [
        {"id": kind, "label": PLAN_TEMPLATES[kind]["label"], "columns": PLAN_TEMPLATES[kind]["columns"]}
        for kind in PLAN_KINDS
    ]
