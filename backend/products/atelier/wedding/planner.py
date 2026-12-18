"""planner.py -- the VLM plans the wedding (Task 6.5).

`01_PROJECT_DESIGN.md` §7.2 item 2 + `dev_phases/PHASE_6_ATELIER.md` Task 6.5:
"Planner -- VLM chat + generated checklists/timelines/budget tables from
`presets.py` templates (guest-list CSV in/out; grounded on the KB so users can
add vendor PDFs/quotes)". This module is the *authoring* half of the Planner tab;
it owns two paths, both thin orchestration over engines that already exist:

  1. **Generated plans** -- the VLM fills a `presets.PLAN_TEMPLATES` skeleton into
     a schema-valid checklist / timeline / budget (`presets.validate_plan`), with
     the same parse -> validate -> auto-retry loop Language Teacher uses, and
     KB grounding of the couple's notes (§7.2 "grounded on the KB"). Behind the
     mock/real split (`dev_phases/01_SANDBOX_WORKFLOW.md` §2):

       * ``VLMPlanAuthor`` (REAL): prompts the shared `vlm.ChatClient`, parses,
         validates, and auto-retries on a schema violation with the error in the
         reprompt (up to `config.WEDDING_PLAN_MAX_RETRIES`). Pure Python over the
         frozen ChatClient interface, so pytest drives it with a stub client
         (malformed-then-valid exercises the retry).
       * ``MockPlanAuthor`` (sandbox default): builds a coherent, schema-valid
         plan deterministically from the template, so the whole tab runs end to
         end with no VLM. Authoring QUALITY is a Phase-8 ledger row.

  2. **Planner chat** -- `build_chat_messages()` assembles the wedding-planner
     persona + the couple's message, grounded on the shared KB; the service
     streams the reply with the Phase-0 `vlm.sse_token_stream` plumbing. Grounding
     reuses Text Hub's `kb_client.ground()` -- Wedding keeps no index of its own.

VRAM discipline: the VLM is the only engine the Planner tab loads, under
Wedding's OWN product-scope (`config.WEDDING_PRODUCT_ID`); `acquire_vlm()` swaps
out any resident SIBLING (a Flux/edit/music/TTS engine left by another tab)
first, so the Model Manager never shows two Wedding engines co-resident (§7.1).
The unload/load lines it logs are the "engine hand-offs" evidence.

All Python is OS-agnostic; no model file is ever downloaded here.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend import config, model_manager, vlm
from backend.products.atelier.wedding import budget, choices, left_over, names, tables
from backend.products.atelier.wedding import presets as pr

log = logging.getLogger("offline_ai.atelier.wedding.planner")

PRODUCT_ID = config.WEDDING_PRODUCT_ID


class PlannerError(RuntimeError):
    """Base class for everything this module raises."""


# ===========================================================================
# Engine acquisition -- the VLM only, swapping out any resident sibling first
# ===========================================================================


def acquire_vlm(*, manager=None, product_id: Optional[str] = None) -> dict:
    """Make the VLM the ONLY Wedding engine resident under `product_id`,
    unloading any resident SIBLING from `WEDDING_ENGINE_KEYS` first (the
    within-product swap the Model Manager's one-PRODUCT rule does not cover --
    a Flux/edit/music engine left by another Wedding tab). Returns
    the post-acquire status. The single choke point that keeps the Planner's VLM
    from ever co-residing with another Wedding engine beyond budget."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    target_key = config.WEDDING_VLM_KEY
    status = manager.status()
    loaded = set(status["loaded_models"])
    resident_others = loaded & (set(config.WEDDING_ENGINE_KEYS) - {target_key})
    if status["active_product"] == product_id and resident_others:
        log.info(
            "Wedding: swapping engine -- unloading %s before loading '%s' "
            "(one engine at a time, §7.1)",
            sorted(resident_others), target_key,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [target_key])


# ===========================================================================
# KB grounding (reuses Text Hub's grounding -- Wedding keeps no index)
# ===========================================================================


def ground_query(query: str) -> Tuple[str, List[dict]]:
    """Ground `query` on the shared KB, returning `(context_block, sources)`. An
    empty/irrelevant KB is a transparent no-op (`("", [])`). Reuses Text Hub's
    `kb_client.ground()` (§7.2 "grounded on the KB so users can add vendor PDFs/
    quotes")."""
    query = (query or "").strip()
    if not query:
        return "", []
    # Import lazily so a bare `planner` import (schema/author tests) does not pull
    # the KB/embedding stack.
    from backend.products.text_hub import kb_client

    result = kb_client.ground(
        query,
        budget_tokens=config.WEDDING_KB_BUDGET_TOKENS,
        k=config.WEDDING_KB_QUERY_K,
        min_score=config.WEDDING_KB_MIN_SCORE,
        max_images=0,  # planning is text-only; never attach KB images
    )
    if not result.grounded:
        return "", []
    log.info(
        "wedding planner: grounded on %d KB source(s): %s",
        len(result.sources), ", ".join(result.source_names()),
    )
    return result.context_block, result.source_payload


# ===========================================================================
# The plan authoring prompt + parse
# ===========================================================================

_SYSTEM_PROMPT = (
    "You are an expert wedding planner. You turn a couple's brief into a clean, "
    "well-structured plan and you output ONLY strict, valid JSON -- no markdown, "
    "no code fences, no commentary before or after the JSON object."
)


def _schema_hint(spec: pr.PlanSpec) -> str:
    """A compact, model-facing description of the required JSON shape for this
    plan kind, drawn from `presets.PLAN_TEMPLATES` so the prompt and the schema
    never drift."""
    kind = spec.kind
    columns = pr.plan_columns(kind)
    per_section = "2-8"
    if kind == pr.KIND_CHECKLIST:
        item_shape = (
            '{"task":"<what to do>","due":"<when, e.g. \'6 months\'>","done":false}'
        )
    elif kind == pr.KIND_TIMELINE:
        item_shape = '{"time":"<e.g. 1:30 PM>","activity":"<what happens>"}'
    else:  # budget: the app multiplies and adds up (`budget.py`)
        columns = ["category", "price", "unit", "quantity"]
        per_section = "1-6"
        item_shape = (
            '{"category":"<line item>","price":<price of ONE unit>,'
            '"unit":"guest|table|hour|piece|total","quantity":<how many units>,'
            '"notes":"<optional>"}'
        )
    hint = (
        "Return a single JSON object with this exact shape:\n"
        "{\n"
        f'  "schema_version": {pr.SCHEMA_VERSION},\n'
        f'  "kind": "{kind}",\n'
        f'  "title": "{spec.title()}",\n'
        '  "sections": [\n'
        '    {"title":"<section heading>","items":[\n'
        f"      {item_shape}\n"
        "    ]}\n"
        "  ]\n"
        "}\n"
        f"The plan is a wedding {pr.PLAN_TEMPLATES[kind]['label'].lower()}. Group "
        f"items into 3-6 sensible sections, each with {per_section} items. Every item MUST "
        f"carry these fields: {columns}. Keep entries concise and practical."
    )
    return hint + ("\n\n" + _budget_rules(spec) if kind == pr.KIND_BUDGET else "")


def _budget_rules(spec: pr.PlanSpec) -> str:
    """How a budget line is counted. Stands at the very end of the prompt, after
    the offers, with the number of guests in it (KI-241: named only at the top,
    it was forgotten by the time the prices were written down)."""
    guests = budget.guests_of(spec.guest_count, spec.notes)
    if guests:
        who = (
            f"{guests} guests come. That is about {budget.tables_for(guests)} table(s) of "
            f"{config.WEDDING_GUESTS_PER_TABLE}, unless the couple says otherwise."
        )
    else:
        who = "Nobody has said how many guests come: assume a number and name it in the notes."
    everyone = guests or "all"
    return (
        "How to count:\n"
        f"- {who}\n"
        "- Don't multiply or add up anything yourself; the app does that. \"price\" is the price of ONE "
        "unit, exactly as the offer gives it.\n"
        f"- A price per guest, person or head: \"unit\":\"guest\" and \"quantity\" = the guests who take it "
        f"(normally {everyone}).\n"
        "- A price for each table, or for something that stands on every table: \"unit\":\"table\" and "
        "\"quantity\" = the number of tables. A price for each piece: \"unit\":\"piece\".\n"
        "- People paid by the hour: \"unit\":\"hour\", \"quantity\" = how many people, and also "
        "\"hours\":<hours each of them works>.\n"
        "- A price for the whole thing, such as a quote's total: \"unit\":\"total\",\"quantity\":1.\n"
        "- \"category\" says what the line is, such as the dinner, the cake or the flowers on the tables. The "
        "name of a supplier goes into the notes.\n"
        "- An offer or a price list is something to choose from; don't copy every line of it. Of several "
        "kinds of the same thing take one, the one that suits the couple, and name the other in the notes. "
        f"Each guest eats one menu, so the guests on all menus together are {everyone}. Leave out a "
        "children's or special menu unless the couple says that somebody needs it.\n"
        "- Use the prices of the offers where there are any. For anything else that a wedding needs, "
        "estimate, and write \"estimate\" in the notes."
    )


def build_authoring_messages(
    spec: pr.PlanSpec,
    *,
    grounding_context: str = "",
    previous_errors: Optional[Sequence[str]] = None,
    previous_plan: str = "",
    doubts: Optional[Sequence[str]] = None,
) -> List[dict]:
    """The chat messages that ask the VLM to author the plan. `grounding_context`
    (from the shared KB, when notes were supplied) is injected before the schema
    so the model grounds on the couple's documents. On a retry, `previous_errors`
    is injected so the model corrects exactly what failed. `doubts` (with the
    `previous_plan` they are about) asks for a valid plan to be looked at again."""
    user = f"Create a wedding {pr.PLAN_TEMPLATES[spec.kind]['label'].lower()}"
    if spec.couple:
        user += f" for {spec.couple}"
    if spec.date:
        user += f", wedding date {spec.date}"
    if spec.guest_count:
        user += f", about {spec.guest_count} guests"
    user += ".\n\n"
    if spec.notes:
        user += f"The couple's asks and constraints:\n{spec.notes}\n\n"
    if grounding_context:
        user += (
            "Relevant context retrieved from the couple's Knowledge Base (prefer "
            "this where it is relevant -- e.g. real vendor quotes -- and stay "
            f"faithful to it):\n{grounding_context}\n\n"
        )
    user += _schema_hint(spec)
    if previous_errors:
        joined = "\n".join(f"- {e}" for e in previous_errors)
        user += (
            "\n\nYour previous reply did NOT satisfy the schema. Fix every one of "
            "these problems and return corrected STRICT JSON only:\n" + joined
        )
    if doubts:
        joined = "\n".join(f"- {d}" for d in doubts)
        user += (
            f"\n\nThis is the plan so far:\n{previous_plan}\n\n"
            "Look at these lines again. Correct what is wrong, keep what is right, and return the whole "
            f"plan as STRICT JSON:\n{joined}"
        )
    return [
        vlm.make_text_message("system", _SYSTEM_PROMPT),
        vlm.make_text_message("user", user),
    ]


# ===========================================================================
# The authors (mock / real split, chosen by component_mode("vlm"))
# ===========================================================================


class VLMPlanAuthor:
    """The REAL author: prompt the VLM, parse, validate, auto-retry on a schema
    violation with the error in the reprompt, then normalize. Written now, run
    against the real Qwen-VL in Phase 8 -- but the whole loop is pure Python over
    the frozen `vlm.ChatClient`, so pytest exercises it with a stub client
    (including the malformed-then-valid retry path)."""

    backend = "real"

    def __init__(
        self,
        client: Optional["vlm.ChatClient"] = None,
        *,
        max_retries: Optional[int] = None,
    ) -> None:
        self._client = client
        self._max_retries = (
            config.WEDDING_PLAN_MAX_RETRIES if max_retries is None else int(max_retries)
        )

    def _resolve_client(self) -> "vlm.ChatClient":
        return self._client if self._client is not None else vlm.get_client()

    async def author(self, spec: pr.PlanSpec, *, grounding_context: str = "") -> Dict[str, Any]:
        spec = spec.normalized()
        client = self._resolve_client()
        errors: List[str] = []
        last_reason = "no reply"
        for attempt in range(self._max_retries + 1):
            messages = build_authoring_messages(
                spec,
                grounding_context=grounding_context,
                previous_errors=errors if attempt else None,
            )
            reply = await client.chat(messages, max_tokens=3072, temperature=0.4)
            try:
                raw = self._read(reply, spec, grounding_context)
            except pr.PlanParseError as exc:
                errors = [str(exc)]
                last_reason = str(exc)
                log.warning(
                    "plan authoring attempt %d: unparseable reply (%s) -- retrying",
                    attempt + 1, exc,
                )
                continue
            errors = pr.validate_plan(raw)
            if spec.kind == pr.KIND_BUDGET:  # the model is asked for a price, never for an estimate
                errors = list(dict.fromkeys(e.replace(".estimate:", ".price:") for e in errors))
            if not errors:
                log.info(
                    "wedding plan authored (%s, %d section(s)) on attempt %d",
                    spec.kind, len(raw.get("sections", [])), attempt + 1,
                )
                if spec.kind == pr.KIND_BUDGET:
                    raw = await self._look_again(client, raw, spec, grounding_context)
                    about = _about(spec, grounding_context)
                    choices.look_over(raw, brief=spec.notes, **about)
                    tables.one_each(raw, guests=about["guests"], brief=spec.notes, offers=grounding_context)
                    tables.one_only(raw, guests=about["guests"], brief=spec.notes, offers=grounding_context)
                    choices.mark_headcount(raw, guests=about["guests"])
                    names.price_of_another(raw, offers=about["offers"])
                    left_over.note(raw, offers=grounding_context)
                return pr.normalize_plan(raw, spec)
            last_reason = f"{len(errors)} schema error(s)"
            log.warning(
                "plan authoring attempt %d: %d schema error(s) -- retrying with "
                "the errors in the reprompt", attempt + 1, len(errors),
            )
        raise PlannerError(
            f"the VLM did not produce a schema-valid {spec.kind} after "
            f"{self._max_retries + 1} attempt(s) ({last_reason}). Last errors: "
            f"{errors[:5]}"
        )

    @staticmethod
    def _read(reply: str, spec: pr.PlanSpec, grounding_context: str) -> Dict[str, Any]:
        """The plan in a reply, with a budget's sums worked out. The model may
        omit the kind/title; they are pinned from the spec so that it is judged
        only on the section content."""
        raw = pr.parse_plan_json(reply)
        raw.setdefault("kind", spec.kind)
        raw.setdefault("title", spec.title())
        if raw["kind"] == pr.KIND_BUDGET:
            budget.work_out(raw, **_about(spec, grounding_context))
            names.name_the_lines(raw, brief=spec.notes, offers=grounding_context)
        return raw

    async def _look_again(
        self, client: "vlm.ChatClient", plan: Dict[str, Any], spec: pr.PlanSpec, grounding_context: str,
    ) -> Dict[str, Any]:
        """Ask ONCE about lines of a budget that are probably counted wrong. The
        first plan stays when there is nothing to ask, or when the second reply
        can't be used or raises more questions than it answers."""
        about = _about(spec, grounding_context)
        doubts = budget.doubts(plan, **about)
        if not doubts:
            return plan
        log.info("wedding budget: asking again about %d line(s)", len(doubts))
        messages = build_authoring_messages(
            spec, grounding_context=grounding_context, doubts=doubts,
            previous_plan=json.dumps(_as_asked(plan), ensure_ascii=False),
        )
        try:
            reply = await client.chat(messages, max_tokens=3072, temperature=0.4)
            second = self._read(reply, spec, grounding_context)
        except (pr.PlanParseError, vlm.VLMError) as exc:
            log.warning("wedding budget: the second look failed (%s) -- the first plan stays", exc)
            return plan
        if pr.validate_plan(second) or len(budget.doubts(second, **about)) > len(doubts):
            log.warning("wedding budget: the second look is no better -- the first plan stays")
            return plan
        return second


def _about(spec: pr.PlanSpec, grounding_context: str) -> Dict[str, Any]:
    """What a budget is checked against: how many guests come, and the texts with prices."""
    return dict(
        guests=budget.guests_of(spec.guest_count, spec.notes),
        offers=f"{spec.notes}\n{grounding_context}",
    )


def _as_asked(plan: Dict[str, Any]) -> Dict[str, Any]:
    """A budget in the shape the model is asked for: without the worked-out
    amounts, which it would otherwise start to change by itself."""
    sections = []
    for section in plan["sections"]:
        items = []
        for item in section["items"]:
            kept = {k: v for k, v in item.items() if k not in ("actual", "estimate")}
            if "price" not in kept:
                kept.update(price=item["estimate"], unit=budget.UNIT_TOTAL, quantity=1)
            items.append(kept)
        sections.append({"title": section["title"], "items": items})
    return {"kind": plan["kind"], "title": plan["title"], "sections": sections}


class MockPlanAuthor:
    """The sandbox author (`component_mode('vlm')=='mock'`): deterministically
    build a coherent, schema-valid plan from the `presets` template, with NO VLM
    call, so the whole Planner tab runs end to end in the sandbox. Authoring
    QUALITY is a Phase-8 ledger row. `grounding_context`, when present, tags the
    title so the grounded path is observable in mock mode too."""

    backend = "mock"

    async def author(self, spec: pr.PlanSpec, *, grounding_context: str = "") -> Dict[str, Any]:
        spec = spec.normalized()
        plan = pr.build_mock_plan(spec, grounded=bool(grounding_context))
        errors = pr.validate_plan(plan)
        if errors:  # pragma: no cover -- guards the builder against itself
            raise PlannerError(f"mock plan builder produced an invalid plan: {errors[:3]}")
        log.info(
            "[mock author] built a deterministic %s for '%s' (grounded=%s; real "
            "VLM authoring is a Phase-8 ledger row)",
            spec.kind, spec.couple or "the couple", bool(grounding_context),
        )
        return pr.normalize_plan(plan, spec)


def get_author(
    client: Optional["vlm.ChatClient"] = None,
    *,
    max_retries: Optional[int] = None,
) -> Any:
    """The author for the current `component_mode('vlm')` -- real or mock. Passing
    an explicit `client` forces the real author (tests use this to drive the
    parse/validate/retry loop with a stub client)."""
    if client is not None or config.component_mode("vlm") == "real":
        return VLMPlanAuthor(client, max_retries=max_retries)
    return MockPlanAuthor()


# ===========================================================================
# Planner chat (persona + KB grounding -> messages the service streams)
# ===========================================================================


def build_chat_messages(
    user_message: str, *, grounding_context: str = ""
) -> List[dict]:
    """Assemble the wedding-planner persona system prompt + the couple's message
    (grounded on the KB when relevant). The service streams the reply via
    `vlm.sse_token_stream`. Grounding is applied by the caller through the
    `GroundingResult` (mirrors Text Hub); here `grounding_context` is only used
    when a caller pre-composes the prompt itself."""
    user = (user_message or "").strip()
    if grounding_context:
        user = f"{grounding_context}\n\n{user}"
    return [
        vlm.make_text_message("system", config.WEDDING_PLANNER_SYSTEM_PROMPT),
        vlm.make_text_message("user", user),
    ]
