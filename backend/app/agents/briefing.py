"""Tool-using briefing agent with ticker verification and anti-fabrication guardrails."""

from collections.abc import Callable
from datetime import date
import json
import re
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel, Field, ValidationError

from app.agents.prompts import BRIEFING_LOOKUP, build_prompt
from app.agents.money import contains_money, parse_amount
from app.agents.guardrails import (
    AgentBudget,
    classify_provider_error,
    detect_prompt_injection,
    extract_evidence_from_tool_payload,
    invoke_research_model,
    invoke_structured_with_fallback,
    log_agent_event,
    make_error,
    model_call_limits,
    sanitize_user_text,
    stop_model_attempts,
    wrap_untrusted,
)
from app.agents.research_tools import ToolCache, fence_tool_context, pack_tool_context, run_cached_tool, scope_tool_payload
from app.agents.tool_turn import append_tool_turn
from app.core.config import Settings, get_settings
from app.core.execution import execution_context, record_control
from app.core.llm import get_role_llm, role_models
from app.models.evidence import Evidence
from app.models.schemas import (
    AgentUsageRecord,
    Clarification,
    CompanyCandidate,
    ResearchBrief,
    ResearchError,
    ResearchRequest,
    Specialist,
    SpecialistTask,
)
from app.tools.contracts import BRIEFING_TOOLS
from app.workflow.state import ResearchState

ALL_SPECIALISTS: tuple[Specialist, ...] = (
    "fundamental",
    "technical",
    "news",
    "valuation",
    "risk",
)
ALLOWED_BRIEFING_TOOLS = frozenset(tool.name for tool in BRIEFING_TOOLS)
TOOL_MAP = {tool.name: tool for tool in BRIEFING_TOOLS}

class BriefingQuestion(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=300)


class BriefingDraft(BaseModel):
    status: Literal["complete", "needs_clarification", "failed"]
    company: str = Field(min_length=1, max_length=200)
    ticker: str = Field(min_length=1, max_length=32)
    exchange: str | None = Field(default=None, max_length=100)
    currency: str | None = Field(default=None, max_length=16)
    objectives: list[str] = Field(min_length=1, max_length=8)
    investment_horizon: str | None = Field(default=None, max_length=120)
    requirements: list[str] = Field(default_factory=list, max_length=10)
    constraints: list[str] = Field(default_factory=list, max_length=10)
    context: str | None = Field(default=None, max_length=1200)
    specialist_tasks: list[SpecialistTask] = Field(default_factory=list, max_length=5)
    required_evidence: list[str] = Field(default_factory=list, max_length=12)
    assumptions: list[str] = Field(default_factory=list, max_length=10)
    unresolved: list[str] = Field(default_factory=list, max_length=10)
    clarification_questions: list[BriefingQuestion] = Field(default_factory=list, max_length=3)


def _compact_payload(payload: dict[str, Any]) -> str:
    compact = {
        "data": [{k: v for k, v in row.items() if k != "issuer_sites"}
                 for row in payload.get("data") or [] if isinstance(row, dict)],
        "unavailable_data": (payload.get("unavailable_data") or [])[:6],
        "errors": [
            {"stage": e.get("stage"), "code": e.get("code"), "message": e.get("message")}
            for e in (payload.get("errors") or [])[:4]
            if isinstance(e, dict)
        ],
    }
    return pack_tool_context([compact], 3000)[0]


def _collect_tool_facts(
    tool_name: str,
    payload: dict[str, Any],
    verified_quotes: dict[str, dict[str, Any]],
    candidates: dict[str, CompanyCandidate],
    evidence_map: dict[str, Evidence],
    unresolved: list[str],
) -> None:
    for ev in extract_evidence_from_tool_payload(payload):
        evidence_map.setdefault(ev.evidence_id, ev)

    for row in payload.get("data") or []:
        if not isinstance(row, dict):
            continue
        raw_ticker = str(row.get("ticker") or "").strip().upper()
        if not raw_ticker:
            continue
        # Detect prompt injection inside external company/exchange text
        for field in ("company", "exchange", "sector", "industry"):
            text = str(row.get(field) or "")
            flags = detect_prompt_injection(text)
            if flags:
                note = f"Ignored suspicious text pattern in {tool_name}.{field} for {raw_ticker}"
                if note not in unresolved:
                    unresolved.append(note)
                row[field] = "[filtered-untrusted-text]"

        if tool_name == "market_data":
            has_identity = any(
                row.get(k) is not None for k in ("company", "price", "exchange")
            )
            if has_identity:
                entry = verified_quotes.setdefault(raw_ticker, {"ticker": raw_ticker})
                for key in ("company", "exchange", "currency", "price", "market_cap"):
                    if row.get(key) is not None:
                        entry[key] = row[key]
                for key in ("sector", "industry"):
                    value = row.get(key)
                    if isinstance(value, str) and 0 < len(value) <= 100 and not value.startswith("[filtered"):
                        entry[key] = value
                sites = row.get("issuer_sites")
                if isinstance(sites, list):
                    merged = [*entry.get("issuer_sites", []), *(s for s in sites if isinstance(s, str))]
                    entry["issuer_sites"] = list(dict.fromkeys(merged))[:3]
                candidates.setdefault(
                    raw_ticker,
                    CompanyCandidate(
                        ticker=raw_ticker,
                        company=entry.get("company"),
                        exchange=entry.get("exchange"),
                        currency=entry.get("currency"),
                        source="Yahoo Finance",
                    ),
                )
        elif tool_name == "resolve_company":
            candidates.setdefault(
                raw_ticker,
                CompanyCandidate(
                    ticker=raw_ticker,
                    company=row.get("company"),
                    exchange=row.get("exchange"),
                    currency=row.get("currency"),
                    quote_type=row.get("quote_type"),
                    source=str(row.get("source") or "Yahoo Finance"),
                ),
            )


def select_listing(answer: str, candidates: list[CompanyCandidate]) -> str | None:
    """Accept a single offered security, never infer an issuer from an exchange."""
    text = " ".join(answer.upper().split())
    matches = set()
    for item in candidates:
        symbol = item.ticker.upper()
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", symbol):
            continue
        aliases = {symbol}
        stem, _, suffix = symbol.rpartition(".")
        exchange = {"NS": "NSE", "BO": "BSE"}.get(suffix)
        if exchange and stem:
            for name in (stem, symbol):
                aliases.update({f"{exchange}:{name}", f"{exchange} {name}", f"{name} {exchange}"})
        if text in aliases:
            matches.add(symbol)
    return next(iter(matches)) if len(matches) == 1 else None


def _run_tool_loop(
    messages: list[BaseMessage],
    config: Settings,
    budget: AgentBudget,
    *,
    llm_factory: Callable[[str], Any] | None,
    tool_map: dict[str, Any],
    tool_cache: ToolCache | None,
    requested_ticker: str,
    as_of: date,
    selected_listing: bool,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, CompanyCandidate],
    dict[str, Evidence],
    list[str],
    list[ResearchError],
]:
    verified_quotes: dict[str, dict[str, Any]] = {}
    candidates: dict[str, CompanyCandidate] = {}
    evidence_map: dict[str, Evidence] = {}
    unresolved: list[str] = []
    errors: list[ResearchError] = []

    if execution_context.get() is not None and requested_ticker and "market_data" in tool_map:
        payload, error = run_cached_tool(
            tool_map, ALLOWED_BRIEFING_TOOLS, "market_data", {"ticker": requested_ticker},
            budget, config, tool_cache,
        )
        if error is not None:
            errors.append(error)
        if payload is not None:
            prior_unavailable = payload.get("unavailable_data") or []
            payload = scope_tool_payload("market_data", payload, requested_ticker, as_of)
            _collect_tool_facts("market_data", payload, verified_quotes, candidates, evidence_map, unresolved)
            unresolved.extend(item["reason"] for item in payload["unavailable_data"][len(prior_unavailable):])
            for item in payload.get("errors") or []:
                try:
                    errors.append(ResearchError.model_validate(item))
                except ValidationError:
                    continue
            if requested_ticker in verified_quotes:
                return verified_quotes, candidates, evidence_map, unresolved, errors
            messages.append(HumanMessage(content=(
                "The direct quote did not verify the requested ticker. Try company lookup if it can clarify the listing. "
                + fence_tool_context(_compact_payload(payload))
            )))

    if selected_listing:
        # The user already chose a tool-supplied match. Another search could
        # only repeat the menu or silently switch to a different security.
        errors.append(make_error(
            "briefing", "listing_verification_failed",
            f"Market data could not verify {requested_ticker}. Retry the lookup later.",
            retryable=True, config=config,
        ))
        return verified_quotes, candidates, evidence_map, unresolved, errors

    if llm_factory is None and not config.groq_api_key.get_secret_value().strip():
        errors.append(make_error("briefing", "config_error", "Set GROQ_API_KEY in backend/.env", config=config))
        return verified_quotes, candidates, evidence_map, unresolved, errors
    models = role_models("briefing", config)
    if not models:
        return verified_quotes, candidates, evidence_map, unresolved, [
            make_error("briefing", "config_error", "No model configured for role 'briefing'", config=config)
        ]

    active_tools = [tool_map[name] for name in sorted(ALLOWED_BRIEFING_TOOLS) if name in tool_map]
    tool_schema = {tool.name: tool.args for tool in active_tools}
    max_turns = min(config.agent_tool_limit + 1, 6)
    if execution_context.get() is not None:
        max_turns = min(max_turns, max(1, config.agent_llm_limit - 1))
    selected_model = models[0]
    model_idx = 0

    for _ in range(max_turns):
        if execution_context.get() is not None and budget.llm_attempts >= config.agent_llm_limit:
            break
        if budget.is_timed_out():
            errors.append(make_error("briefing", "timeout", "Agent execution timeout reached", config=config))
            break

        response = None
        while model_idx < len(models):
            if budget.llm_attempts >= config.agent_llm_limit:
                break
            selected_model = models[model_idx]
            try:
                max_tokens, reservation = model_call_limits(messages, tool_schema, budget, config.agent_output_tokens)
                llm = (
                    llm_factory(selected_model)
                    if llm_factory is not None
                    else get_role_llm("briefing", config, model=selected_model, max_tokens=max_tokens)
                )
                bound = llm.bind_tools(active_tools)
                response = invoke_research_model(
                    bound, messages, config, budget, selected_model,
                    reservation=reservation,
                )
                break
            except Exception as exc:  # noqa: BLE001 - isolate provider errors
                code, retryable = classify_provider_error(exc)
                errors.append(
                    make_error(
                        "briefing",
                        code,
                        f"Model '{selected_model}' tool-loop call failed: {code}",
                        retryable=retryable,
                        config=config,
                    )
                )
                log_agent_event(
                    "briefing",
                    "tool_loop_model_error",
                    config=config,
                    model=selected_model,
                    code=code,
                )
                model_idx += 1
                if stop_model_attempts(code, budget):
                    break

        if not isinstance(response, AIMessage):
            break
        invalid = append_tool_turn(messages, response, "briefing", config)
        if invalid:
            errors.append(invalid)
            break
        if not response.tool_calls:
            break

        for call in response.tool_calls:
            call_name, call_args, call_id = call["name"], call["args"], call["id"]
            ticker = str(call_args.get("ticker") or "").strip().upper()
            if call_name == "resolve_company" and contains_money(str(call_args.get("query", ""))):
                payload = None
                err = make_error("briefing", "private_query", "Use only the issuer name or ticker for lookup", config=config)
            elif call_name == "market_data" and requested_ticker and ticker != requested_ticker:
                payload = None
                err = make_error("briefing", "ticker_mismatch", "Quote call did not match the requested ticker", config=config)
            else:
                if call_name == "market_data" and ticker:
                    call_args = {**call_args, "ticker": ticker}
                payload, err = run_cached_tool(
                    tool_map, ALLOWED_BRIEFING_TOOLS, call_name, call_args, budget, config, tool_cache,
                )

            if err is not None:
                errors.append(err)
                messages.append(
                    ToolMessage(
                        content=wrap_untrusted(
                            "tool_error",
                            json.dumps({"error": err.code, "message": err.message}),
                        ),
                        tool_call_id=call_id,
                    )
                )
                continue

            assert payload is not None
            original_unavailable = payload.get("unavailable_data") or []
            scoped = scope_tool_payload(call_name, payload, ticker, as_of)
            scoped_unavailable = scoped.get("unavailable_data") or []
            for item in scoped_unavailable[len(original_unavailable):]:
                note = item["reason"]
                if note not in unresolved:
                    unresolved.append(note)
            # Fact collection sanitizes its rows for prompting. Keep cached data raw.
            payload = {**scoped, "data": [dict(row) for row in scoped.get("data") or [] if isinstance(row, dict)]}
            _collect_tool_facts(
                call_name, payload, verified_quotes, candidates, evidence_map, unresolved
            )
            messages.append(
                ToolMessage(
                    content=fence_tool_context(_compact_payload(payload)),
                    tool_call_id=call_id,
                )
            )
        if execution_context.get() is not None:
            if not requested_ticker and len(candidates) == 1 and not verified_quotes and "market_data" in tool_map:
                # A unique lookup can be verified directly without a second planning turn.
                symbol = next(iter(candidates))
                quote, error = run_cached_tool(
                    tool_map, ALLOWED_BRIEFING_TOOLS, "market_data", {"ticker": symbol},
                    budget, config, tool_cache,
                )
                if error:
                    errors.append(error)
                if quote:
                    scoped = scope_tool_payload("market_data", quote, symbol, as_of)
                    _collect_tool_facts("market_data", scoped, verified_quotes, candidates, evidence_map, unresolved)
            if requested_ticker in verified_quotes or (not requested_ticker and candidates):
                break

    return verified_quotes, candidates, evidence_map, unresolved, errors


def _default_specialist_tasks(
    company: str, ticker: str, horizon: str | None
) -> dict[Specialist, SpecialistTask]:
    h = horizon or "unspecified (use standard multi-period research horizon)"
    return {
        "fundamental": SpecialistTask(
            specialist="fundamental",
            objective=f"Analyze financial statements, growth, margins, earnings, and balance-sheet ratios for {company} ({ticker}).",
            required_evidence=["income statement", "balance sheet", "cash flow statement", "key ratios"],
            key_questions=["How are revenue, margins, and cash flow trending?"],
            priority="high",
        ),
        "technical": SpecialistTask(
            specialist="technical",
            objective=f"Evaluate price trend, volume, momentum, and moving averages for {ticker} over horizon: {h}.",
            required_evidence=["daily OHLCV history", "SMA/EMA/RSI/MACD indicators"],
            key_questions=["What is the prevailing trend and momentum profile?"],
            priority="medium",
        ),
        "news": SpecialistTask(
            specialist="news",
            objective=f"Gather recent news, catalysts, sentiment, and material announcements for {company} ({ticker}).",
            required_evidence=["recent dated news items with source URLs"],
            key_questions=["What near-term catalysts or headwinds affect the thesis?"],
            priority="medium",
        ),
        "valuation": SpecialistTask(
            specialist="valuation",
            objective=f"Assess valuation multiples and intrinsic value assumptions for {company} ({ticker}).",
            required_evidence=["market cap", "current quote", "earnings/cash flow multiples", "explicit DCF assumptions"],
            key_questions=["How does current valuation compare with fundamentals and explicit assumptions?"],
            priority="high",
        ),
        "risk": SpecialistTask(
            specialist="risk",
            objective=f"Identify financial, operational, market, and regulatory risks for {company} ({ticker}).",
            required_evidence=["leverage and liquidity metrics", "volatility/drawdown", "news risk factors"],
            key_questions=["What are the principal downside risks and data uncertainties?"],
            priority="high",
        ),
    }


def _ensure_all_specialists(
    tasks: list[SpecialistTask], company: str, ticker: str, horizon: str | None
) -> list[SpecialistTask]:
    by_name: dict[Specialist, SpecialistTask] = {}
    for task in tasks:
        by_name.setdefault(task.specialist, task)
    defaults = _default_specialist_tasks(company, ticker, horizon)
    return [by_name.get(name, defaults[name]) for name in ALL_SPECIALISTS]


def _build_context_summary(
    request: ResearchRequest,
    clarification: Clarification,
    as_of: date,
) -> str:
    parts = [
        f"as_of={as_of.isoformat()}",
        f"normalized_query={wrap_untrusted('user_query', clarification.normalized_query, max_chars=1500)}",
    ]
    if request.company:
        parts.append(f"company_hint={wrap_untrusted('company_hint', request.company, max_chars=200)}")
    if request.ticker:
        parts.append(f"ticker_hint={wrap_untrusted('ticker_hint', request.ticker, max_chars=32)}")
    if clarification.objectives:
        parts.append("objectives=" + "; ".join(clarification.objectives))
    if clarification.companies:
        parts.append("companies=" + ", ".join(clarification.companies))
    if clarification.investment_horizon:
        parts.append(f"horizon={clarification.investment_horizon}")
    if clarification.constraints:
        parts.append("constraints=" + "; ".join(clarification.constraints))
    if clarification.answers:
        ans = "\n".join(f"- {k}: {v}" for k, v in clarification.answers.items())
        parts.append(f"answers={wrap_untrusted('user_answers', ans, max_chars=2000)}")
    if clarification.missing_essential:
        parts.append("missing_essential=" + "; ".join(clarification.missing_essential))
    if clarification.conflicts:
        parts.append("conflicts=" + "; ".join(clarification.conflicts))
    return "\n".join(parts)


class Mandate(BaseModel):
    issuer: str
    ticker: str
    exchange: str | None
    currency: str | None
    as_of: date
    horizon: str | None
    objectives: list[str]
    constraints: list[str]
    requirements: list[str]
    profile: dict[str, str]


def generate_research_brief(mandate: Mandate) -> str:
    """One JSON line. Bound UTF-8 bytes conservatively without truncating serialized JSON."""
    record_control("briefing", "generate_research_brief")
    fields = mandate.model_dump(mode="json", exclude_none=True)
    for limit in (280, 160, 96, 48):
        compact = {k: [item[:limit] for item in dict.fromkeys(v)][:5] if isinstance(v, list) else v
                   for k, v in fields.items() if v}
        for key in ("constraints", "requirements"):
            if limit <= 96 and key in compact:
                compact[key] = compact[key][:2]
        text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        if len(text.encode("utf-8")) <= 1000 and len(text.splitlines()) <= 30:
            return text
    raise ValueError("Mandate exceeds the handoff limit")


def create_research_brief(
    request: ResearchRequest,
    clarification: Clarification,
    *,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
) -> tuple[ResearchBrief, AgentUsageRecord]:
    """Resolve company/ticker using bounded tools and produce a grounded ResearchBrief."""
    config = (settings or get_settings()).for_stage("briefing")
    budget = AgentBudget(
        agent="briefing",
        token_budget=config.agent_token_budget,
        tool_limit=config.agent_tool_limit,
        timeout_seconds=config.agent_timeout_seconds,
    )
    as_of = request.as_of or date.today()
    requested_ticker = (request.ticker or "").strip().upper()
    base_objectives = clarification.objectives or [sanitize_user_text(clarification.normalized_query, 300) or request.query]

    # Gate: do not spend LLM or tool tokens if clarification is blocked or incomplete
    if clarification.status == "unsupported":
        brief = ResearchBrief(
            company=request.company or "Unresolved",
            ticker=request.ticker or "UNRESOLVED",
            objectives=base_objectives,
            as_of=as_of,
            status="failed",
            unresolved=["Request was marked unsupported during clarification."],
            errors=list(clarification.errors),
        )
        return brief, budget.to_usage_record("failed")

    if not clarification.is_sufficient or clarification.status == "needs_clarification":
        brief = ResearchBrief(
            company=request.company or "Unresolved",
            ticker=request.ticker or "UNRESOLVED",
            objectives=base_objectives,
            as_of=as_of,
            status="needs_clarification",
            clarification_questions=dict(clarification.questions),
            unresolved=["Clarification must be completed before briefing."],
        )
        return brief, budget.to_usage_record("needs_clarification")

    active_tool_map = {t.name: t for t in tools} if tools is not None else TOOL_MAP
    context_summary = _build_context_summary(request, clarification, as_of)

    # Phase A: Bounded tool-calling verification loop
    loop_messages: list[BaseMessage] = [
        SystemMessage(content=BRIEFING_LOOKUP),
        HumanMessage(content=context_summary),
    ]
    selected_listing = bool(
        execution_context.get() and requested_ticker
        and clarification.answers.get("ticker_selection") == requested_ticker
    )
    verified_quotes, candidates, evidence_map, unresolved, errors = _run_tool_loop(
        loop_messages,
        config,
        budget,
        llm_factory=llm_factory,
        tool_map=active_tool_map,
        tool_cache=tool_cache,
        requested_ticker=requested_ticker,
        as_of=as_of,
        selected_listing=selected_listing,
    )

    candidate_list = list(candidates.values())
    evidence_list = list(evidence_map.values())
    evidence_ids = list(evidence_map.keys())

    # Deterministic check: if multiple distinct search matches exist and no quote was verified
    # against an explicitly requested ticker, stop before inventing a selection.
    explicit_verified = requested_ticker in verified_quotes if requested_ticker else False
    if selected_listing and not explicit_verified:
        failed = ResearchBrief(
            company=request.company or requested_ticker, ticker=requested_ticker,
            objectives=base_objectives, as_of=as_of, status="failed", errors=errors,
            unresolved=["No verified market profile was returned for the chosen listing."],
        )
        return failed, budget.to_usage_record("failed")

    # Phase B: Structured brief generation grounded in verified tool results
    execution = execution_context.get()

    def verified_draft(ticker: str) -> BriefingDraft:
        return BriefingDraft(
            status="complete", ticker=ticker, company=str(verified_quotes[ticker].get("company") or ticker),
            objectives=[item[:240] for item in base_objectives[:8]],
            constraints=[item[:180] for item in clarification.constraints[:10]],
            investment_horizon=(clarification.investment_horizon or "")[:120] or None,
        )

    can_anchor = execution is not None and not clarification.missing_essential and not clarification.conflicts
    if execution is not None and explicit_verified:
        draft = verified_draft(requested_ticker)
    elif can_anchor and not requested_ticker and len(candidate_list) == len(verified_quotes) == 1:
        draft = verified_draft(next(iter(verified_quotes)))
    elif execution is not None and (
        candidate_list or not any(error.code in {
            "auth_error", "invalid_request", "live_budget", "config_error", "cancelled", "timeout",
        } for error in errors)
    ):
        # An empty lookup, an unverified search hit or a conflicting listing
        # cannot be resolved by asking a model to supply a mandatory ticker.
        # Keep the verified-choice menu and exact-symbol prompt server-owned.
        draft = BriefingDraft(status="needs_clarification", ticker="UNRESOLVED", company="Unresolved",
                              objectives=base_objectives[:8])
    else:
        draft = None
        if execution is None and not any(error.code in {"auth_error", "invalid_request", "live_budget", "config_error"} for error in errors):
            contracts = {key: item.args_schema.model_json_schema() for key, item in active_tool_map.items()
                         if key in ALLOWED_BRIEFING_TOOLS}
            contracts["generate_research_brief"] = Mandate.model_json_schema()
            master = build_prompt("briefing", tool_contracts=contracts, output_schema=BriefingDraft.model_json_schema(), native=True)
            facts_payload, _ = pack_tool_context([
                {"tool": "verified_quotes", "data": [{k: v for k, v in row.items() if k != "issuer_sites"}
                                                      for row in verified_quotes.values()]},
                {"tool": "candidate_matches", "data": [c.model_dump(mode="json") for c in candidate_list]},
                {"tool": "tool_notes", "data": [{"note": note} for note in unresolved[:6]]},
                {"tool": "tool_errors", "data": [{"code": e.code, "message": e.message} for e in errors[:4]]},
            ], 4000)
            draft_messages = [
                SystemMessage(content=master),
                HumanMessage(
                    content=(
                        f"{context_summary}\n\n"
                        f"verified_tool_results="
                        f"{fence_tool_context(facts_payload)}"
                    )
                ),
            ]
            draft, draft_errors = invoke_structured_with_fallback(
                "briefing", BriefingDraft, draft_messages, config, budget, llm_factory=llm_factory,
            )
            errors.extend(draft_errors)

    if draft is None:
        brief = ResearchBrief(
            company=request.company or (candidate_list[0].company if candidate_list and candidate_list[0].company else "Unresolved"),
            ticker=requested_ticker or "UNRESOLVED",
            objectives=base_objectives,
            as_of=as_of,
            status="failed",
            candidate_matches=candidate_list,
            unresolved=[*unresolved, "Briefing model failed to produce a valid brief."],
            evidence=evidence_list,
            evidence_ids=evidence_ids,
            errors=errors,
        )
        return brief, budget.to_usage_record("failed")

    # Deterministic anti-fabrication & grounding checks
    draft_ticker = draft.ticker.strip().upper()
    # Only verified listing choices may reach the clarification UI.
    questions: dict[str, str] = {}
    final_unresolved = list(dict.fromkeys([*unresolved, *draft.unresolved]))
    assumptions = list(dict.fromkeys(draft.assumptions))
    status = draft.status

    is_verified_ticker = draft_ticker in verified_quotes
    ambiguous_candidates = (
        len(candidate_list) > 1
        and not explicit_verified
        and not (is_verified_ticker and len(verified_quotes) == 1 and requested_ticker == draft_ticker)
    )

    if not verified_quotes and not candidate_list:
        status = "needs_clarification"
        draft_ticker = requested_ticker or "UNRESOLVED"
        msg = "No valid ticker or company match could be verified from market data tools."
        if msg not in final_unresolved:
            final_unresolved.append(msg)
        questions.setdefault(
            "ticker",
            "I could not verify that company or ticker. Please provide the exact company name, ticker symbol, and exchange.",
        )
    elif ambiguous_candidates:
        status = "needs_clarification"
        draft_ticker = "UNRESOLVED"
        options = ", ".join(
            f"{c.ticker} ({c.company or 'unknown'}, {c.exchange or 'unknown exchange'})"
            for c in candidate_list[:5]
        )
        msg = f"Multiple candidate securities matched: {options}."
        if msg not in final_unresolved:
            final_unresolved.append(msg)
        questions.setdefault(
            "ticker_selection",
            f"Multiple matches were found ({options}). Enter one exact ticker including any exchange suffix.",
        )
    elif status == "complete" and (
        not is_verified_ticker or (requested_ticker and draft_ticker != requested_ticker)
    ):
        # Never allow an unverified or LLM-fabricated ticker through as complete
        status = "needs_clarification"
        msg = (
            f"Ticker '{draft_ticker}' conflicts with the requested ticker '{requested_ticker}'."
            if requested_ticker and draft_ticker != requested_ticker
            else f"Ticker '{draft_ticker}' was not verified by market data tools."
        )
        if msg not in final_unresolved:
            final_unresolved.append(msg)
        questions.setdefault(
            "ticker",
            f"Please confirm the exact ticker and exchange to research (could not verify '{draft_ticker}').",
        )
        draft_ticker = requested_ticker or "UNRESOLVED"

    if status == "needs_clarification" and not questions:
        questions["ticker"] = "Which ticker and exchange should I use for this company?"

    # Ground identity fields strictly in verified tool payloads when available
    verified_entry = verified_quotes.get(draft_ticker, {})
    candidate = candidates.get(draft_ticker)
    company = str(verified_entry.get("company") or (candidate.company if candidate else None)
                  or (draft_ticker if status == "complete" else request.company or "Unresolved"))
    exchange = verified_entry.get("exchange") or (candidate.exchange if candidate and is_verified_ticker else None)
    currency = verified_entry.get("currency") or (candidate.currency if candidate and is_verified_ticker else None)

    if clarification.missing_essential:
        for item in clarification.missing_essential:
            note = f"Unresolved prior gap: {item}"
            if note not in final_unresolved:
                final_unresolved.append(note)

    specialist_tasks = (
        _ensure_all_specialists(draft.specialist_tasks, company, draft_ticker, draft.investment_horizon)
        if status == "complete"
        else draft.specialist_tasks
    )

    brief = ResearchBrief(
        company=company,
        ticker=draft_ticker,
        sector=verified_entry.get("sector"),
        industry=verified_entry.get("industry"),
        issuer_sites=verified_entry.get("issuer_sites", []),
        objectives=draft.objectives or base_objectives,
        as_of=as_of,
        context=draft.context,
        assumptions=assumptions,
        status=status,
        exchange=exchange,
        currency=currency,
        investment_horizon=clarification.investment_horizon or draft.investment_horizon,
        requirements=draft.requirements,
        constraints=list(dict.fromkeys([*clarification.constraints, *draft.constraints])),
        specialist_tasks=specialist_tasks,
        required_evidence=draft.required_evidence,
        unresolved=final_unresolved,
        candidate_matches=candidate_list,
        clarification_questions=questions,
        evidence=evidence_list,
        evidence_ids=evidence_ids,
        errors=errors,
    )
    if status == "complete":
        try:
            brief.supervisor_brief = generate_research_brief(Mandate(
                issuer=company, ticker=draft_ticker, exchange=exchange, currency=currency, as_of=as_of,
                horizon=brief.investment_horizon, objectives=brief.objectives, constraints=brief.constraints,
                requirements=brief.requirements + brief.required_evidence,
                profile={k: (parse_amount(v) or v) if k == "investment_amount" else v
                         for k, v in clarification.answers.items()
                         if k in {"investment_amount", "risk_tolerance", "investment_goal", "position"}},
            ))
        except ValueError:
            brief.status = status = "failed"
            brief.errors.append(make_error("briefing", "brief_limit", "Please narrow the requested scope"))
    return brief, budget.to_usage_record(status)


def run_briefing(
    state: ResearchState,
    *,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
) -> dict[str, Any]:
    """LangGraph-compatible node wrapper updating brief, evidence, usage, and errors."""
    clarification = state.get("clarification") or Clarification(
        normalized_query=state["request"].query
    )
    brief, usage = create_research_brief(
        state["request"],
        clarification,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
    )
    update: dict[str, Any] = {
        "brief": brief,
        "usage": [usage],
    }
    if brief.evidence:
        update["evidence"] = list(brief.evidence)
    if brief.errors:
        update["errors"] = list(brief.errors)
    return update
