"""Shared bounded execution runner for Phase 4 specialist agents."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, timedelta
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
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, create_model

from app.agents.calculation_sources import GroundedMetricRequest, resolve_metric_inputs
from app.agents.prompts import TOOL_SELECTION, build_prompt, specialist_draft_prompt
from app.tools.news_events import distinct
from app.tools.tavily_search import search_topic
from app.agents.observed_findings import mentions_company
from app.agents.guardrails import (
    AgentBudget,
    MIN_REPLY_TOKENS,
    classify_provider_error,
    detect_prompt_injection,
    extract_evidence_from_tool_payload,
    invoke_research_model,
    invoke_structured_with_fallback,
    make_error,
    model_call_limits,
    model_prompt_cost,
    role_capacity,
    sanitize_user_text,
    stop_model_attempts,
    utc_now,
    wrap_untrusted,
)
from app.agents.observed_findings import STRUCTURED_SUMMARY_GAP, observed_findings
from app.agents.tool_turn import append_tool_turn
from app.agents.research_tools import (
    SessionToolCache as SessionToolCache, ToolCache as ToolCache, fence_tool_context,
    pack_tool_context, run_cached_tool, scope_tool_payload, think_tool,
)
from app.tools.source_selection import bind_sources
from app.core.config import Settings, get_settings
from app.core.execution import execution_context
from app.agents.prompts import BANK_GUIDANCE
from app.workflow.requirements import is_bank, assess
from app.workflow.sectors import guidance
from app.core.llm import get_role_llm, role_models
from app.models.evidence import Evidence
from app.models.orchestration import DecisionSummary, ResearchAssignment
from app.models.schemas import (
    RiskCategory,
    AgentUsageRecord,
    Claim,
    ResearchBrief,
    ResearchError,
    Specialist,
    SpecialistOutput,
    UnavailableData,
)
from app.tools.contracts import TOOLS
from app.workflow.state import ResearchState

DEFAULT_TOOL_MAP = {tool.name: tool for tool in TOOLS}
_MAX_TOOL_LOOP_TURNS = 3
_TOOL_CONTEXT_CHARS = 3800
_FINAL_CONTEXT_CHARS = 5500
_FINAL_REPLY_RESERVE = 1200


class DraftClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=350)
    evidence_ids: list[str] = Field(min_length=1, max_length=6)
    assumptions: list[str] = Field(default_factory=list, max_length=4)
    implication: str | None = Field(default=None, max_length=220)
    uncertainty: str | None = Field(default=None, max_length=180)
    severity: Literal["low", "moderate", "high"] | None = None
    risk_category: RiskCategory | None = None


class RiskDraftClaim(DraftClaim):
    model_config = ConfigDict(extra="forbid", from_attributes=True)

    likelihood: Literal["low", "moderate", "high", "unknown"] | None = None
    mitigation: str | None = Field(default=None, max_length=180)
    monitoring_indicator: str | None = Field(default=None, max_length=180)


class SpecialistDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[DraftClaim] = Field(default_factory=list, max_length=6)
    assumptions: list[str] = Field(default_factory=list, max_length=6)
    unavailable_data: list[UnavailableData] = Field(default_factory=list, max_length=6)


# Keep the existing wire contract name, without charging every role for the risk schema.
RiskDraft = create_model("SpecialistDraft", __base__=SpecialistDraft, __config__=ConfigDict(extra="forbid", from_attributes=True),
                         claims=(list[RiskDraftClaim], Field(default_factory=list, max_length=6)))


def _contract(role):
    return RiskDraft if role == "risk" else SpecialistDraft


@dataclass(frozen=True)
class SpecialistSpec:
    name: Specialist
    allowed_tools: frozenset[str]
    prefetch_fn: Callable[[ResearchBrief], list[tuple[str, dict[str, Any]]]]
    system_prompt: str = ""
    allow_followup_tools: bool = True
    max_output_tokens: int | None = None
    max_followup_turns: int = _MAX_TOOL_LOOP_TURNS


def history_window(brief: ResearchBrief, default_days: int = 180) -> tuple[str, str]:
    """Return ISO (start, end) dates bounded by brief.as_of and horizon."""
    horizon = (brief.investment_horizon or "").lower()
    lookback = re.search(r"\b(?:past|last|previous|trailing)\s+\d+[\s-]*(?:days?|weeks?|months?|years?)\b",
                         " ".join(brief.objectives), re.I)
    if lookback:
        horizon = lookback.group().lower()
    days = default_days
    explicit = re.search(r"(?<![\d.])([1-9]\d{0,2})[\s-]*(day|week|month|year)s?\b", horizon)
    if explicit:
        amount, unit = explicit.groups()
        days = min(365, round(int(amount) * {"day": 1, "week": 7, "month": 365 / 12, "year": 365}[unit]))
    elif any(k in horizon for k in ("day", "week", "swing", "short")):
        days = 90
    elif any(k in horizon for k in ("2 year", "2y", "3 year", "3y", "5 year", "long")):
        days = 365
    end = brief.as_of + timedelta(days=1)
    start = brief.as_of - timedelta(days=days)
    return start.isoformat(), end.isoformat()


def news_window(brief: ResearchBrief, days: int = 30) -> tuple[str, str]:
    end = brief.as_of
    start = brief.as_of - timedelta(days=days)
    return start.isoformat(), end.isoformat()


_KEY_STATEMENT_LINES = (
    "Total Revenue",
    "Gross Profit",
    "Operating Income",
    "Net Income",
    "Diluted EPS",
    "Basic EPS",
    "EBITDA",
    "EBIT",
    "Total Assets",
    "Total Liabilities Net Minority Interest",
    "Total Debt",
    "Net Debt",
    "Interest Expense",
    "Cash And Cash Equivalents",
    "Stockholders Equity",
    "Current Assets",
    "Current Liabilities",
    "Operating Cash Flow",
    "Free Cash Flow",
    "Capital Expenditure",
    "Cash Dividends Paid",
)


def _compact_financial_statements(statements: Any) -> dict[str, Any]:
    if not isinstance(statements, dict):
        return {}
    out: dict[str, Any] = {}
    for stmt_name, fields in statements.items():
        if not isinstance(fields, dict):
            continue
        picked = {k: fields[k] for k in _KEY_STATEMENT_LINES if k in fields and fields[k] is not None}
        if not picked:
            picked = {k: v for k, v in list(fields.items())[:6] if v is not None}
        if picked:
            out[stmt_name] = picked
    return out


def _compact_row(tool_name: str, row: dict[str, Any]) -> dict[str, Any]:
    """Shrink large arrays/dicts for LLM token efficiency while keeping evidence_id FIRST and intact."""
    eid = row.get("evidence_id")
    if tool_name == "historical_prices" and isinstance(row.get("bars"), list):
        bars = row["bars"]
        if len(bars) > 6:
            closes = [b.get("close") for b in bars if isinstance(b.get("close"), (int, float))]
            return {
                "evidence_id": eid,
                "ticker": row.get("ticker"),
                "currency": row.get("currency"),
                "bar_count": len(bars),
                "session_status": row.get("session_status"),
                "adjustment": row.get("adjustment"),
                "first_bar": bars[0],
                "last_bar": bars[-1],
                "min_close": min(closes) if closes else None,
                "max_close": max(closes) if closes else None,
                "recent_bars": bars[-3:],
            }
    if tool_name == "financial_data":
        return {
            "evidence_id": eid,
            "ticker": row.get("ticker"),
            "frequency": row.get("frequency"),
            **{k: row[k] for k in ("provider", "form", "reporting_basis", "published_at", "published_on")
               if row.get(k)},
            "end": row.get("end"),
            "currency": row.get("currency"),
            "metrics": row.get("metrics"),
            "units": row.get("units"),
            "key_lines": _compact_financial_statements(row.get("statements")),
        }
    if tool_name in {"news_search", "tavily_search"}:
        headline = row.get("headline") or row.get("title") or ""
        return {
            "evidence_id": eid,
            **({"event": row["event"]} if row.get("event") else {}),
            **({"filing_form": row["filing_form"]} if row.get("filing_form") else {}),
            "headline": sanitize_user_text(str(headline), 140),
            "publisher": row.get("publisher"),
            "published_at": row.get("published_at"),
            "url": row.get("url"),
        }
    if eid is not None:
        return {"evidence_id": eid, **{k: v for k, v in row.items() if k != "evidence_id"}}
    return row


def _sanitize_external_row(
    tool_name: str,
    row: dict[str, Any],
    notes: list[UnavailableData],
) -> dict[str, Any]:
    """Strip suspicious prompt-injection text inside external string fields."""
    cleaned = dict(row)
    if "event" in cleaned and detect_prompt_injection(str(cleaned["event"])):
        cleaned.pop("event")
    for key in ("company", "headline", "title", "summary", "description", "publisher", "passage"):
        val = cleaned.get(key)
        if isinstance(val, str) and detect_prompt_injection(val):
            cleaned[key] = "[filtered-untrusted-text]"
            note = UnavailableData(
                item=f"{tool_name}.{key}",
                reason="Suspicious instruction-like text filtered from provider payload",
            )
            if note not in notes:
                notes.append(note)
    return cleaned


def _compact_payload(tool_name: str, payload: dict[str, Any], brief: ResearchBrief | None = None) -> dict[str, Any]:
    """Select useful rows before the prompt packer applies its size limit."""
    raw_rows = [r for r in (payload.get("data") or []) if isinstance(r, dict)]
    if tool_name == "market_data":
        ratios = {e.get("evidence_id"): {p["metric"]: p["value"] for p in e.get("observations", [])
                                       if p.get("unit") == "x" and p.get("metric") and p.get("value") is not None}
                  for e in payload.get("evidence", []) if isinstance(e, dict)}
        raw_rows = [dict(row, multiples=ratios[row["evidence_id"]]) if ratios.get(row.get("evidence_id"))
                    and row.get("price") else row for row in raw_rows]
    if tool_name == "financial_data":
        raw_rows.sort(key=lambda r: str(r.get("end") or ""), reverse=True)
        # A prior-year quarter is ordinarily fifth in a quarterly feed. Keep
        # the actual comparison input ahead of intervening periods.
        if brief and raw_rows:
            latest = raw_rows[0]
            target = next((r for r in brief.checklist if r.comparison and
                           r.frequency == latest.get("frequency")), None)
            if target:
                low, high = target.comparison_days
                for i, prior in enumerate(raw_rows[1:], 1):
                    try:
                        distance = (date.fromisoformat(str(latest["end"])) -
                                    date.fromisoformat(str(prior["end"]))).days
                    except (KeyError, ValueError):
                        continue
                    if (low <= distance <= high and latest.get("currency") == prior.get("currency")
                            and latest.get("reporting_basis") == prior.get("reporting_basis")):
                        raw_rows.insert(1, raw_rows.pop(i))
                        break
        raw_rows = raw_rows[:3]
    elif tool_name in {"news_search", "tavily_search"}:
        # The document adapter supplies at most one verified event. Keep it visible
        # even when the aggregator returns hundreds of newer general headlines.
        relevant = [row for row in raw_rows if brief and mentions_company(
            row.get("headline") or "", brief.company, brief.ticker)]
        raw_rows = distinct(relevant or raw_rows)
    else:
        raw_rows = raw_rows[:8]

    return {
        "tool": tool_name,
        "total_items": len(payload.get("data") or []),
        "data": [_compact_row(tool_name, row) for row in raw_rows],
        "unavailable_data": (payload.get("unavailable_data") or [])[:6],
        "errors": [
            {"stage": e.get("stage"), "code": e.get("code")}
            for e in (payload.get("errors") or [])[:4]
            if isinstance(e, dict)
        ],
    }


def _ingest_payload(
    tool_name: str,
    payload: dict[str, Any],
    evidence_map: dict[str, Evidence],
    unavailable: list[UnavailableData],
    errors: list[ResearchError],
) -> list[dict[str, Any]]:
    for ev in extract_evidence_from_tool_payload(payload):
        evidence_map.setdefault(ev.evidence_id, ev)
    for item in payload.get("unavailable_data") or []:
        try:
            u = item if isinstance(item, UnavailableData) else UnavailableData.model_validate(item)
            if u not in unavailable:
                unavailable.append(u)
        except Exception:  # noqa: BLE001
            continue
    for raw_err in payload.get("errors") or []:
        try:
            err = raw_err if isinstance(raw_err, ResearchError) else ResearchError.model_validate(raw_err)
            errors.append(err)
        except Exception:  # noqa: BLE001
            continue
    sanitized: list[dict[str, Any]] = []
    for row in payload.get("data") or []:
        if isinstance(row, dict):
            sanitized.append(_sanitize_external_row(tool_name, row, unavailable))
    return sanitized


def _brief_context(
    spec: SpecialistSpec, brief: ResearchBrief, assignment: ResearchAssignment | None,
) -> str:
    task = assignment.task if assignment else next((t for t in brief.specialist_tasks if t.specialist == spec.name), None)
    parts = [
        f"company={brief.company}",
        f"ticker={brief.ticker}",
        f"as_of={brief.as_of.isoformat()}",
    ]
    if brief.industry or brief.sector:
        parts.append(f"industry={brief.industry or brief.sector}")
        if is_bank(brief) and spec.name in BANK_GUIDANCE:
            parts.append(BANK_GUIDANCE[spec.name])
    if lens := guidance(brief, spec.name):
        parts.append(lens)
    for req in brief.checklist:
        if req.owner == spec.name and req.essential:
            parts.append(f"Required {req.frequency}: {req.objective} ({', '.join(req.metrics) or req.basis})")
    if brief.exchange:
        parts.append(f"exchange={brief.exchange}")
    if brief.currency:
        parts.append(f"currency={brief.currency}")
    if brief.investment_horizon:
        parts.append(f"horizon={brief.investment_horizon}")
    if brief.objectives:
        parts.append("objectives=" + "; ".join(brief.objectives[:4]))
    if brief.constraints:
        parts.append("constraints=" + "; ".join(brief.constraints[:4]))
    if task is not None:
        parts.append(f"task={task.objective}")
        if task.key_questions:
            parts.append("questions=" + "; ".join(task.key_questions[:3]))
        if assignment and task.required_evidence:
            parts.append("required_evidence=" + "; ".join(item[:140] for item in task.required_evidence[:4]))
    if assignment and assignment.gap:
        parts.append("Resolve this specific gap first: " + assignment.gap.detail)
    parts = [wrap_untrusted("task_context", "\n".join(parts), max_chars=2200)]
    if assignment and assignment.peers:
        peers = [
            {
                "task_id": peer.task_id, "specialist": peer.specialist,
                "finding": peer.claim.statement[:190],
                "evidence": [
                    {"id": ev.evidence_id, "source": ev.source.name[:65],
                     "period": ev.period.end.isoformat() if ev.period else None,
                     "unit": ev.unit, "observation": ev.observation[:90]}
                    for ev in peer.evidence[:2]
                ],
            }
            for peer in assignment.peers[:3]
        ]
        context = json.dumps(peers, ensure_ascii=False)
        parts.append("peer_leads=" + wrap_untrusted("peer_findings", context, max_chars=len(context)))
        parts.append("Use peer findings as research leads. Cite only evidence in your verified tool results.")
    return "\n".join(parts)


def _run_tool_call(
    spec: SpecialistSpec,
    tool_map: dict[str, Any],
    call_name: str,
    call_args: dict[str, Any],
    budget: AgentBudget,
    config: Settings,
    tool_cache: ToolCache | None,
    brief: ResearchBrief,
    visible_rows: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, ResearchError | None]:
    ticker = brief.ticker.strip().upper()
    if call_name in spec.allowed_tools and call_name not in {"financial_metric", "dcf"}:
        if str(call_args.get("ticker") or "").strip().upper() != ticker:
            return None, make_error(spec.name, "ticker_mismatch", "Tool call must use the brief's ticker", config=config)
        call_args = {**call_args, "ticker": ticker}
        if call_name in {"historical_prices", "technical_indicators", "news_search", "tavily_search"}:
            latest_end = brief.as_of if call_name in {"news_search", "tavily_search"} else brief.as_of + timedelta(days=1)
            try:
                end = date.fromisoformat(str(call_args.get("end")))
            except ValueError:
                end = None
            if end is not None and end > latest_end:
                return None, make_error(spec.name, "date_out_of_scope", "Tool call exceeds the brief's as-of date", config=config)

    source_ids: list[str] = []
    operand_refs = []
    if call_name == "financial_metric" and call_name in spec.allowed_tools:
        operand_refs = [call_args.get(key) for key in ("numerator", "denominator")]
        call_args, source_ids = resolve_metric_inputs(call_args, visible_rows)
        if not source_ids:
            return None, make_error(
                spec.name, "unsupported_calculation_inputs",
                "Both metric operands must match compatible observations from the shown tool records",
                config=config,
            )
    cache = None if call_name in {"financial_metric", "dcf"} else tool_cache
    scope = ""
    if call_name in {"financial_data", "news_search", "company_inv_rel", "tavily_search", "valuation_recovery"}:
        scope = f"{brief.exchange}:{brief.as_of}:{bool(config.sec_user_agent)}:{config.india_results_dir}"
    payload, error = run_cached_tool(tool_map, spec.allowed_tools, call_name, call_args, budget, config, cache,
                                     scope=scope)
    if payload is None:
        return None, error
    if call_name in {"financial_metric", "dcf"}:
        rows = payload.get("data") or []
        if any(
            not isinstance(row, dict) or not isinstance(row.get("metric"), str)
            or not isinstance(row.get("unit"), str) or not isinstance(row.get("value"), (int, float))
            for row in rows
        ):
            return None, make_error(spec.name, "malformed_tool_output", "Calculator result is missing a metric, value or unit", config=config)
        assumptions = [f"Observed operand evidence: {evidence_id}" for evidence_id in source_ids]
        if call_name == "financial_metric" and all(isinstance(ref, dict) for ref in operand_refs):
            assumptions.extend(
                f"{key} source: {ref['evidence_id']} · {ref['field']}"
                for key, ref in zip(("Numerator", "Denominator"), operand_refs)
            )
        claim_assumptions = assumptions if call_name == "financial_metric" else [
            f"DCF scenario assumption {key}: {call_args[key]}"
            for key in ("cash_flows", "discount_rate", "terminal_growth", "unit", "cash_flow_basis") if key in call_args
        ]
        return {
            **payload,
            "data": [{**row, "source_evidence_ids": source_ids, "calculation_assumptions": claim_assumptions,
                      "calculation_tool": call_name}
                     for row in rows],
            "evidence": [{**ev, "assumptions": [*(ev.get("assumptions") or []), *assumptions]}
                         for ev in payload.get("evidence") or [] if isinstance(ev, dict)],
        }, None
    return scope_tool_payload(call_name, payload, ticker, brief.as_of, frequency=call_args.get("frequency")), None


def _run_followup_loop(
    spec: SpecialistSpec,
    messages: list[BaseMessage],
    tool_map: dict[str, Any],
    budget: AgentBudget,
    config: Settings,
    tool_cache: ToolCache | None,
    llm_factory: Callable[[str], Any] | None,
    evidence_map: dict[str, Evidence],
    collected_summaries: list[dict[str, Any]],
    visible_rows: dict[str, dict[str, Any]],
    brief: ResearchBrief,
    brief_ctx: str,
    unavailable: list[UnavailableData],
    errors: list[ResearchError],
) -> None:
    if not spec.allow_followup_tools or spec.max_followup_turns <= 0:
        return
    active_tools: list[Any] = []
    tool_schema: dict[str, Any] = {}
    for name in sorted(spec.allowed_tools.intersection(tool_map)):
        if name == "valuation_recovery" and any(row["tool"] == name for row in collected_summaries):
            continue
        if name == "financial_metric":
            definition = convert_to_openai_tool(GroundedMetricRequest)
            definition["function"]["name"] = name
            active_tools.append(definition)
            tool_schema[name] = definition
        else:
            tool = tool_map[name]
            active_tools.append(tool)
            tool_schema[name] = {"description": tool.description, "parameters": tool.args}
    if not active_tools:
        return
    # Selection is a small routing task. Keep the role's larger reasoning allowance for analysis.
    final_limit = spec.max_output_tokens or config.specialist_output_tokens
    config = config.for_stage("tool_selection")
    models = role_models(spec.name, config)
    if not models:
        return

    model_idx = 0
    for _ in range(spec.max_followup_turns):
        if budget.is_timed_out() or budget.is_token_exhausted() or budget.tool_calls >= budget.tool_limit:
            break
        if execution_context.get() is not None and budget.llm_attempts >= config.agent_llm_limit - 1:
            break
        output_limit = spec.max_output_tokens or config.specialist_output_tokens
        reserve = min(1200, final_limit) if config.managed_chat else min(_FINAL_REPLY_RESERVE, output_limit, config.agent_output_tokens)
        if execution_context.get() is not None:
            draft_context, _ = pack_tool_context(collected_summaries, _FINAL_CONTEXT_CHARS)
            draft_prompt = model_prompt_cost(
                _draft_messages(spec, brief_ctx, draft_context), _contract(spec.name).model_json_schema(),
            )
            growth_room = (_FINAL_CONTEXT_CHARS - len(draft_context)) // 3
            reserve += draft_prompt + min(384, growth_room)
            tool_prompt = model_prompt_cost(messages, tool_schema)
        else:
            tool_prompt = 0
        tool_reply_floor = max(MIN_REPLY_TOKENS, min(256, output_limit))
        available = role_capacity(budget)
        if available - reserve - tool_prompt < tool_reply_floor:
            break

        response = None
        while model_idx < len(models):
            model_name = models[model_idx]
            try:
                max_tokens, reservation = model_call_limits(
                    messages, tool_schema, budget, output_limit, keep_tokens=reserve,
                )
                llm = (
                    llm_factory(model_name)
                    if llm_factory is not None
                    else get_role_llm(spec.name, config, model=model_name, max_tokens=max_tokens)
                )
                response = invoke_research_model(
                    llm.bind_tools(active_tools), messages, config, budget, model_name,
                    reservation=reservation,
                )
                break
            except Exception as exc:  # noqa: BLE001
                code, retryable = classify_provider_error(exc)
                errors.append(
                    make_error(
                        spec.name,
                        code,
                        f"Model '{model_name}' tool-loop call failed: {code}",
                        retryable=retryable,
                        config=config,
                    )
                )
                model_idx += 1
                if stop_model_attempts(code, budget):
                    break

        if response is None or not isinstance(response, AIMessage):
            break
        invalid = append_tool_turn(messages, response, spec.name, config)
        if invalid:
            errors.append(invalid)
            break
        if not response.tool_calls:
            break

        for call in response.tool_calls:
            call_name, call_args, call_id = call["name"], call["args"], call["id"]
            payload, err = _run_tool_call(
                spec, tool_map, call_name, call_args, budget, config, tool_cache, brief, visible_rows,
            )
            if err is not None:
                errors.append(err)
                messages.append(
                    ToolMessage(
                        content=wrap_untrusted(
                            "tool_error", json.dumps({"error": err.code, "message": err.message})
                        ),
                        tool_call_id=call_id,
                    )
                )
                continue
            assert payload is not None
            sanitized_rows = _ingest_payload(call_name, payload, evidence_map, unavailable, errors)
            compact = _compact_payload(call_name, {**payload, "data": sanitized_rows}, brief)
            collected_summaries.append(compact)
            content, _ = pack_tool_context([compact], 3200)
            visible_rows.update(_shown_rows(content, include_calculations=False))
            messages.append(
                ToolMessage(content=fence_tool_context(content), tool_call_id=call_id)
            )
        # Stop when a single targeted statement fetch supplied the requested missing period.
        if (config.managed_chat and spec.name == "fundamental"
                and len(response.tool_calls) == 1 and response.tool_calls[0]["name"] == "financial_data"
                and collected_summaries and collected_summaries[-1]["tool"] == "financial_data"
                and any(row.get("frequency") == "quarterly" for row in collected_summaries[-1]["data"])
                and not re.search(r"\b(?:ratio|calculate|cagr)\b", brief_ctx, re.I)):
            break


def _shown_rows(content: str, *, include_calculations: bool = True) -> dict[str, dict[str, Any]]:
    return {
        row["evidence_id"]: row
        for batch in json.loads(content)
        if include_calculations or batch["tool"] not in {"financial_metric", "dcf"}
        for row in batch["data"]
        if isinstance(row.get("evidence_id"), str)
    }


def _draft_messages(spec: SpecialistSpec, brief_ctx: str, evidence: str) -> list[BaseMessage]:
    return [
        SystemMessage(content=spec.system_prompt + "\n" + specialist_draft_prompt(spec.name)),
        HumanMessage(content=f"{brief_ctx}\n\nverified_evidence={fence_tool_context(evidence)}"),
    ]


def _valuation_retry(spec: SpecialistSpec, brief_ctx: str, evidence: str) -> tuple[list[BaseMessage], str] | None:
    """Repack only already exposed rows for one native structured repair."""
    if spec.name != "valuation" or len(evidence) <= 1600:
        return None
    compact, ids = pack_tool_context(json.loads(evidence), 1600, role=spec.name)
    if not ids:
        return None
    messages = _draft_messages(spec, brief_ctx, compact)
    messages.append(HumanMessage(content="Return only the strongest supported valuation finding. Cite only shown IDs."))
    return messages, compact


def _source_plan(spec, brief, assignment, tools, batches):
    """Yield one lookup at a time so later admissions can depend on actual results."""
    role = spec.name
    goal = " ".join([*brief.objectives, *(t.objective for t in brief.specialist_tasks if t.specialist == role)])
    gap = assignment.gap.detail if assignment and assignment.gap else ""
    search = "tavily_search" in tools and "tavily_search" in spec.allowed_tools
    documents = "company_inv_rel" in tools
    ticker = brief.ticker
    if role == "risk" and not gap and brief.checklist and not re.search(
        r"material risks?|business|regulatory|supply|competition|risk (?:assessment|profile)", goal, re.I
    ) and all(
        requirement.owner == "risk" and requirement.frequency != "event" for requirement in brief.checklist
    ):
        search = documents = False
    if role == "valuation" and not gap and re.search(r"\b(?:p/e|eps|multiple)\b", goal, re.I) and not re.search(
        r"risk|outlook|competition|scenario|forecast", goal, re.I
    ):
        search = False
    if gap and documents and role == "fundamental" and "company_inv_rel" in gap:
        # Results were already requested during initial research. Change the discovery focus.
        yield "company_inv_rel", dict(ticker=ticker, focus="segments")
        if not any(b["data"] for b in batches):
            yield "company_inv_rel", dict(ticker=ticker, focus="events")
        return
    if role == "risk" and is_bank(brief) and "company_inv_rel" in tools:
        # Reuse the same verified bank results as fundamentals, including on narrow risk requests.
        yield "company_inv_rel", dict(ticker=ticker, focus="results")
    if search:
        topic = search_topic(gap or goal, {"risk": "risks", "valuation": "valuation"}.get(role, "developments"))
        if role in {"risk", "valuation"} and not gap:
            topic = "risks"
        if gap and assignment.attempt > 1 and topic == "developments":
            topic = "corporate_action" if assignment.attempt == 2 else "regulation"
        start, end = news_window(brief, 90 if role != "news" or gap else 30)
        search_args = dict(ticker=ticker, start=start, end=end, topic=topic)
        if role != "valuation":
            yield "tavily_search", search_args
    prefetched = spec.prefetch_fn(brief)
    if role == "fundamental" and documents:
        # Get the primary period and issuer disclosures before optional quote or extra periods.
        statements = [(n, a) for n, a in prefetched if n == "financial_data"]
        if statements:
            yield statements[0]
            prefetched.remove(statements[0])
        yield "company_inv_rel", dict(ticker=ticker, focus="results")
    for name, args in prefetched:
        if role == "news" and search and name == "market_data":
            continue
        if role != "news" and name == "news_search" and any(b["tool"] == "tavily_search" and len(b["data"]) >= 2 for b in batches):
            continue
        yield name, args
    if role == "valuation" and "valuation_benchmarks" in tools:
        yield "valuation_benchmarks", dict(ticker=ticker)
    if role == "valuation" and "valuation_recovery" in tools:
        yield "valuation_recovery", dict(ticker=ticker)
    if role == "valuation" and search and not any(
        batch["tool"] == "valuation_recovery" and any("published_fair_value" in row for row in batch["data"])
        for batch in batches
    ):
        yield "tavily_search", search_args
    if not documents or (role == "valuation" and not gap and not search and not re.search(r"risk|outlook|forecast|scenario", goal, re.I)):
        return
    covered = any(b["tool"] in {"tavily_search", "news_search"} and any(
        mentions_company(row.get("headline", ""), brief.company, ticker) for row in b["data"]
    ) for b in batches)
    if role == "fundamental":
        segments = re.search(r"segment|business mix|demerger|division", gap or goal, re.I)
        if segments:
            yield "company_inv_rel", dict(ticker=ticker, focus="segments")
    elif role in {"risk", "valuation", "news"} and (role == "news" or gap or not covered):
        yield "company_inv_rel", dict(ticker=ticker, focus="events" if role == "news" else "risks")


def run_specialist(
    spec: SpecialistSpec,
    brief: ResearchBrief,
    *,
    attempt: int = 1,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
    research_id: str | None = None,
    assignment: ResearchAssignment | None = None,
    decisions: list[DecisionSummary] | None = None,
) -> tuple[SpecialistOutput, AgentUsageRecord]:
    """Run one bounded, evidence-grounded specialist agent against a validated ResearchBrief."""
    conflict = bool(assignment and assignment.gap and assignment.gap.code in {
        "conflicting_evidence", "currency_mismatch", "unsupported_claim",
    })
    config = (settings or get_settings()).for_stage(spec.name, conflict=conflict and spec.name in {"news", "technical", "fundamental"})
    if not config.managed_chat and spec.name == "news" and "tavily_search" not in {t.name for t in tools or []} and not config.tavily_api_key.get_secret_value():
        spec = replace(spec, allow_followup_tools=False)
    if config.managed_chat and spec.name == "news":
        # News can extend a thin or explicitly requested window beyond the initial feed.
        spec = replace(spec, allow_followup_tools=True, max_followup_turns=1)
    budget = AgentBudget(
        agent=spec.name,
        token_budget=config.specialist_token_budget,
        tool_limit=config.specialist_tool_limit,
        timeout_seconds=config.agent_timeout_seconds,
        research_id=research_id,
    )

    if brief.status != "complete" or not brief.ticker or brief.ticker.upper() == "UNRESOLVED":
        err = make_error(
            spec.name,
            "invalid_brief",
            f"Specialist '{spec.name}' requires a verified, complete ResearchBrief",
            config=config,
        )
        output = SpecialistOutput(
            specialist=spec.name,
            attempt=max(1, attempt),
            status="failed",
            completed_at=utc_now(),
            errors=[err],
        )
        return output, budget.to_usage_record("failed")

    tool_map = {t.name: t for t in tools} if tools is not None else bind_sources(DEFAULT_TOOL_MAP, brief, config, tool_cache)
    evidence_map: dict[str, Evidence] = (
        {ev.evidence_id: ev for ev in brief.evidence} if brief.as_of >= date.today() else {}
    )
    if spec.name == "valuation" and tools is None:
        from app.tools.valuation_recovery import bind_recovery
        tool_map["valuation_recovery"] = bind_recovery(brief, config, evidence_map)
    contracts = {name: tool_map[name].args_schema.model_json_schema()
                 for name in sorted(spec.allowed_tools.intersection(tool_map))}
    if "financial_metric" in contracts:
        contracts["financial_metric"] = GroundedMetricRequest.model_json_schema()
    spec = replace(spec, system_prompt=build_prompt(
        spec.name, tool_contracts=contracts, output_schema=_contract(spec.name).model_json_schema(), native=True,
    ))
    if assignment and assignment.gap:
        for peer in assignment.peers:
            if peer.specialist == spec.name:
                evidence_map.update({ev.evidence_id: ev for ev in peer.evidence
                                     if ev.available_by(brief.as_of) and ev.source.listing in (None, brief.ticker)})
    unavailable: list[UnavailableData] = []
    errors: list[ResearchError] = []
    collected_summaries: list[dict[str, Any]] = []

    # Step 1: Deterministic prefetch of core tools (reuses thread-safe session cache)
    for tool_name, args in _source_plan(spec, brief, assignment, tool_map, collected_summaries):
        if tool_name == "valuation_recovery":
            from app.tools.valuation_recovery import needs_recovery
            if not needs_recovery(brief, list(evidence_map.values())):
                continue
        if budget.is_timed_out() or budget.tool_calls >= budget.tool_limit:
            break
        payload, err = _run_tool_call(
            spec, tool_map, tool_name, args, budget, config, tool_cache, brief, {},
        )
        if err is not None:
            errors.append(err)
            continue
        assert payload is not None
        sanitized_rows = _ingest_payload(tool_name, payload, evidence_map, unavailable, errors)
        compact = _compact_payload(tool_name, {**payload, "data": sanitized_rows}, brief)
        if tool_name == "technical_indicators":
            for row in compact["data"]:
                source = evidence_map.get(row.get("evidence_id"))
                if source and source.period:
                    row["end"] = source.period.end.isoformat()
        collected_summaries.append(compact)

    if spec.name == "news":
        feeds = [batch for batch in collected_summaries if batch["tool"] in {"news_search", "tavily_search"}]
        if len(feeds) > 1:
            kept = distinct([row for feed in feeds for row in feed["data"]])
            for feed in feeds:
                feed["data"] = [r for r in kept if r in feed["data"]]
        collected_summaries.sort(key=lambda b: b["tool"] != "company_inv_rel")
    if spec.name in {"valuation", "risk"} and assignment and assignment.gap and assignment.peers:
        # Only prior verified evidence can be cited, and only in the last-resort research pass.
        rows = []
        for peer in assignment.peers:
            if peer.specialist == spec.name:
                continue
            for ev in peer.evidence:
                if (ev.evidence_id in evidence_map or not ev.available_by(brief.as_of)
                        or ev.source.listing not in (None, brief.ticker) or detect_prompt_injection(ev.observation)):
                    continue
                evidence_map[ev.evidence_id] = ev
                rows.append({"evidence_id": ev.evidence_id, "observation": ev.observation[:260],
                             "source": ev.source.name, "period": str(ev.period.end) if ev.period else None})
        if rows:
            collected_summaries.insert(0, {"tool": "verified_peer_sources", "data": rows[:4]})
    if any(batch["tool"] in {"tavily_search", "news_search"} and any(
        mentions_company(row.get("headline", ""), brief.company, brief.ticker) for row in batch["data"]
    ) for batch in collected_summaries):
        unavailable = [item for item in unavailable if item.item != "news"]
    brief_ctx = _brief_context(spec, brief, assignment)
    evidence_blob, _ = pack_tool_context(collected_summaries, _TOOL_CONTEXT_CHARS)
    visible_rows = _shown_rows(evidence_blob, include_calculations=False)

    # Step 2: Optional bounded LLM follow-up tool loop (for calculations/extra windows)
    if assignment and assignment.gap is not None:
        decision = think_tool(
            spec.name, list(visible_rows), [assignment.gap], [],
            can_research=budget.tool_calls < budget.tool_limit and not budget.is_timed_out(),
        )
        if decisions is not None:
            decisions.append(decision)
        if not spec.allow_followup_tools and decision.action == "continue":
            spec = replace(spec, allow_followup_tools=True, max_followup_turns=1)
    if (config.managed_chat and spec.name == "news" and not (assignment and assignment.gap)
            and not re.search(r"\b(?:week|quarter|months|years|since)\b", " ".join(brief.objectives), re.I)
            and sum(len(batch["data"]) for batch in collected_summaries if batch["tool"] in {"news_search", "tavily_search"}) >= 6):
        # A full recent feed covers an ordinary news request. A longer window or
        # targeted reassignment still has access to the genuine research loop.
        spec = replace(spec, allow_followup_tools=False)
    if config.managed_chat and brief.checklist and not (assignment and assignment.gap):
        objectives = [r for r in assess(brief, list(evidence_map.values()), [])
                      if r.requirement.owner == spec.name and r.requirement.essential]
        if objectives and all(r.status == "supported" for r in objectives) and not re.search(
            r"calculate|scenario|compare|cagr|ratio|quarter.over.quarter|year.over.year", " ".join(brief.objectives), re.I
        ):
            spec = replace(spec, allow_followup_tools=False)
    if spec.allow_followup_tools and budget.tool_calls < budget.tool_limit:
        loop_messages: list[BaseMessage] = [
            SystemMessage(content=f"{spec.system_prompt}\n{TOOL_SELECTION} "
                          f"At most {min(2, budget.tool_limit - budget.tool_calls)} tools this turn."),
            HumanMessage(
                content=f"{brief_ctx}\n\nprefetched={fence_tool_context(evidence_blob)}"
            ),
        ]
        _run_followup_loop(
            spec,
            loop_messages,
            tool_map,
            budget,
            config,
            tool_cache,
            llm_factory,
            evidence_map,
            collected_summaries,
            visible_rows,
            brief,
            brief_ctx,
            unavailable,
            errors,
        )

    if spec.name in {"fundamental", "technical", "news"} and assignment and assignment.gap and re.search(
        r"conflict|contradict|restatement|reconcil|demerger", assignment.gap.detail, re.I
    ):
        config = config.for_stage(spec.name, conflict=True)
    # Step 3: Structured findings grounded strictly in evidence_map
    specialist_cfg = config.model_copy(
        update={
            "agent_output_tokens": min(
                spec.max_output_tokens or config.specialist_output_tokens,
                config.agent_output_tokens,
            )
        }
    )
    # Fit whole evidence rows while leaving room to actually produce the structured reply.
    for max_chars in (_FINAL_CONTEXT_CHARS, 3200, 1800, 1200, 850):
        full_blob, shown_ids = pack_tool_context(collected_summaries, max_chars, role=spec.name)
        draft_messages = _draft_messages(spec, brief_ctx, full_blob)
        estimate = model_prompt_cost(draft_messages, _contract(spec.name).model_json_schema())
        # A reasoning-only completion is particularly costly for the two
        # smallest roles. Prefer fewer complete evidence rows to a tiny answer.
        target = 2500 if config.managed_chat and spec.name in {"technical", "news"} else _FINAL_REPLY_RESERVE
        if (execution_context.get() is None
                or role_capacity(budget) - estimate >= min(target, specialist_cfg.agent_output_tokens)):
            break
    shown_rows = _shown_rows(full_blob)
    draft, draft_errors = (None, [])
    if not any(error.stage == spec.name and error.code in {"auth_error", "invalid_request", "live_budget"} for error in errors):
        retry = _valuation_retry(spec, brief_ctx, full_blob) if config.managed_chat else None
        draft, draft_errors = invoke_structured_with_fallback(
            spec.name,
            _contract(spec.name),
            draft_messages,
            specialist_cfg,
            budget,
            llm_factory=llm_factory,
            json_repair=retry is None,
            repair_messages=retry[0] if retry else None,
        )
        if retry and draft is not None and any(
            err.code in {"malformed_output", "output_truncated"} for err in draft_errors
        ):
            shown_rows = _shown_rows(retry[1])
            shown_ids = set(shown_rows)
    errors.extend(draft_errors)

    claims: list[Claim] = []
    can_preserve_observations = draft is not None or any(
        error.code in {"malformed_output", "output_truncated", "budget_exhausted", "llm_limit_reached"}
        for error in draft_errors
    )
    if draft is None:
        if not errors:
            errors.append(
                make_error(
                    spec.name,
                    "malformed_output",
                    f"Specialist '{spec.name}' produced no valid output",
                    config=config,
                )
            )
        draft = SpecialistDraft()

    # Keep model commentary separate from figures emitted by the tools.
    valid_ids = evidence_map.keys() & shown_ids
    for idx, draft_claim in enumerate(draft.claims, start=1):
        grounded_ids = list(dict.fromkeys(eid.strip() for eid in draft_claim.evidence_ids))
        if not draft_claim.statement.strip() or not valid_ids.issuperset(grounded_ids):
            unavailable.append(
                UnavailableData(
                    item=f"ungrounded_claim_{idx}",
                    reason="Dropped empty claim or claim citing evidence absent from the model's evidence context",
                )
            )
            continue
        calculation_rows = [shown_rows[eid] for eid in grounded_ids if "calculation_assumptions" in shown_rows[eid]]
        input_ids = [eid for row in calculation_rows for eid in row["source_evidence_ids"]]
        if not evidence_map.keys() >= set(input_ids):
            unavailable.append(UnavailableData(item=f"ungrounded_claim_{idx}", reason="Missing calculation source evidence"))
            continue
        statement = draft_claim.statement.strip()
        if spec.name == "risk":
            draft_claim = RiskDraftClaim.model_validate(draft_claim)
        if spec.name == "risk" and any(
            re.search(r"\d|%|\b(?:percent|odds|one in|fifty.fifty)\b", v, re.I)
            for v in (statement, draft_claim.implication, draft_claim.uncertainty, draft_claim.mitigation,
                      draft_claim.monitoring_indicator) if v
        ):
            unavailable.append(UnavailableData(item=f"ungrounded_claim_{idx}", reason="Risk prose must be qualitative"))
            continue
        if detect_prompt_injection(statement) or any(
            detect_prompt_injection(value) for value in (draft_claim.implication, draft_claim.uncertainty, getattr(draft_claim, "mitigation", None), getattr(draft_claim, "monitoring_indicator", None)) if value
        ):
            unavailable.append(UnavailableData(item=f"ungrounded_claim_{idx}", reason="Filtered unsafe finding text"))
            continue
        if calculation_rows:
            results = []
            for row in calculation_rows:
                metric = row["metric"].replace("_", " ").capitalize()
                if row["calculation_tool"] == "dcf":
                    metric = "DCF scenario with assumed inputs"
                unit = row["unit"]
                value = f"{row['value']}{unit}" if unit in {"%", "x"} else f"{row['value']} {unit}"
                results.append(f"{metric}: {value}")
            statement = ". ".join(results)
        assumptions = [a.strip() for a in draft_claim.assumptions if a.strip()]
        assumptions.extend(a for row in calculation_rows for a in row["calculation_assumptions"])
        claims.append(
            Claim(
                claim_id=f"{spec.name}-c{len(claims) + 1}",
                statement=statement,
                evidence_ids=list(dict.fromkeys([*grounded_ids, *input_ids])),
                assumptions=list(dict.fromkeys(assumptions)),
                implication=draft_claim.implication or None,
                uncertainty=draft_claim.uncertainty or None,
                severity=(
                    draft_claim.severity
                    if spec.name == "risk" and draft_claim.implication and draft_claim.uncertainty else None
                ),
                risk_category=draft_claim.risk_category if spec.name == "risk" else None,
                likelihood=(draft_claim.likelihood if draft_claim.uncertainty and draft_claim.implication else "unknown")
                if spec.name == "risk" else None,
                mitigation=draft_claim.mitigation if spec.name == "risk" else None,
                monitoring_indicator=draft_claim.monitoring_indicator if spec.name == "risk" else None,
            )
        )

    for item in draft.unavailable_data:
        if item not in unavailable:
            unavailable.append(item)

    limited = any(error.code == "rate_limit" for error in errors)
    if not claims and (can_preserve_observations or limited):
        retained = evidence_map if can_preserve_observations else {
            eid: item for eid, item in evidence_map.items()
            if item.observations or (spec.name == "news" and item.source.url and item.source.published_at)
        }
        claims = observed_findings(spec.name, collected_summaries, retained, company=brief.company, ticker=brief.ticker)
        if claims:
            unavailable.append(UnavailableData(
                item=STRUCTURED_SUMMARY_GAP,
                reason=("The model rate limit prevented interpretation. Verified source observations remain available."
                        if limited else "Model synthesis produced no validated claims; only direct source observations were retained"),
            ))

    # Diagnostics remain in the audit even when a different source satisfied the mandate.
    checks = [o for o in assess(brief, list(evidence_map.values()), [])
              if o.requirement.owner == spec.name and o.requirement.essential]
    blocking = any(item.item == STRUCTURED_SUMMARY_GAP or item.item.startswith("ungrounded_claim_")
                   or re.search(r"conflict|contradict|unsafe", item.reason, re.I) for item in unavailable)
    missing = [o.requirement.objective for o in checks if o.status != "supported"]
    if missing:
        unavailable.append(UnavailableData(item="Required coverage", reason=", ".join(missing)))
    covered = bool(checks and not missing and not blocking and claims)
    # Determine final status honoring SpecialistOutput validators
    if not claims and errors:
        status = "failed"
    elif (any(e.stage not in {"Yahoo news", "Finnhub news", "tavily_search", "company_inv_rel",
                             "Yahoo peers", "Finnhub valuations", "Yahoo growth estimates"}
              for e in errors) or (errors or unavailable) and not covered):
        status = "partial"
    elif not claims:
        unavailable.append(
            UnavailableData(item="claims", reason="No evidence-backed claims were generated")
        )
        status = "partial"
    else:
        status = "complete"

    # Retain referenced evidence + brief/non-news evidence (avoid storing hundreds of unused articles)
    referenced_ids = {eid for c in claims for eid in c.evidence_ids}
    if len(evidence_map) > 25:
        top_events = {row["evidence_id"] for b in collected_summaries
                      for row in b["data"] if row.get("event") and row.get("evidence_id") in shown_ids}
        kept_ids = referenced_ids | top_events | {ev.evidence_id for ev in brief.evidence}
        kept_ids.update(eid for eid, ev in evidence_map.items() if ev.observations or ev.price_bars
                        or (ev.source.form == "8-K" and ev.source.accession))
        retained_evidence = [ev for eid, ev in evidence_map.items() if eid in kept_ids]
        if not retained_evidence:
            retained_evidence = list(evidence_map.values())[:10]
    else:
        retained_evidence = list(evidence_map.values())

    output = SpecialistOutput(
        specialist=spec.name,
        attempt=max(1, attempt),
        status=status,
        completed_at=utc_now(),
        claims=claims,
        evidence=retained_evidence,
        assumptions=list(dict.fromkeys(a.strip() for a in draft.assumptions if a.strip())),
        unavailable_data=unavailable,
        errors=errors,
    )
    return output, budget.to_usage_record(status)


def specialist_node_update(
    spec: SpecialistSpec,
    state: ResearchState,
    *,
    attempt: int = 1,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
) -> dict[str, Any]:
    """LangGraph-compatible node update for ResearchState reducers."""
    brief = state.get("brief")
    if brief is None:
        err = make_error(
            spec.name,
            "missing_brief",
            f"Cannot run specialist '{spec.name}' without ResearchBrief in state",
            config=settings,
        )
        output = SpecialistOutput(
            specialist=spec.name,
            attempt=max(1, attempt),
            status="failed",
            completed_at=utc_now(),
            errors=[err],
        )
        return {
            "specialist_outputs": [output],
            "errors": [err],
        }
    output, usage = run_specialist(
        spec,
        brief,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
        research_id=state.get("research_id"),
        assignment=state["wave"][0] if state.get("wave") else None,
        decisions=(decisions := []),
    )
    update: dict[str, Any] = {
        "specialist_outputs": [output],
        "usage": [usage],
    }
    if output.evidence:
        update["evidence"] = list(output.evidence)
    if output.errors:
        update["errors"] = list(output.errors)
    if decisions:
        update["decisions"] = decisions
    return update
