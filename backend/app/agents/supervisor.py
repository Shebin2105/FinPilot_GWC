"""Plan and review specialist research without doing financial calculations."""

from collections.abc import Callable
import json
import re
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.agents.prompts import (
    BANK_GUIDANCE, SUPERVISOR_INCREMENTAL, SUPERVISOR_RECOVERY, build_prompt, supervisor_stage,
)
from app.agents.briefing import ALL_SPECIALISTS, _default_specialist_tasks
from app.workflow.requirements import assess, is_bank
from app.workflow.technical_scope import technical_scope
from app.tools.price_models import ranges
from app.workflow.sectors import guidance, profile, named
from app.agents.guardrails import (
    AgentBudget, detect_prompt_injection, invoke_structured_with_fallback, make_error,
    model_prompt_cost, role_capacity, wrap_untrusted,
)
from app.agents.observed_findings import STRUCTURED_SUMMARY_GAP
from app.agents.research_tools import think_tool, unrequested_fiscal_year
from app.core.config import ROLE_TOKENS, Settings
from app.core.execution import record_control
from app.models.evidence import Evidence, FinancialObservation
from app.models.orchestration import (
    PeerFinding, ResearchAssignment, DecisionSummary, FollowUp, GapResolution, PlannedTask, ResearchGap, ResearchPlan, ReviewDecision,
)
from app.models.schemas import (
    AgentUsageRecord, EvidenceConflict, ResearchBrief, ResearchError, ResearchRequest, Specialist, SpecialistOutput,
)

_FOCUS = {
    "fundamental": r"quarterly results|interim results|profitability|segments?|earnings(?! variability)|financial (?:statements|performance|health)|fundamentals?|revenue|margins?|cash flows?|capex|capital expenditure|gross profit|net income|operating income|total assets",
    "news": r"news|headlines?|catalysts?|sentiment|recent developments",
    "valuation": r"cheap|expensive|overpriced|underpriced|overvalued|undervalued|fairly valued|fair value|valuations?|dcf|ddm|dividend discount|intrinsic value|price target|multiples?|p/?e|p/?b|peg|eps",
    "risk": r"risks?|expected shortfall|var\b|refinancing|earnings variability|leverage|liquidity|debt|regulatory|drawdown|volatility|downside deviation|interest coverage|current ratio",
}
_BROAD = re.compile(r"\b(?:comprehensive|overall|full|deep dive|all five|all areas)\b", re.I)
_COMPLEX = re.compile(r"\b(?:compare|versus|reconcile|despite|depend|scenario|impact|vs)\b", re.I)
_REQUESTED_METRICS = {
    "fundamental": (
        ("revenue", r"\brevenue\b", {"revenue"}),
        ("margin", r"\b(?:net |profit )?margins?\b", {"net margin", "profit_margin"}),
        ("gross_margin", r"\bgross margins?\b", {"gross margin"}),
        ("operating_margin", r"\boperating margins?\b", {"operating margin"}),
        ("cash_flow", r"\b(?:operating |free )?cash flows?\b", {"operating cash flow", "free cash flow"}),
    ),
    "technical": (
        ("volume", r"\b(?:trading volume|volume trends?)\b",
         {"daily trading volume", "recent versus prior 20-session average volume"}),
    ),
    "valuation": (
        ("eps", r"\beps\b", {"diluted eps", "pe", "trailing eps", "forward eps"}),
        ("market_cap", r"\bmarket cap(?:italization)?\b", {"market capitalization"}),
        ("p_e", r"\b(?:p/?e|earnings multiple)\b", {"pe", "trailing p/e", "forward p/e"}),
        ("ev_multiple", r"\b(?:ev[/ -]ebitda|enterprise value multiple)\b", {"ev_multiple", "ev/ebitda"}),
    ),
    "risk": (
        ("liquidity", r"\b(?:liquidity|current ratio)\b", {"current ratio", "current_ratio"}),
        ("debt", r"\b(?:debt|leverage)\b", {"total debt", "debt-to-equity", "debt_to_equity"}),
        ("drawdown", r"\bdrawdown\b", {"maximum drawdown"}),
    ),
}
_LONG_WINDOW = re.compile(r"\b(?:12[-‑– ]months?|one year|annual|long[-‑ ]term)\b", re.I)
_SHORT_WINDOW = re.compile(r"\b(?:20[-‑– ]day|short[-‑ ]term|recent pullback|near[-‑ ]term)\b", re.I)


def _different_windows(detail: str) -> bool:
    return bool(
        _LONG_WINDOW.search(detail) and _SHORT_WINDOW.search(detail)
        and re.search(r"pullback|momentum|moving average|uptrend|downtrend", detail, re.I)
    )


def _unavailable_source(role: Specialist, detail: str) -> bool:
    if role == "news":
        return bool(re.search(r"\b(?:paywalled|subscriber.only|proprietary analyst)\b", detail, re.I))
    if role in {"fundamental", "valuation", "risk"}:
        return bool(re.search(r"\b(?:proprietary database|paid terminal)\b", detail, re.I))
    return False


def _different_basis(detail: str) -> bool:
    return bool(
        re.search(r"\b(?:forecast|prediction|projects?|opinion|projection)\b", detail, re.I)
        and re.search(r"\b(?:current|as of|already|historical|reported|opinion pieces)\b", detail, re.I)
    )


def _request_scope(query: str) -> list[Specialist]:
    scope = technical_scope(query)
    if _BROAD.search(query) and not re.search(r"\bonly\b", query, re.I):
        return [role for role in ALL_SPECIALISTS if role != "technical" or not scope.excluded]
    focus_query = scope.text
    if re.search(r"\b(?:quarterly|q[1-4]|interim)\b", focus_query, re.I):
        focus_query = re.sub(r"\beps\b", "earnings", focus_query, flags=re.I)
    selected = {name for name, pattern in _FOCUS.items() if re.search(rf"\b(?:{pattern})\b", focus_query, re.I)}
    if scope.requested:
        selected.add("technical")
    return [role for role in ALL_SPECIALISTS if role in selected]


def _brief_summary(brief: ResearchBrief) -> dict[str, Any]:
    if brief.supervisor_brief:
        return json.loads(brief.supervisor_brief)
    return {
        "ticker": brief.ticker,
        "as_of": brief.as_of.isoformat(),
        "currency": brief.currency,
        "horizon": (brief.investment_horizon or "")[:120],
        "objectives": [item[:180] for item in brief.objectives[:4]],
        "constraints": [item[:140] for item in brief.constraints[:4]],
        "requirements": [item[:140] for item in brief.requirements[:4]],
    }


def _budget(config: Settings, research_id: str) -> AgentBudget:
    # The generic agent default predates the managed supervisor allocation.
    # Honor a deliberately lower local ceiling, including an environment override.
    limit = config.agent_token_budget
    if config.managed_chat and "agent_token_budget" not in config.model_fields_set:
        limit = ROLE_TOKENS["supervisor"]
    return AgentBudget("supervisor", min(limit, ROLE_TOKENS["supervisor"]), 0,
                       config.agent_timeout_seconds, research_id=research_id)


def plan_research(
    request: ResearchRequest,
    brief: ResearchBrief,
    config: Settings,
    research_id: str,
    *,
    llm_factory: Callable[[str], Any] | None = None,
    decisions: list[DecisionSummary] | None = None,
) -> tuple[ResearchPlan, AgentUsageRecord, list[ResearchError]]:
    """Route straightforward requests directly and use a structured planner for ambiguous scope."""
    budget = _budget(config, research_id)
    mandate = _brief_summary(brief)
    if lens := guidance(brief, "supervisor"):
        mandate["sector_review"] = lens
    if is_bank(brief):
        mandate["bank_review"] = BANK_GUIDANCE["supervisor"]
    scope = technical_scope(request.query)
    focus = _request_scope(request.query)
    eligible = [role for role in ALL_SPECIALISTS if role != "technical" or not scope.excluded]
    sector = profile(brief)
    if sector and any(named(request.query, m) for m in sector.metrics) and not focus:
        focus = ["fundamental"]
    # A user's risk tolerance or income goal is context, not a narrow risk or income mandate.
    if mandate.get("profile") and not re.search(r"\bonly\b", request.query, re.I):
        focus = eligible
    default_tasks = _default_specialist_tasks(brief.company, brief.ticker, brief.investment_horizon)
    by_role = {task.specialist: task for task in brief.specialist_tasks}
    fallback = ResearchPlan(tasks=[
        PlannedTask(
            specialist=name, objective=task.objective[:240],
            priority="high" if len(focus) == 1 else task.priority,
            required_evidence=task.required_evidence[:4], key_questions=task.key_questions[:3],
        )
        for name in focus or eligible
        for task in [by_role.get(name, default_tasks[name])]
    ])
    simple_broad = bool(re.fullmatch(
        r"\s*(?:please\s+)?(?:analy[sz]e|research|review|evaluate)\s+[\w .&-]{1,90}[.!?]?\s*",
        request.query, flags=re.I,
    ))
    checkpoint = think_tool("supervisor", brief.evidence_ids, [], [], can_research=True,
                            planning=[task.specialist for task in fallback.tasks])
    if decisions is not None:
        decisions.append(checkpoint)
    if (focus and not _COMPLEX.search(request.query)) or simple_broad:
        return fallback, budget.to_usage_record("complete"), []

    # The deterministic plan remains usable even if a complex planning request
    # fails. Leave most of the role balance for inspecting actual findings.
    if config.managed_chat:
        budget.token_budget = min(budget.token_budget, 4500)
    data = {"request": request.query[:450], "brief": mandate, "expected_roles": focus, "proposed_roles": checkpoint.requirements}
    config = (config.for_stage("supervisor_plan") if config.managed_chat
              else config.model_copy(update={"agent_output_tokens": config.supervisor_output_tokens}))
    plan, errors = invoke_structured_with_fallback(
        "supervisor", ResearchPlan,
        [
            SystemMessage(content=_supervisor_prompt(ResearchPlan)),
            HumanMessage(content=wrap_untrusted("planning_input", json.dumps(data), max_chars=6500)),
        ],
        config, budget, llm_factory=llm_factory,
    )
    if plan is None:
        return fallback, budget.to_usage_record("partial" if errors else "complete"), errors
    # Repair before the scheduler releases unselected budgets. Preserve the planner's
    # useful objectives and dependency graph, adding missing obligations as roots.
    allowed = set(eligible)
    if focus and re.search(r"\bonly\b", request.query, re.I):
        allowed.intersection_update(focus)
    tasks = [task for task in plan.tasks if task.specialist in allowed]
    if any(set(task.depends_on) - allowed for task in tasks):
        # Silently stripping a prerequisite would change the meaning of its dependent task.
        return fallback, budget.to_usage_record("complete"), errors
    present = {task.specialist for task in tasks}
    tasks.extend(task for task in fallback.tasks if task.specialist in focus and task.specialist not in present)
    return ResearchPlan(tasks=tasks or fallback.tasks), budget.to_usage_record("complete"), errors


def latest_findings(outputs: list[SpecialistOutput]) -> dict[Specialist, SpecialistOutput]:
    """Keep synthesized findings when a later attempt only recovered direct observations."""
    by_role: dict[Specialist, SpecialistOutput] = {}
    for output in sorted(outputs, key=lambda item: item.attempt):
        previous = by_role.get(output.specialist)
        if previous and previous.claims:
            fallback = any(gap.item == STRUCTURED_SUMMARY_GAP for gap in output.unavailable_data)
            previous_fallback = any(gap.item == STRUCTURED_SUMMARY_GAP for gap in previous.unavailable_data)
            if not output.claims or (fallback and not previous_fallback):
                continue
        if previous:
            # Targeted research updates the interpretation without discarding earlier statement periods.
            prior = {e.evidence_id: e for e in previous.evidence}
            for e in output.evidence:
                if e.evidence_id in prior and prior[e.evidence_id] != e:
                    raise ValueError("A follow-up changed a previously observed evidence record")
                prior[e.evidence_id] = e
            output = output.model_copy(update={"evidence": list(prior.values())})
        by_role[output.specialist] = output
    return by_role


def conduct_research(
    task: PlannedTask, attempt: int, iteration: int, depends_on: list[str],
    peers: list[PeerFinding], gap: ResearchGap | None = None,
) -> ResearchAssignment:
    """Build one typed Send payload. Only the scheduler can execute specialist work."""
    if not 1 <= attempt <= 3 or (attempt > 1) != bool(gap):
        raise ValueError("Unexpected specialist attempt")
    if gap and (not gap.actionable or gap.specialist != task.specialist or not depends_on):
        raise ValueError("Follow-up must address the assigned research gap")
    return ResearchAssignment(task_id=f"{task.specialist}:{attempt}", task=task, attempt=attempt,
                              iteration=iteration, depends_on=depends_on, peers=peers, gap=gap)


def _supervisor_prompt(schema) -> str:
    from pydantic import TypeAdapter
    contracts = {fn.__name__: TypeAdapter(fn).json_schema()
                 for fn in (think_tool, conduct_research, verify_findings)}
    return build_prompt("supervisor", tool_contracts=contracts,
                        output_schema=schema.model_json_schema(), native=True) + supervisor_stage(schema.__name__)


def _target(brief, req):
    fields = ", ".join(req.metrics) or req.objective
    source = ("company_inv_rel segments" if "segment" in fields.lower() else
              "company_inv_rel segments or supplemental earnings tables" if req.frequency in {"annual", "quarterly"}
              else "company_inv_rel events and dated reporting" if req.frequency == "event"
              else req.source_types[0] if req.source_types else req.basis)
    return (f"{brief.ticker} · retrieve {req.frequency} {fields} through {brief.as_of} via {source}. "
            "Cite date, basis and units. Skip previously exhausted sources.")[:240]


def verify_findings(
    request: ResearchRequest, brief: ResearchBrief, plan: ResearchPlan,
    outputs: list[SpecialistOutput], evidence: dict[str, Evidence],
) -> tuple[list[ResearchGap], list[EvidenceConflict]]:
    record_control("supervisor", "verify_findings")
    latest = latest_findings(outputs)
    newest = {out.specialist: out for out in sorted(outputs, key=lambda item: item.attempt)}
    gaps: list[ResearchGap] = []
    groups: dict[tuple[Any, ...], list[tuple[Specialist, str, FinancialObservation]]] = {}
    requested = " ".join([request.query, *brief.requirements, brief.investment_horizon or ""])
    asks_dcf = re.search(r"\bdcf\b|discounted cash flow", " ".join([request.query, *brief.requirements]), re.I)
    for task in plan.tasks:
        role = task.specialist
        out = latest.get(role)
        if out is None:
            gaps.append(ResearchGap(specialist=role, code="missing_output", detail="No specialist findings were returned"))
            continue
        refs = list(dict.fromkeys(eid for claim in out.claims for eid in claim.evidence_ids))
        received: set[str] = set()
        for eid in dict.fromkeys([*refs, *(record.evidence_id for record in out.evidence)]):
            item = evidence.get(eid)
            if item is None or not item.available_by(brief.as_of):
                if eid not in refs:
                    continue
                gaps.append(ResearchGap(
                    specialist=role, code="unsupported_claim", detail="A claim cited unavailable or out-of-cutoff evidence",
                ))
                continue
            observations = list(item.observations)
            if item.value is not None:
                observations.append(FinancialObservation(metric=item.observation, value=item.value, unit=item.unit,
                                                         period=item.period))
            for obs in observations:
                if obs.period is not None and obs.period.end > brief.as_of:
                    continue
                symbol = obs.unit.split("/", 1)[0]
                if brief.currency and re.fullmatch(r"[A-Z]{3}", symbol) and symbol != brief.currency:
                    gaps.append(ResearchGap(
                        specialist=role, code="currency_mismatch", evidence_ids=[eid],
                        detail=f"Reconcile {obs.metric} in {obs.unit} with {brief.currency} before comparison",
                    ))
                    continue
                received.add(obs.metric.casefold())
                if obs.period is None:
                    continue
                # Separate different scenarios and observation windows before comparing values.
                statement = obs.period.label in {"annual", "quarterly"}
                key = (
                    obs.metric.casefold().strip(), None if statement else obs.period.start, obs.period.end,
                    obs.period.label, obs.unit, obs.price_basis,
                    # A missing basis cannot establish agreement with an explicit filing.
                    None if statement else tuple(sorted(item.assumptions)),
                )
                groups.setdefault(key, []).append((role, eid, obs))
        for code, trigger, labels in _REQUESTED_METRICS.get(role, ()):
            if re.search(trigger, requested, re.I) and not (labels & received):
                gaps.append(ResearchGap(
                    specialist=role, code=f"missing_metric_{code}",
                    detail=f"Find {code.replace('_', ' ')} for the requested horizon with the exact value, unit, "
                           "period and source. If deriving it, cite both compatible inputs.",
                ))
        if not out.claims or (out.unavailable_data and out.status != "complete") or newest[role].status == "failed":
            errors = newest[role].errors
            current = [
                entry for entry in out.unavailable_data
                if entry.item != "Required coverage" and not unrequested_fiscal_year(entry.item, requested, brief.as_of.year)
            ]
            missing = [entry.item for entry in current if not _unavailable_source(role, entry.item)][:3]
            missing = [item for item in missing if item != STRUCTURED_SUMMARY_GAP]
            retryable = any(error.retryable for error in errors)
            permanent_limit = any(error.code in {
                "auth_error", "config_error", "model_unavailable", "budget_exhausted",
                "llm_limit_reached", "tool_limit_reached",
            } for error in errors)
            if missing or current or not out.claims or newest[role].status == "failed":
                detail = "Verify missing evidence for " + ", ".join(missing) if missing else (
                    "The model could not complete its interpretation. Verified evidence remains available."
                    if out.claims and any(entry.item == STRUCTURED_SUMMARY_GAP for entry in current) else
                    "The current data tools could not supply the requested source coverage"
                    if current and out.claims and newest[role].status != "failed" else "No usable findings from the latest attempt"
                )
                gaps.append(ResearchGap(
                    specialist=role, code="missing_evidence", detail=detail[:240], evidence_ids=refs[:5],
                    actionable=not permanent_limit and (retryable or not errors)
                    and (bool(missing) or not out.claims or newest[role].status == "failed"),
                ))
        if role == "valuation" and asks_dcf and not any(
            band.method == "DCF" for band in ranges(brief, list(evidence.values()), [])
        ) and not any(
            evidence[eid].observation.casefold() == "dcf"
            and evidence[eid].value is not None and evidence[eid].unit
            and all(any(key in a for a in evidence[eid].assumptions)
                    for key in ("cash_flows", "discount_rate", "terminal_growth"))
            for eid in refs if eid in evidence
        ):
            gaps.append(ResearchGap(
                specialist=role, code="missing_valuation_inputs",
                detail="Supply a sourced valuation context and explicit cash flow, discount rate and terminal growth assumptions",
                evidence_ids=refs[:5],
            ))

    conflicts: list[EvidenceConflict] = []
    for members in groups.values():
        records = {eid: obs for _, eid, obs in members}
        values = [item.value for item in records.values()]
        if len(set(values)) < 2 or max(values) - min(values) <= max(map(abs, values)) / 1_000_000:
            continue
        ids = list(records)[:6]
        item = records[ids[0]]
        description = f"Different {item.unit} values for {item.metric[:130]} for the period ending {item.period.end}"
        if len({evidence[eid].source.reporting_basis for eid in ids}) > 1:
            description += ". Reporting bases differ or are unspecified. Do not combine these observations"
        conflicts.append(EvidenceConflict(description=description, evidence_ids=ids))
        role = next(role for role, eid, _ in members if eid == ids[0])
        gaps.append(ResearchGap(
            specialist=role, code="conflicting_evidence", detail=description, evidence_ids=ids,
        ))
    for item in assess(brief, list(evidence.values()), conflicts):
        requirement = item.requirement
        if (not requirement.essential or item.status in {"supported", "inapplicable"}
                or requirement.frequency == "quarterly"):
            continue
        if any(g.specialist == requirement.owner and g.code.startswith("missing_metric_") for g in gaps):
            continue
        gaps.append(ResearchGap(
            specialist=requirement.owner, code="coverage_gap",
            detail=_target(brief, requirement),
            evidence_ids=item.evidence_ids[:6],
            # Generic missing history is a limitation unless a new source or explicit
            # objective makes it actionable. Never repeat an identical price window.
            actionable=(requirement.frequency == "event" or (
                requirement.frequency == "annual" and any(
                    word in requested.casefold() for word in ("filing", "investor", "disclosure")
                )
            )),
        ))
    return gaps, conflicts


def _review_changes(
    outputs: list[SpecialistOutput], tasks: list[ResearchAssignment],
) -> dict[Specialist, SpecialistOutput]:
    """Select only changes from this wave, before latest_findings merges old evidence."""
    active = {task.task_id: task for task in tasks}
    changes = {}
    for out in outputs:
        task = active.get(out.task_id)
        if not task or task.task.specialist != out.specialist or task.attempt != out.attempt:
            continue
        previous = [old for old in outputs if old.specialist == out.specialist and old.attempt < out.attempt]
        prior_ids = {e.evidence_id for old in previous for e in old.evidence}
        prior_claims = {(c.statement, frozenset(c.evidence_ids)) for old in previous for c in old.claims}
        claims = [c for c in out.claims if (c.statement, frozenset(c.evidence_ids)) not in prior_claims]
        cited = {eid for claim in claims for eid in claim.evidence_ids}
        records = [e for e in out.evidence if e.evidence_id not in prior_ids or e.evidence_id in cited]
        if claims or records:
            changes[out.specialist] = out.model_copy(update={"claims": claims, "evidence": records})
    return changes


def _review_input(
    request: ResearchRequest, brief: ResearchBrief, plan: ResearchPlan,
    findings: dict[Specialist, SpecialistOutput], evidence: dict[str, Evidence],
    gaps: list[ResearchGap], prior: list[ResearchGap], conflicts: list[EvidenceConflict],
    *, incremental: bool, can_follow_up: bool,
) -> dict[str, Any]:
    """Pack complete claims and source records. Full-history checks run separately."""
    roles = set(findings)
    rows = []
    catalog = {}
    for task in plan.tasks:
        out = findings.get(task.specialist)
        if not out:
            continue
        eligible = {e.evidence_id: e for e in out.evidence
                    if e.evidence_id in evidence and e.available_by(brief.as_of)}
        claims = []
        for claim in out.claims:
            refs = list(dict.fromkeys(claim.evidence_ids))
            if not refs or not eligible.keys() >= set(refs):
                continue
            claims.append({"claim": claim.statement[:190], "evidence": refs[:3]})
            if len(claims) == (3 if incremental else 2):
                break
        records = sorted((e for e in eligible.values() if e.observations),
                         key=lambda e: max((p.period.end for p in e.observations if p.period), default=brief.as_of),
                         reverse=True)
        cited = [eid for c in claims for eid in c["evidence"]]
        keys = dict.fromkeys(cited + [e.evidence_id for e in records[:1]])
        row = {"role": out.specialist, "status": out.status, "claims": claims}
        if not incremental:
            row["objective"] = task.objective[:140]
            row["observed_metrics"] = sorted({obs.metric for e in records for obs in e.observations})[:20]
        if records and records[0].evidence_id not in cited:
            row["available_evidence"] = [records[0].evidence_id]
        rows.append(row)
        for eid in keys:
            if eid in catalog:
                continue
            item = eligible[eid]
            record = {"observation": item.observation[:90]}
            if item.value is not None:
                record.update(value=str(item.value), unit=item.unit)
            if item.period:
                record["period"] = item.period.model_dump(mode="json", exclude_none=True)
            if item.assumptions:
                record["assumptions"] = [a[:80] for a in item.assumptions[:2]]
            if item.observations:
                # Avoid resending an entire daily history or a full statement table.
                metrics = {}
                for point in item.observations:
                    old = metrics.get(point.metric)
                    if old is None or (point.period and (not old.period or point.period.end > old.period.end)):
                        metrics[point.metric] = point
                record["observations"] = [
                    [p.metric, str(p.value), p.unit, p.period.end.isoformat() if p.period else None]
                    for p in list(metrics.values())[:6]
                ]
            catalog[eid] = record

    payload = {
        "question": request.query[:300], "can_follow_up": can_follow_up,
        "findings": rows, "evidence": catalog,
        "known_gaps": [g.detail for g in gaps if g.specialist in roles][:5],
        "prior_gaps": [{"specialist": g.specialist, "code": g.code, "detail": g.detail}
                       for g in prior if g.specialist in roles][:6],
        "conflicts": [c.description[:160] for c in conflicts
                      if not incremental or catalog.keys() & set(c.evidence_ids)][:4],
    }
    if incremental:
        payload["update_for"] = brief.ticker
        payload["as_of"] = brief.as_of.isoformat()
    else:
        payload["brief"] = _brief_summary(brief)
        payload["checklist"] = [
            [o.requirement.owner, o.requirement.objective[:120], o.status]
            for o in assess(brief, list(evidence.values()), conflicts) if o.requirement.essential
        ][:15]
    return payload


def _compact_review(payload: dict[str, Any]) -> dict[str, Any]:
    """Retry only a short, cited summary. Keep the full evidence in workflow state."""
    compact = {k: payload[k] for k in ("can_follow_up", "prior_gaps", "conflicts")}
    compact["question"] = payload["question"][:180]
    compact["known_gaps"] = [detail[:100] for detail in payload["known_gaps"][:3]]
    compact["prior_gaps"] = [{**g, "detail": g["detail"][:100]} for g in payload["prior_gaps"][:3]]
    compact["conflicts"] = [text[:100] for text in payload["conflicts"][:2]]
    rows = []
    ids = set()
    for row in payload["findings"]:
        reduced = {"role": row["role"], "status": row["status"]}
        if row["claims"]:
            claim = row["claims"][0]
            reduced.update(claim=claim["claim"][:120], evidence=claim["evidence"])
            ids.update(claim["evidence"])
        elif row.get("available_evidence"):
            reduced["evidence"] = row["available_evidence"]
            ids.update(row["available_evidence"])
        rows.append(reduced)
    compact["findings"] = rows
    compact["evidence"] = {eid: record["observation"][:65]
                           for eid, record in payload["evidence"].items() if eid in ids}
    return compact


def _review_messages(payload: dict[str, Any], *, recovery: bool = False) -> list[BaseMessage]:
    prompt = SUPERVISOR_RECOVERY if recovery else _supervisor_prompt(ReviewDecision)
    if "update_for" in payload and not recovery:
        prompt += SUPERVISOR_INCREMENTAL
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return [SystemMessage(content=prompt), HumanMessage(content=wrap_untrusted("review_input", text, len(text)))]


def _focused_review(payload: dict[str, Any], samples: int) -> dict[str, Any]:
    """Drop duplicate inventories before reducing the number of observations per source."""
    # The deterministic checklist covers every metric. Keep the user mandate,
    # all roles, claims, citations, comparison bases, gaps and conflicts intact.
    focused = dict(payload)
    focused["findings"] = [
        {key: value for key, value in row.items() if key not in {"observed_metrics", "objective"}}
        for row in payload["findings"]
    ]
    catalog = {}
    for eid, record in payload["evidence"].items():
        item = dict(record)
        if "observations" in item:
            # Prefer values named in a claim over arbitrary leading table rows.
            text = " ".join(c["claim"] for row in focused["findings"]
                            for c in row["claims"] if eid in c["evidence"]).casefold()
            ranked = sorted(item["observations"], key=lambda p: p[0].casefold() not in text)
            item["observations"] = ranked[:samples]
        catalog[eid] = item
    focused["evidence"] = catalog
    return focused


def _run_review(payload, config, budget, llm_factory):
    """Fit one primary decision and, if needed, one reasoning-free recovery in this role."""
    messages = _review_messages(payload)
    compact = _compact_review(payload)
    recovery = _review_messages(compact, recovery=True)
    if config.managed_chat:
        schema = ReviewDecision.model_json_schema()
        available = role_capacity(budget)
        prompt = model_prompt_cost(messages, schema)
        retry_prompt = model_prompt_cost(recovery, schema)
        # This headroom is local to the supervisor and reusable on the next wave.
        # A length finish must not strand the role without enough for another prompt.
        repair_cost = retry_prompt + 768
        first_review = config.active_stage == "supervisor_review"
        minimum = 4096 if first_review else 1024
        # Preserve the same pressure to trim repeated inputs after increasing
        # the allowance. A five-role review hit length at 8,171 tokens.
        target = min(12_192, config.agent_output_tokens)
        if first_review and prompt + repair_cost + target > available:
            original = payload
            for samples in (2, 1):
                candidate = _focused_review(original, samples)
                shorter = _review_messages(candidate)
                cost = model_prompt_cost(shorter, schema)
                if cost < prompt:
                    messages, payload, prompt = shorter, candidate, cost
                if prompt + repair_cost + target <= available:
                    break
        if available - prompt - repair_cost < minimum and retry_prompt < prompt:
            messages, payload, prompt = recovery, compact, retry_prompt
        room = available - prompt
        if room < 512 or config.agent_output_tokens < 512:
            return None, [make_error("supervisor", "budget_exhausted",
                                     "Insufficient supervisor balance for a compact verified review")], payload
        if room >= minimum + repair_cost:
            room -= repair_cost
        elif room < minimum:
            # A short final request should go directly to the answer.
            config = config.for_stage("supervisor_repair")
        config = config.model_copy(update={"agent_output_tokens": min(config.agent_output_tokens, room)})
    draft, errors = invoke_structured_with_fallback(
        "supervisor", ReviewDecision, messages, config, budget,
        llm_factory=llm_factory, repair_messages=recovery if config.managed_chat else None,
    )
    # A repaired answer may only cite records actually sent to that retry.
    if draft and config.managed_chat and errors:
        payload = compact
        # Retain the original provider failure code for auditing while making
        # the successful recovery explicit in the report and job diagnostics.
        errors = [
            error.model_copy(update={
                "message": "Supervisor review recovered with a validated decision after "
                           + ("a truncated reply." if error.code == "output_truncated" else "an invalid reply."),
                "retryable": False,
            }) if error.code in {"output_truncated", "malformed_output"} else error
            for error in errors
        ]
    return draft, errors, payload


def review_research(
    request: ResearchRequest, brief: ResearchBrief, plan: ResearchPlan,
    outputs: list[SpecialistOutput], evidence: list[Evidence], config: Settings, research_id: str,
    *, can_follow_up: bool, contextual: bool, prior_gaps: list[ResearchGap] | None = None,
    followup_tasks: list[ResearchAssignment] | None = None,
    prior_conflicts: list[EvidenceConflict] | None = None,
    llm_factory: Callable[[str], Any] | None = None,
) -> tuple[ReviewDecision, DecisionSummary, AgentUsageRecord, list[ResearchError]]:
    """Review deterministic gaps first and use a model only for useful contextual judgment."""
    budget = _budget(config, research_id)
    evidence_map = {item.evidence_id: item for item in evidence}
    gaps, conflicts = verify_findings(request, brief, plan, outputs, evidence_map)
    errors: list[ResearchError] = []
    suggestions: list[FollowUp] = []
    resolutions: list[GapResolution] = []
    contextual_review_succeeded = False
    prior_gaps = prior_gaps or []
    incremental = followup_tasks is not None
    if incremental:
        findings = _review_changes(outputs, followup_tasks)
    else:
        findings = latest_findings(outputs)
    if contextual and any(out.claims or out.evidence for out in findings.values()):
        payload = _review_input(
            request, brief, plan, findings, evidence_map, gaps, prior_gaps,
            [*conflicts, *(prior_conflicts or [])], incremental=incremental, can_follow_up=can_follow_up,
        )
        if config.managed_chat:
            stage = "supervisor_review"
            if incremental:
                stage = "supervisor_followup" if can_follow_up else "supervisor_reconcile"
            model_config = config.for_stage(stage)
        else:
            model_config = config.model_copy(update={"agent_output_tokens": config.supervisor_output_tokens})
        draft, errors, shown = _run_review(payload, model_config, budget, llm_factory)
        exposed_ids = set(shown["evidence"])
        if draft:
            contextual_review_succeeded = True
            selected = set(findings)
            requested = " ".join([request.query, *brief.requirements, brief.investment_horizon or ""])
            gaps.extend(gap.model_copy(update={"actionable": gap.actionable and not _unavailable_source(gap.specialist, gap.detail)})
                        for gap in draft.gaps[:6]
                        if gap.specialist in selected and exposed_ids.issuperset(gap.evidence_ids)
                        and not unrequested_fiscal_year(gap.detail, requested, brief.as_of.year)
                        and not (gap.code == "conflicting_evidence" and (
                            _different_windows(gap.detail) or _different_basis(gap.detail)
                        ))
                        and not detect_prompt_injection(gap.detail))
            conflicts.extend(conflict for conflict in draft.conflicts[:4]
                             if exposed_ids.issuperset(conflict.evidence_ids)
                             and not _different_windows(conflict.description)
                             and not _different_basis(conflict.description)
                             and not re.search(r"\b(?:lacks?|without|not present|unsupported|missing)\b", conflict.description, re.I)
                             and not detect_prompt_injection(conflict.description))
            suggestions = [followup for followup in draft.followups
                           if followup.specialist in selected and exposed_ids.issuperset(followup.evidence_ids)
                           and not unrequested_fiscal_year(followup.objective, requested, brief.as_of.year)
                           and not _different_windows(followup.objective)
                           and not _different_basis(followup.objective)
                           and not _unavailable_source(followup.specialist, followup.objective)
                           and not detect_prompt_injection(followup.objective)]
            resolution_keys = {(g["specialist"], g["code"]) for g in shown["prior_gaps"]
                               if g["code"] not in {"conflicting_evidence", "contextual_review_unavailable"}}
            for resolution in draft.resolutions:
                finding = findings.get(resolution.specialist)
                if finding is None or finding.attempt == 1 or not exposed_ids.issuperset(resolution.evidence_ids):
                    continue
                cited = {eid for claim in finding.claims for eid in claim.evidence_ids}
                if (resolution.specialist, resolution.code) in resolution_keys and cited.issuperset(resolution.evidence_ids):
                    resolutions.append(resolution)
        elif errors:
            gaps.append(ResearchGap(
                specialist=plan.tasks[0].specialist, code="contextual_review_unavailable",
                detail="Contextual review did not complete. Deterministic evidence checks still ran.", actionable=False,
            ))

    latest = latest_findings(outputs)
    # Follow-up suggestions cannot invent their own missing evidence.
    for conflict in conflicts:
        if any(gap.code == "conflicting_evidence" and set(gap.evidence_ids) == set(conflict.evidence_ids) for gap in gaps):
            continue
        cited = set(conflict.evidence_ids)
        role = next((out.specialist for out in latest.values()
                     if any(cited.intersection(claim.evidence_ids) for claim in out.claims)), None)
        if role:
            gaps.append(ResearchGap(
                specialist=role, code="conflicting_evidence", detail=conflict.description[:240],
                evidence_ids=conflict.evidence_ids[:6],
            ))
    current_keys = {(gap.specialist, gap.code) for gap in gaps}
    resolved_keys = {(resolution.specialist, resolution.code) for resolution in resolutions}
    for prior in prior_gaps:
        key = (prior.specialist, prior.code)
        if key in current_keys or key in resolved_keys:
            continue
        if prior.code == "contextual_review_unavailable" and contextual_review_succeeded and not incremental:
            continue
        # The deterministic checks can clear their own structural failures.
        if prior.code.startswith("missing_metric_") or prior.code in {
            "quarterly_coverage", "coverage_gap",
            "missing_output", "missing_evidence", "missing_valuation_inputs", "currency_mismatch", "unsupported_claim",
        }:
            continue
        gaps.append(prior)
    # Check the whole retrieved inventory, not only the two claims shown to the reviewer.
    inventory = assess(brief, list(evidence_map.values()), conflicts)
    issuer_enabled = bool(config.investor_relations_enabled and (
        brief.issuer_sites or config.investor_relations_urls.get(brief.ticker)))
    for gap in gaps:
        if gap.code == "coverage_gap" and "company_inv_rel" in gap.detail and gap.specialist == "fundamental":
            gap.actionable = issuer_enabled and not any(
                e.source.reference and "segments" in e.source.reference for e in evidence_map.values()
            )
    for quarterly in (o for o in inventory if o.requirement.frequency == "quarterly" and o.requirement.essential):
        owner = quarterly.requirement.owner
        # The quarterly tool (and any configured filing fallback) was already tried.
        # Do not spend another role attempt solely to repeat that operation.
        for gap in gaps:
            if (gap.specialist == owner and gap.code in {"missing_evidence", "review_gap"}
                    and re.search(r"quarter|interim", gap.detail, re.I)
                    and not re.search(r"[,;]", gap.detail)):
                gap.actionable = False
        if quarterly.status != "supported":
            gaps.append(ResearchGap(specialist=owner, code="quarterly_coverage",
                                    detail=_target(brief, quarterly.requirement),
                                    actionable=bool(issuer_enabled
                                                    and owner == "fundamental"
                                                    and not any("investor relations" in e.source.name.lower()
                                                                for e in evidence_map.values())),
                                    evidence_ids=quarterly.evidence_ids[:6]))
    # Drop repeated diagnostics and optional-only requests. Keep genuine limitations visible.
    unique = {}
    for gap in gaps:
        key = (gap.specialist, gap.code, " ".join(gap.detail.casefold().split()))
        if key in unique:
            prior = unique[key]
            prior.evidence_ids = list(dict.fromkeys(prior.evidence_ids + gap.evidence_ids))[:6]
            prior.actionable = prior.actionable and gap.actionable
        else:
            unique[key] = gap.model_copy(deep=True)
    gaps = list(unique.values())
    used_roles: set[Specialist] = set()
    followups = []
    for gap in sorted(gaps, key=lambda item: (
        item.code != "conflicting_evidence", item.code not in {"quarterly_coverage", "coverage_gap"},
        not item.code.startswith("missing_metric_"),
    )):
        if not can_follow_up or not gap.actionable or gap.specialist in used_roles:
            continue
        last = max((out for out in outputs if out.specialist == gap.specialist), key=lambda out: out.attempt, default=None)
        if last is not None and any(e.code in {"auth_error", "config_error", "model_unavailable", "rate_limit", "invalid_request", "live_budget"} for e in last.errors):
            continue
        used_roles.add(gap.specialist)
        proposal = next((
            candidate for candidate in suggestions if candidate.specialist == gap.specialist
            and gap.code not in {"coverage_gap", "quarterly_coverage"} and not gap.code.startswith("missing_metric_")
            and (gap.code != "conflicting_evidence" or set(gap.evidence_ids).intersection(candidate.evidence_ids))
        ), None)
        followups.append(proposal or FollowUp(
            specialist=gap.specialist, objective=gap.detail, evidence_ids=gap.evidence_ids,
        ))
    gaps = list({(gap.specialist, gap.code, gap.detail): gap for gap in gaps}.values())
    conflicts = list({frozenset(conflict.evidence_ids): conflict for conflict in conflicts}.values())
    decision = ReviewDecision(followups=followups[:3], gaps=gaps, conflicts=conflicts, resolutions=resolutions)
    summary = think_tool("supervisor", list(evidence_map), decision.gaps, decision.conflicts, can_research=bool(followups))
    return decision, summary, budget.to_usage_record("partial" if errors else "complete"), errors
