"""Grounded analyst draft with one optional, field-specific correction."""
from collections.abc import Callable
from typing import Any
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, field_validator

from app.agents.answer_analysis import (
    align_signals, analyst_brief, compare_periods, explain, horizon, prose_issue, render_entry, search_findings,
    standalone_fact,
)
from app.agents.research_tools import think_tool
from app.agents.answer_evidence import AnswerEvidence
from app.agents.answer_policy import (
    assemble, lead_options, ordered, question_context, selection_options, validate_selection,
)
from app.agents.guardrails import (
    AgentBudget, invoke_structured_with_fallback, make_error, model_prompt_cost,
    role_capacity, wrap_untrusted,
)
from app.agents.money import investment_in_query
from app.agents.prompts import build_prompt
from app.agents.report_generator import ReportMaterial
from app.core.config import Settings
from app.core.execution import execution_context, record_control
from app.models.assessment import (
    ANALYSIS_CHARS, ANALYSIS_LIMIT, FINDINGS_PER_ENTRY, OUTLOOK_CHARS, OUTLOOK_LIMIT,
    AnswerContext, AnswerPlan, AnswerSeries, Implication, Interpretation, Selection, Signal,
)
from app.models.orchestration import DecisionSummary, ResearchGap
from app.models.relative_valuation import evaluate
from app.models.schemas import FinalReport, ResearchError
from app.workflow.aggregation import AggregatedResearch


ROLE = "answering"
MINIMUM_REPLY = 640


def source_view(research: AggregatedResearch | FinalReport, material: ReportMaterial | FinalReport) -> AnswerEvidence:
    if isinstance(material, FinalReport):
        valuation = material.valuation_v2
    elif any(section.specialist == "valuation" for section in material.sections):
        valuation = evaluate(
            research.brief, research.evidence, research.conflicts,
            material.metrics, material.limitations,
        )
    else:
        valuation = None
    return AnswerEvidence(
        cutoff=research.brief.as_of,
        ticker=research.brief.ticker,
        currency=research.brief.currency,
        metrics=material.metrics,
        claims=material.claims,
        records={e.evidence_id: e for e in research.evidence},
        sections=material.sections,
        valuation=valuation,
        disputed={eid for conflict in research.conflicts for eid in conflict.evidence_ids},
        has_conflict=bool(research.conflicts),
        sector=research.brief.sector or "",
        industry=research.brief.industry or "",
    )


class AnswerDraft(BaseModel):
    """Transient JSON only. Validate each member before building the strict saved Selection."""
    model_config = ConfigDict(extra="forbid")
    lead: str = Field(default="", max_length=128)
    supporting: tuple[JsonValue, ...] = Field(default=(), max_length=8)
    counterpoints: tuple[JsonValue, ...] = Field(default=(), max_length=8)
    watch: tuple[JsonValue, ...] = Field(default=(), max_length=8)
    analysis: tuple[JsonValue, ...] = Field(default=(), max_length=4)
    outlook: tuple[JsonValue, ...] = Field(default=(), max_length=4)

    @field_validator("lead", mode="before")
    @classmethod
    def isolate_invalid_lead(cls, value):
        return value if isinstance(value, str) and len(value) <= 128 else ""

    @field_validator("supporting", "counterpoints", "watch", "analysis", "outlook", mode="before")
    @classmethod
    def isolate_invalid_lists(cls, value):
        # Let review_draft reject just this field. Never interpret a scalar as a list of keys.
        return value if isinstance(value, (tuple, list)) else (None,)


def selection_schema(keys: list[str], options: dict[str, list[str]]) -> dict:
    def array(allowed: list[str], maximum: int = 3) -> dict:
        # An empty enum is invalid JSON Schema. No eligible items means only [] is valid.
        items = {"type": "string", "enum": allowed} if allowed else {"type": "string"}
        # Sarvam's grammar rejects uniqueItems even on nested arrays. review_draft and
        # the final Selection checks enforce distinct keys locally on both attempts.
        return {"type": "array", "items": items, "maxItems": min(maximum, len(allowed))}

    def prose(field: str, size: int, limit: int) -> dict:
        properties = {
            "keys": {**array(keys, FINDINGS_PER_ENTRY), "minItems": 1 if keys else 0},
            field: {"type": "string", "minLength": 1, "maxLength": size},
        }
        if field == "text":
            properties["focus"] = {"type": "string", "enum": ["meaning", "case", "risk"]}
        return {
            "type": "array", "maxItems": limit if keys else 0,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": list(properties), "properties": properties,
            },
        }

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["lead", "supporting", "counterpoints", "watch", "analysis", "outlook"],
        "properties": {
            "lead": {"type": "string", "enum": options["lead"]},
            "supporting": array(options["supporting"]),
            "counterpoints": array(options["counterpoints"]),
            "watch": {**array(options["watch"]), "minItems": 1},
            "analysis": prose("text", ANALYSIS_CHARS, ANALYSIS_LIMIT),
            "outlook": prose("condition", OUTLOOK_CHARS, OUTLOOK_LIMIT),
        },
    }


def prepare_analysis(context: AnswerContext, evidence: AnswerEvidence):
    """Run read-only search and coverage checks once, outside the provider call."""
    record_control(ROLE, "search_findings")
    choices = search_findings(context, evidence, hybrid=True)
    periods = {}
    tools = {"search_findings": Signal.model_json_schema(), "think_tool": DecisionSummary.model_json_schema()}
    financial = {"sales", "earnings", "profitability", "cash", "liquidity", "debt", "income"}
    if any(row.topic in financial for row in choices.values()):
        record_control(ROLE, "compare_periods")
        periods = compare_periods(context, evidence)
        align_signals(choices, periods)
        tools["compare_periods"] = AnswerSeries.model_json_schema()
    brief = analyst_brief(context, evidence, choices, periods)
    choices = {**choices, **brief.findings}
    ids = {m.metric_id: [m.evidence_id] for m in evidence.metrics}
    ids.update({c.claim_id: c.evidence_ids for c in evidence.claims})
    records = list(dict.fromkeys(eid for row in choices.values() for ref in row.references for eid in ids.get(ref, ())))
    gaps = [ResearchGap(specialist=topic if topic in {"news", "risk", "valuation"} else
                        "technical" if topic in {"price", "trend"} else "fundamental",
                        code="evidence_gap", detail=f"No eligible {topic} finding", actionable=False)
            for topic in context.topics if not any(row.topic == topic for row in choices.values())]
    if evidence.has_conflict:
        gaps.append(ResearchGap(specialist="fundamental", code="conflict",
                                detail="Disputed evidence was excluded. Keep conclusions conditional.",
                                actionable=False))
    if "quarter" in context.question.lower() and "quarterly" not in periods and financial.intersection(context.topics):
        gaps.append(ResearchGap(specialist="fundamental", code="prior_quarter",
                                detail="No same-quarter comparison. Label sequential moves separately.",
                                actionable=False))
    decision = think_tool(ROLE, records, gaps, [], can_research=False)
    packet = {
        "python_opening": brief.opening,
        "opening_keys": brief.featured,
        "calculated_keys": list(brief.findings),
        "requested_topics": context.topics,
        "horizon": horizon(context),
        "think_tool": {"coverage": decision.action, "gaps": decision.requirements},
        "compare_periods": {name: {"end": str(next(iter(rows.values())).current.period.end),
                                   "vs": str(next(iter(rows.values())).prior.period.end),
                                   "changes": {key: m.plot.change for key, m in rows.items()}}
                            for name, rows in periods.items()},
    }
    return choices, packet, tools


def messages_for(context: AnswerContext, evidence: AnswerEvidence, cards, options, analysis, tools):
    keys = [item.key for item in cards]
    schema = selection_schema(keys, options)
    # The numeric investment amount is only needed locally for currency and exposure context.
    preferences = context.profile.model_dump(exclude={"amount"}, exclude_none=True)
    question = context.question
    if private := investment_in_query(question):
        question = question.replace(private, "[stated investment amount]")
    packet = {
        **analysis,
        "ticker": evidence.ticker,
        "cutoff": str(evidence.cutoff),
        "question": question,
        "intent": "investment research" if context.investment else "factual",
        "preferences": preferences,
        "conflicts": evidence.has_conflict,
        "lead_options": options["lead"],
        "supporting_options": options["supporting"],
        "counterpoint_options": options["counterpoints"],
        "watch_options": options["watch"],
        "findings": [
            {
                "key": s.key,
                "label": s.label,
                "date": s.period,
                "basis": s.basis,
                "direction": s.direction,
                "fact": s.fact,
                "implication": s.meaning,
                "watch": s.watch,
            }
            for s in cards
        ],
    }
    serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    messages = [
        SystemMessage(content=build_prompt(ROLE, tool_contracts=tools, output_schema=schema, native=True)),
        HumanMessage(content=wrap_untrusted("assessment", serialized, max_chars=len(serialized))),
    ]
    return messages, schema


def review_draft(
    draft: AnswerDraft, exposed: dict[str, Signal], options: dict[str, list[str]], evidence: AnswerEvidence,
    *, hybrid: bool = True, context: AnswerContext | None = None,
) -> tuple[dict, list[ResearchError], set[str]]:
    """Isolate bad fields. Never record unknown strings or rejected model prose."""
    errors: list[ResearchError] = []
    rejected: set[str] = set()

    def reject(field: str, index: int, reason: str, key: str = "") -> None:
        rejected.add(field)
        code = {"analysis": "unsupported_interpretation", "outlook": "unsupported_condition"}.get(
            field, "invalid_answer_selection")
        label = f"{field}[{index}]" if index >= 0 else field
        detail = f" ({key})" if key in exposed else ""
        errors.append(make_error(ROLE, code, f"{label}{detail} — {reason}"))

    lead = draft.lead if draft.lead in options["lead"] else ""
    if not lead:
        reject("lead", -1, "outside question scope", draft.lead)
    accepted: dict = {"lead": lead}
    for field in ("supporting", "counterpoints", "watch"):
        valid: list[str] = []
        for index, key in enumerate(getattr(draft, field)):
            if not isinstance(key, str) or key not in exposed:
                reject(field, index, "unknown finding")
            elif key in valid or (field != "watch" and key == lead):
                reject(field, index, "duplicate finding", key)
            elif key not in options[field]:
                reject(field, index, f"ineligible direction or scope ({exposed[key].direction})", key)
            elif len(valid) == 3:
                reject(field, index, "too many findings", key)
            else:
                valid.append(key)
        accepted[field] = valid
    if not draft.watch:
        reject("watch", -1, "missing monitoring finding")

    for field, contract, limit in (
        ("analysis", Interpretation, ANALYSIS_LIMIT), ("outlook", Implication, OUTLOOK_LIMIT),
    ):
        items = []
        seen = set()
        for index, obj in enumerate(getattr(draft, field)):
            try:
                item = contract.model_validate(obj)
            except ValidationError as exc:
                problem = exc.errors(include_input=False, include_context=False, include_url=False)[0]
                reject(field, index, f"invalid entry ({problem['type']})")
                continue
            issue = None
            text = item.text if isinstance(item, Interpretation) else item.condition
            if hybrid:
                try:
                    text = render_entry(item, exposed, evidence, context)
                except ValueError as exc:
                    issue = str(exc)
            else:
                issue = prose_issue(item, exposed, evidence)
            normalized = " ".join(text.casefold().split())
            if issue or normalized in seen or len(items) == limit:
                reject(field, index, issue or "repeated or excess entry")
                continue
            seen.add(normalized)
            entry = item.model_dump(mode="json")
            prose_field = "text" if isinstance(item, Interpretation) else "condition"
            # Keep prose and evidence keys separate in the checkpoint and in any
            # correction prompt. A standalone fact must still rebind on replay.
            if hybrid and not standalone_fact(entry[prose_field]):
                entry[prose_field] = text
            items.append(entry)
        accepted[field] = items
    # A single bad optional entry does not require a new call when its siblings survived.
    repair = {field for field in rejected if not accepted[field] and (field not in options or options[field])}
    return accepted, errors, repair


def _validated_selection(context: AnswerContext, choices: dict[str, Signal], accepted: dict) -> Selection | None:
    if not accepted.get("lead"):
        return None
    if not accepted["watch"]:
        # The verified lead already has a source-bound monitoring instruction.
        accepted = {**accepted, "watch": [accepted["lead"]]}
    selection = Selection.model_validate(accepted)
    validate_selection(context, choices, selection)
    return selection


def _can_correct(budget: AgentBudget, config: Settings) -> bool:
    if budget.llm_attempts >= min(2, config.agent_llm_limit) or budget.remaining_seconds() < 3:
        return False
    runtime = execution_context.get()
    if runtime is None:
        return True
    remaining = runtime.usage()
    return (not runtime.cancelled.is_set() and remaining.remaining_llm_calls > 1
            and remaining.remaining_seconds > 18 and remaining.remaining_tokens > config.report_token_budget)


def decide(context: AnswerContext, evidence: AnswerEvidence, config: Settings, budget: AgentBudget,
           factory: Callable[[str], Any] | None) -> tuple[Selection | None, list[ResearchError]]:
    if context.restricted or not config.answering_enabled:
        return None, []
    choices, analysis, tools = prepare_analysis(context, evidence)
    calculated = [choices.pop(k) for k in analysis.pop("calculated_keys")]
    leads = lead_options(context, choices)
    if not leads:
        return None, []
    # A single requested figure is already fully answered by its dated comparison.
    # Keep interpretation for questions about causes, implications, or suitability.
    if (context.targeted and not context.investment and len(choices) == 1 and not calculated
            and not evidence.has_conflict and choices[leads[0]].basis in {"observation", "comparison"}
            and re.match(r"^(?:show|give|list|what (?:is|was|were))\b", context.question, re.I)
            and not re.search(r"\b(?:why|how|explain|interpret|drivers?|outlook|forecast|impact|risks?|"
                              r"implications?|imply|mean|assess|expect|future)\b", context.question, re.I)):
        return None, []
    ranked = ordered(context, choices)

    available = role_capacity(budget)
    for limit, extra in dict.fromkeys(((len(ranked), len(calculated)), (10, 5), (6, 3), (3, 1))):
        cards = ranked[:limit]
        exposed = {item.key: item for item in cards}
        options = selection_options(context, exposed)
        options["lead"] = [k for k in options["lead"] if k in leads]
        if not options["lead"] or not options["watch"]:
            continue
        if len(options["lead"]) == 1:
            for field in ("supporting", "counterpoints"):
                options[field] = [k for k in options[field] if k != options["lead"][0]]
        context_rows = calculated[:extra]
        exposed.update({s.key: s for s in context_rows})
        messages, schema = messages_for(context, evidence, [*cards, *context_rows], options, analysis, tools)
        estimate = model_prompt_cost(messages, schema)
        room = available - estimate
        if room >= MINIMUM_REPLY:
            break
    else:
        return None, [make_error(ROLE, "budget_exhausted", "No room for a grounded answering decision")]
    stage = config.for_stage(ROLE)

    def invoke(request, contract, allowance):
        local = stage.model_copy(update={
            "agent_llm_limit": min(2, config.agent_llm_limit),
            "llm_max_retries": 0, "agent_fallback_model": "",
            "agent_output_tokens": min(allowance, stage.agent_output_tokens) if stage.managed_chat else allowance,
            "llm_timeout_seconds": min(config.llm_timeout_seconds, budget.remaining_seconds()),
        })
        return invoke_structured_with_fallback(
            ROLE, AnswerDraft, request, local, budget,
            llm_factory=factory, structured_method="json_schema", provider_schema=contract,
        )

    # Leave space for one fresh prompt and reply inside this role, only when viable.
    reserve = estimate + 2 * MINIMUM_REPLY
    if _can_correct(budget, config) and room >= reserve + 2 * MINIMUM_REPLY:
        room -= reserve
    draft, errors = invoke(messages, schema, room)
    if draft is None:
        if not errors or errors[-1].code not in {"malformed_output", "output_truncated"}:
            return None, errors
        accepted, repair = {}, set(schema["required"])
        feedback = [errors[-1].code]
    else:
        accepted, problems, repair = review_draft(draft, exposed, options, evidence, context=context)
        errors.extend(problems)
        feedback = [issue.message for issue in problems]

    if repair and _can_correct(budget, config):
        fields = [field for field in schema["required"] if field in repair]
        properties = {k: schema["properties"][k] for k in fields}
        correction = {**schema, "required": fields, "properties": properties}
        frozen = {k: v for k, v in accepted.items() if k not in repair}
        request = [*messages, HumanMessage(content="Correct only the listed fields. Write complete sentences "
            "in plain English without figures, labels or placeholders. Put citations only in the keys array. " + json.dumps({
            "fields": fields, "issues": feedback[:8], "accepted": frozen,
        }, ensure_ascii=False, separators=(",", ":")))]
        remaining = role_capacity(budget) - model_prompt_cost(request, correction)
        if remaining >= MINIMUM_REPLY:
            fixed, failures = invoke(request, correction, remaining)
            errors.extend(failures)
            if fixed is not None:
                merged = AnswerDraft.model_validate({**frozen, **fixed.model_dump(include=repair)})
                accepted, problems, _ = review_draft(merged, exposed, options, evidence, context=context)
                errors.extend(problems)

    # Supporting calculations are available for citation only. They must never
    # displace a valid lead when the investment question has many candidates.
    return _validated_selection(context, choices, accepted), errors


def plan_answer(query: str, answers: dict[str, str], research: AggregatedResearch,
                material: ReportMaterial, config: Settings, budget: AgentBudget,
                factory: Callable[[str], Any] | None, admitted: bool):
    context = question_context(query, answers)
    selection = None
    errors = []
    if admitted and config.answering_enabled:
        selection, errors = decide(context, source_view(research, material), config, budget, factory)
    plan = AnswerPlan(
        edition=3,
        context=context, selection=selection,
        mode="model" if selection else "deterministic",
    )
    return plan, errors


def attach_answer(report: FinalReport, plan: AnswerPlan, *, diagnostics: list[ResearchError] | None = None) -> FinalReport:
    """Rebind after report checks. A removed finding must never survive as an answer citation."""
    evidence = source_view(report, report)
    try:
        answer = explain(plan, evidence)
    except ValueError:
        if not plan.selection:
            raise
        # The writer may remove a specialist claim. Recheck only against the final evidence,
        # without another model request or any changes to saved-report verification.
        context = plan.context
        choices = search_findings(context, evidence, hybrid=plan.edition == 3)
        periods = compare_periods(context, evidence)
        align_signals(choices, periods)
        book = dict(choices)
        if plan.edition == 3:
            book.update(analyst_brief(context, evidence, choices, periods).findings)
        draft = AnswerDraft.model_validate(plan.selection.model_dump(mode="json"))
        kept, problems, _ = review_draft(draft, book, selection_options(context, choices), evidence,
                                         hybrid=plan.edition == 3, context=context)
        selection = _validated_selection(context, choices, kept) if problems else None
        if diagnostics is not None:
            diagnostics.extend(problems or [make_error(ROLE, "assessment_rejected", "Final answer could not be bound")])
        rebound = AnswerPlan(context=context, edition=plan.edition,
                             mode="model" if selection else "deterministic", selection=selection)
        answer = explain(rebound, evidence)
    candidate = report.model_copy(update={"investment_assessment": answer})
    verify_answer(candidate)
    return candidate


def verify_answer(report: FinalReport) -> None:
    answer = report.investment_assessment
    if answer is None:
        return
    known = {m.metric_id for m in report.metrics} | {c.claim_id for c in report.claims}
    if not known.issuperset(answer.direct_references) or any(
            not known.issuperset(item.references) for item in answer.cited()):
        raise ValueError("Unknown assessment reference")
    selection = answer.plan.selection
    if answer.version == 1 and selection and (selection.outlook or selection.analysis):
        raise ValueError("Unexpected commentary in legacy assessment")
    if answer.version >= 2 and answer.version != answer.plan.edition:
        raise ValueError("Assessment methodology mismatch")
    evidence = source_view(report, report)
    # Some archived V3 reports expanded embedded tags into entire sentences.
    # Accept only an exact, evidence-bound reconstruction of that earlier format.
    if answer.version == 3 and selection and (
        any("[[" in entry.text for entry in selection.analysis)
        or any("[[" in entry.condition for entry in selection.outlook)
    ):
        try:
            original = explain(answer.plan, evidence, legacy_inline=True)
        except ValueError:
            # The old expansion can exceed section limits even for valid short prose.
            pass
        else:
            if answer == original:
                return
    render = explain if answer.version >= 2 else assemble
    expected = render(answer.plan, evidence)
    if answer != expected:
        raise ValueError("Assessment no longer agrees with its evidence or model prices")
