"""Phase 6 tests using synthetic or mocked provider data."""

import json
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from time import monotonic

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from app.agents.guardrails import AgentBudget
from app.agents.report_generator import (
    ReportDraft, _selection_schema, build_report, prepare_report, render_markdown, retain_valid_analysis, validate_draft,
)
from app.core.execution import ExecutionLimit, ProviderGate, WorkflowExecution
from app.core.llm import role_models
from app.models.evidence import Evidence, FinancialObservation, FinancialPeriod, Source
from app.models.orchestration import ResearchGap, ReviewedResearch, ReviewDecision
from app.models.schemas import Claim, EvidenceConflict, FinalReport, ResearchBrief, ResearchError, SpecialistOutput, SpecialistTask
from app.tools.contracts import as_tool, dcf
from app.workflow.aggregation import AggregatedResearch, aggregate_research
from test_phase4 import AS_OF, _cfg, _mock_tools
from test_phase5 import _replace_tool, _request, _session_days, _with_quote, _with_sessions, _workflow

CUTOFF = date(2025, 12, 31)
STAMP = datetime(2026, 1, 15, tzinfo=timezone.utc)


def _record(eid, *, value="125000000", year=2025):
    period = FinancialPeriod(end=date(year, 9, 30), label="annual")
    return Evidence(
        evidence_id=eid, source=Source(name="Example filings", url="https://example.org/filing", retrieved_at=STAMP,
                                      published_on=date(year, 11, 5)),
        observation="Filed results", period=period,
        observations=[FinancialObservation(metric="Revenue", value=value, unit="USD", period=period)],
    )


def _reviewed(records, claims, *, role="fundamental", gaps=None, conflicts=None):
    return ReviewedResearch(
        research_id="synthetic", status="partial" if gaps or conflicts else "complete",
        brief=ResearchBrief(
            company="Example Corp", ticker="EXAMPLE", objectives=["Compare annual operating trends"], as_of=CUTOFF,
            specialist_tasks=[SpecialistTask(specialist=role, objective="Review the requested measures")],
        ),
        findings=[SpecialistOutput(
            specialist=role, status="complete", completed_at=STAMP, evidence=records, claims=claims,
        )],
        evidence=records, gaps=gaps or [], conflicts=conflicts or [],
    )


def _report(aggregate, draft=None):
    budget = AgentBudget("report_generator", 1000, 0, 10)
    return build_report(
        aggregate, prepare_report(aggregate), draft, usage=budget.to_usage_record("complete"), report_errors=[],
    )


def test_aggregation_deduplicates_exact_records_and_keeps_conflict_provenance():
    original = _record("filed")
    duplicate = original.model_copy(update={"evidence_id": "same-file"})
    conflicting = _record("restated", value="130000000")
    reviewed = _reviewed(
        [original, duplicate, conflicting],
        [Claim(claim_id="review", statement="Sales improved", evidence_ids=["same-file"], assumptions=["Annual basis"])],
        gaps=[ResearchGap(specialist="fundamental", code="revision", detail="Reconcile amounts", evidence_ids=["same-file"])],
        conflicts=[EvidenceConflict(description="Two filings report different amounts", evidence_ids=["same-file", "restated"])],
    )
    aggregate = aggregate_research(reviewed)
    assert aggregate.evidence_aliases == {"same-file": "filed"}
    assert aggregate.groups[0].objective == "Review the requested measures"
    assert aggregate.groups[0].claims[0].evidence_ids == ["filed"]
    assert aggregate.groups[0].claims[0].assumptions == ["Annual basis"]
    assert aggregate.gaps[0].evidence_ids == ["filed"]
    assert aggregate.conflicts[0].evidence_ids == ["filed", "restated"]
    assert aggregate.evidence[0] == original
    assert AggregatedResearch.model_validate_json(aggregate.model_dump_json()) == aggregate
    assert _report(aggregate).conflicts == aggregate.conflicts


def test_reviewed_conflict_can_keep_two_identical_records_with_distinct_ids():
    first = _record("first")
    second = first.model_copy(update={"evidence_id": "second"})
    reviewed = _reviewed([first, second], [], conflicts=[
        EvidenceConflict(description="Review linked the two records", evidence_ids=["first", "second"]),
    ])
    aggregate = aggregate_research(reviewed)
    assert aggregate.evidence == reviewed.evidence
    assert aggregate.conflicts == reviewed.conflicts


def test_unchecked_numbers_and_future_claims_are_omitted_while_verified_rows_remain():
    reviewed = _reviewed([_record("current"), _record("prior", year=2024), _record("future", year=2026)], [
        Claim(claim_id="invented", statement="Revenue was EUR 999 trillion", evidence_ids=["current"]),
        Claim(claim_id="future-finding", statement="Sales trends strengthened", evidence_ids=["future"]),
    ])
    aggregate = aggregate_research(reviewed)
    material = prepare_report(aggregate)
    assert not material.claims
    ids = [point.metric_id for point in material.metrics]
    draft = ReportDraft(highlights=ids[:1], insights=[{"kind": "observed_change", "references": ids}])
    assert not validate_draft(draft, aggregate, material, ids)
    report = _report(aggregate, draft)
    assert report.status == "partial"
    assert {p.value for p in report.metrics} == {Decimal("125000000")}
    assert len(report.chart_series[0]) == 2
    assert {item.item for item in report.limitations} == {"invented", "future-finding"}
    assert "999 trillion" not in render_markdown(report)
    assert "Revenue was unchanged" in render_markdown(report)
    assert "https://example.org/filing" in render_markdown(report)
    assert FinalReport.model_validate_json(report.model_dump_json()) == report
    for field, value in [("value", "999"), ("unit", "EUR"), ("period", {"end": "2025-03-01"}), ("evidence_id", "unknown")]:
        damaged = report.model_dump(mode="json")
        damaged["metrics"][0][field] = value
        with pytest.raises(ValidationError):
            FinalReport.model_validate(damaged)


def test_scenario_validation_and_missing_or_failed_specialists():
    valid = dcf([100, 110], 0.1, 0.02, "USD").evidence[0]
    invalid = valid.model_copy(update={"evidence_id": "incomplete", "assumptions": ["cash_flows=[100, 110]"]})
    reviewed = _reviewed([valid, invalid], [], role="valuation")
    failure = ResearchError(stage="risk", code="provider_error", message="Unavailable", occurred_at=STAMP)
    reviewed.findings.append(SpecialistOutput(specialist="risk", status="failed", errors=[failure], completed_at=STAMP))
    report = _report(aggregate_research(reviewed, tasks=[
        SpecialistTask(specialist="valuation", objective="Build a scenario"),
        SpecialistTask(specialist="risk", objective="Assess risks"),
        SpecialistTask(specialist="news", objective="Check announcements"),
    ]))
    point, = report.metrics
    assert point.kind == "scenario" and point.assumptions == valid.assumptions
    assert "gives a modeled range" in render_markdown(report)
    assert report.status == "partial"
    assert any(item.evidence_ids == ["incomplete"] for item in report.limitations)
    assert any(item.specialist == "news" and item.item == "missing_output" for item in report.limitations)
    assert {section.specialist for section in report.sections if section.status == "failed"} == {"risk", "news"}


def _exposed(messages):
    for message in messages:
        if "<untrusted_report_input>\n" in message.content:
            data = message.content.split("<untrusted_report_input>\n", 1)[1].rsplit("\n</untrusted_report_input>", 1)[0]
            return json.loads(data)["findings"]
    raise AssertionError("Missing report context")


def _news_findings(schema):
    return schema(claims=[
        {"statement": "The headline reports a product announcement", "evidence_ids": ["ev-news"]},
        {"statement": "The announcement provides a company-specific catalyst", "evidence_ids": ["ev-news"]},
    ])


def example_workflow(*, capture_prompts=None):
    tools = _mock_tools()
    originals = {tool.name: tool for tool in tools}
    days = _session_days()
    latest_year = AS_OF.year if AS_OF > date(AS_OF.year, 11, 15) else AS_OF.year - 1

    def market_data(ticker: str):
        return _with_quote(originals["market_data"].invoke({"ticker": ticker}))

    def financial_data(ticker: str, frequency: str = "annual"):
        result = originals["financial_data"].invoke({"ticker": ticker, "frequency": frequency})
        original = Evidence.model_validate(result["evidence"][0])
        row = result["data"][0]
        for index, (year, revenue, margin, cash, debt, liquidity) in enumerate((
            (latest_year, 125, ".22", 27, 56, "1.15"), (latest_year - 1, 100, ".18", 19, 61, "1.05"),
        )):
            eid = original.evidence_id if index == 0 else f"{original.evidence_id}-prior"
            period = FinancialPeriod(end=date(year, 9, 30), label=frequency)
            profit = int(revenue * 1_000_000 * Decimal(margin))
            observations = [
                FinancialObservation(
                    metric=metric, value=value, unit=unit, period=period,
                    method={"Net margin": "Net income ÷ revenue", "Current ratio": "Current assets ÷ current liabilities"}.get(metric),
                )
                for metric, value, unit in (
                    ("Revenue", revenue * 1_000_000, "USD"), ("Net margin", margin, "fraction"),
                    ("Net income", profit, "USD"),
                    ("Operating cash flow", cash * 1_000_000, "USD"), ("Total debt", debt * 1_000_000, "USD"),
                    ("Current ratio", liquidity, "x"), ("Free cash flow", (cash - 6) * 1_000_000, "USD"),
                )
            ]
            source = original.source.model_copy(update={"published_on": date(year, 11, 15)})
            record = original.model_copy(update={"evidence_id": eid, "period": period,
                                                 "source": source, "observations": observations})
            if index == 0:
                result["data"].clear()
                result["evidence"].clear()
            result["data"].append({**row, "end": period.end.isoformat(), "evidence_id": eid,
                                   "statements": {"income": {"Total Revenue": revenue * 1_000_000,
                                                             "Net Income": profit}}})
            result["evidence"].append(record.model_dump(mode="json"))
        return result

    def technical_indicators(ticker: str, start: str, end: str):
        result = originals["technical_indicators"].invoke({"ticker": ticker, "start": start, "end": end})
        record = Evidence.model_validate(result["evidence"][0])
        record.period = FinancialPeriod(start=days[0], end=days[-1])
        result["data"][0]["metrics"] = {"rsi14": 53.43578, "histogram": -1.67705, "volume_change": .12}
        record.observations = [
            FinancialObservation(metric=metric, value=value, unit=unit, period=record.period,
                                 method=f"{metric} calculated from daily unadjusted OHLCV")
            for metric, value, unit in (
                ("14-session RSI", 53.43578, "0–100"), ("MACD histogram", "-1.67705", "USD"),
                ("Recent versus prior 20-session average volume", ".12", "fraction"),
            )
        ]
        result["evidence"] = [record.model_dump(mode="json")]
        return result

    def historical_prices(ticker: str, start: str, end: str):
        return _with_sessions(originals["historical_prices"].invoke({"ticker": ticker, "start": start, "end": end}))

    tools = _replace_tool(tools, "financial_data", financial_data)
    tools = _replace_tool(tools, "market_data", market_data)
    tools = _replace_tool(tools, "technical_indicators", technical_indicators)
    tools = _replace_tool(tools, "historical_prices", historical_prices)
    tools = [as_tool(dcf) if tool.name == "dcf" else tool for tool in tools]

    def use_scenario(role, messages):
        if capture_prompts is not None:
            capture_prompts[role, "tools"] = messages[0].content
        if role == "valuation" and len(messages) == 2:
            return AIMessage(content="", usage_metadata={"input_tokens": 1680, "output_tokens": 85, "total_tokens": 1765}, tool_calls=[{
                "name": "dcf", "id": "synthetic-scenario",
                "args": {"cash_flows": [21_000_000, 23_000_000, 25_000_000], "discount_rate": 0.10,
                         "terminal_growth": 0.02, "unit": "USD", "cash_flow_basis": "fcff"},
            }])
        return None

    def select(role, model, schema, messages, calls):
        if capture_prompts is not None:
            capture_prompts[role, schema.__name__] = messages[0].content
        if schema is ReportDraft:
            findings = _exposed(messages)
            ids = {role: item["id"] for item in reversed(findings) for role in item["roles"]}
            scenario = next((item["id"] for item in findings if item.get("basis") == "scenario"), None)
            analysis = [
                {"scope": scope, "references": [ids[r] for r in roles], "interpretation": statement,
                 "uncertainty": uncertainty}
                for scope, roles, statement, uncertainty in (
                    ("fundamental", ["fundamental"], "Higher revenue alongside wider margins indicates stronger operating performance",
                     "The filings do not isolate how much pricing and sales mix each contributed"),
                    ("technical", ["technical"], "Soft near-term momentum tempers the longer price advance",
                     "The indicator window does not establish that the longer trend has reversed"),
                    ("news", ["news"], "The company announced a product launch. Its contribution to sales depends "
                     "on whether customers adopt the product and whether purchases add to existing demand. "
                     "The announcement alone cannot establish how much new business the launch will generate "
                     "or when customers might place orders.",
                     "The announcement gives no sales guidance"),
                    ("valuation", ["valuation"], "The cash flow scenario illustrates how much the valuation depends on future growth and discounting",
                     "Projected cash flows are assumptions, and the scenario does not establish an earnings multiple"),
                    ("risk", ["risk"], "Falling debt and better liquidity could reduce refinancing pressure",
                     "The funding maturity profile remains unverified"),
                    ("synthesis", ["fundamental", "technical"], "Higher profitability provides a buffer to absorb a slowdown, while weaker momentum signals caution",
                     "The price history does not show whether investors have priced in the operating improvement"),
                    ("outlook", ["fundamental", "technical"], "The operating trend is encouraging, while softer momentum argues for a qualified near-term outlook",
                     "The evidence leaves the valuation conclusion open"),
                )
            ]
            if scenario:
                next(item for item in analysis if item["scope"] == "valuation")["references"] = [scenario]
            return schema(
                highlights=[item["id"] for item in findings[:5]], insights=[
                    {"kind": "risk_context", "references": [ids["fundamental"], ids["risk"]]},
                ],
                analysis=analysis,
            )
        if schema.__name__ == "SpecialistDraft":
            statements = {
                "fundamental": ("Reported annual revenue increased between the two illustrated periods", "ev-fin-annual"),
                "technical": ("Soft momentum accompanies the longer advance", "ev-ind"),
                "valuation": ("The market quote provides a reference point for valuation", "ev-mkt"),
                "risk": ("Leverage remains a funding exposure even as debt falls", "ev-fin-annual"),
                "news": ("The feed reported a company product announcement", "ev-news"),
            }
            statement, ref = statements[role]
            refs = [ref, "ev-fin-annual-prior"] if role in {"fundamental", "risk"} else [ref]
            if role == "technical":
                refs.append("ev-hist")
            fields = {
                "severity": "moderate", "risk_category": "financial",
                "implication": "The balance could limit flexibility if funding tightens",
                "uncertainty": "The maturity schedule is unavailable",
            } if role == "risk" else {}
            return schema(claims=[{"statement": statement, "evidence_ids": refs, **fields}])
        return None

    return _workflow(structured_hook=select, bound_hook=use_scenario, tools=tools)


def test_output_depth_covers_all_roles_without_expanding_tool_calls():
    from app.agents.prompts import REPORT_GENERATOR_PROMPT

    prompts = {}
    workflow, _ = example_workflow(capture_prompts=prompts)
    report = workflow.session().start(_request())["report"]
    assert report.generation_mode == "model_assisted"
    for role in ("fundamental", "technical", "valuation", "risk", "news"):
        prompt = prompts[role, "SpecialistDraft"]
        assert "up to six distinct findings" in prompt
        assert "Return fewer when evidence is thin" in prompt
        assert "Never add filler" in prompt
        assert "Cite exact evidence_id" in prompt
    assert "cash conversion, reinvestment" in prompts["fundamental", "SpecialistDraft"]
    assert "short-term momentum" in prompts["technical", "SpecialistDraft"]
    assert "benchmark fit" in prompts["valuation", "SpecialistDraft"]
    for role in ("clarifier", "supervisor"):
        assert any("Use available output tokens" in prompt for (agent, _), prompt in prompts.items()
                   if agent == role), role
    assert "Merge syndicated coverage" in prompts["news", "SpecialistDraft"]
    assert "monitoring indicator" in prompts["risk", "SpecialistDraft"]
    assert "under forty words" not in prompts["report_generator", "ReportDraft"]
    for key, prompt in prompts.items():
        assert (REPORT_GENERATOR_PROMPT in prompt) == (key == ("report_generator", "ReportDraft"))
        if key[1] == "tools":
            assert "up to six distinct findings" not in prompt
    news = [item for item in report.analysis if item.scope == "news"]
    assert len(news) == 1 and news[0].references
    assert len(news[0].interpretation.split()) > 40
    assert "whether customers adopt the product" in render_markdown(report)


def test_full_query_to_report_with_all_five_specialists():
    workflow, calls = example_workflow()
    state = workflow.session().start(_request(), research_id="phase6-demo")
    report = state["report"]
    assert report.status == state["status"] == "complete"
    assert report.generation_mode == "model_assisted"
    assert len(report.sections) == len(state["aggregation"].groups) == 5
    assert report.chart_series and len(report.insights) == 1
    assert state["execution_status"] == "completed"
    assert len(report.analysis) == 7
    text = render_markdown(report)
    assert "Revenue rose from 100.00M USD to 125.00M USD" in text and "25.00%" in text
    assert "Net margin widened from 18.00% to 22.00%, a gain of 4.00 percentage points" in text
    assert "recent versus prior" in text.casefold() and "conventional 30–70 band" in text
    assert "absorb a slowdown" in text
    assert "remaining" in text or "unverified" in text
    assert text.count("| Revenue |") == 2
    assert "Apple launches product" in text
    assert "gives a modeled range" in text
    assert "DCF scenario · enterprise value" in text
    assert text.count("Projected annual cash flows in order") == 1
    assert [item.topic for item in report.executive_summary[:2]] == ["Overall takeaway", "Business performance"]
    assert report.coverage.risk_categories["regulatory"] == "unassessed"
    # Keep the supported exposure while discarding the model's unmeasured risk label.
    assert any(c.risk_category == "financial" and c.implication for c in report.claims)
    assert all(c.severity is None for c in report.claims)
    fallback = _report(state["aggregation"])
    assert {item.scope for item in fallback.analysis} >= {"technical", "news", "synthesis"}
    assert "Operating cash flow rose while total debt fell" in render_markdown(fallback)
    assert report.usage.usage.total_tokens == 70
    assert calls["report_generator", "ReportDraft"] == 1
    assert {event.event for event in state["events"]} >= {"completed", "drafted", "validated"}


@pytest.mark.parametrize("corrected", [True, False])
def test_narrow_report_corrects_invalid_reference_once_then_stops(corrected):
    def invalid_reference(role, model, schema, messages, calls):
        if schema is not ReportDraft:
            if role == "news":
                return _news_findings(schema)
            return None
        if calls[role, schema.__name__] == 2:
            assert "Correction required" in messages[-1].content
            if corrected:
                return schema(highlights=[_exposed(messages)[0]["id"]])
        return schema(highlights=["made-up-id"])

    workflow, calls = _workflow(structured_hook=invalid_reference)
    state = workflow.session().start(_request("Show AAPL news only"))
    assert calls["report_generator", "ReportDraft"] == 2
    assert calls["news", "SpecialistDraft"] == 1
    assert [section.specialist for section in state["report"].sections] == ["news"]
    assert "made-up-id" not in state["report"].executive_highlights
    assert state["report"].generation_mode == ("model_assisted" if corrected else "deterministic")
    assert any(event.event == "correction_requested" for event in state["events"])


@pytest.mark.parametrize("budget", [256, 10000])
def test_small_budget_or_malformed_output_uses_deterministic_report(budget):
    def malformed(role, model, schema, messages, calls):
        if schema is ReportDraft:
            return {"highlights": 9, "made_up_text": "Revenue is 999 trillion"}
        if role == "news":
            return _news_findings(schema)
        return None

    workflow, calls = _workflow(structured_hook=malformed, config={"report_token_budget": budget})
    state = workflow.session().start(_request("Show AAPL news only"))
    assert calls["report_generator", "ReportDraft"] == (0 if budget == 256 else 2)
    assert state["report"].generation_mode == "deterministic"
    assert len(state["report"].claims) == 3
    assert "999 trillion" not in state["report"].model_dump_json()
    assert any(error.code == ("budget_exhausted" if budget == 256 else "malformed_output") for error in state["report"].errors)


def test_report_model_defaults_to_configured_supervisor():
    assert role_models("report_generator", _cfg(supervisor_model="reasoning-model"))[0] == "reasoning-model"
    assert role_models("report_generator", _cfg(supervisor_model="reasoning-model", report_model="report-model"))[0] == "report-model"


def test_provider_schema_limits_selections_to_current_context_ids():
    schema = _selection_schema({"f1": "internal-id", "f2": "another-id"})
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"highlights", "insights", "analysis"}
    assert schema["properties"]["highlights"]["items"]["enum"] == ["f1", "f2"]
    insight = schema["$defs"]["ReportInsight"]
    assert insight["additionalProperties"] is False
    assert insight["properties"]["references"]["items"]["enum"] == ["f1", "f2"]


def test_report_rejects_reversed_comparison_and_wrong_role_references():
    aggregate = aggregate_research(_reviewed([_record("new"), _record("old", value="100000000", year=2024)], []))
    material = prepare_report(aggregate)
    ids = [metric.metric_id for metric in material.metrics]
    prose = {"scope": "fundamental", "references": ids, "interpretation": "Revenue fell during the period",
             "uncertainty": "The source does not establish the cause"}
    draft = ReportDraft(highlights=ids[:1], analysis=[prose])
    assert any("reverses" in error for error in validate_draft(draft, aggregate, material, ids))
    draft.analysis[0].interpretation = "Revenue increased during the period"
    assert not validate_draft(draft, aggregate, material, ids)
    draft.analysis[0].scope = "valuation"
    assert any("own section" in error for error in validate_draft(draft, aggregate, material, ids))
    draft.analysis[0].scope = "fundamental"
    draft.analysis[0].interpretation = "Revenue increased by 70 percent"
    assert any("qualitative" in error for error in validate_draft(draft, aggregate, material, ids))


def test_comparisons_exclude_mismatched_period_units_and_handle_zero_baseline():
    annual = _record("new")
    zero = _record("zero", value="0", year=2024)
    quarterly = _record("quarter", value="25000000", year=2024)
    quarterly.period = quarterly.period.model_copy(update={"label": "quarterly"})
    quarterly.observations[0].period = quarterly.period
    euros = _record("euros", value="90000000", year=2024)
    euros.observations[0].unit = "EUR"
    report = _report(aggregate_research(_reviewed([annual, zero, quarterly, euros], [])))
    change, = report.comparisons
    assert change.difference == Decimal("125000000")
    assert change.percent_change is None
    payload = report.model_dump(mode="json")
    payload["comparisons"][0]["percent_change"] = "100"
    with pytest.raises(ValidationError, match="comparison"):
        FinalReport.model_validate(payload)


def test_supervisor_targets_missing_eps_and_ignores_unrequested_history():
    def review(role, model, schema, messages, calls):
        if schema is ReviewDecision:
            return schema(
                gaps=[ResearchGap(specialist="fundamental", code="generic", detail="Verify FY2022 revenue")],
                conflicts=[EvidenceConflict(
                    description="The 12-month uptrend and the recent pullback conflict",
                    evidence_ids=["ev-ind", "ev-fin-annual"],
                )],
            )
        return None

    workflow, _ = _workflow(structured_hook=review)
    state = workflow.session().start(_request("Research AAPL fundamentals and technical analysis, and check EPS for valuation"))
    followups = [assignment for assignment in state["assignments"] if assignment.attempt == 2]
    assert [assignment.task.specialist for assignment in followups] == ["valuation"]
    assert followups[0].gap.code == "missing_metric_eps"
    assert state["execution_status"] == "completed"
    assert state["report"].status == "partial"
    assert state["report"].coverage.missing_metrics
    assert not state["conflicts"]
    assert not any("2022" in gap.detail for gap in state["gaps"])


def test_rate_limit_cooldown_isolated_from_other_models():
    gate = ProviderGate(_cfg(workflow_llm_interval_seconds=0))

    def limited():
        error = RuntimeError("rate limit")
        error.response = SimpleNamespace(status_code=429, headers={"retry-after": "60"})
        raise error

    with pytest.raises(RuntimeError, match="rate limit"):
        gate.invoke(limited, monotonic() + 1, model="model-a")
    with pytest.raises(ExecutionLimit):
        gate.invoke(lambda: "should not run", monotonic() + 1, model="model-a")
    assert gate.invoke(lambda: "available", monotonic() + 1, model="model-b") == "available"


def test_rejected_provider_call_leaves_token_reservation_for_report():
    settings = _cfg(workflow_token_budget=10_000, report_token_budget=10_000, workflow_llm_interval_seconds=0)
    execution = WorkflowExecution(settings, ProviderGate(settings))
    calls = []

    def limited():
        calls.append("limited")
        error = RuntimeError("rate limit")
        error.response = SimpleNamespace(status_code=429, headers={})
        raise error

    with execution.active():
        with pytest.raises(RuntimeError):
            execution.model(limited, agent="risk", model="model-a", reserve=7500, estimated_input=3000, timeout=1)
        assert execution.usage().charged_tokens == 0
        assert execution.role_remaining("risk") == 7500
        with pytest.raises(ExecutionLimit, match="Role allocation"):
            execution.model(lambda: None, agent="risk", model="model-b", reserve=7501, timeout=1)
        execution.model(lambda: None, agent="report_generator", model="model-b", reserve=6500,
                        estimated_input=5499, timeout=1)
        assert execution.usage().bucket_tokens["report_generator"] == execution.usage().charged_tokens == 6500
        assert "emergency" not in execution.usage().bucket_tokens
        with pytest.raises(ExecutionLimit, match="Workflow token reservation"):
            execution.model(lambda: pytest.fail("overspend"), agent="risk", model="model-b", reserve=3501, timeout=1)
        assert execution.role_remaining("risk") == 7500
    assert calls == ["limited"]
    assert execution.usage().llm_calls == 2


def test_unverified_figure_does_not_erase_a_grounded_qualitative_implication():
    handoff = _reviewed([_record("filed")], [
        Claim(claim_id="mixed", statement="Sales were 999 trillion USD", evidence_ids=["filed"],
              implication="Sales provide a reference for assessing demand",
              uncertainty="The source does not separate pricing from volume"),
    ])
    report = _report(aggregate_research(handoff))
    assert "999 trillion" not in report.model_dump_json()
    assert report.claims[0].statement == "Sales provide a reference for assessing demand"
    assert report.coverage.rejected_claims == ["mixed"]
    assert report.sections[0].status == "partial"


def test_report_keeps_valid_paragraphs_if_another_paragraph_invents_figures():
    aggregate = aggregate_research(_reviewed([_record("filed")], []))
    material = prepare_report(aggregate)
    ids = [point.metric_id for point in material.metrics]
    draft = ReportDraft(highlights=ids, analysis=[
        {"scope": "fundamental", "references": ids, "interpretation": "Revenue provides a baseline for comparison",
         "uncertainty": "The record does not explain the revenue drivers"},
        {"scope": "outlook", "references": ids, "interpretation": "Revenue will reach 999 trillion",
         "uncertainty": "The claim depends on demand"},
    ])
    accepted, rejected = retain_valid_analysis(draft, aggregate, material, ids)
    assert rejected == ["outlook"]
    assert not validate_draft(accepted, aggregate, material, ids)
    assert [item.scope for item in _report(aggregate, accepted).analysis] == ["fundamental"]


def test_report_checks_completed_session_prices_and_preserves_both_sources():
    day = date(2025, 12, 29)
    quote, close, weekend = (_record(name) for name in ("quote", "close", "weekend"))
    for record, metric, value, when, basis in (
        (quote, "Quote price", "108.123456", day, "session_close"),
        (close, "Unadjusted closing price", "100", day, "session_close"),
        (weekend, "Unadjusted closing price", "999", date(2025, 12, 28), "session_close"),
    ):
        record.period = None
        record.observations = [FinancialObservation(
            metric=metric, value=value, unit="USD", price_basis=basis,
            period=FinancialPeriod(end=when, label="quote date" if metric == "Quote price" else "daily"),
        )]
    research = _reviewed([quote, close, weekend], [], role="technical")
    research.brief.exchange = "NasdaqGS"
    report = _report(aggregate_research(research))
    gap = next(gap for gap in report.limitations if gap.item == "Price discrepancy")
    assert gap.evidence_ids == ["quote", "close"]
    assert report.status == "partial" and report.execution_status == "completed"
    assert {item.value for item in report.metrics} == {Decimal("108.123456"), Decimal("100")}
    quote.observations[0].price_basis = "snapshot"
    assert not any(g.item == "Price discrepancy" for g in _report(aggregate_research(research)).limitations)


def test_dcf_enterprise_value_cannot_be_synthesized_as_equity_price():
    scenario = dcf([100, 110], .1, .02, "USD", cash_flow_basis="fcff").evidence[0]
    quote = _record("quote")
    quote.observations = [FinancialObservation(metric="Market capitalization", value="125000000", unit="USD")]
    aggregated = aggregate_research(_reviewed([scenario, quote], [], role="valuation"))
    material = prepare_report(aggregated)
    ids = [point.metric_id for point in material.metrics]
    draft = ReportDraft(highlights=ids[:1], analysis=[{
        "scope": "valuation", "references": ids, "interpretation": "The stock is cheap relative to modeled value",
        "uncertainty": "Cash flow assumptions remain uncertain",
    }])
    assert any("verified reconciliation" in reason for reason in validate_draft(draft, aggregated, material, ids))
    assert "Enterprise value covers debt and equity capital" in render_markdown(_report(aggregated))
    with pytest.raises(ValueError, match="unscaled"):
        dcf([100, 110], .1, .02, "USD/share", cash_flow_basis="fcfe")


def test_verified_financial_risk_inputs_survive_risk_specialist_failure():
    evidence = _record("filed")
    evidence.observations.append(FinancialObservation(metric="Total debt", value=56, unit="USD", period=evidence.period))
    research = _reviewed([evidence], [])
    research.findings.append(SpecialistOutput(
        specialist="risk", status="failed", completed_at=STAMP, errors=[
            ResearchError(stage="risk", code="rate_limit", message="Quota reached", occurred_at=STAMP),
        ],
    ))
    report = _report(aggregate_research(research))
    assert report.coverage.failed_areas == ["risk"]
    assert report.coverage.risk_categories["financial"] == "evidence_available"
    assert any("Total debt" in item.text for item in report.executive_summary if item.topic == "Main risks")


def test_valuation_can_recover_an_annual_pe_from_compatible_verified_inputs():
    quote = _record("quote")
    quote.period = None
    quote.observations = [FinancialObservation(
        metric="Quote price", value=120, unit="USD",
        period=FinancialPeriod(end=date(2025, 12, 30), label="quote date"),
    )]
    filing = _record("filing")
    filing.observations = [FinancialObservation(metric="Diluted EPS", value=4, unit="USD/share", period=filing.period)]
    reviewed = _reviewed([quote, filing], [], role="valuation")
    result = _report(aggregate_research(reviewed))
    multiple = next(item for item in result.metrics if item.metric == "pe")
    assert multiple.value == 30
    assert multiple.input_evidence_ids == ["quote", "filing"]
    assert all(item.kind != "scenario" for item in result.metrics)
    filing.observations[0].unit = "EUR/share"
    assert all(item.metric != "pe" for item in _report(aggregate_research(reviewed)).metrics)
