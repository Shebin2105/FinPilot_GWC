"""Hand-computed examples and an offline replay. No live model or provider access."""
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from app.agents.answer_analysis import render_entry, search_findings
from app.agents.answer_findings import derive_findings
from app.agents.answer_policy import question_context
from app.agents.answering import attach_answer, decide, prepare_analysis, source_view, verify_answer
from app.agents.guardrails import AgentBudget
from app.agents.report_generator import render_markdown
from app.core.execution import ProviderGate, WorkflowExecution
from app.models.assessment import AnswerPlan, Interpretation
from app.models.evidence import FinancialObservation
from app.models.schemas import FinalReport
from app.workflow.aggregation import aggregate_research
from test_phase6 import _record, _report, _reviewed
from test_sarvam_migration import reply, settings


def example(**overrides):
    columns = {
        "Revenue": (80, 100, 120), "Net income": (10, 15, 20),
        "Operating income": (16, 20, 21), "Gross profit": (32, 40, 54),
        "Operating cash flow": (13, 18, 16), "Capital expenditure": (-6, -5, -8),
        **overrides,
    }
    rows = []
    for i, year in enumerate((2023, 2024, 2025)):
        row = _record(f"statement-{year}", year=year)
        row.observations = [
            FinancialObservation(metric=name, unit="fraction" if name in {"Net interest margin", "Effective tax rate"} else "USD",
                                 value=str(values[i]), period=row.period)
            for name, values in columns.items() if values[i] is not None
        ]
        rows.append(row)
    reviewed = _reviewed(rows, [])
    reviewed.brief.currency = "USD"
    return _report(aggregate_research(reviewed))


def insights(view):
    context = question_context("Comprehensive equity analysis for a long-term investment", {})
    return {f.key: f for f in derive_findings(context, view)}


@pytest.mark.parametrize("expense", [-8, 8])
def test_missing_free_cash_flow_uses_cash_and_capex_without_overwriting_statements(expense):
    report = example(**{"Capital expenditure": (-6, -5, expense)})
    question = question_context("Compare annual free cash flow", {})
    plan = AnswerPlan(context=question, edition=3, mode="deterministic")
    result = attach_answer(report, plan)
    a = result.investment_assessment
    assert a.lead.key == "free_cash" and a.lead.basis == "calculated_change"
    assert "$8.00" in a.direct_answer and "$13.00" in a.direct_answer
    assert "absolute capital expenditure" in a.direct_answer
    assert not any("prior period is needed" in note for note in a.uncertainties)
    assert len(a.lead.references) == 4
    assert result.metrics == report.metrics
    assert not any(p.metric == "Free cash flow" for p in report.metrics)
    assert FinalReport.model_validate_json(result.model_dump_json()).investment_assessment == a


def test_growth_conversion_incremental_margin_and_cost_gap_are_distinct():
    report = example()
    facts = insights(source_view(report, report))
    assert "22.47%" in facts["annual_pace"].text  # sqrt(120 / 80) - 1
    assert "slowed" in facts["annual_pace"].text
    assert "5.00%" in facts["annual_incremental"].text  # (21 - 20) / (120 - 100)
    assert "120.00% to 80.00%" in facts["annual_conversion"].text
    assert "20.00% to 27.50%" in facts["annual_costs"].text
    assert len(facts["annual_costs"].references) == 6
    assert len(facts["annual_conversion"].references) == 4
    assert all(set(f.references) <= {m.metric_id for m in report.metrics} for f in facts.values())


@pytest.mark.parametrize("failure", ["zero", "negative", "stale", "disputed", "currency",
                                      "duration", "duplicate", "lender", "wrong_year", "wrong_frequency"])
def test_missing_margin_is_never_repaired_with_incompatible_inputs(failure):
    report = example()
    view = source_view(report, report)
    point = next(p for p in view.metrics if p.metric == "Revenue" and p.period.end.year == 2025)
    question = "What was the annual operating margin?"
    if failure in {"zero", "negative"}:
        point.value = Decimal(0 if failure == "zero" else -1)
    elif failure == "stale":
        view.cutoff = date(2028, 1, 1)
    elif failure == "disputed":
        view.disputed.add(point.evidence_id)
    elif failure == "currency":
        point.unit = "INR"
    elif failure == "duration":
        point.period = point.period.model_copy(update={"start": date(2025, 7, 1)})
    elif failure == "duplicate":
        view.metrics.append(point.model_copy(update={"metric_id": "untrusted", "value": Decimal(500)}))
    elif failure == "lender":
        view.industry = "Regional Banks"
    elif failure == "wrong_year":
        question = "What was the annual operating margin in 2020?"
    else:
        question = "What was the quarterly operating margin?"
    choices = search_findings(question_context(question, {}), view, hybrid=True)
    assert "margin" not in choices


def test_loss_does_not_produce_a_cash_conversion_ratio():
    report = example(**{"Net income": (10, 15, -2)})
    facts = insights(source_view(report, report))
    assert "annual_conversion" not in facts
    assert "misleading" in facts["annual_loss_cash"].text


def test_for_cash_and_capital_efficiency_only_require_their_own_inputs():
    report = example(**{"Total assets": (125, 140, 180), "Effective tax rate": (0.25, 0.25, 0.2),
                        "Invested capital": (90, 100, 110)})
    view = source_view(report, report)
    facts = insights(view)
    assert "annual_dupont" not in facts
    assert "2.50%" in facts["annual_accruals"].text  # (20 - 16) / 160
    assert "16.00%" in facts["annual_roic"].text  # 21 * .8 / 105
    view.metrics = [p for p in view.metrics if p.metric != "Effective tax rate"]
    assert "annual_roic" not in insights(view)


def test_model_can_explain_and_cite_a_calculation_with_no_saved_metric_for_the_result():
    report = example()
    context = question_context("How did annual operating margin change?", {})
    view = source_view(report, report)
    cfg = settings()
    runtime = WorkflowExecution(cfg, ProviderGate(cfg))
    text = "The additional revenue did less to lift operating profit than the prior margin suggested."
    draft = {"lead": "margin", "watch": ["margin"], "supporting": [], "counterpoints": [],
             "analysis": [{"keys": ["margin", "annual_incremental"], "text": text, "focus": "meaning"}],
             "outlook": []}
    with runtime.active(), runtime.agent(), patch("app.core.llm._client") as client:
        post = client.return_value.post
        post.return_value = reply(json.dumps(draft))
        decision, errors = decide(context, view, cfg, AgentBudget("answering", 79500, 0, 45), None)
        assert decision and not errors
        wire = post.call_args.kwargs["json"]["messages"][-1]["content"]
        assert "17.50%" in wire and "20.00%" in wire and "5.00%" in wire
    result = attach_answer(report, AnswerPlan(edition=3, context=context, mode="model", selection=decision))
    answer = result.investment_assessment
    assert answer.lead.basis == "calculated_change"
    assert "-2.50 percentage points" in answer.direct_answer
    assert answer.sections[0].text == text
    assert set(answer.sections[0].references) == set(answer.lead.references)
    assert "What this means for you" in render_markdown(result)
    assert FinalReport.model_validate_json(result.model_dump_json()).investment_assessment == answer


def test_bank_uses_spreads_and_funding_instead_of_industrial_measures():
    report = example(**{"Net interest margin": ("0.04", "0.045", "0.042"),
                        "Advances": (75, 90, 99), "Deposits": (100, 120, 125)})
    view = source_view(report, report)
    view.industry = "Banks"
    facts = insights(view)
    assert "-0.30 percentage points" in facts["annual_nim"].text
    assert "75.00% to 79.20%" in facts["annual_funding"].text
    assert "annual_conversion" not in facts


def test_free_text_can_use_a_verified_horizon_but_not_invent_a_forecast_or_citation():
    report = example()
    view = source_view(report, report)
    context = question_context("Compare revenue and margins over the next 12 months", {})
    book, _, _ = prepare_analysis(context, view)
    def bind(text):
        return render_entry(Interpretation(keys=["sales", "annual_costs"], text=text), book, view, context)
    assert bind("Revenue growth may unlock higher profit margins.")
    assert bind("For the next 12 months, track cost pressure.")
    assert bind("[[annual_costs]]") == book["annual_costs"].fact
    for unsafe in ("An increase of 33% is possible.", "For the next 18 months, wait.",
                   "[[annual_conversion]]", "[[unknown-id]]", "[external](https://example.com)"):
        with pytest.raises(ValueError):
            bind(unsafe)


def test_natural_figures_require_the_right_measure_unit_direction_and_comparison():
    report = example()
    view = source_view(report, report)
    context = question_context("Compare annual revenue and cash flow", {})
    book, _, _ = prepare_analysis(context, view)
    def bind(text):
        return render_entry(Interpretation(keys=["sales", "cash"], text=text), book, view, context)
    assert bind("Sales grew by 20% while operating cash flow fell 11.11%.")
    for unsupported in ("Sales grew by 21%.", "Sales grew by 11.11%.", "Sales fell by 20%.",
                        "Operating cash flow grew 20%.", "Sales grew by 20 percentage points.",
                        "Sales could grow by 20%.", "The business may earn 20% next year."):
        with pytest.raises(ValueError):
            bind(unsupported)


def test_saved_apple_hybrid_opening_is_the_exact_input_to_high_reasoning():
    saved = Path(__file__).resolve().parents[2] / "publication-audit/answer-prose-AAPL-20261226/report.json"
    if not saved.is_file():
        pytest.skip("Local Apple replay export absent")
    report = FinalReport.model_validate_json(saved.read_bytes())
    context = report.investment_assessment.plan.context
    view = source_view(report, report)
    config = settings()
    runtime = WorkflowExecution(config, ProviderGate(config))
    budget = AgentBudget("answering", 79500, 0, 45)
    draft = {
        "lead": "sales",
        "supporting": [],
        "counterpoints": [
            "margin",
            "cash"
        ],
        "watch": [
            "sales",
            "cash"
        ],
        "analysis": [
            {
                "focus": "meaning",
                "keys": [
                    "quarterly_conversion",
                    "sales"
                ],
                "text": "For the next 12 months, the question is how much of the additional revenue turns into cash. The latest quarter leaves less cash behind each unit of profit. A rebound would help distinguish a timing issue from a more lasting change."
            },
            {
                "focus": "case",
                "keys": [
                    "sales",
                    "quarterly_incremental"
                ],
                "text": "Higher sales still added operating profit. The business can grow earnings even when the return on each additional sale is below its previous average."
            },
            {
                "focus": "risk",
                "keys": [
                    "quarterly_costs",
                    "historical_pe"
                ],
                "text": "The improvement in gross margin did not reach operating margin. If that gap continues to widen, investors paying a premium for earnings growth could be disappointed."
            }
        ],
        "outlook": [
            {
                "keys": [
                    "quarterly_conversion"
                ],
                "condition": "A recovery in cash generation alongside rising earnings would make the growth more useful for reinvestment."
            },
            {
                "keys": [
                    "quarterly_costs"
                ],
                "condition": "If the gap between gross and operating profit widens again, check which costs are growing faster than sales."
            }
        ]
    }
    with runtime.active(), runtime.agent(), patch("app.core.llm._client") as client:
        post = client.return_value.post
        post.return_value = reply(json.dumps(draft))
        selection, errors = decide(context, view, config, budget, None)
        assert not errors and selection and post.call_count == 1
        body = post.call_args.kwargs["json"]
        assert body["max_tokens"] > 25000 and body["reasoning_effort"] == "high"
        packet = body["messages"][-1]["content"]
    result = attach_answer(report, AnswerPlan(edition=3, context=context, mode="model", selection=selection))
    answer = result.investment_assessment
    assert answer.version == 3
    assert "108.24% to 91.50%" in answer.direct_answer and "16.76%" in answer.direct_answer
    assert json.dumps(answer.direct_answer, ensure_ascii=False)[1:-1] in packet
    assert "26.68%" in packet and "quarterly_incremental" in packet
    assert len(answer.opening_sources) == len(answer.direct_answer.split("\n\n")) == 3
    assert {ref for block in answer.opening_sources for ref in block.references} == set(answer.direct_references)
    assert sum(bool(s.series) for s in answer.sections) == 2
    assert sum(s.title.startswith("What to watch") for s in answer.sections) == 2
    for item in draft["analysis"]:
        assert item["text"] in render_markdown(result)
    verify_answer(result)
    altered = answer.model_copy(update={"direct_answer": "Unsupported"})
    with pytest.raises(ValueError):
        verify_answer(result.model_copy(update={"investment_assessment": altered}))
