"""Synthetic recovery inputs and read-only replays of prior valuation resources."""
from datetime import datetime, timezone
from decimal import Decimal as D
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from app.agents.specialist_base import _source_plan
from app.agents.valuation import VALUATION_SPEC
from app.api.v1.analysis import ReportResource, replay_valuation
from app.core.config import Settings
from app.models.evidence import FinancialObservation, FinancialPeriod, Evidence
from app.models.schemas import EvidenceConflict, ReportMetric, ReportLimitation, ResearchBrief
from app.models.relative_valuation import evaluate
from app.tools.valuation_benchmarks import _point
from app.tools import valuation_recovery as recovery
from app.tools.market_data import Result
from test_research_intelligence import sample
from test_valuation_v2 import ROOT

STAMP = datetime(2026, 6, 30, 11, tzinfo=timezone.utc)
NEWS = dict(url="https://www.morningstar.com/stocks/example", published_date="2026-06-10T08:00:00Z",
            raw_content="NASDAQ:EXAMPLE\nOur fair value estimate for Example Corp is $121.25 per share.")


def reference_snapshot(*, dispute=None, stale=False, currency="USD", listing="TEST", gap=None,
                       book=10, multiple=5, peers=False, samples=20):
    """Synthetic distributor with no qualifying intrinsic model and a dated quote."""
    brief = ResearchBrief(company="Synthetic distributor", ticker="TEST", industry="Distribution",
                          as_of=STAMP.date(), currency="USD", objectives=["Valuation"])
    day = "2026-06-01" if stale else "2026-06-30"
    period = FinancialPeriod(label="quote date", end=day)
    observations = [
        FinancialObservation(metric=m, value=v, unit=u, period=period,
                             price_basis="snapshot" if m == "Quote price" else None)
        for m, v, u in [("Quote price", 50, currency), ("Book value per share", book, "USD/share"),
                        ("Price / book", multiple, "x"), ("Trailing P/E", 10, "x"), ("Trailing EPS", 5, "USD/share")]
    ]
    series = {f"{2021+i//4}-{('03-31','06-30','09-30','12-31')[i%4]}": D(i+3)
              for i in range(2, 2+samples)}
    benchmark = (_point("Peer median · Trailing P/E", {"ABC": D(5), "DEF": D(7), "GHI": D(9)}, day, "test")
                 if peers else _point("5-year median · Price / book", series, max(series), "test"))
    evidence, metrics = [], []
    for key, rows in [("quote", observations), ("benchmark", [benchmark]), ("annual", [
        FinancialObservation(metric="Net income", value=500, unit="USD",
                             period=FinancialPeriod(label="annual", end="2025-12-31"))
    ])]:
        source = dict(name="Example", listing=listing, reference="test", retrieved_at=STAMP)
        evidence.append(Evidence(evidence_id=key, source=source, observation=key, observations=rows))
        for o in rows:
            metrics.append(ReportMetric(metric_id=o.metric, evidence_id=key, kind="derived" if o.method else "observed",
                                        **o.model_dump()))
    conflicts = [EvidenceConflict(description=dispute, evidence_ids=["quote", "annual"])] if dispute else []
    limits = [ReportLimitation(item=gap, reason="Synthetic limitation", specialist="valuation")] if gap else []
    v = evaluate(brief, evidence, conflicts, metrics, limits)
    return ReportResource(report_id="test", research_id="test", brief=brief, summary="test", generated_at=STAMP,
                          metrics=metrics, evidence=evidence, valuation_v2=v, conflicts=conflicts, limitations=limits)


def test_period_warning_keeps_independent_book_inputs_and_immutable_audit():
    r = reference_snapshot(dispute="Provider trailing P/E versus FY2025 net income. TTM must not be blended with annual.")
    assert not r.valuation_v2.quote_ref
    before = r.valuation_v2.model_dump()
    view = r.valuation_view
    assert view.quote_ref == "Quote price" and not view.fair and not view.expensive
    assert view.comparison.median_price == D("145") and view.comparison.upper_price == D("192.50")
    assert {view.quote_ref, view.comparison.benchmark_ref, view.comparison.input_ref} <= set(view.references)
    assert "Trailing P/E" not in view.references and "Net income" not in view.references
    forged = r.model_dump()
    forged["valuation_view"]["comparison"]["median_price"] = 999
    replay = ReportResource.model_validate(forged)
    assert replay.valuation_view == view and replay.valuation_v2.model_dump() == before
    assert replay.conflicts == r.conflicts


def test_matched_trailing_earnings_use_peer_distribution():
    view = reference_snapshot(peers=True).valuation_view
    assert view.comparison.input_ref == "Trailing EPS"
    assert view.comparison.median_price == 35 and view.comparison.upper_price == 40
    assert view.fair is None


def test_missing_valuation_section_can_use_existing_evidence_without_manufacturing_prices():
    r = reference_snapshot()
    r.valuation_v2 = None
    assert not r.sections
    assert r.valuation_view.comparison.median_price == 145
    missing = r.model_copy(update={"evidence": [], "metrics": []})
    v = ReportResource.model_validate_json(missing.model_dump_json()).valuation_view
    assert v and not v.fair and not v.quote_ref and not v.closing_ref and not v.comparison
    assert not v.references


def test_named_field_conflict_does_not_suppress_independent_quote_or_other_observations():
    r = reference_snapshot()
    for record, amount in zip((r.evidence[0], r.evidence[2]), (200, 250)):
        fcf = FinancialObservation(metric="Free cash flow", value=amount, unit="USD",
                                   period=FinancialPeriod(label="annual", end="2025-12-31"))
        record.observations.append(fcf)
        r.metrics.append(ReportMetric(metric_id=f"fcf-{amount}", evidence_id=record.evidence_id, **fcf.model_dump()))
    r.conflicts.append(EvidenceConflict(
        description="Different USD values for Free cash flow for the period ending 2025-12-31. "
                    "Reporting bases differ or are unspecified. Do not combine these observations",
        evidence_ids=["quote", "annual"],
    ))
    r.valuation_v2 = evaluate(r.brief, r.evidence, r.conflicts, r.metrics, r.limitations)
    assert not r.valuation_v2.quote_ref
    v = ReportResource.model_validate_json(r.model_dump_json()).valuation_view
    assert v.quote_ref == "Quote price" and "Net income" in v.references
    assert not {"fcf-200", "fcf-250"}.intersection(v.references)
    assert v.comparison.median_price == 145


@pytest.mark.parametrize("kwargs", [
    {"stale": True}, {"currency": "INR"}, {"listing": "OTHER"}, {"gap": "price_discrepancy"},
    {"gap": "currency mismatch"}, {"dispute": "Quote price disputed"},
    {"dispute": "Trailing P/E versus annual net income must not be combined. Book value is disputed."},
])
def test_unsafe_price_has_no_automatic_anchor(kwargs):
    v = reference_snapshot(**kwargs).valuation_view
    assert not v.quote_ref and not v.comparison and not v.fair


@pytest.mark.parametrize("kwargs", [{"samples": 18}, {"multiple": 8}, {"book": -1}, {"book": 0}])
def test_missing_or_contradictory_multiple_preserves_quote_only(kwargs):
    v = reference_snapshot(**kwargs).valuation_view
    assert v.quote_ref == "Quote price" and not v.comparison and not v.fair


@pytest.mark.parametrize("basis,day,gap,available", [
    ("session_close", "2026-06-29", None, True), (None, "2026-06-29", None, False),
    ("session_close", "2026-06-10", None, False), ("session_close", "2026-06-29", "Price discrepancy", False),
])
def test_confirmed_close_supports_only_a_price_scenario(basis, day, gap, available):
    r = reference_snapshot(stale=True, gap=gap)
    close = FinancialObservation(metric="Unadjusted closing price", price_basis=basis, value=80, unit="USD",
                                 period=FinancialPeriod(label="daily", end=day))
    r.evidence[0].observations.append(close)
    r.metrics.append(ReportMetric(metric_id="close", evidence_id="quote", **close.model_dump()))
    view = ReportResource.model_validate_json(r.model_dump_json()).valuation_view
    assert (view.closing_ref == "close") is available
    assert not view.quote_ref and not view.comparison and not view.fair


@pytest.fixture
def setup(monkeypatch):
    job = sample()
    brief = job.brief
    brief.as_of = STAMP.date()
    brief.industry = "Software"
    brief.company = "Example Corp"
    for e in job.evidence:
        e.source.retrieved_at = STAMP
    job.evidence[0].observations.append(FinancialObservation(
        metric="Provider beta", unit="x", value=1, period=FinancialPeriod(end=STAMP.date(), label="quote date")))
    cfg = Settings(_env_file=None, tavily_api_key="test", sec_user_agent="", india_results_dir="")
    raw = Mock(return_value=Result())
    lookup = Mock(return_value=[NEWS])
    monkeypatch.setattr(recovery, "statement_snapshot", raw)
    monkeypatch.setattr(recovery, "discover", lookup)
    monkeypatch.setattr(recovery, "now", lambda: STAMP)
    monkeypatch.setattr(recovery, "market_data", Mock(side_effect=AssertionError("Unexpected quote lookup")))
    evidence = {e.evidence_id:e for e in job.evidence}
    tool = recovery.bind_recovery(brief, cfg, evidence)
    return brief, job.evidence, tool, raw, lookup


def invoke(tool):
    payload = tool.invoke({"ticker": "EXAMPLE"})
    assert not payload["errors"]
    return [Evidence.model_validate(e) for e in payload["evidence"]]


def test_recovery_plan_and_filled_inputs_stop_search(setup):
    brief, records, tool, raw, lookup = setup
    assert tool.name in VALUATION_SPEC.allowed_tools
    sequence = [name for name, _ in _source_plan(VALUATION_SPEC, brief, None,
                                                  {tool.name:tool,"valuation_benchmarks":object()}, [])]
    assert sequence.index("financial_data") < sequence.index("valuation_benchmarks") < sequence.index(tool.name)
    assert recovery.needs_recovery(brief, records)
    for e in records:
        extra = FinancialObservation(metric="Diluted average shares", value=1000000, unit="shares", period=e.period)
        raw.return_value.record({}, e.source, "Test input", e.period, observations=[extra])
    additions = invoke(tool)
    assert len(additions) == 3
    raw.assert_called_once_with("EXAMPLE", "annual", pretty=False)
    lookup.assert_not_called()
    value = recovery.preview(brief, records+additions)
    assert value.fair and value.primary.method == "FCFE DCF" and not value.published_ref
    assert value.primary.starting_value == 10
    for original, addition in zip(records, additions):
        original.observations.extend(addition.observations)
    assert not invoke(tool)
    assert raw.call_count == 1


def test_external_opinion_never_feeds_prices(setup):
    brief, records, tool, raw, lookup = setup
    recovered = invoke(tool)
    assert len(recovered) == 1
    lookup.assert_called_once()
    assert recovered[0].observations[0].value == D("121.25")
    value = recovery.preview(brief, records + recovered)
    assert value.published_ref in value.references
    assert value.fair is value.attractive is value.expensive is None
    recovered[0].source.url = "https://morningstar.com.example.org/stocks/test"
    assert not recovery.preview(brief, records + recovered).published_ref


@pytest.mark.parametrize("bad", [
    {"url":"https://morningstar.com@evil.example/stocks/news"},
    {"url":"https://simplywall.st/community/estimate"},
    {"raw_content":None, "content":NEWS["raw_content"]},
    {"published_date":"2025-01-01T00:00:00Z"},
    {"published_date":"2026-07-01T00:00:00Z"},
    {"published_date":"2026-06-01"},
    {"raw_content":NEWS["raw_content"].replace("EXAMPLE", "WRONG")},
    {"raw_content":NEWS["raw_content"].replace("Example Corp", "Other Corp")},
    {"raw_content":NEWS["raw_content"].replace("fair value estimate", "price target")},
    {"raw_content":NEWS["raw_content"].replace("$", "INR ")},
    {"raw_content":NEWS["raw_content"].replace("per share", "million")},
    {"raw_content":NEWS["raw_content"].replace("$121.25", "$120–$125")},
    {"raw_content":NEWS["raw_content"].replace("is", "was")},
])
def test_discard_unverifiable_opinions(setup, bad):
    _, _, tool, _, lookup = setup
    lookup.return_value = [{**NEWS, **bad}]
    assert not invoke(tool)


def test_same_date_disagreement_and_wrong_listing(setup):
    _, _, tool, raw, lookup = setup
    assert not tool.invoke({"ticker":"BAD"})["data"]
    raw.assert_not_called()
    lookup.return_value = [NEWS, {**NEWS,"raw_content":NEWS["raw_content"].replace("121.25","80")}]
    assert not invoke(tool)


def test_v2_replay_preserves_original_and_disputes():
    path = ROOT/"publication-audit/valuation-v3/IDFC-original.json"
    if not path.exists():
        pytest.skip("Local bank export missing")
    snapshot = ReportResource.model_validate_json(path.read_bytes())
    saved = snapshot.model_dump_json()
    assert snapshot.valuation_v2.version == 2 and not snapshot.valuation_v2.fair
    v = replay_valuation(snapshot)
    assert v.primary_method == "Residual income" and v.quote_ref
    assert v.primary.base.terminal < v.primary.base.roe
    assert v.expensive > v.fair > v.attractive > 0
    assert v.check.method == "Justified P/B"
    assert saved == snapshot.model_dump_json()
    snapshot.conflicts.append(EvidenceConflict(description="Annual common equity disputed",
                                                evidence_ids=snapshot.conflicts[0].evidence_ids))
    assert not replay_valuation(snapshot).fair
    forged = snapshot.model_dump()
    forged["valuation_v2"]["fair"] = "999"
    with pytest.raises(ValidationError):
        ReportResource.model_validate(forged)


def test_published_opinion_survives_aggregation_and_markdown(setup):
    from app.agents.report_generator import render_markdown
    from app.models.schemas import Claim, FinalReport
    from app.workflow.aggregation import aggregate_research
    from test_phase6 import _report, _reviewed
    brief, records, tool, _, _ = setup
    published, = invoke(tool)
    job = _reviewed([*records, published], [Claim(
        claim_id="example", statement="Operating cash flow funded capital spending.",
        evidence_ids=[records[0].evidence_id],
    )], role="valuation")
    job.brief = brief
    report = _report(aggregate_research(job))
    check = FinalReport.model_validate_json(report.model_dump_json())
    assert check.valuation_v2.published_ref
    assert check.valuation_v2.fair is None
    markdown = render_markdown(check)
    assert "Published fair value" in markdown and "Morningstar" in markdown and "121.25" in markdown
    assert "Expensive above" not in markdown


def test_mandatory_prefetch_wins_over_optional_search(setup):
    brief, _, tool, _, _ = setup
    tools = {"valuation_benchmarks":object(),tool.name:tool,"tavily_search":object()}
    plan = [name for name,_ in _source_plan(VALUATION_SPEC, brief, None, tools, [])]
    assert plan[:4] == ["market_data","financial_data","valuation_benchmarks","valuation_recovery"]


def test_separate_annual_conflict_blocks_external_search(setup):
    brief, records, tool, raw, lookup = setup
    for record in records:
        first = next(x for x in record.observations if x.metric == "Free cash flow")
        record.observations.append(first.model_copy(update={"value":D(1)}))
    assert not recovery.needs_recovery(brief, records)
    assert not invoke(tool)
    raw.assert_not_called()
    lookup.assert_not_called()


def test_default_runtime_binds_backup_and_retains_article(setup, monkeypatch):
    from app.agents import specialist_base
    from app.agents.valuation import run_valuation_specialist
    from test_phase4 import _brief, _cfg, _FakeLLM, _mock_tools
    from langchain_core.messages import AIMessage
    _, _, _, _, lookup = setup
    brief = _brief()
    brief.as_of = STAMP.date()
    brief.industry = "Software"
    brief.company = "Apple Inc."
    brief.currency = "USD"
    lookup.return_value = [{**NEWS, "raw_content":"NASDAQ:AAPL\nOur fair value for Apple is $122 per share."}]
    monkeypatch.setattr(specialist_base, "bind_sources", lambda *_:{t.name:t for t in _mock_tools()})
    output, _ = run_valuation_specialist(
        brief, settings=_cfg(tavily_api_key="test",sec_user_agent="",india_results_dir=""),
        llm_factory=lambda _: _FakeLLM(
            bound=lambda *_: AIMessage(content="READY"),
            structured=lambda schema, _:schema(claims=[]),
        ),
    )
    lookup.assert_called_once()
    assert any(e.source.name == "Morningstar" for e in output.evidence), output.errors
