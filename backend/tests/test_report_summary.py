"""Fictional ExampleCo values. They are test inputs, not market data."""
from decimal import Decimal

from app.agents.report_summary import executive_summary
from app.models.evidence import FinancialObservation
from app.models.schemas import FinalReport, ReportComparison, ReportMetric

NOW = "2026-01-10T00:00:00Z"


def point(mid, metric, value, unit, end, label="annual", **extra):
    return ReportMetric(metric_id=mid, evidence_id="e", metric=metric, value=Decimal(value), unit=unit,
                        period={"end": end, "label": label}, **extra)


def make(points, pairs=(), coverage=None, **extra):
    by_id = {p.metric_id: p for p in points}
    records, metrics = [], []
    for p in points:
        source = {"name": "fixture", "reference": "test", "retrieved_at": NOW}
        record = {"evidence_id": f"e-{p.metric_id}", "source": source, "observation": p.metric}
        if p.kind == "scenario":
            source["name"] = "FinPilot calculator"
            record.update(value=p.value, unit=p.unit, period=p.period, assumptions=p.assumptions)
        else:
            record["observations"] = [p.model_dump(include=set(FinancialObservation.model_fields))]
        records.append(record)
        metrics.append(p.model_copy(update={"evidence_id": record["evidence_id"]}))
    if coverage is not None:
        coverage = {"requested_objectives": ["test"], "requested_areas": [], "covered_areas": [],
                    "incomplete_areas": [], "failed_areas": [], "missing_metrics": [], "rejected_claims": [],
                    "unresolved_conflicts": 0, "validation": "validated_fallback", **coverage}
    return FinalReport(
        report_id="t:report", research_id="t", generated_at=NOW, summary="test",
        brief={"company": "ExampleCo", "ticker": "EXM", "objectives": ["test"], "as_of": "2026-01-10"},
        evidence=records, metrics=metrics, coverage=coverage,
        comparisons=[ReportComparison.between(by_id[a], by_id[b]) for a, b in pairs], **extra)


def business(end="2025-12-31"):
    points = [point("r0", "Revenue", "100000000", "USD", "2024-12-31"), point("r1", "Revenue", "110000000", "USD", "2025-12-31"),
              point("m0", "Net margin", "0.10", "fraction", "2024-12-31"), point("m1", "Net margin", "0.12", "fraction", "2025-12-31"),
              point("c0", "Operating cash flow", "20000000", "USD", "2024-12-31" if end == "2025-12-31" else "2023-12-31"),
              point("c1", "Operating cash flow", "25000000", "USD", end)]
    return points, [("r0", "r1"), ("m0", "m1"), ("c0", "c1")]


def texts(report):
    return {f.topic: f for f in executive_summary(report)}


def test_takeaway_leads_and_figures_are_cited():
    findings = executive_summary(make(*business()))
    assert findings[0].topic == "Overall takeaway"
    assert "all improved" in findings[0].text
    body = findings[1]
    for piece in ("100.00M USD", "110.00M USD", "10.00%", "2.00 percentage points", "2024-12-31"):
        assert piece in body.text
    assert set(body.references) == {"r0", "r1", "m0", "m1", "c0", "c1"}


def test_mismatched_periods_are_not_connected():
    out = texts(make(*business("2024-12-31")))
    assert "all improved" not in out["Overall takeaway"].text
    assert "kept a larger share" not in out["Business performance"].text


def test_partial_run_keeps_market_risk_and_names_gaps():
    report = make([point("d", "Maximum drawdown", "-0.2", "fraction", "2025-12-31", "daily")], status="partial",
                  coverage={"failed_areas": ["news", "risk"], "risk_categories":
                            {"market": "evidence_available", "regulatory": "unassessed"}})
    out = texts(report)
    assert "-20.00%" in out["Main risks"].text and "regulatory" in out["Main risks"].text
    assert "news, risk" in out["Overall takeaway"].text


def test_missing_evidence():
    out = texts(make([], sections=[{"specialist": "fundamental", "objective": "x", "status": "failed"}]))
    assert "too limited" in out["Business performance"].text
    assert "No validated figures" in out["Overall takeaway"].text


def test_longest_price_window_is_used():
    closes = [point(f"p{i}", "Unadjusted closing price", v, "USD", d, "daily")
              for i, (v, d) in enumerate([("100", "2025-01-02"), ("150", "2025-12-30"), ("120", "2025-12-31")])]
    text = texts(make(closes))["Price and trading"].text
    assert "+20.00%" in text and "2025-01-02" in text


def test_enterprise_value_is_not_compared_with_market_cap():
    points = [point("cap", "Market capitalization", "900000000", "USD", "2025-12-31", "quote date"),
              point("dcf", "DCF", "1200000000", "USD", "2025-12-31", kind="scenario",
                    assumptions=["cash_flow_basis=fcff", "cash_flows=[1]", "discount_rate=0.1", "terminal_growth=0.02"])]
    text = texts(make(points))["Valuation"].text
    assert "cannot be compared" in text and "not an established fair value" in text
    assert "undervalued" not in text and "upside" not in text


def test_every_summary_reference_resolves():
    report = make(*business())
    known = {p.metric_id for p in report.metrics}
    assert all(set(f.references) <= known for f in executive_summary(report))


def test_summary_skips_unrelated_feed_headlines():
    report = make([], sections=[{"specialist": "news", "objective": "Review company news", "status": "partial"}]).model_dump()
    report["evidence"] = [
        {"evidence_id": eid, "observation": headline,
         "source": {"name": "fixture", "reference": eid, "retrieved_at": NOW, "published_at": NOW}}
        for eid, headline in (("unrelated", "Another company expands"), ("related", "ExampleCo expands its factory"))
    ]
    report["claims"] = [
        {"claim_id": item["evidence_id"], "statement": item["observation"],
         "kind": "source_observation", "evidence_ids": [item["evidence_id"]]}
        for item in report["evidence"]
    ]
    news = texts(FinalReport.model_validate(report))["Recent developments"]
    assert news.references == ["related"]
    assert "Another company" not in news.text
