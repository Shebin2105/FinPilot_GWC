"""Offline replay. A report export can test rendering but cannot reproduce the research handoff."""
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
import json

from app.agents.publication import publish
from app.agents.report_generator import build_report, prepare_report
from app.models.schemas import AgentUsageRecord, FinalReport, ReportMetric
from app.workflow.aggregation import aggregate_research, ReviewedResearch

FIX = Path(__file__).parent / "fixtures"
ROOT = FIX.parents[2]
AUDIT = ROOT / "publication-audit"
QUERY = ("Analyze Reliance Industries (RELIANCE.NS) over the next 12 months. Review financial "
         "performance and segment developments where available. Compare leverage, market "
         "trend, valuation and downside risks. Use INR, label fiscal periods and explain why "
         "recent catalysts matter.")


def load_partial(ticker):
    """The printed register numbers are our only evidence keys. No invented retrieval dates."""
    d = json.loads((FIX / f"{ticker}.partial.json").read_text(encoding="utf8"))
    assert d["label"] == "reconstructed-from-PDF, partial"
    brief = NS(objectives=[], sector=None, industry=None, **{k: d[k] for k in ("company", "ticker", "exchange", "currency", "investment_horizon")},
               as_of=date.fromisoformat(d["as_of"]))
    records = []
    for key, row in d["evidence"].items():
        source = NS(name=row["publisher"], listing=ticker, published_at=None, published_on=None,
                    form=None, reporting_basis=None, retrieved_at=row.get("retrieved_at"))
        records.append(NS(evidence_id=key, source=source, observation=row["observation"], price_bars=[], event=None))
    points = []
    units = {"crore": 10**7, "lakh crore": 10**12, "B": 10**9, "M": 10**6, "%": Decimal("0.01")}
    for table in d["tables"]:
        for name, (unit, *values) in table["metrics"].items():
            for (eid, end), raw in zip(table["columns"], values, strict=True):
                assert eid in d["evidence"]
                if raw is None:
                    continue
                points.append(ReportMetric(metric_id=f"cell-{len(points)}", evidence_id=eid, metric=name,
                    value=Decimal(raw) * units.get(unit, 1), original_unit=unit, original_value=raw,
                    unit="fraction" if unit == "%" else brief.currency if unit in units else unit,
                    period=dict(end=end, label=table["period"])))
    return NS(brief=brief, metrics=points, evidence=records, conflicts=[], limitations=[], claims=[],
              sections=[], assumptions=[], analysis=[], coverage=None, valuation_v2=None, valuation_assessment=None, status="partial")


def reconstructed_view(ticker):
    # Render only the data visible in the PDF. These are table groups, not simulated agent outcomes.
    r = load_partial(ticker)
    view = publish(r).model_dump(mode="json")
    view["caveat"] = "Reconstructed from the printed tables. Rounded inputs can affect comparisons."
    view["limitations"] = ["The original report data and daily series were unavailable for replay."]
    view["thesis"] = "Reconstructed from PDF, partial. " + view["thesis"]
    rows = [p.model_dump(mode="json") for p in r.metrics]
    groups = {}
    for p in rows:
        label = p["period"]["label"]
        area = {"daily": "technical", "quote date": "valuation"}.get(label, "fundamental")
        groups.setdefault(area, []).append(p["metric_id"])
    return dict(research_id="pdf-"+ticker, brief={**vars(r.brief), "objectives":[]},
                summary="", evidence=[{**vars(e), "source":vars(e.source)} for e in r.evidence],
                sections=[dict(specialist=k, references=v, objective="") for k,v in groups.items()],
                status="partial", metrics=rows, publication=view, claims=[], analysis=[], comparisons=[],
                insights=[], conflicts=[], chart_series=[], executive_summary=[], assumptions=[], limitations=[])


def fixture(ticker):
    path = FIX / "exports" / f"{ticker}.json"
    if not path.exists():
        if ticker in ("RELIANCE.NS", "SOFI"):
            return "reconstructed-from-PDF, partial", reconstructed_view(ticker)
        if ticker == "META":
            return "synthetic", dict(research_id="synthetic-meta", status="partial", summary="Synthetic fixture",
                 brief=dict(company="Synthetic Meta Example", ticker="SYNTH-META", currency="USD", objectives=[]),
                 metrics=[], claims=[], sections=[], evidence=[], conflicts=[], assumptions=[], analysis=[],
                 insights=[], comparisons=[], chart_series=[], limitations=[], executive_summary=[])
        path = FIX / "aapl-handoff.json"
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if "research" in raw or "findings" in raw:
        source = ReviewedResearch.model_validate(raw.get("research", raw))
        aggregate = aggregate_research(source)
        result = build_report(aggregate, prepare_report(aggregate), None,
                              usage=AgentUsageRecord(agent="report_generator"), report_errors=[])
        mode = "handoff"
    else:
        result = FinalReport.model_validate(raw.get("report", raw))
        mode = "report only"
    assert result.brief.ticker == ticker
    return mode, FinalReport.model_validate_json(result.model_dump_json()).model_dump(mode="json")


if __name__ == "__main__":
    AUDIT.mkdir(exist_ok=True)
    for name in ("AAPL", "RELIANCE.NS", "SOFI", "META"):
        mode, payload = fixture(name)
        if mode == "synthetic":
            payload["metrics"] = [dict(metric="Revenue", unit="USD", value="123456789.01",
                                     metric_id="fictional", kind="observed", evidence_id="synthetic",
                                     period=dict(label="annual", end="2000-12-31"))]
            payload["evidence"] = [dict(evidence_id="synthetic", source=dict(name="Fictional"), observation="Synthetic revenue")]
        obj = dict(id=payload["research_id"], ticker=payload["brief"]["ticker"], company=payload["brief"]["company"],
                   query=QUERY if name=="RELIANCE.NS" else "", report=payload)
        (AUDIT / f"{name}.json").write_text(json.dumps(obj, default=str),encoding="utf8")
        print(name,mode,len(payload["metrics"]),[i["id"] for i in payload.get("publication",{}).get("findings",[])])

