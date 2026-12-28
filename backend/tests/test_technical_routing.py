"""Regression tests for lost research objectives, using the real graph with offline providers."""
from datetime import date
import json

import pytest

from app.agents.supervisor import _request_scope, plan_research
from app.models.orchestration import PlannedTask, ResearchPlan
from app.models.schemas import ResearchBrief, ResearchRequest
from app.workflow.requirements import assess, checklist
from report_replay import AUDIT, QUERY
from test_phase4 import _cfg, _mock_tools
from test_phase5 import _workflow, _request

ALL = {"technical", "news", "fundamental", "valuation", "risk"}


def _brief():
    sample = AUDIT / "reliance-sample" / "research.json"
    if sample.exists():
        return ResearchBrief.model_validate(json.loads(sample.read_text(encoding="utf8"))["brief"])
    return ResearchBrief(ticker="RELIANCE.NS", company="Reliance Industries Limited", currency="INR",
                         exchange="NSE", as_of=date(2026, 12, 24),
                         objectives=["Evaluate market trend and valuation"])


@pytest.mark.parametrize("failure", ["truncation", "omission"])
def test_reliance_mandate_survives_lossy_planner(monkeypatch, failure):
    brief = _brief()
    def respond(*args, **kwargs):
        if failure == "truncation":
            return None, []
        return ResearchPlan(tasks=[
            PlannedTask(specialist="fundamental", objective="Check the segment disclosures"),
            PlannedTask(specialist="risk", objective="Compare leverage", depends_on=["fundamental"]),
            PlannedTask(specialist="valuation", objective="Review the multiples"),
            PlannedTask(specialist="news", objective="Identify catalysts"),
        ]), []
    monkeypatch.setattr("app.agents.supervisor.invoke_structured_with_fallback", respond)
    decisions = []
    plan, _, _ = plan_research(ResearchRequest(query=QUERY, ticker=brief.ticker), brief,
                               _cfg(), "offline-reliance", decisions=decisions)
    tasks = {task.specialist:task for task in plan.tasks}
    assert set(tasks) == ALL == set(decisions[0].requirements)
    if failure == "omission":
        assert tasks["risk"].depends_on == ["fundamental"]
    requirements = checklist(QUERY, brief, set(tasks))
    assert any(r.owner == "technical" and r.minimum_periods >= 20 for r in requirements)
    assert any(r.owner == "technical" and "20-session SMA" in r.metrics for r in requirements)
    assert any(r.owner == "fundamental" and "Revenue" in r.metrics for r in requirements)


def test_partial_plan_reaches_real_scheduler_and_tools_once():
    counts = {}
    def omit_technical(role, model, schema, messages, calls):
        if schema is ResearchPlan:
            return ResearchPlan(tasks=[PlannedTask(specialist="valuation", objective="Compare earnings")])
    flow, calls = _workflow(structured_hook=omit_technical, tools=_mock_tools(counts))
    state = flow.session().start(_request("Compare AAPL valuation and market trends"))
    assert calls["supervisor", "ResearchPlan"] == 1
    assert {a.task_id for a in state["assignments"] if a.attempt == 1} == {"technical:1", "valuation:1"}
    dispatches = [event.task_id for event in state["events"] if event.code == "conduct_research"]
    assert dispatches.count("technical:1") == dispatches.count("valuation:1") == 1
    assert counts["historical_prices"] == counts["technical_indicators"] == 1
    assert {o.specialist for o in state["research"].findings} == {"valuation","technical"}
    assert "technical" in {s.specialist for s in state["report"].sections}
    assert state["workflow_usage"].released_tokens_by_bucket.get("technical", 0) < 3000


@pytest.mark.parametrize(("query", "expected"), [
    ("Review market-trend and catalysts", {"technical", "news"}),
    ("Revenue growth and share-price momentum", {"fundamental", "technical"}),
    ("Compare stock performance against the Nifty 50", {"technical"}),
    ("Recent price action and volume", {"technical"}),
    ("Moving averages and RSI", {"technical"}),
    ("Analyze market share trends and revenue", {"fundamental"}),
    ("Earnings momentum and price targets", {"fundamental","valuation"}),
    ("Valuation only, exclude technical analysis", {"valuation"}),
    ("Risk and valuation without price history", {"risk","valuation"}),
    ("Comprehensive research except technical analysis", ALL - {"technical"}),
    ("Review sales volume and operating margin", {"fundamental"}),
    ("Show only the target price", {"valuation"}),
])
def test_route_specialists_for_financial_intent(query, expected):
    assert set(_request_scope(query)) == expected


def test_price_history_is_not_proof_of_a_completed_trend_review():
    from test_quality_calculations import _price_history
    brief = ResearchBrief(company="Test", ticker="TEST", exchange="NasdaqGS", currency="USD",
                          as_of="2025-04-04", objectives=["Market trend"])
    brief.checklist = checklist("Review the market trend", brief, {"technical"})
    source = _price_history("TEST")
    scores = assess(brief, source.evidence, [])
    assert any("20-session SMA" in score.requirement.metrics and score.status == "unavailable"
               for score in scores)



def test_saved_reliance_prices_feed_bound_tool_after_dispatch(monkeypatch):
    """Use the saved security history and force an index outage. No live requests."""
    from app.agents.guardrails import canonical_call_key
    from app.agents.research_tools import SessionToolCache
    from app.agents.specialist_base import history_window
    from app.agents.technical import TECHNICAL_SPEC
    from app.agents.publication import publish
    from app.models.schemas import FinalReport
    from app.tools.market_data import Result
    from app.tools.source_selection import bind_sources

    path = AUDIT / "reviewed.json"
    if not path.exists():
        pytest.skip("Saved Reliance capture unavailable")
    report = FinalReport.model_validate(json.loads(path.read_text(encoding="utf8"))["report"])
    brief = report.brief
    legacy = report.model_dump(mode="json")
    legacy["publication"] = publish(report, version=1).model_dump(mode="json", exclude={"version"})
    historical = FinalReport.model_validate(legacy)
    assert historical.publication.version == 1
    assert all(item.id != "recent_trend" for item in historical.publication.sections)
    recent = next(item for item in publish(report).sections if item.id == "recent_trend")
    assert "5.37% below" in recent.text
    assert "₹1,305.12" in recent.text
    prices = next(e for e in report.evidence if e.price_bars)
    brief.checklist = checklist(QUERY, brief, ALL)
    start, end = history_window(brief)
    args = dict(ticker=brief.ticker, start=start, end=end)
    assert ("technical_indicators", args) in TECHNICAL_SPEC.prefetch_fn(brief)
    assert all(b.open and b.high and b.low for b in prices.price_bars)
    row = dict(ticker=brief.ticker, currency="INR", evidence_id=prices.evidence_id, adjustment="unadjusted",
               session_status="confirmed", bars=[b.model_dump(mode="json") for b in prices.price_bars])
    cache = SessionToolCache()
    cache.set(canonical_call_key("historical_prices", args),
              Result(data=[row], evidence=[prices]).model_dump(mode="json"))
    attempted = []
    def offline(symbol, *window):
        attempted.append((symbol, *window))
        return Result()
    monkeypatch.setattr("app.tools.source_selection.historical_prices", offline)
    bound = bind_sources({}, brief, _cfg(), cache)
    result = Result.model_validate(bound["technical_indicators"].invoke(args))
    assert attempted == [("^NSEI", date.fromisoformat(start), date.fromisoformat(end))]
    assert result.evidence[0].price_bars == prices.price_bars
    metrics = {m.metric:m for m in result.evidence[0].observations}
    assert float(metrics["20-session SMA"].value) == pytest.approx(1305.119989)
    assert {"14-session RSI", "MACD histogram"} <= metrics.keys()
    assert "Beta" not in metrics
    assert any(m.item == "Beta" for m in result.unavailable_data)
    def score():
        return next(s.status for s in assess(brief, [prices, *result.evidence], [])
                    if s.requirement.objective == "Price trend")
    assert score() == "supported"
    metrics["20-session SMA"].value += 100
    assert score() != "supported"


def test_stale_and_wrong_listing_cannot_complete_trend():
    from app.tools.technical_indicators import indicators_from_history
    from test_quality_calculations import _price_history
    brief = ResearchBrief(company="Test", ticker="TEST", exchange="NasdaqGS", currency="USD",
                          as_of="2025-04-30", objectives=["market trend"])
    brief.checklist = checklist("market trend", brief, {"technical"})
    for ticker in ("TEST", "OTHER"):
        scoped = indicators_from_history(_price_history(ticker), ticker, date(2025,3,1), date(2025,4,5))
        scores = assess(brief, scoped.evidence, [])
        assert all(s.status != "supported" for s in scores)


@pytest.mark.parametrize("outage", [True, False], ids=["index-outage", "aligned-index"])
def test_real_prices_to_report_even_when_planner_drops_technical(monkeypatch, outage):
    """Only transport and model replies are faked. Use the workflow's own cache and scheduler."""
    from datetime import timedelta
    from decimal import Decimal
    from app.agents.specialist_base import DraftClaim
    from app.models.evidence import Evidence, FinancialObservation
    from app.tools.market_data import Result
    from app.tools.sessions import session_for
    from app.tools.source_selection import bind_sources
    from test_phase4 import AS_OF, NOW
    from test_phase5 import _replace_tool

    # Use the fixture's retrieval time. After midnight in India the prior US
    # session can still be open on the machine's actual clock.
    monkeypatch.setattr("app.tools.technical_indicators.now", lambda: NOW)
    dates = [AS_OF - timedelta(days=n) for n in reversed(range(1,120))
             if session_for("NYSE", AS_OF - timedelta(days=n)).status == "open"][-61:]
    assert len(dates) == 61
    calls = []
    def series(symbol):
        calls.append(symbol)
        if symbol == "^GSPC" and outage:
            return Result()
        step = 1 if symbol == "AAPL" else 2
        bars = [dict(date=d, open=100+i*step, close=100+i*step, high=101+i*step,
                     low=99+i*step, volume=10000+i) for i,d in enumerate(dates)]
        source = Evidence(evidence_id="series-" + symbol, observation=f"{symbol} daily OHLCV",
            period=dict(start=dates[0], end=dates[-1]), price_bars=bars,
            source=dict(name="Fixture", url="https://example.org/history", listing=symbol, retrieved_at=NOW),
            observations=[FinancialObservation(metric="Unadjusted closing price", unit="USD",
                value=bar["close"], period=dict(end=bar["date"],label="daily"), price_basis="session_close")
                for bar in (bars[0],bars[-1])])
        return Result(data=[dict(ticker=symbol, currency="USD", bars=bars, adjustment="unadjusted",
                      session_status="confirmed", evidence_id=source.evidence_id)], evidence=[source])

    def prices(ticker: str, start: str, end: str):
        return series(ticker).model_dump(mode="json")

    def model(role, model, schema, messages, counters):
        if schema is ResearchPlan:
            return schema(tasks=[PlannedTask(specialist="valuation",objective="Evaluate earnings")])
        if role == "technical":
            return schema(claims=[DraftClaim(statement="The latest close exceeded its moving average",
                                              evidence_ids=["indicators:series-AAPL"])])
    tools = _replace_tool(_mock_tools(), "historical_prices", prices)
    quote = next(t for t in tools if t.name == "market_data")
    def listed_quote(ticker: str):
        payload = quote.invoke({"ticker": ticker})
        payload["data"][0].update(exchange="NasdaqGS", price=160)
        return payload
    tools = _replace_tool(tools, "market_data", listed_quote)
    flow, _ = _workflow(structured_hook=model, tools=tools)
    session = flow.session()
    brief = ResearchBrief(company="Apple", ticker="AAPL", currency="USD", exchange="NasdaqGS",
                          as_of=AS_OF, objectives=["Market trend and valuation"])
    brief.checklist = checklist("Market trend and valuation", brief, {"technical","valuation"})
    monkeypatch.setattr("app.tools.source_selection.historical_prices", lambda ticker, *_: series(ticker))
    indicator = bind_sources({}, brief, flow.settings, session.cache)["technical_indicators"]
    flow.specialist_tools = [indicator if tool.name == indicator.name else tool for tool in tools]
    state = session.start(_request("Compare AAPL valuation with its market trend"))
    assert calls == ["AAPL", "^GSPC"]
    report = state["report"]
    tech = next(section for section in report.sections if section.specialist == "technical")
    metrics = {m.metric: m for m in report.metrics if m.metric_id in tech.references}
    assert metrics["20-session SMA"].value == Decimal("150.5")
    assert ("Relative price return" in metrics) == (not outage)
    assert "14-session RSI" in metrics and "MACD histogram" in metrics
    assert next(o for o in report.coverage.objectives if o.requirement.objective == "Price trend").status == "supported"
    assert set(report.publication.thesisReferences) == {
        metrics["20-session SMA"].metric_id, metrics["Unadjusted closing price"].metric_id,
    }
    assert "6.31% above" in report.publication.thesis
    assert sum(item.id == "session_returns" for item in report.publication.sections) == 1
    assert not any(s.task_id == "technical:2" for s in state["assignments"])


def test_beta_uses_only_contiguous_recent_pairs_when_earlier_data_is_missing():
    from app.tools.technical_indicators import indicators_from_history
    from test_quality_calculations import _price_history
    asset = _price_history("TEST", count=25, skip=2)
    market = _price_history("^GSPC", count=25)
    result = indicators_from_history(asset,"TEST",date(2025,3,1),date(2025,4,5),
                                     benchmark=market, compare=True)
    assert len(result.data) == 2
    assert result.data[1]["paired_returns"] == 21
    beta, = result.evidence[1].observations
    assert beta.metric == "Beta" and float(beta.value) == pytest.approx(2)
    assert beta.period.start == date(2025,3,6)
    assert len(beta.operands) == 44
    assert "relative_performance" not in result.data[1]
    assert any(item.item == "Relative performance" for item in result.unavailable_data)


@pytest.mark.parametrize("term", ["price-to-earnings", "price to book", "price/sales",
                                   "share price target", "price to free cash flow"])
def test_valuation_requests_never_consume_technical_budget(term):
    assert _request_scope("Review Acme " + term + " only") == ["valuation"]


def test_factual_chart_question_does_not_request_an_investment_profile():
    from app.agents.clarifier import ClarifierInput, clarifier_tool
    for term in ("MACD", "moving averages", "market trends", "support and resistance"):
        query = f"Review AAPL {term}"
        assert clarifier_tool(ClarifierInput(query=query, answers={})) == ({}, {})
        assert _request_scope(query) == ["technical"]
    assert clarifier_tool(ClarifierInput(query="Should I buy AAPL based on MACD?",answers={})) != ({},{})


def test_850_character_draft_preserves_citable_prices_and_prioritizes_key_indicators():
    from app.agents.research_tools import pack_tool_context
    batches = [
        {"tool":"technical_indicators","data":[dict(evidence_id="ind-"+'a'*32, currency="USD",
            end="2025-03-31", metrics={"sma20":104, "histogram":-0.4, "rsi14":47},
            units={"rsi14":"0-100"}, unused="x"*1500)]},
        {"tool":"historical_prices","data":[dict(evidence_id="series-"+'b'*32, currency="USD",
            first_bar={"date":"2025-03-03","close":100},last_bar={"date":"2025-03-31","close":121},
            recent_bars=["x"*900])]},
        {"tool":"market_data","data":[{"evidence_id":"m","company":"x"*1000}]},
    ]
    packed, allowed = pack_tool_context(batches, 850, role="technical")
    assert len(packed) <= 850
    rows = [row for group in json.loads(packed) for row in group["data"]]
    assert allowed == {"ind-"+'a'*32, "series-"+'b'*32} == {row["evidence_id"] for row in rows}
    assert any(row.get("metrics", {}).get("sma20")==104 for row in rows)
    assert any(row.get("last_bar", {}).get("close")==121 for row in rows)


def test_exact_reliance_question_routes_all_five_through_graph(monkeypatch):
    """Reproduce the original repaired four-role plan, including an explicit dependency."""
    brief = _brief().model_copy(update={"checklist":[]})
    monkeypatch.setattr("app.workflow.graph.run_briefing", lambda *args, **kwargs: {
        "brief": brief, "evidence": brief.evidence,
    })
    def omit(role, model, schema, messages, calls):
        if schema is ResearchPlan:
            return ResearchPlan(tasks=[
                PlannedTask(specialist=name, objective=f"Review {name}",
                            depends_on=["fundamental"] if name == "risk" else [])
                for name in ("fundamental","news","valuation","risk")])
    flow, _ = _workflow(structured_hook=omit)
    state = flow.session().start(ResearchRequest(query=QUERY, ticker=brief.ticker))
    assert state["execution_status"] == "completed"
    initial = {a.task_id:a for a in state["assignments"] if a.attempt == 1}
    assert set(initial) == {name+":1" for name in ALL}
    assert initial["risk:1"].depends_on == ["fundamental:1"]
    dispatched = [e.task_id for e in state["events"] if e.code == "conduct_research"]
    assert all(dispatched.count(task) == 1 for task in initial)
    assert {o.specialist for o in state["research"].findings} == ALL
    assert {section.specialist for section in state["report"].sections} == ALL
    assert any(e.code=="think_tool" and e.stage=="supervisor" for e in state["events"])
    assert any(e.code=="verify_findings" and e.stage=="supervisor" for e in state["events"])
