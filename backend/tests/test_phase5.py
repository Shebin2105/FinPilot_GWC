"""Integration coverage for real Phase 5 routing with mocked external calls."""

from collections import Counter
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from app.agents.clarifier import ClarifierQuestion
from app.agents.specialist_base import DraftClaim
from app.models.evidence import DailyBar, Evidence, FinancialObservation, FinancialPeriod
from app.models.orchestration import PlannedTask, ResearchPlan, ReviewDecision
from app.models.schemas import ResearchRequest
from app.workflow.graph import ResearchWorkflow
from test_phase4 import AS_OF, _cfg, _ev, _FakeLLM, _mock_tools


_CLAIMS = {
    "fundamental": "ev-fin-annual",
    "technical": "ev-ind",
    "news": "ev-news",
    "valuation": "ev-mkt",
    "risk": "ev-hist",
}


def _workflow(*, structured_hook=None, bound_hook=None, tools=None, config=None):
    calls = Counter()

    def factory(role, model):
        def structured(schema, messages):
            calls[role, schema.__name__] += 1
            if structured_hook is not None:
                custom = structured_hook(role, model, schema, messages, calls)
                if custom is not None:
                    return custom
            if role == "clarifier":
                return schema(status="complete", normalized_query="Research AAPL", is_sufficient=True)
            if role == "briefing":
                return schema(
                    status="complete", ticker="AAPL", company="Apple", objectives=["Research AAPL"],
                )
            if schema is ReviewDecision:
                return schema()
            return schema(claims=[DraftClaim(statement=f"{role} finding", evidence_ids=[_CLAIMS[role]])])

        def bound(_, messages):
            if bound_hook is not None:
                custom = bound_hook(role, messages)
                if custom is not None:
                    return custom
            usage = {"input_tokens": 40, "output_tokens": 15, "total_tokens": 55}
            if role == "briefing" and len(messages) == 2:
                return AIMessage(
                    content="", usage_metadata=usage,
                    tool_calls=[{"name": "market_data", "args": {"ticker": "AAPL"}, "id": "identity"}],
                )
            return AIMessage(content="READY", usage_metadata=usage)

        return _FakeLLM(structured=structured, bound=bound)

    tools = _mock_tools() if tools is None else tools
    settings = _cfg(workflow_llm_interval_seconds=0, **(config or {}))
    return ResearchWorkflow(
        settings, llm_factory=factory, briefing_tools=tools, specialist_tools=tools,
    ), calls


def _request(query="Analyze AAPL financial statements, technicals, news, valuation and risks", *, ticker="AAPL"):
    return ResearchRequest(query=query, ticker=ticker)


def _replace_tool(tools, name, function):
    replacement = StructuredTool.from_function(func=function, name=name, description=f"Mock {name}")
    return [replacement if tool.name == name else tool for tool in tools]


def _session_days():
    """Synthetic weekday-only trading calendar, ending before the research date."""
    days = []
    day = AS_OF
    while len(days) < 40:
        day -= timedelta(days=1)
        if day.weekday() < 5:
            days.append(day)
    return list(reversed(days))


def _with_quote(payload):
    day = _session_days()[-1]
    stamp = datetime.combine(day, time(21), tzinfo=timezone.utc)
    payload["data"][0].update(price=212, market_cap=325_000_000, trailing_pe=16,
                              as_of=stamp.isoformat(), timing="historical")
    record = Evidence.model_validate(payload["evidence"][0])
    record.observations = [
        FinancialObservation(metric=metric, value=value, unit=unit, as_of=stamp,
                             period=FinancialPeriod(end=day, label="quote date"),
                             price_basis="session_close" if metric == "Quote price" else None)
        for metric, value, unit in (
            ("Quote price", 212, "USD"), ("Market capitalization", 325_000_000, "USD"), ("Trailing P/E", 16, "x"),
        )
    ]
    payload["evidence"] = [record.model_dump(mode="json")]
    return payload


def _with_sessions(payload):
    days = _session_days()
    bars = []
    for i, day in enumerate(days):
        close = 190 + i if i < 31 else 251 - i
        bars.append(dict(date=day.isoformat(), open=close, high=close+2, low=close-1, close=close,
                         volume=1000 if i < 20 else 1120))
    record = Evidence.model_validate(payload["evidence"][0])
    record.period = FinancialPeriod(start=days[0], end=days[-1])
    record.price_bars = [DailyBar.model_validate(bar) for bar in bars]
    record.observations = [
        FinancialObservation(metric="Unadjusted closing price", value=bar.close, unit="USD",
                             period=FinancialPeriod(end=bar.date, label="daily"), price_basis="session_close")
        for bar in (record.price_bars[0], record.price_bars[-1])
    ]
    payload["data"][0]["bars"] = bars
    payload["evidence"] = [record.model_dump(mode="json")]
    return payload


def test_all_specialists_overlap_and_merge_without_repeating_identity_fetch():
    counts = {}
    tools = _mock_tools(counts)
    originals = {tool.name: tool for tool in tools}
    rendezvous = Barrier(2, timeout=4)

    def financial_data(ticker: str, frequency: str = "annual"):
        rendezvous.wait()
        payload = originals["financial_data"].invoke({"ticker": ticker, "frequency": frequency})
        row = payload["data"][0]
        record = Evidence.model_validate(payload["evidence"][0])
        record.period = FinancialPeriod(end=row["end"], label=frequency)
        record.source.published_on = AS_OF - timedelta(days=5)
        record.observations = [
            FinancialObservation(metric=metric, value=row["statements"]["income"][key], unit="USD", period=record.period)
            for metric, key in (("Revenue", "Total Revenue"), ("Net income", "Net Income"))
        ]
        payload["evidence"] = [record.model_dump(mode="json")]
        return payload

    def historical_prices(ticker: str, start: str, end: str):
        rendezvous.wait()
        return _with_sessions(originals["historical_prices"].invoke({"ticker": ticker, "start": start, "end": end}))

    def market_data(ticker: str):
        return _with_quote(originals["market_data"].invoke({"ticker": ticker}))

    tools = _replace_tool(tools, "market_data", market_data)
    tools = _replace_tool(tools, "financial_data", financial_data)
    tools = _replace_tool(tools, "historical_prices", historical_prices)
    workflow, calls = _workflow(tools=tools, config={"workflow_concurrency": 5})
    state = workflow.session().start(_request(), research_id="all-specialists")
    assert state["status"] == "complete"
    assert state["research"].research_id == "all-specialists"
    assert {out.specialist for out in state["research"].findings} == _CLAIMS.keys()
    assert {out.task_id for out in state["specialist_outputs"]} == {f"{role}:1" for role in _CLAIMS}
    assert {item.evidence_id for item in state["research"].evidence} == set(_CLAIMS.values())
    assert len({item.evidence_id for item in state["evidence"]}) == len(state["evidence"])
    assert counts["market_data"] == 1
    assert calls["supervisor", "ResearchPlan"] == 0
    assert calls["supervisor", "ReviewDecision"] == 1
    assert state["workflow_usage"].tool_calls == sum(counts.values())


def test_narrow_request_avoids_unrelated_tools_and_supervisor_model_calls():
    counts = {}
    workflow, calls = _workflow(tools=_mock_tools(counts))
    state = workflow.session().start(_request("Show AAPL news only"))
    assert state["status"] == "complete"
    assert [output.specialist for output in state["research"].findings] == ["news"]
    assert counts == {"market_data": 1, "news_search": 1}
    assert not any(role == "supervisor" for role, _ in calls)
    assert state["decisions"][-1].action == "finish"


def test_specialist_observes_new_tool_evidence_and_cannot_repeat_the_call():
    counts = {}
    contexts = []

    def bound(role, messages):
        if role != "fundamental":
            return None
        contexts.append(messages[-1].content)
        return AIMessage(content="", usage_metadata={"input_tokens": 680, "output_tokens": 45, "total_tokens": 725},
                         tool_calls=[{
            "name": "financial_data", "args": {"ticker": "AAPL", "frequency": "quarterly"},
            "id": f"quarterly-{len(contexts)}",
        }])

    def draft(role, model, schema, messages, calls):
        if role == "fundamental":
            return schema(claims=[DraftClaim(
                statement="Quarterly statements available", evidence_ids=["ev-fin-quarterly"],
            )])
        return None

    workflow, _ = _workflow(
        bound_hook=bound, structured_hook=draft, tools=_mock_tools(counts),
        config={"workflow_followup_limit": 0},
    )
    result = workflow.session().start(_request("Show AAPL fundamentals only"))
    finding, = result["research"].findings
    assert len(contexts) == 2
    assert "ev-fin-quarterly" in contexts[1]
    assert counts["financial_data:quarterly"] == 1
    assert any(error.code == "repeated_tool_call" for error in finding.errors)
    assert finding.claims[0].evidence_ids == ["ev-fin-quarterly"]


def test_completed_research_can_use_the_last_slot_without_a_false_gap():
    workflow, calls = _workflow(config={"workflow_llm_limit": 2, "workflow_tool_limit": 2})
    state = workflow.session().start(_request("Show AAPL news only"))
    assert state["status"] == "complete"
    assert state["workflow_usage"].remaining_llm_calls == 0
    assert state["workflow_usage"].remaining_tool_calls == 0
    assert calls["briefing", "BriefingDraft"] == 0
    research = state["research"]
    assert type(research).model_validate_json(research.model_dump_json()) == research


def test_clarification_pauses_resumes_and_keeps_usage_and_event_history():
    def clarification(role, model, schema, messages, calls):
        if role == "clarifier" and calls[role, schema.__name__] == 1:
            return schema(
                status="needs_clarification", normalized_query="Show news only", is_sufficient=False,
                missing_essential=["ticker"],
                questions=[ClarifierQuestion(key="ticker", question="What ticker should I research?")],
            )
        return None

    workflow, calls = _workflow(structured_hook=clarification)
    session = workflow.session()
    paused = session.start(_request("Show news only", ticker=None), research_id="resume-test")
    assert paused["status"] == "needs_clarification"
    assert paused["questions"] == {"ticker": "What ticker should I research?"}
    assert not paused.get("specialist_outputs")
    with pytest.raises(ValueError, match="question keys"):
        session.resume({"unrelated": "AAPL"})
    final = session.resume({"ticker": "AAPL"})
    assert final["status"] == "complete"
    assert final["research_id"] == "resume-test"
    assert final["request"].ticker == "AAPL"
    assert final["clarification_turns"] == 1
    assert final["workflow_usage"].llm_calls > paused["workflow_usage"].llm_calls
    assert calls["clarifier", "ClarifierDecision"] == 2
    events = {event.event for event in final["events"]}
    assert {"waiting_for_answers", "answers_received", "specialist_started", "tool_call"} <= events
    with pytest.raises(ValueError, match="waiting"):
        session.resume({"ticker": "AAPL"})


def test_planner_dependencies_delay_and_supply_relevant_peer_evidence():
    def check_dependency(role, model, schema, messages, calls):
        if schema is ResearchPlan:
            return ResearchPlan(tasks=[
                PlannedTask(specialist="news", objective="Locate recent announcement"),
                PlannedTask(specialist="risk", objective="Assess regulatory exposure", depends_on=["news"]),
            ])
        if role == "risk":
            prompt = str(messages[-1].content)
            assert "news finding" in prompt
            assert "ev-news" in prompt
        return None

    workflow, calls = _workflow(structured_hook=check_dependency)
    state = workflow.session().start(_request("Assess the impact of recent news on risks"))
    assert state["status"] == "complete"
    assert calls["supervisor", "ResearchPlan"] == 1
    assert [task.task_id for task in state["assignments"]] == ["news:1", "risk:1"]
    assert state["assignments"][1].depends_on == ["news:1"]
    assert state["assignments"][1].peers[0].claim.evidence_ids == ["ev-news"]
    with pytest.raises(ValidationError, match="acyclic"):
        ResearchPlan(tasks=[
            PlannedTask(specialist="news", objective="News", depends_on=["risk"]),
            PlannedTask(specialist="risk", objective="Risk", depends_on=["news"]),
        ])


def test_conflict_triggers_one_targeted_attempt_and_keeps_original_findings():
    tools = _mock_tools()
    originals = {tool.name: tool for tool in tools}
    period_end = AS_OF - timedelta(days=40)

    def comparable(payload, eid, value):
        record = _ev(eid, "Comparable four-quarter revenue").model_copy(update={
            "period": FinancialPeriod(end=period_end), "value": Decimal(value), "unit": "USD",
        })
        payload["evidence"] = [record.model_dump(mode="json")]
        return payload

    def financial_data(ticker: str, frequency: str = "annual"):
        result = originals["financial_data"].invoke({"ticker": ticker, "frequency": frequency})
        return comparable(result, "ev-fin-annual", 100)

    def historical_prices(ticker: str, start: str, end: str):
        result = originals["historical_prices"].invoke({"ticker": ticker, "start": start, "end": end})
        return comparable(result, "ev-hist", 110)

    def resolve(role, model, schema, messages, calls):
        if role == "fundamental" and calls[role, schema.__name__] == 2:
            assert "Comparable four-quarter revenue" in str(messages[-1].content)
            assert "risk finding" in str(messages[-1].content)
            return schema(claims=[DraftClaim(statement="Quote confirmed", evidence_ids=["ev-mkt"])])
        return None

    tools = _replace_tool(_replace_tool(tools, "financial_data", financial_data), "historical_prices", historical_prices)
    workflow, calls = _workflow(structured_hook=resolve, tools=tools)
    state = workflow.session().start(_request("Research AAPL revenue and risks"))
    assert state["review_round"] == 2
    assert calls["fundamental", "SpecialistDraft"] == 2
    assert calls["risk", "SpecialistDraft"] == 1
    assert len(state["review_history"][0].conflicts) == 1
    assert set(state["review_history"][0].conflicts[0].evidence_ids) == {"ev-fin-annual", "ev-hist"}
    targeted = [assignment for assignment in state["assignments"] if assignment.attempt == 2]
    assert [task.task_id for task in targeted] == ["fundamental:2"]
    assert {peer.task_id for peer in targeted[0].peers} == {"fundamental:1", "risk:1"}
    assert {output.task_id for output in state["specialist_outputs"]} == {"fundamental:1", "fundamental:2", "risk:1"}
    # An unrelated quote does not reconcile conflicting revenue observations.
    assert state["status"] == "partial"
    assert any(set(issue.evidence_ids) == {"ev-fin-annual", "ev-hist"} for issue in state["research"].conflicts)


def test_failed_specialist_does_not_erase_other_useful_findings():
    def failed_news(role, model, schema, messages, calls):
        if role == "news":
            error = RuntimeError("authentication rejected")
            error.response = SimpleNamespace(status_code=401)
            return error
        return None

    tools = _mock_tools()
    original = next(tool for tool in tools if tool.name == "financial_data")

    def financial_data(ticker: str, frequency: str = "annual"):
        payload = original.invoke({"ticker": ticker, "frequency": frequency})
        row = payload["data"][0]
        payload["evidence"][0].update(
            observations=[dict(metric="Revenue", value=row["statements"]["income"]["Total Revenue"],
                               unit="USD", period=dict(end=row["end"], label=frequency))]
        )
        return payload

    workflow, calls = _workflow(structured_hook=failed_news,
                                tools=_replace_tool(tools, "financial_data", financial_data))
    state = workflow.session().start(_request("Research AAPL revenue and news"))
    assert state["status"] == "partial"
    assert {out.specialist: out.status for out in state["research"].findings} == {
        "fundamental": "complete", "news": "failed",
    }
    assert calls["news", "SpecialistDraft"] == 1
    assert any(error.code == "auth_error" for error in state["errors"])
    assert any(gap.specialist == "news" and not gap.actionable for gap in state["research"].gaps)


def test_provider_schema_errors_are_retried_and_rate_limit_uses_fallback():
    def provider_errors(role, model, schema, messages, calls):
        if role == "clarifier" and calls[role, schema.__name__] == 1:
            return {"status": "unrecognized"}
        if role == "news" and model != "fallback-model":
            error = RuntimeError("rate limited")
            error.response = SimpleNamespace(status_code=429, headers={"retry-after": "1"})
            return error
        return None

    workflow, calls = _workflow(structured_hook=provider_errors)
    state = workflow.session().start(_request("Show AAPL news only"))
    assert calls["clarifier", "ClarifierDecision"] == 2
    assert calls["news", "SpecialistDraft"] == 2
    assert {error.code for error in state["errors"]} >= {"malformed_output", "rate_limit"}
    assert state["research"].findings[0].claims


def test_rate_limited_news_preserves_dated_headline_without_restarting_specialist():
    def limit_news(role, model, schema, messages, calls):
        if role == "news":
            error = RuntimeError("rate limited")
            error.response = SimpleNamespace(status_code=429, headers={"retry-after": "60"})
            return error
        return None

    workflow, calls = _workflow(structured_hook=limit_news, config={"agent_fallback_model": ""})
    state = workflow.session().start(_request("Show AAPL news only"))
    assert state["status"] == "partial"
    assert calls["news", "SpecialistDraft"] == 1
    assert state["research"].findings[0].status == "partial"
    assert any(claim.kind == "source_observation" and "Apple launches product" in claim.statement
               for claim in state["report"].claims)
    assert not any("structured_summary" in gap.detail for gap in state["research"].gaps)


def test_timeout_keeps_graph_bounded_and_unknown_evidence_is_omitted():
    release = Event()

    def timeout_and_unknown(role, model, schema, messages, calls):
        if role == "fundamental":
            release.wait(timeout=4)
            return TimeoutError("fundamental model did not complete")
        if role == "news":
            return schema(claims=[
                DraftClaim(statement="Invented", evidence_ids=["imagined-id"]),
                DraftClaim(statement="Sourced", evidence_ids=["ev-news"]),
            ])
        return None

    workflow, _ = _workflow(
        structured_hook=timeout_and_unknown,
        config={"llm_timeout_seconds": 0.35, "workflow_followup_limit": 0, "workflow_llm_concurrency": 3},
    )
    try:
        state = workflow.session().start(_request("Research AAPL revenue and news"))
        assert state["status"] == "partial"
        assert any(error.code == "timeout" for error in state["errors"])
        assert [claim.statement for out in state["research"].findings for claim in out.claims] == ["Sourced"]
        assert not any(item.evidence_id == "imagined-id" for item in state["research"].evidence)
    finally:
        release.set()


def test_shared_budgets_stop_parallel_work_and_expose_usage():
    workflow, _ = _workflow(config={"workflow_tool_limit": 2, "workflow_llm_limit": 7})
    state = workflow.session().start(_request())
    usage = state["workflow_usage"]
    assert usage.tool_calls <= 2
    assert usage.llm_calls <= 7
    assert usage.remaining_llm_calls == 7 - usage.llm_calls
    assert usage.remaining_tool_calls == 2 - usage.tool_calls
    assert state["status"] in {"partial", "failed"}
    assert any(error.code in {"llm_limit_reached", "tool_limit_reached"} for error in state["errors"])


def test_tiny_research_budget_allows_intake_and_denies_research_models():
    workflow, calls = _workflow(config={"workflow_token_budget": 100})
    state = workflow.session().start(_request())
    assert state["status"] == "partial"
    assert state["brief"].ticker == "AAPL"
    assert state["workflow_usage"].charged_tokens == 0
    assert {role for role, _ in calls} <= {"clarifier", "briefing"}
    assert "budget_exhausted" in {error.code for error in state["errors"]}
