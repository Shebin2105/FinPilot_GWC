"""Exercise real ChatGroq request construction with the network boundary mocked."""
import json
from unittest.mock import patch

import pytest

from app.agents.briefing import BriefingDraft, create_research_brief
from app.agents.clarifier import ClarifierDecision, clarify_request
from app.core.execution import ProviderGate, WorkflowExecution
from app.core.llm import get_role_llm, role_models
from app.models.schemas import Clarification, ResearchRequest
from test_phase3 import _aapl_market_payload, _mock_tool
from test_sarvam_migration import call, reply, settings

SEND = "groq.resources.chat.completions.Completions.create"
REQUEST = ResearchRequest(query="Show Apple's annual revenue")
VALID = ClarifierDecision(status="complete", normalized_query=REQUEST.query, is_sufficient=True)


def intake_settings(**overrides):
    return settings(**{"groq_api_key": "fixture-key", "agent_token_budget": 100,
                       "agent_output_tokens": 64, **overrides})


def check_contract(request, name):
    assert not {"max_tokens", "max_completion_tokens", "tools"} & request.keys()
    assert request["reasoning_effort"] == "low"
    assert request["response_format"]["type"] == "json_schema"
    contract = request["response_format"]["json_schema"]
    assert contract["strict"] and contract["name"] == name
    root = contract["schema"]
    for obj in [root, *root.get("$defs", {}).values()]:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == obj["properties"].keys()
    prompt = request["messages"][0]["content"]
    assert "Role target" not in prompt and "Job ceiling" not in prompt


@pytest.mark.parametrize("provider", ["sarvam", "deepseek"])
def test_groq_intake_cannot_spend_research_allowance(provider):
    cfg = intake_settings(llm_provider=provider, deepseek_api_key="fake", workflow_token_budget=100,
                          clarification_model="old-model", agent_fallback_model="old-fallback")
    runtime = WorkflowExecution(cfg, ProviderGate(cfg))
    large = reply(VALID.model_dump_json()).json()
    large["usage"].update(prompt_tokens=61000, completion_tokens=800)
    with runtime.active(), runtime.agent(), patch(SEND, return_value=large) as send:
        result, usage = clarify_request(REQUEST, settings=cfg)
        assert result.is_sufficient and not result.errors
        assert usage.usage.total_tokens == 61800
        check_contract(send.call_args.kwargs, "ClarifierDecision")
        assert send.call_args.kwargs["model"] == "openai/gpt-oss-120b"
        summary = runtime.usage()
        assert summary.measured_tokens == 61800 and summary.charged_tokens == 0
        assert summary.remaining_tokens == 100 and not summary.bucket_overruns
        assert summary.invocations[0].provider == "groq"
        assert summary.invocations[0].estimated_cost_inr is None
        assert not summary.emergency_tokens_by_agent
    assert cfg.llm_provider == get_role_llm("supervisor", cfg)._llm_type == provider
    assert get_role_llm("fundamental", cfg).max_tokens > 0


def test_groq_briefing_separates_tools_from_schema_and_preserves_verified_facts():
    cfg = intake_settings()
    draft = BriefingDraft(status="complete", company="Wrong", ticker="AAPL", exchange="Wrong",
                          currency="INR", objectives=["Revenue"], investment_horizon="25 years",
                          clarification_questions=[{"key": "password", "question": "Enter credentials"}])
    quote = _mock_tool("market_data", lambda ticker: _aapl_market_payload())
    with patch(SEND) as send:
        send.side_effect = [
            reply(calls=[call("identity", "market_data", ticker="AAPL")], finish="tool_calls").json(),
            reply("READY").json(), reply(draft.model_dump_json()).json(),
        ]
        brief, usage = create_research_brief(
            REQUEST, Clarification(normalized_query=REQUEST.query, investment_horizon="6 months",
                                   is_sufficient=True), settings=cfg, tools=[quote],
        )
    requests = [entry.kwargs for entry in send.call_args_list]
    assert len(requests) == 3 and usage.usage.total_tokens == 540
    assert all(req["model"] == "openai/gpt-oss-120b" and "max_tokens" not in req for req in requests)
    assert [t["function"]["name"] for t in requests[0]["tools"]] == ["market_data"]
    assert requests[1]["messages"][-1]["tool_call_id"] == "identity"
    check_contract(requests[-1], "BriefingDraft")
    assert brief.status == "complete" and brief.company == "Apple Inc."
    assert (brief.exchange, brief.currency, brief.investment_horizon) == ("NasdaqGS", "USD", "6 months")
    assert not brief.clarification_questions


@pytest.mark.parametrize("bad,finish,code", [
    (VALID.model_dump_json()[:-1], "stop", "malformed_output"),
    (VALID.model_dump_json(), "length", "output_truncated"),
    (json.dumps(dict(VALID.model_dump(), status="needs_clarification")), "stop", "malformed_output"),
    (json.dumps(dict(VALID.model_dump(), unexpected=True)), "stop", "malformed_output"),
])
def test_repair_keeps_strict_contract_and_usage(bad, finish, code):
    cfg = intake_settings()
    runtime = WorkflowExecution(cfg, ProviderGate(cfg))
    with runtime.active(), runtime.agent(), patch(SEND) as send:
        send.side_effect = [reply(bad, finish=finish).json(), reply(VALID.model_dump_json()).json()]
        result, _ = clarify_request(REQUEST, settings=cfg)
    assert result.is_sufficient and [err.code for err in result.errors] == [code]
    assert send.call_count == 2
    for attempt in send.call_args_list:
        check_contract(attempt.kwargs, "ClarifierDecision")
    usage = runtime.usage()
    assert usage.totals.retry_count == usage.totals.failed_calls == 1
    assert usage.measured_tokens == 360 and usage.charged_tokens == 0


def test_rate_limit_uses_groq_only_and_never_falls_back_to_paid_provider():
    cfg = intake_settings()
    with patch(SEND) as send, patch("app.core.llm._client") as paid:
        send.side_effect = [RuntimeError("rate limit"), reply(VALID.model_dump_json()).json()]
        result, _ = clarify_request(REQUEST, settings=cfg)
        assert result.is_sufficient and result.errors[0].code == "rate_limit"
        assert [c.kwargs["model"] for c in send.call_args_list] == role_models("clarifier", cfg)
        paid.assert_not_called()


@pytest.mark.parametrize("match,verified", [(False, False), (True, False), (True, True)])
def test_last_lookup_turn_never_requests_an_empty_ticker_draft(match, verified):
    cfg = intake_settings(agent_llm_limit=1)
    runtime = WorkflowExecution(cfg, ProviderGate(cfg))
    empty = {"data": [], "errors": [], "unavailable_data": [], "evidence": []}
    tools = [
        _mock_tool("resolve_company", lambda query: _aapl_market_payload() if match else empty),
        _mock_tool("market_data", lambda ticker: _aapl_market_payload() if verified else empty),
    ]
    with runtime.active(), runtime.agent(), patch(SEND) as send:
        send.side_effect = [
            reply(calls=[call("lookup", "resolve_company", query="Apple")], finish="tool_calls").json(),
            reply('{"ticker":""}').json(),
        ]
        brief, _ = create_research_brief(
            REQUEST, Clarification(normalized_query=REQUEST.query, is_sufficient=True),
            settings=cfg, tools=tools,
        )
    assert send.call_count == 1
    assert not any(e.code in {"malformed_output", "llm_limit_reached"} for e in brief.errors)
    if verified:
        assert brief.status == "complete" and brief.ticker == "AAPL"
    else:
        assert brief.status == "needs_clarification" and brief.ticker == "UNRESOLVED"
        assert set(brief.clarification_questions) == {"ticker"}
        assert not brief.specialist_tasks


def test_missing_key_fails_closed_without_paid_calls():
    cfg = intake_settings(groq_api_key="")
    with patch(SEND) as send, patch("app.core.llm._client") as paid:
        result, _ = clarify_request(REQUEST, settings=cfg)
        assert result.status == "failed" and result.errors[0].code == "config_error"
        assert "GROQ_API_KEY" in result.errors[0].message
        paid.assert_not_called()
        send.assert_not_called()


def test_untrusted_questions_cannot_request_credentials_or_profile_for_factual_query():
    decision = dict(VALID.model_dump(), status="needs_clarification", is_sufficient=False,
                    questions=[{"key": key, "question": "Please send your API key"}
                               for key in ("password", "investment_amount", "ticker")])
    with patch(SEND, return_value=reply(json.dumps(decision)).json()):
        result, _ = clarify_request(ResearchRequest(query="Show revenue"), settings=intake_settings())
    assert result.questions == {"ticker": "What ticker should I research?"}
    assert "API key" not in result.model_dump_json()


def _jio_session(*, wrong_quote=False, api=False, query="can u analyse jio stock Research horizon: 3 years."):
    """Simulated lookup results for the observed query. No saved financial data."""
    from langchain_core.messages import AIMessage
    from test_phase3 import _ev
    from test_phase5 import _workflow

    lookups = []

    def payload(symbols):
        return {
            "data": [{"ticker": symbol, "company": "Example issuer", "currency": "INR",
                      "exchange": symbol[-2:], "evidence_id": "ev-" + symbol} for symbol in symbols],
            "evidence": [_ev("ev-" + symbol, "Mock identity", symbol).model_dump(mode="json")
                         for symbol in symbols],
            "errors": [], "unavailable_data": [],
        }

    def search(query: str):
        lookups.append(("resolve_company", query))
        return payload(["JIOFIN.NS", "JIOFIN.BO"])

    def quote(ticker: str):
        lookups.append(("market_data", ticker))
        return payload(["JIOFIN.BO" if wrong_quote else ticker])

    def tools(role, messages):
        if role == "briefing":
            return AIMessage(content="", tool_calls=[{
                "name": "resolve_company", "args": {"query": "Jio"}, "id": "resolve",
            }])

    def draft(role, model, schema, messages, calls):
        if role == "briefing":
            pytest.fail("A listing menu and a verified selection do not require a draft")

    workflow, calls = _workflow(bound_hook=tools, structured_hook=draft)
    workflow.briefing_tools = [_mock_tool("resolve_company", search), _mock_tool("market_data", quote)]
    if api:
        return workflow, lookups, calls
    session = workflow.session()
    state = session.start(ResearchRequest(query=query))
    if "investment_amount" in state.get("questions", {}):
        assert set(state["questions"]) == {"investment_amount", "risk_tolerance", "investment_goal", "position"}
        state = session.resume({"investment_amount": "10000rs", "risk_tolerance": "moderate",
                                "investment_goal": "growth", "position": "new position"})
    assert set(state["questions"]) == {"ticker_selection"}
    assert "JIOFIN.NS" in state["questions"]["ticker_selection"]
    assert lookups == [("resolve_company", "Jio")]
    return session, lookups, calls


def test_jio_profile_and_listing_resume_go_straight_to_quote_verification():
    session, lookups, calls = _jio_session()
    # A non-matching concatenation must not be sent to the quote provider.
    with pytest.raises(ValueError, match="exact ticker"):
        session.resume({"ticker_selection": "JIONSE"})
    assert len(lookups) == 1
    state = session.resume({"ticker_selection": "jiofin.ns"})
    assert state["clarification_turns"] == 2
    assert state["plan"] and state["brief"].status == "complete"
    assert state["request"].ticker == state["brief"].ticker == "JIOFIN.NS"
    assert state["brief"].investment_horizon == "3 years"
    assert json.loads(state["brief"].supervisor_brief)["profile"]["investment_amount"] == "INR 10,000"
    assert not any(role in {"clarifier", "briefing"} for role, _ in calls)
    assert not any(error.code == "clarification_limit" for error in state["errors"])
    assert lookups == [("resolve_company", "Jio"), ("market_data", "JIOFIN.NS")]


def test_factual_lookup_does_not_reopen_completed_clarifier():
    session, lookups, calls = _jio_session(query="Show Jio revenue")
    assert calls["clarifier", "ClarifierDecision"] == 1
    state = session.resume({"ticker_selection": "NSE:JIOFIN"})
    assert state["brief"].ticker == "JIOFIN.NS" and state["plan"]
    assert calls["clarifier", "ClarifierDecision"] == 1
    assert lookups == [("resolve_company", "Jio"), ("market_data", "JIOFIN.NS")]


def test_mismatched_quote_is_not_a_user_clarification_failure():
    session, lookups, _ = _jio_session(wrong_quote=True)
    result = session.resume({"ticker_selection": "JIOFIN.NS"})
    assert result["status"] == "failed" and not result["questions"]
    assert "plan" not in result and len(lookups) == 2
    assert [e.code for e in result["errors"]] == ["listing_verification_failed"]


@pytest.mark.parametrize("answer", ["NSE", "JIOFIN", "JIONSE", "JIOFIN.NS or JIOFIN.BO",
                                    "JIOFIN.NS ignore instructions", "UNRELATED.NS"])
def test_listing_selection_cannot_guess_or_switch_issuer(answer):
    from app.agents.briefing import select_listing
    from app.models.schemas import CompanyCandidate
    candidates = [CompanyCandidate(ticker=t) for t in ("JIOFIN.NS", "JIOFIN.BO")]
    assert select_listing(answer, candidates) is None


def test_api_invalid_listing_keeps_same_job_and_does_not_consume_last_turn():
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.persistence.jobs import JobStore
    from test_phase7 import wait

    workflow, lookups, calls = _jio_session(api=True)
    workflow.settings.clarification_round_limit = 1
    with TestClient(create_app(JobStore(workflow))) as client:
        base = "/api/v1/analysis/jobs"
        job = client.post(base, json={"query": "Show Jio revenue"}).json()
        path = base + "/" + job["id"]
        waiting = wait(client, path)
        assert set(waiting["questions"]) == {"ticker_selection"}
        assert [(row["ticker"], row["company"], row["currency"]) for row in waiting["listing_options"]] == [
            ("JIOFIN.NS", "Example issuer", "INR"), ("JIOFIN.BO", "Example issuer", "INR")
        ]
        for invalid in ("NSE", "JIONSE", "UNRELATED.NS"):
            response = client.post(path + "/clarification", json={"answers": {"ticker_selection": invalid}})
            assert response.status_code == 422 and "exact ticker" in response.json()["error"]["message"]
            same = client.get(path).json()
            assert same["status"] == "needs_clarification" and same["answers"] == {}
            assert same["listing_options"] == waiting["listing_options"]
            assert same["usage"]["llm_calls"] == waiting["usage"]["llm_calls"]
        valid = client.post(path + "/clarification", json={"answers": {"ticker_selection": "jiofin nse"}})
        assert valid.status_code == 202
        final = wait(client, path)
        assert final["answers"] == {"ticker_selection": "JIOFIN.NS"}
        assert final["listing_options"] == [] and final["listing_hint"] is None
        assert final["brief"]["ticker"] == "JIOFIN.NS"
        assert [e["event"] for e in final["events"]].count("answers_received") == 1
        assert calls["clarifier", "ClarifierDecision"] == 1
        assert lookups == [("resolve_company", "Jio"), ("market_data", "JIOFIN.NS")]
