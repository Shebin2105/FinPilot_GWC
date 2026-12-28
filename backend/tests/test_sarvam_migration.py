"""Transport-level integration tests. No inference or market network requests."""
from datetime import date
import json
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
import pytest

from app.agents.fundamental import FUNDAMENTAL_SPEC
from app.agents.guardrails import AgentBudget, invoke_structured_with_fallback, redact_secrets
from langchain_core.messages import HumanMessage
from app.agents.news import NEWS_SPEC
from app.agents.risk import RISK_SPEC
from app.agents.specialist_base import SpecialistDraft, run_specialist
from app.agents.supervisor import _request_scope
from app.agents.technical import TECHNICAL_SPEC
from app.agents.valuation import VALUATION_SPEC
from app.core.config import Settings
from app.core.execution import ExecutionLimit, ProviderGate, WorkflowExecution
from app.core.llm import get_role_llm, role_models
from app.core.telemetry import estimate, usage_fields
from app.main import create_app
from app.persistence.jobs import JobStore
from app.workflow.graph import ResearchWorkflow
from test_phase4 import _brief, _mock_tools
from test_phase7 import wait


def settings(**options):
    return Settings(_env_file=None, sarvam_api_key="private-test-key", workflow_llm_interval_seconds=0,
                    sarvam_price_until=date.max, **options)


def reply(content="", calls=None, finish="stop"):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": content,
                                 "reasoning_content": "private-transient", "tool_calls": calls or []},
                     "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 80,
                  "prompt_tokens_details": {"cached_tokens": 40},
                  "completion_tokens_details": {"reasoning_tokens": 60}},
    })


def call(identifier, name, **arguments):
    return {"id": identifier, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


VALID = '{"claims":[{"statement":"Observed","evidence_ids":["e1"]}]}'


def managed_draft(config):
    """Exercise the managed provider through a role still using it."""
    return invoke_structured_with_fallback(
        "technical", SpecialistDraft, [HumanMessage(content="Summarize price history")],
        config.for_stage("technical"), AgentBudget("technical", 16000, 2, 20), json_repair=True,
    )


def test_defaults_override_legacy_and_per_stage_policy():
    c = settings(llm_model="legacy", agent_fallback_model="legacy",
                 sarvam_stages={"technical": {"effort": "none", "max_tokens": 634}})
    for role in ["fundamental", "technical", "news", "risk", "valuation",
                 "supervisor", "report_generator"]:
        assert role_models(role, c) == ["deepseekv4.1-flash-1214"]
        model = get_role_llm(role, c)
        assert model is get_role_llm(role, c)
        assert model._llm_type == "sarvam"
    assert get_role_llm("technical", c).max_tokens == 634
    assert get_role_llm("supervisor", c.for_stage("supervisor_review")).reasoning_effort == "high"
    assert get_role_llm("supervisor", c.for_stage("supervisor_review", conflict=True)).reasoning_effort == "high"
    assert get_role_llm("supervisor", c).reasoning_effort == "high"
    assert "private-test-key" not in redact_secrets("private-test-key", c)
    with pytest.raises(ValueError):
        get_role_llm("news", c, model="legacy")


def test_cost_counts_reasoning_once_and_expiry():
    c = settings()
    assert estimate(c, 87, 0, 2696) == pytest.approx(0.149498)
    fields = usage_fields(c, reply().json()["usage"])
    assert fields["visible_output_tokens"] == 20
    assert fields["estimated_cost_inr"] == pytest.approx((60*14 + 40*0.25 + 80*55)/1e6)
    assert estimate(c.model_copy(update={"sarvam_price_until": date.min}), 100, 40, 80) is None
    assert usage_fields(c, {})["estimated_cost_inr"] is None
    assert usage_fields(c, {"prompt_tokens": 20, "completion_tokens": 10})["visible_output_tokens"] is None


@pytest.mark.parametrize("first,code", [(reply(""), "malformed_output"), (reply("{"), "malformed_output"),
                                       (reply(VALID, finish="length"), "output_truncated")])
def test_schema_repair_bounded(first, code):
    c = settings()
    runtime = WorkflowExecution(c, ProviderGate(c))
    with patch("app.core.llm._client") as client, runtime.active(), runtime.agent():
        client.return_value.post.side_effect = [first, reply(VALID)]
        result, errors = managed_draft(c)
        sent = [args.kwargs["json"] for args in client.return_value.post.call_args_list]
    assert result is not None and errors[0].code == code
    assert [req["response_format"]["type"] for req in sent] == ["json_schema", "json_object"]
    assert [req["reasoning_effort"] for req in sent] == ["none", "none"]
    usage = runtime.usage()
    assert usage.totals.failed_calls == usage.totals.retry_count == 1
    assert usage.measured_tokens == 360
    assert usage.by_agent["technical"].reasoning_tokens == 120
    assert "private" not in usage.model_dump_json()


@pytest.mark.parametrize("status,expected", [(429, 2), (503, 2), (401, 1), (400, 1), (422, 1)])
def test_admission_is_per_attempt(status, expected):
    c = settings(llm_max_retries=1)
    runtime = WorkflowExecution(c, ProviderGate(c))
    with patch("app.core.llm._client") as client, runtime.active(), runtime.agent():
        client.return_value.post.side_effect = [httpx.Response(status, headers={"Retry-After": "0"}), reply(VALID)]
        result, errors = managed_draft(c)
    usage = runtime.usage()
    assert usage.totals.invocation_count == usage.llm_calls == expected
    assert usage.totals.retry_count == expected - 1
    assert (result is not None) == (expected == 2)


def test_tool_batch_replay_and_real_specialist_contract():
    c = settings()
    runtime = WorkflowExecution(c, ProviderGate(c))
    counts = {}
    with patch("app.core.llm._client") as client, runtime.active(), runtime.agent():
        client.return_value.post.side_effect = [
            reply(calls=[call("a", "financial_data", ticker="AAPL", frequency="quarterly"),
                         call("b", "market_data", ticker="MSFT")], finish="tool_calls"),
            reply("READY"),
            reply('{"claims":[{"statement":"Earnings were reported","evidence_ids":["ev-fin-quarterly"]}]}'),
        ]
        result, _ = run_specialist(FUNDAMENTAL_SPEC, _brief(), settings=c, tools=_mock_tools(counts))
        sent = [a.kwargs["json"] for a in client.return_value.post.call_args_list]
    replay = sent[1]["messages"][-3:]
    assert replay[0]["reasoning_content"] == "private-transient"
    assert sent[0]["max_tokens"] == 1200
    assert [request["reasoning_effort"] for request in sent] == ["none", "none", "low"]
    final = runtime.usage().invocations[-1]
    assert final.role_tokens_before == 9500 - 2 * 180
    assert sent[-1]["max_tokens"] == final.granted_output_tokens == final.role_tokens_before - final.estimated_input_tokens
    assert [m["tool_call_id"] for m in replay[1:]] == ["a", "b"]
    assert counts["financial_data:quarterly"] == 1 and counts["market_data"] == 1
    assert "private-transient" not in str(sent[-1]) + result.model_dump_json()
    assert result.claims and runtime.usage().totals.tool_calls == 2


@pytest.mark.parametrize("spec", [FUNDAMENTAL_SPEC, TECHNICAL_SPEC, NEWS_SPEC, RISK_SPEC, VALUATION_SPEC])
def test_all_specialists_expose_only_allowed_tools(spec):
    with patch("app.core.llm._client") as client:
        client.return_value.post.side_effect = [reply("READY"), reply('{"claims":[]}')]
        run_specialist(spec, _brief(), settings=settings(), tools=_mock_tools())
        sent = client.return_value.post.call_args_list[0].kwargs["json"]
    assert {t["function"]["name"] for t in sent["tools"]} == spec.allowed_tools.intersection(t.name for t in _mock_tools())


def test_cancellation_and_no_inference_after_cancel():
    c = settings()
    runtime = WorkflowExecution(c, ProviderGate(c))
    runtime.cancelled.set()
    with pytest.raises(ExecutionLimit, match="cancelled"):
        runtime.model(lambda: pytest.fail("cancelled"), agent="risk", model=c.sarvam_model, reserve=1, timeout=1)
    with TestClient(create_app(JobStore(ResearchWorkflow(c)))) as client:
        base = "/api/v1/analysis/jobs"
        path = base + "/" + client.post(base, json={"query": "Give me a stock report"}).json()["id"]
        assert wait(client, path)["status"] == "needs_clarification"
        assert client.post(path + "/cancel").json()["cancelled"]
        assert client.get(path).json()["status"] == "failed"
        assert client.post(path + "/clarification", json={"answers": {"company": "AAPL"}}).status_code == 409


def test_nvidia_scope_matches_all_five():
    assert set(_request_scope("Analyze NVIDIA's financial performance, technical trends, competitive position, "
                              "recent developments, valuation and material risks.")) == {
        "fundamental", "technical", "valuation", "news", "risk"}


def test_oversized_batch_is_rejected_without_unbounded_diagnostics():
    with patch("app.core.llm._client") as client:
        client.return_value.post.side_effect = [
            reply(calls=[call(str(i), "financial_data", ticker="AAPL", frequency="quarterly")
                         for i in range(22)], finish="tool_calls"),
            reply('{"claims":[]}'),
        ]
        counts = {}
        result, _ = run_specialist(FUNDAMENTAL_SPEC, _brief(), settings=settings(), tools=_mock_tools(counts))
    assert "financial_data:quarterly" not in counts
    assert [e.code for e in result.errors].count("tool_limit_reached") == 1
    assert client.return_value.post.call_count == 2


def test_material_conflicts_keep_news_reasoning_disabled_by_default():
    c = settings()
    assert get_role_llm("news", c.for_stage("news", conflict=True)).reasoning_effort == "none"
    assert get_role_llm("news", c.for_stage("news")).reasoning_effort == "none"
    off = settings(sarvam_escalate_conflicts=False)
    assert get_role_llm("news", off.for_stage("news", conflict=True)).reasoning_effort == "none"


def test_technical_cannot_spend_more_than_its_own_allocation():
    c = settings(workflow_token_budget=10000)
    runtime = WorkflowExecution(c, ProviderGate(c))
    with runtime.active(), pytest.raises(ExecutionLimit, match="Role allocation"):
        runtime.model(lambda: pytest.fail("overspend"), agent="technical", model=c.sarvam_model,
                      reserve=7400, timeout=1)
    assert runtime.usage().llm_calls == 0


def test_cancel_active_attempt_records_late_usage_without_another_request():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release, accounted = Event(), Event(), Event()
    c = settings()
    runtime = WorkflowExecution(c, ProviderGate(c))

    def delayed(*args, **kwargs):
        started.set()
        assert release.wait(4)
        return reply(VALID)

    def execute():
        from app.core.telemetry import capture_calls
        with capture_calls(lambda call: accounted.set()), runtime.active(), runtime.agent():
            return managed_draft(c)

    with patch("app.core.llm._client") as client, ThreadPoolExecutor(max_workers=1) as pool:
        client.return_value.post.side_effect = delayed
        task = pool.submit(execute)
        assert started.wait(3)
        runtime.cancelled.set()
        result, errors = task.result(timeout=2)
        assert errors[0].code == "cancelled"
        release.set()
        assert accounted.wait(2)
        assert client.return_value.post.call_count == 1
    assert runtime.usage().measured_tokens == 180


def test_live_meter_reserves_before_concurrent_sends(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from scripts.verify_sarvam import Meter

    c = settings(sarvam_live_budget_inr=0.1)
    entered, release = Event(), Event()
    meter = Meter(c, tmp_path, "mock")
    url = c.sarvam_base_url + "/chat/completions"
    payload = dict(max_tokens=1000, model=c.sarvam_model)

    def hold(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return reply(VALID)

    meter.post = hold
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(meter.send, url, json=payload)
        assert entered.wait(2)
        with pytest.raises(ExecutionLimit, match="spending cap"):
            meter.send(url, json=payload)
        release.set()
        assert future.result(timeout=1).is_success
    assert Meter(c, tmp_path, "mock").records[0]["held_inr"] == pytest.approx(0.00525)


def test_summary_calls_out_deterioration_with_sales_growth():
    from decimal import Decimal
    from test_report_summary import business, make
    from app.agents.report_summary import executive_summary

    points, pairs = business()
    for point in points:
        if point.metric_id in {"m1", "c1"}:
            point.value = Decimal("0.08" if point.metric_id == "m1" else "15000000")
    summary = executive_summary(make(points, pairs))
    assert "Revenue grew" in summary[0].text and "less operating cash" in summary[0].text


def test_context_checks_respect_period_and_multiple_basis():
    from app.agents.report_generator import _unsupported_context
    from test_report_summary import point

    metrics = [point("cash", "Operating cash flow", "20", "USD", "2025-12-31"),
               point("pe", "pe", "20", "x", "2025-12-31")]
    assert _unsupported_context("Forward consensus, cash-flow data, and export details are missing.", metrics)
    assert _unsupported_context("Missing forward consensus and deterministic multiple outputs.", metrics)
    assert _unsupported_context("Negative OBV indicates distribution.", metrics)
    assert not _unsupported_context("Quarterly operating cash flow is missing.", metrics)
    assert not _unsupported_context("Forward cash flow estimates are missing.", metrics)
    assert not _unsupported_context("Cash generation grew. Segment disclosures are unavailable.", metrics)


def test_report_repair_usage_and_no_mixing_of_model_budgets():
    from app.agents.guardrails import AgentBudget, invoke_structured_with_fallback
    from app.agents.report_generator import ReportDraft, _selection_schema
    from langchain_core.messages import HumanMessage

    c = settings().for_stage("repair")
    runtime = WorkflowExecution(c, ProviderGate(c))
    budget = AgentBudget("report_generator", 10000, 0, 10)
    with patch("app.core.llm._client") as client, runtime.active(), runtime.agent():
        client.return_value.post.return_value = reply('{"highlights":["f1"],"analysis":[],"insights":[]}')
        draft, errors = invoke_structured_with_fallback(
            "report_generator", ReportDraft, [HumanMessage(content="Correct references")], c, budget,
            structured_method="json_schema", provider_schema=_selection_schema({"f1": "ref"}),
        )
        request = client.return_value.post.call_args.kwargs["json"]
    assert request["response_format"]["json_schema"]["schema"]["properties"]["highlights"]["items"]["enum"] == ["f1"]
    assert request["reasoning_effort"] == "none"
    assert request["max_tokens"] == 6500 - runtime.usage().invocations[0].estimated_input_tokens
    assert draft.highlights == ["f1"] and not errors
    assert runtime.usage().by_agent["report_generator"].retry_count == 1


def test_missing_usage_cannot_be_presented_as_free_inference():
    c = settings()
    runtime = WorkflowExecution(c, ProviderGate(c))
    with patch("app.core.llm._client") as client, runtime.active(), runtime.agent():
        client.return_value.post.return_value = httpx.Response(200, json={"choices": reply(VALID).json()["choices"]})
        result, errors = managed_draft(c)
    assert result is not None and not errors
    usage = runtime.usage()
    assert usage.measured_tokens == 0 and usage.charged_tokens > 0
    assert usage.totals.estimated_cost_inr is None and not usage.invocations[0].usage_reported


def test_synthesis_uses_latest_debt_direction_even_if_prior_year_reversed():
    from app.agents.report_generator import ReportMaterial, _add_evidence_analysis
    from test_report_summary import point, make

    metrics = [point(f"{prefix}{i}", name, str(value), "USD", f"{2023+i}-12-31")
               for name, prefix, series in [("Operating cash flow", "c", [2, 4, 6]), ("Total debt", "d", [5, 3, 4])]
               for i, value in enumerate(series)]
    report = make(metrics, [("c0", "c1"), ("d0", "d1"), ("c1", "c2"), ("d1", "d2")])
    material = ReportMaterial(metrics=report.metrics, sections=[
        dict(specialist=role, objective="Test", status="complete", references=[f"{prefix}{i}" for i in range(3)])
        for role, prefix in (("fundamental", "c"), ("risk", "d"))
    ])
    result = _add_evidence_analysis(material, report.comparisons, [])
    assert "both rose" in result[0].interpretation
    assert set(result[0].references) == {"c1", "c2", "d1", "d2"}
