from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from app.agents.clarifier import ClarifierQuestion, clarify_request
from app.main import create_app
from app.persistence.jobs import JobStore
from app.models.schemas import ResearchRequest
from test_phase5 import _workflow
from test_phase6 import example_workflow


def wait(client, path):
    deadline = monotonic() + 10
    while monotonic() < deadline:
        job = client.get(path).json()
        if job["status"] not in {"queued", "running"}:
            return job
        sleep(0.03)
    raise AssertionError("Job did not finish")


def test_generic_request_pauses_without_calling_provider():
    def forbidden(_):
        raise AssertionError("An obvious missing company needs no model.")

    result, usage = clarify_request(ResearchRequest(query="Give me a stock report"), llm_factory=forbidden)
    assert result.status == "needs_clarification"
    assert set(result.questions) == {"company"}
    assert usage.usage.llm_calls == 0


def test_research_job_progress_idempotency_and_report():
    workflow, _ = _workflow()
    with TestClient(create_app(JobStore(workflow))) as client:
        assert client.get("/api/v1/health").json() == {"status": "ok"}
        base = "/api/v1/analysis/jobs"
        body = {"query": "Analyze AAPL revenue", "ticker": "AAPL"}
        headers = {"Idempotency-Key": "one"}
        first = client.post(base, json=body, headers=headers)
        assert first.status_code == 202
        job_id = first.json()["id"]
        assert client.post(base, json=body, headers=headers).json()["id"] == job_id
        assert client.post(base, json={"query": "Different"}, headers=headers).status_code == 409
        path = f"{base}/{job_id}"
        final = wait(client, path)
        assert final["report_available"] and final["status"] in {"complete", "partial"}
        assert any(event["event"] == "specialist_started" for event in client.get(path + "/events").json())
        assert client.get(path + "/report").json()["brief"]["ticker"] == "AAPL"
        assert client.post(path + "/clarification", json={"answers": {"ticker": "AAPL"}}).status_code == 409
        assert client.get(base + "/missing").json()["error"]["code"] == "job_not_found"
        assert client.post(base, json={"query": ""}).status_code == 422


def _malformed_with_usage():
    from langchain_core.messages import AIMessage
    return {"raw": AIMessage(content="{", usage_metadata={
        "input_tokens": 370, "output_tokens": 20, "total_tokens": 390,
    }), "parsed": None, "parsing_error": ValueError("Invalid JSON")}


def test_repeated_malformed_clarification_keeps_explicit_ticker_and_reaches_report():
    def invalid(role, model, schema, messages, calls):
        if role == "clarifier":
            return _malformed_with_usage()

    workflow, calls = _workflow(structured_hook=invalid, config={"agent_fallback_model": ""})
    with TestClient(create_app(JobStore(workflow))) as client:
        base = "/api/v1/analysis/jobs"
        body = {"query": "Analyze AAPL revenue", "ticker": "AAPL"}
        job_id = client.post(base, json=body).json()["id"]
        path = base + "/" + job_id
        final = wait(client, path)
        assert final["requested_ticker"] == "AAPL"
        assert calls["clarifier", "ClarifierDecision"] == 2
        assert [e["code"] for e in final["errors"] if e["stage"] == "clarifier"] == ["malformed_output"] * 2
        assert any(event["event"] == "specialist_started" for event in final["events"])
        assert final["report_available"]
        assert client.get(path + "/report").json()["brief"]["ticker"] == "AAPL"


@pytest.mark.parametrize("query,expected_calls", [("Research Apple revenue", 3), ("Analyze AAPL revenue", 2)])
def test_malformed_clarification_without_listing_pauses_then_resumes_same_job(query, expected_calls):
    def invalid(role, model, schema, messages, calls):
        if role == "clarifier" and calls[role, schema.__name__] <= 2:
            return _malformed_with_usage()

    workflow, calls = _workflow(structured_hook=invalid, config={"agent_fallback_model": ""})
    with TestClient(create_app(JobStore(workflow))) as client:
        base = "/api/v1/analysis/jobs"
        job_id = client.post(base, json={"query": query}).json()["id"]
        path = base + "/" + job_id
        waiting = wait(client, path)
        assert waiting["status"] == "needs_clarification" and set(waiting["questions"]) == {"ticker"}
        assert not any(event["event"] == "specialist_started" for event in waiting["events"])
        assert client.post(path + "/clarification", json={"answers": {"ticker": "AAPL"}}).status_code == 202
        final = wait(client, path)
        assert final["id"] == job_id and final["report_available"]
        assert final["brief"]["ticker"] == "AAPL"
        assert calls["clarifier", "ClarifierDecision"] == expected_calls


def test_clarification_resumes_same_job():
    def clarification(role, model, schema, messages, calls):
        if role == "clarifier" and calls[role, schema.__name__] == 1:
            return schema(
                status="needs_clarification", normalized_query="Show news only", is_sufficient=False,
                missing_essential=["ticker"],
                questions=[ClarifierQuestion(key="ticker", question="What ticker should I research?")],
            )
        return None

    workflow, _ = _workflow(structured_hook=clarification)
    with TestClient(create_app(JobStore(workflow))) as client:
        base = "/api/v1/analysis/jobs"
        job_id = client.post(base, json={"query": "Show news only"}).json()["id"]
        path = base + "/" + job_id
        waiting = wait(client, path)
        assert waiting["status"] == "needs_clarification"
        assert waiting["questions"] == {"ticker": "What ticker should I research?"}
        assert client.post(path + "/clarification", json={"answers": {"wrong": "AAPL"}}).status_code == 422
        assert client.post(path + "/clarification", json={"answers": {"ticker": "AAPL"}}).status_code == 202
        final = wait(client, path)
        assert final["id"] == job_id and final["report_available"]
        assert final["answers"] == {"ticker": "AAPL"}
        assert "answers_received" in {event["event"] for event in final["events"]}


def test_report_api_preserves_backend_scenario_sensitivity():
    workflow, _ = example_workflow()
    with TestClient(create_app(JobStore(workflow))) as client:
        base = "/api/v1/analysis/jobs"
        job_id = client.post(base, json={"query": "Analyze AAPL financial statements, technicals, news, valuation and risks", "ticker": "AAPL"}).json()["id"]
        path = base + "/" + job_id
        assert wait(client, path)["report_available"]
        report = client.get(path + "/report").json()
        band, = report["scenario_sensitivity"]
        assert band["metric_id"] in {point["metric_id"] for point in report["metrics"] if point["kind"] == "scenario"}
        assert band["rate_shift_percentage_points"] == 1
