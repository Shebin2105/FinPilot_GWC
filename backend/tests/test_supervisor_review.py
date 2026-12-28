"""Supervisor admission and review tests. All provider traffic is intercepted."""
import json
from unittest.mock import patch

import httpx
import pytest

from app.agents.guardrails import AgentBudget, model_prompt_cost
from app.agents.supervisor import (
    _compact_review, _review_messages, _run_review, conduct_research, review_research,
)
from app.core.execution import ProviderGate, WorkflowExecution
from app.models.orchestration import PlannedTask, ResearchGap, ResearchPlan, ReviewDecision
from app.models.schemas import Claim, ResearchRequest
from test_phase5 import _workflow
from test_phase6 import _record, _reviewed
from test_sarvam_migration import reply, settings


def sample():
    records = [_record("current"), _record("previous", year=2024)]
    claims = [
        Claim(claim_id="first", statement="Revenue was disclosed in the annual filing", evidence_ids=["current"]),
        Claim(claim_id="second", statement="Older fiscal results are available", evidence_ids=["previous"]),
    ]
    job = _reviewed(records, claims)
    job.findings[0].task_id = "fundamental:1"
    plan = ResearchPlan(tasks=[PlannedTask(specialist="fundamental", objective="Evaluate revenue trends")])
    return job, plan


def call_review(run, job, plan, **kwargs):
    return review_research(
        ResearchRequest(query="Review annual revenue", ticker=job.brief.ticker), job.brief,
        plan, job.findings, job.evidence, run.config, job.research_id, contextual=True,
        can_follow_up=kwargs.pop("can_follow_up", True), **kwargs,
    )


def response(content, inp, output, reasoning, finish="stop"):
    row = reply(json.dumps(content) if isinstance(content, dict) else content, finish=finish).json()
    row["usage"].update(prompt_tokens=inp, completion_tokens=output,
                        completion_tokens_details={"reasoning_tokens": reasoning})
    return httpx.Response(200, json=row)


def payload(request):
    return json.loads(request["messages"][-1]["content"].splitlines()[1])


@pytest.mark.parametrize("provider", ["sarvam", "deepseek"])
@pytest.mark.parametrize("finish", ["length", "stop"])
def test_crwv_failure_recovers_once_with_a_smaller_grounded_request(provider, finish):
    # CRWV recorded 4390 input, 5709 completion and 4577 reasoning.
    # The incomplete payload is synthetic, never accepted or replayed.
    override = {"supervisor_repair": {"effort": "high", "max_tokens": 4000}}
    cfg = settings(llm_provider=provider, deepseek_api_key="test", sarvam_stages=override, deepseek_stages=override)
    run = WorkflowExecution(cfg, ProviderGate(cfg))
    job, plan = sample()
    first = response('{"gaps":[{"detail":"discard-this', 4390, 5709, 4577, finish)
    corrected = response({"gaps": [
        {"specialist": "fundamental", "code": "segment", "detail": "Verify segment contribution",
         "evidence_ids": ["current"]},
        {"specialist": "fundamental", "code": "unseen", "detail": "Stale citation",
         "evidence_ids": ["previous"]},
    ]}, 1200, 161, 0)
    with run.active(), run.agent(), patch("app.core.llm._client") as client:
        client.return_value.post.side_effect = [first, corrected]
        decision, _, _, errors = call_review(run, job, plan)
        original, retry = [call.kwargs["json"] for call in client.return_value.post.call_args_list]
    assert original["reasoning_effort"] == "high"
    assert "previous" in payload(original)["evidence"]
    assert set(payload(retry)["evidence"]) == {"current"}
    assert len(str(retry)) < len(str(original)) and "discard-this" not in str(retry)
    if provider == "sarvam":
        assert retry["reasoning_effort"] == "none"
    else:
        assert retry["thinking"] == {"type": "disabled"} and "reasoning_effort" not in retry
    assert [e.code for e in errors] == ["output_truncated" if finish == "length" else "malformed_output"]
    assert "recovered with a validated decision" in errors[0].message and not errors[0].retryable
    assert [g.code for g in decision.gaps] == ["segment"]
    assert decision.followups[0].objective == "Verify segment contribution"
    first_call, second_call = run.usage().invocations
    assert first_call.stage == "supervisor_review"
    assert second_call.stage == "supervisor_repair" and second_call.reasoning_effort == "none"
    assert second_call.role_tokens_before == 8901 and second_call.retry_count == 1
    assert run.role_remaining("supervisor") == 7540 and run.role_remaining("report_generator") == 6500


def test_full_grant_consumption_still_leaves_a_repair_and_stops_after_two_failures():
    cfg = settings()
    run = WorkflowExecution(cfg, ProviderGate(cfg))
    job, plan = sample()

    def exhaust(*args, **kwargs):
        sent = kwargs["json"]
        # Consume the entire grant, even the conservative preflight input estimate.
        before = run.usage().bucket_tokens["supervisor"] - run.usage().charged_tokens
        amount = sent["max_tokens"]
        return response("", before - amount, amount, amount if sent["reasoning_effort"] == "high" else 0, "length")

    with run.active(), run.agent(), patch("app.core.llm._client") as client:
        client.return_value.post.side_effect = exhaust
        decision, _, _, errors = call_review(run, job, plan)
    assert [e.code for e in errors] == ["output_truncated", "output_truncated"]
    assert any(g.code == "contextual_review_unavailable" for g in decision.gaps)
    assert all("recovered" not in e.message for e in errors)
    assert run.usage().llm_calls == 2 and run.usage().charged_tokens == 19000
    assert run.usage().invocations[1].granted_output_tokens >= 768
    assert run.role_remaining("report_generator") == 6500


@pytest.mark.parametrize("override,expected", [({}, 19000), ({"agent_token_budget": 16000}, 16000)])
def test_supervisor_grant_uses_the_new_allocation_unless_locally_restricted(override, expected):
    cfg = settings(**override)
    run = WorkflowExecution(cfg, ProviderGate(cfg))
    job, plan = sample()
    with run.active(), run.agent(), patch("app.core.llm._client") as client:
        client.return_value.post.return_value = response({}, 2100, 9000, 7772)
        _, _, _, errors = call_review(run, job, plan)
        sent = client.return_value.post.call_args.kwargs["json"]
        recovery = _review_messages(_compact_review(payload(sent)), recovery=True)
        reserve = model_prompt_cost(recovery, ReviewDecision.model_json_schema()) + 768
    call, = run.usage().invocations
    assert not errors and call.role_tokens_before == 19000
    assert call.granted_output_tokens == sent["max_tokens"] >= 9000
    assert call.granted_output_tokens + call.estimated_input_tokens + reserve == expected
    assert run.role_remaining("supervisor") == 7900


def test_identical_cached_followup_does_not_trigger_another_model_review():
    def hook(role, model, schema, messages, calls):
        if schema is ReviewDecision:
            return schema(gaps=[ResearchGap(specialist="news", code="event", detail="Verify disclosure terms")])

    workflow, calls = _workflow(structured_hook=hook)
    state = workflow.session().start(ResearchRequest(query="AAPL news and revenue", ticker="AAPL"))
    assert calls["supervisor", "ReviewDecision"] == 1
    assert {a.task_id: a.gap.code for a in state["assignments"] if a.attempt > 1} == {
        "fundamental:2": "missing_metric_revenue", "news:2": "event",
    }
    assert any(g.code == "event" for g in state["gaps"])
    assert len(state["review_history"]) == 2 and state["report"]


@pytest.mark.parametrize("can_follow_up", [True, False])
def test_incremental_review_resolves_only_current_cited_changes(can_follow_up):
    cfg = settings()
    run = WorkflowExecution(cfg, ProviderGate(cfg))
    job, plan = sample()
    gap = ResearchGap(specialist="fundamental", code="growth", detail="Check change in revenue")
    other = ResearchGap(specialist="risk", code="funding", detail="Review debt maturities")
    task = conduct_research(plan.tasks[0], 2, 1, ["fundamental:1"], [], gap)
    new = _record("new-source", year=2023)
    job.evidence.append(new)
    job.findings.append(job.findings[0].model_copy(update={
        "task_id": task.task_id, "attempt": 2, "evidence": job.evidence,
        "claims": [*job.findings[0].claims, Claim(claim_id="updated", statement="Earlier revenue is available",
                                                 evidence_ids=["new-source"])],
    }))
    response_data = {"resolutions": [
        {"specialist": "fundamental", "code": "growth", "evidence_ids": ["new-source"]},
        {"specialist": "risk", "code": "funding", "evidence_ids": ["new-source"]},
        {"specialist": "fundamental", "code": "growth", "evidence_ids": ["previous"]},
    ]}
    with run.active(), run.agent(), patch("app.core.llm._client") as client:
        client.return_value.post.return_value = response(response_data, 1300, 240, 50)
        decision, _, _, errors = call_review(run, job, plan, followup_tasks=[task],
                                            prior_gaps=[gap, other], can_follow_up=can_follow_up)
        sent = client.return_value.post.call_args.kwargs["json"]
    assert not errors and sent["reasoning_effort"] == "low"
    assert run.usage().invocations[0].stage == ("supervisor_followup" if can_follow_up else "supervisor_reconcile")
    body = payload(sent)
    assert list(body["evidence"]) == ["new-source"] and "checklist" not in body
    assert [g["code"] for g in body["prior_gaps"]] == ["growth"]
    assert [x.evidence_ids for x in decision.resolutions] == [["new-source"]]
    assert "growth" not in {g.code for g in decision.gaps} and other in decision.gaps


def test_large_review_preserves_citations_and_makes_space_for_the_answer():
    # Reproduce a five-role payload with repeated metric tables. A 7,000-token
    # completion including the recorded 5,586 reasoning tokens exceeded the
    # live 6,555-token grant. This mock stops at the actual wire limit.
    cfg = settings()
    run = WorkflowExecution(cfg, ProviderGate(cfg))
    data = {
        "question": "Assess the sustainability of recurring income",
        "brief": {"ticker": "SAMPLE", "horizon": "three years"},
        "can_follow_up": True, "known_gaps": ["Dividend history is incomplete"],
        "prior_gaps": [], "conflicts": ["Reported cash balances differ"],
        "checklist": [["fundamental", "Check cash generation", "partial"]],
        "findings": [], "evidence": {},
    }
    measures = ["Quarterly financial observation " + str(i) for i in range(19)] + ["Cash"]
    for role in ("fundamental", "technical", "risk", "valuation", "news"):
        claims = []
        for index in range(2):
            eid = (role + "-" + str(index)).ljust(32, "0")
            claims.append({"claim": "Cash was reported in the latest filing. Additional spending commitments "
                                    "and upcoming debt maturities may constrain available funds.",
                           "evidence": [eid]})
            data["evidence"][eid] = {
                "observation": "Audited statement",
                "observations": [[name, "12000000", "USD", "2025-12-31"] for name in measures[-6:]],
            }
        data["findings"].append({"role": role, "claims": claims, "observed_metrics": measures,
                                 "status": "partial", "objective": "Check funding"})
    original = json.dumps(data)

    def provider(*args, **kwargs):
        wire = kwargs["json"]
        assert wire["reasoning_effort"] == "high"
        if wire["max_tokens"] < 7000:
            return response("", 4489, wire["max_tokens"], 5586, "length")
        return response({"gaps": [], "conflicts": [], "followups": [], "resolutions": []},
                        4489, 7000, 5586)

    with run.active(), run.agent(), patch("app.core.llm._client") as client:
        schema = ReviewDecision.model_json_schema()
        retry = model_prompt_cost(_review_messages(_compact_review(data), recovery=True), schema)
        raw_room = 15000 - model_prompt_cost(_review_messages(data), schema) - retry - 768
        assert raw_room < 7000
        client.return_value.post.side_effect = provider
        result, errors, shown = _run_review(data, cfg.for_stage("supervisor_review"),
                                            AgentBudget("supervisor", 15000, 0, 30), None)
        sent = payload(client.return_value.post.call_args.kwargs["json"])
    assert result == ReviewDecision() and not errors and client.return_value.post.call_count == 1
    assert json.dumps(data) == original and sent == shown
    assert sent["evidence"].keys() == data["evidence"].keys()
    assert [row["claims"] for row in sent["findings"]] == [row["claims"] for row in data["findings"]]
    assert all(item["observations"][0] == ["Cash", "12000000", "USD", "2025-12-31"]
               for item in sent["evidence"].values())
    for key in ("brief", "question", "checklist", "known_gaps", "conflicts"):
        assert sent[key] == data[key]
    invocation, = run.usage().invocations
    assert invocation.granted_output_tokens >= 8192
    assert invocation.granted_output_tokens + invocation.estimated_input_tokens + retry + 768 <= 15000
