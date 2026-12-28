"""Per-role accounting, provider pacing and timeout recovery with local fixtures."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic
from unittest.mock import patch

import httpx
import pytest
from langchain_core.messages import HumanMessage

from app.agents.guardrails import AgentBudget, invoke_structured_with_fallback, model_call_limits
from app.agents.specialist_base import SpecialistDraft
from app.core.config import GLOBAL_TOKEN_LIMIT, ROLE_TOKENS
from app.core.execution import ExecutionLimit, ProviderGate, WorkflowExecution
from app.models.orchestration import ReviewDecision
from test_phase5 import _workflow, _request
from test_sarvam_migration import reply, settings


def runtime(**kwargs):
    cfg = settings(**kwargs)
    return WorkflowExecution(cfg, ProviderGate(cfg))


def charged(run, agent, count, **kwargs):
    return run.model(lambda: None, agent=agent, model="fixture", reserve=count, timeout=2, **kwargs)


def test_fixed_split_and_intake_independence():
    run = runtime()
    assert ROLE_TOKENS == {
        "supervisor": 19000, "fundamental": 9500, "technical": 5000, "news": 5500,
        "risk": 7500, "valuation": 8000, "report_generator": 6500, "answering": 25000,
    }
    assert sum(ROLE_TOKENS.values()) == GLOBAL_TOKEN_LIMIT == 86000
    assert run.role_remaining("answering") == GLOBAL_TOKEN_LIMIT - ROLE_TOKENS["report_generator"]
    with run.active(), run.agent():
        for role in ("clarifier", "briefing"):
            charged(run, role, 61000)
        assert run.usage().remaining_tokens == GLOBAL_TOKEN_LIMIT
        for name in ("emergency", "reallocated", "followup", "intake_reserve"):
            with pytest.raises(ExecutionLimit, match="Unknown research allocation"):
                charged(run, name, 10)
        assert run.usage().llm_calls == 2


def test_answer_draws_unused_capacity_without_spending_the_report_hold():
    run = runtime()
    with run.active(), run.agent():
        charged(run, "supervisor", 14000)
        assert run.role_remaining("answering") == 65500
        charged(run, "answering", 31200)
        assert run.role_remaining("answering") == 34300
        charged(run, "answering", 34300)
        with pytest.raises(ExecutionLimit, match="Role allocation exhausted"):
            charged(run, "answering", 1)
        assert run.usage().remaining_tokens == 6500
        charged(run, "report_generator", 6500)
        usage = run.usage()
        assert usage.bucket_limits["answering"] == usage.bucket_tokens["answering"] == 65500
        assert not usage.bucket_overruns and usage.remaining_tokens == 0


def test_truncated_supervisor_first_pass_can_afford_a_repair():
    # Recorded first-attempt usage from MSFT. Payload and repair are synthetic.
    role, inputs, output = "supervisor", 3568, 2600
    run = runtime()
    cfg = run.config.for_stage("supervisor_review")
    schema = ReviewDecision
    result = '{}'
    first = reply("{", finish="length").json()
    first["usage"].update(prompt_tokens=inputs, completion_tokens=output)
    repair = reply(result).json()
    repair["usage"].update(prompt_tokens=inputs + 260, completion_tokens=320)
    with run.active(), run.agent(), patch("app.core.llm._client") as client:
        charged(run, "clarifier", 1383)
        client.return_value.post.side_effect = [httpx.Response(200, json=row) for row in (first, repair)]
        draft, errors = invoke_structured_with_fallback(
            role, schema, [HumanMessage(content="evidence " * (inputs // 4))],
            cfg, AgentBudget(role, 16000, 5, 15), json_repair=True,
        )
        assert isinstance(draft, schema), errors
        assert errors[0].code == "output_truncated"
        sent = client.return_value.post.call_args_list
        assert len(sent) == 2
        assert [call.kwargs["json"]["reasoning_effort"] for call in sent] == ["high", "none"]
        usage = run.usage()
        assert usage.bucket_tokens[role] == inputs + output + inputs + 580
        assert sum(usage.bucket_tokens.values()) == usage.charged_tokens
        assert not usage.bucket_overruns and not usage.reallocated_tokens_by_agent


def test_valuation_retry_fits_reduced_budget_and_rejects_hidden_evidence():
    from dataclasses import replace
    from app.agents import specialist_base
    from app.agents.valuation import VALUATION_SPEC
    from test_phase4 import _brief, _mock_tools

    # MSFT first pass used 5,072. The old synthetic full retry needed another
    # 3,268, which no longer fits. Exercise the actual compact retry path.
    run = runtime()
    first = reply("{", finish="length").json()
    first["usage"].update(prompt_tokens=2688, completion_tokens=2384)
    retry = reply('{"claims":[{"statement":"Market quote available","evidence_ids":["ev-mkt"]},'
                  '{"statement":"Do not accept this claim","evidence_ids":["ev-fin-annual"]}]}').json()
    retry["usage"].update(prompt_tokens=1400, completion_tokens=320)
    compact = specialist_base._compact_payload

    def large_statement(tool, *args, **kwargs):
        batch = compact(tool, *args, **kwargs)
        if tool == "financial_data":
            batch["data"][0]["statement_notes"] = "annual results " * 190
        return batch

    with run.active(), run.agent(), patch("app.core.llm._client") as client, patch.object(
        specialist_base, "_compact_payload", large_statement,
    ):
        client.return_value.post.side_effect = [httpx.Response(200, json=row) for row in (first, retry)]
        result, _ = specialist_base.run_specialist(
            replace(VALUATION_SPEC, allow_followup_tools=False), _brief(),
            tools=_mock_tools(), settings=run.config,
        )
    original, repair = [call.kwargs["json"] for call in client.return_value.post.call_args_list]
    assert original["reasoning_effort"] == repair["reasoning_effort"] == "none"
    assert "ev-fin-annual" in str(original["messages"]) and "ev-fin-annual" not in str(repair["messages"])
    assert "ev-mkt" in str(repair["messages"])
    assert [claim.evidence_ids for claim in result.claims] == [["ev-mkt"]]
    assert any(item.item == "ungrounded_claim_2" for item in result.unavailable_data)
    assert [error.code for error in result.errors] == ["output_truncated"]
    a, b = run.usage().invocations
    assert b.estimated_input_tokens < a.estimated_input_tokens
    assert b.estimated_input_tokens + b.granted_output_tokens <= 2928
    assert run.role_remaining("valuation") == 1208 and not run.usage().bucket_overruns


def test_repair_cannot_use_another_agents_unspent_tokens():
    run = runtime()
    # The original 5,079-token risk attempt leaves 2,421 for prompt AND reply.
    with run.active(), run.agent("risk:1"):
        charged(run, "risk", 5079)
        assert run.role_remaining("risk") == 2421
        with pytest.raises(ExecutionLimit, match="Agent token"):
            model_call_limits([HumanMessage(content="evidence " * 810)], {},
                              AgentBudget("risk", 16000, 2, 15), 2000)
        assert run.role_remaining("news") == 5500
        assert run.usage().llm_calls == 1


def test_followups_share_a_role_across_attempts_without_pooling():
    run = runtime()
    with run.active():
        for n, cost in enumerate([4000, 2000, 1500], 1):
            with run.agent(f"risk:{n}"):
                charged(run, "risk", cost)
        assert run.role_remaining("risk") == 0
        with pytest.raises(ExecutionLimit, match="Role allocation"):
            charged(run, "risk", 1)
        with run.agent("news:2"):
            charged(run, "news", 1000)
        assert run.role_remaining("news") == 4500
        assert run.usage().charged_tokens == 8500


def test_parallel_rejection_refunds_only_its_own_role():
    run = runtime()
    started, release = Event(), Event()

    def reject():
        started.set()
        assert release.wait(4)
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"))
        response.raise_for_status()

    with run.active(), ThreadPoolExecutor(1) as pool:
        pending = pool.submit(run.model, reject, agent="valuation", model="mock", reserve=8000, timeout=4)
        try:
            assert started.wait(2)
            assert run.role_remaining("valuation") == 0
            with pytest.raises(ExecutionLimit):
                charged(run, "valuation", 1)
            charged(run, "technical", 3200)
        finally:
            release.set()
        with pytest.raises(httpx.HTTPStatusError):
            pending.result()
        assert run.role_remaining("valuation") == 8000
        assert run.usage().charged_tokens == 3200


def test_previous_fundamental_timeout_is_reconciled_after_late_usage():
    from app.core.telemetry import Invocation, emit

    run = runtime(llm_timeout_seconds=0.1)
    ready, release, recorded = Event(), Event(), Event()

    def delayed():
        ready.set()
        assert release.wait(4)
        emit(Invocation(agent="fundamental", model="mock", provider="sarvam", usage_reported=True,
                        input_tokens=2566, output_tokens=3816))
        recorded.set()

    with run.active(), run.agent("fundamental:1"):
        try:
            with pytest.raises(ExecutionLimit, match="timeout"):
                run.model(delayed, agent="fundamental", model="mock", reserve=7000, estimated_input=3000, timeout=2)
            assert ready.is_set()
            assert run.usage().charged_tokens == 7000
            assert run.usage().bucket_tokens["fundamental"] == 7000
        finally:
            release.set()
        assert recorded.wait(2)
        usage = run.usage()
        assert usage.llm_calls == 1 and usage.measured_tokens == usage.charged_tokens == 6382
        assert usage.bucket_tokens["fundamental"] == 6382 and not usage.bucket_overruns
        assert run.role_remaining("fundamental") == 3118
        assert usage.remaining_tokens == GLOBAL_TOKEN_LIMIT - 6382


def test_queue_wait_uses_agent_deadline_before_provider_clock_starts():
    run = runtime(llm_timeout_seconds=0.05, workflow_llm_concurrency=1)
    entered, release = Event(), Event()

    def hold_slot():
        entered.set()
        release.wait(0.2)

    with run.active(), ThreadPoolExecutor(1) as pool:
        held = pool.submit(run.gate.invoke, hold_slot, monotonic() + 2, model="busy")
        assert entered.wait(2)
        try:
            run.model(lambda: None, agent="risk", model="mock", reserve=100, timeout=2)
        finally:
            release.set()
        held.result()
        assert run.usage().charged_tokens == 100


def test_full_graph_retains_fixed_limits_and_times():
    cfg = settings()
    assert (cfg.llm_timeout_seconds, cfg.agent_timeout_seconds, cfg.workflow_timeout_seconds) == (75, 120, 480)
    assert cfg.report_token_budget == ROLE_TOKENS["report_generator"]
    for policies in (cfg.sarvam_stages, cfg.deepseek_stages):
        for stage, policy in policies.items():
            if stage in {"supervisor_plan", "supervisor_review", "answering"}:
                assert policy.effort == "high"
            elif stage in {"supervisor_followup", "supervisor_reconcile", "fundamental",
                           "clarifier", "briefing"}:
                assert policy.effort == "low"
            else:
                assert policy.effort == "none"
    workflow, _ = _workflow()
    usage = workflow.session().start(_request())["workflow_usage"]
    assert all(usage.bucket_limits[role] == cap for role, cap in ROLE_TOKENS.items() if role != "answering")
    if usage.bucket_tokens["answering"]:
        spent_before = sum(v for k, v in usage.bucket_tokens.items() if k not in {"answering", "report_generator"})
        assert usage.bucket_limits["answering"] == usage.token_limit - spent_before - cfg.report_token_budget
    assert not usage.released_tokens_by_bucket and not usage.reallocated_tokens_by_agent
    assert sum(usage.bucket_tokens.values()) == usage.charged_tokens


@pytest.mark.parametrize("provider", ["sarvam", "deepseek"])
@pytest.mark.parametrize("stage", ["valuation", "tool_selection", "repair"])
def test_valuation_wire_disables_reasoning_despite_overrides(provider, stage):
    from app.core.llm import get_role_llm

    cfg = settings(llm_provider=provider, deepseek_api_key="test", **{
        provider + "_stages": {stage: {"effort": "low", "max_tokens": 977}},
        provider + "_escalate_conflicts": True,
    })
    with patch("app.core.llm._client") as client:
        client.return_value.post.return_value = reply("OK")
        get_role_llm("valuation", cfg.for_stage(stage, conflict=True)).invoke([HumanMessage(content="Check")])
        body = client.return_value.post.call_args.kwargs["json"]
    assert body["max_tokens"] == 977
    if provider == "sarvam":
        assert body["reasoning_effort"] == "none"
    else:
        assert body["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in body
    assert get_role_llm("fundamental", cfg).reasoning_effort == "low"


@pytest.mark.parametrize("role,inputs,old_output", [
    ("technical", 2344, 422), ("news", 2638, 1889), ("supervisor", 4053, 4500),
    ("report_generator", 2738, 3027),
])
def test_nbis_request_independent_of_spent_and_inflight_peer_balances(role, inputs, old_output):
    """NBIS usage counts, synthetic evidence and mocked replies. No live model inference."""
    from app.agents.report_generator import ReportDraft

    schema, content = {
        "supervisor": (ReviewDecision, "{}"),
        "report_generator": (ReportDraft, '{"highlights":["f1"]}'),
    }.get(role, (SpecialistDraft, '{"claims":[{"statement":"Observed","evidence_ids":["e1"]}]}'))
    stage = "supervisor_review" if role == "supervisor" else role
    # Keep the request identical in all three cases, including the bound JSON schema.
    messages = [HumanMessage(content="verified source e1 " * (inputs // 8))]
    grants = []
    for state in ("idle", "spent", "inflight"):
        run = runtime()
        started, release = Event(), Event()

        def hold():
            started.set()
            assert release.wait(5)

        with run.active(), run.agent(), ThreadPoolExecutor(1) as pool, patch("app.core.llm._client") as client:
            pending = None
            if state != "idle":
                for peer, allowance in ROLE_TOKENS.items():
                    if peer == role:
                        continue
                    if state == "inflight" and peer == "fundamental":
                        pending = pool.submit(run.model, hold, agent=peer, model="fixture",
                                              reserve=allowance, timeout=6)
                        assert started.wait(2)
                    else:
                        charged(run, peer, allowance)
                assert run.usage().remaining_tokens == ROLE_TOKENS[role]
            try:
                payload = reply(content).json()
                payload["usage"].update(prompt_tokens=inputs, completion_tokens=old_output + 100)
                payload["usage"]["completion_tokens_details"]["reasoning_tokens"] = old_output
                client.return_value.post.return_value = httpx.Response(200, json=payload)
                draft, errors = invoke_structured_with_fallback(
                    role, schema, messages, run.config.for_stage(stage), AgentBudget(role, ROLE_TOKENS[role], 5, 15),
                )
                assert isinstance(draft, schema) and not errors
                sent = client.return_value.post.call_args.kwargs["json"]
                grant = sent["max_tokens"]
                call = run.usage().invocations[-1]
                assert call.role_tokens_before == ROLE_TOKENS[role]
                assert call.granted_output_tokens == grant == ROLE_TOKENS[role] - call.estimated_input_tokens
                assert grant >= old_output + 100
                assert call.visible_output_tokens == 100
                assert run.role_remaining(role) == ROLE_TOKENS[role] - inputs - old_output - 100
                assert run.usage().charged_tokens <= GLOBAL_TOKEN_LIMIT
                grants.append(grant)
            finally:
                release.set()
                if pending:
                    pending.result()
    assert len(set(grants)) == 1


def test_followup_request_only_sees_its_own_prior_usage():
    run = runtime()
    with run.active(), run.agent("technical:2"), patch("app.core.llm._client") as client:
        charged(run, "technical", 2766)
        charged(run, "news", 5500)
        client.return_value.post.return_value = reply('{"claims":[{"statement":"Observed","evidence_ids":["e"]}]}')
        draft, errors = invoke_structured_with_fallback(
            "technical", SpecialistDraft, [HumanMessage(content="Review the verified indicator e")],
            run.config.for_stage("technical"), AgentBudget("technical", 16000, 3, 15),
        )
        assert draft and not errors
        call = run.usage().invocations[-1]
        assert call.role_tokens_before == 2234
        assert call.granted_output_tokens == 2234 - call.estimated_input_tokens
        assert run.role_remaining("technical") == 2234 - 180
        assert run.role_remaining("news") == 0


def test_reasoning_only_truncation_cannot_borrow_or_discard_peers_budget():
    """Exercise actual max_tokens exhaustion instead of a short malformed reply."""
    run = runtime()
    with run.active(), run.agent("technical:1"), patch("app.core.llm._client") as client:
        def truncate(*args, **kwargs):
            granted = kwargs["json"]["max_tokens"]
            assert granted > 422
            response = reply("", finish="length").json()
            response["usage"].update(
                prompt_tokens=ROLE_TOKENS["technical"] - granted,
                completion_tokens=granted,
                completion_tokens_details={"reasoning_tokens": granted},
            )
            return httpx.Response(200, json=response)

        client.return_value.post.side_effect = truncate
        draft, errors = invoke_structured_with_fallback(
            "technical", SpecialistDraft, [HumanMessage(content="Compare the two dated closing prices.")],
            run.config.for_stage("technical"), AgentBudget("technical", 16000, 5, 15), json_repair=True,
        )
        assert draft is None and [e.code for e in errors] == ["output_truncated", "budget_exhausted"]
        assert client.return_value.post.call_count == 1
        invocation = run.usage().invocations[0]
        assert invocation.finish_reason == "length" and invocation.visible_output_tokens == 0
        assert invocation.reasoning_tokens == invocation.granted_output_tokens
        assert run.role_remaining("technical") == 0
        assert run.usage().remaining_tokens == GLOBAL_TOKEN_LIMIT - ROLE_TOKENS["technical"]
        assert all(run.role_remaining(role) == cap for role, cap in ROLE_TOKENS.items()
                   if role not in {"technical", "answering"})
        assert run.role_remaining("answering") == run.usage().remaining_tokens - run.config.report_token_budget


def test_all_eight_roles_fit_without_double_reserving_report_or_review():
    run = runtime(workflow_llm_concurrency=5)
    release = Event()
    started = {role: Event() for role in ROLE_TOKENS if role not in {"risk", "report_generator", "answering"}}

    def wait_for_peers(role):
        started[role].set()
        assert release.wait(6)

    with run.active(), ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(run.model, lambda role=role: wait_for_peers(role),
                               agent=role, model="fixture", reserve=ROLE_TOKENS[role], timeout=7)
                   for role in started]
        try:
            assert all(event.wait(3) for event in started.values())
            assert run.usage().remaining_tokens == sum(ROLE_TOKENS[k] for k in ("risk", "report_generator", "answering"))
            assert run.usage().charged_tokens == 0
        finally:
            release.set()
        for future in futures:
            future.result()
        charged(run, "risk", ROLE_TOKENS["risk"])
        charged(run, "answering", ROLE_TOKENS["answering"])
        charged(run, "report_generator", ROLE_TOKENS["report_generator"])
        usage = run.usage()
        assert usage.remaining_tokens == 0 and usage.charged_tokens == GLOBAL_TOKEN_LIMIT
        assert usage.bucket_tokens == ROLE_TOKENS and not usage.bucket_overruns
