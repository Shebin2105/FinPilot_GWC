"""No live calls. Exercise direct DeepSeek at the HTTP boundary."""
import json
from unittest.mock import patch

import httpx
from pydantic import ValidationError
import pytest

from app.agents.fundamental import FUNDAMENTAL_SPEC
from app.agents.guardrails import redact_secrets
from app.agents.specialist_base import run_specialist
from app.core.config import Settings
from app.core.execution import ProviderGate, WorkflowExecution
from app.core.llm import get_llm, get_role_llm, role_models
from test_phase4 import _brief, _mock_tools
from test_sarvam_migration import VALID, call, managed_draft, reply


def direct(**options):
    return Settings(_env_file=None, **{
        "llm_provider": "deepseek", "deepseek_api_key": "direct-key",
        "groq_api_key": "legacy-key", "sarvam_api_key": "alternate-key",
        "clarification_model": "legacy-model", "agent_fallback_model": "legacy-fallback",
        "workflow_llm_interval_seconds": 0, "llm_max_retries": 1,
        **options,
    })


def test_opt_in_credentials_roles_and_models():
    c = direct(deepseek_role_models={"supervisor": "deepseek-v4-pro"})
    assert get_llm(c)._llm_type == "deepseek"
    assert role_models("supervisor", c) == ["deepseek-v4-pro"]
    assert role_models("clarifier", c) == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert "direct-key" not in redact_secrets("direct-key", c)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        get_llm(direct(deepseek_api_key=""))
    with pytest.raises(ValueError, match="not configured"):
        get_role_llm("supervisor", c, model="openai/gpt-oss-20b")
    groq = direct(llm_provider="groq", llm_model="deepseek-flash")
    with pytest.raises(ValueError, match="cannot be sent to Groq"):
        get_llm(groq)
    with pytest.raises(ValueError, match="cannot be sent to Groq"):
        get_role_llm("news", groq, model="deepseek-v4-pro")
    with pytest.raises(ValidationError):
        direct(deepseek_role_models={"risk": "unknown"})
    with pytest.raises(ValidationError):
        direct(deepseek_stages={"invalid": {"effort": "high", "max_tokens": 500}})


@pytest.mark.parametrize("first,code", [
    (reply("   "), "malformed_output"),
    (reply('{"status":"invalid"}'), "malformed_output"),
    (reply(VALID, finish="length"), "output_truncated"),
])
def test_direct_schema_validation_repair_and_accounting(first, code):
    c = direct(deepseek_stages={"technical": {"effort": "low", "max_tokens": 980}})
    runtime = WorkflowExecution(c, ProviderGate(c))
    valid = reply(VALID).json()
    valid["usage"].pop("prompt_tokens_details")
    valid["usage"]["prompt_cache_hit_tokens"] = 17
    with patch("app.core.llm._client") as client, runtime.active(), runtime.agent():
        client.return_value.post.side_effect = [first, httpx.Response(200, json=valid)]
        result, errors = managed_draft(c)
    assert result is not None and errors[0].code == code
    requests = client.return_value.post.call_args_list
    for request in requests:
        assert request.args[0] == "https://api.deepseek.com/chat/completions"
        assert request.kwargs["headers"] == {"Authorization": "Bearer direct-key"}
        wire = request.kwargs["json"]
        assert wire["model"] == "deepseek-flash"
        assert wire["response_format"] == {"type": "json_object"}
        assert "claims" in str(wire["messages"]) and "JSON" in str(wire["messages"])
        assert "temperature" not in wire
    original, repair = [req.kwargs["json"] for req in requests]
    assert original["thinking"] == {"type": "enabled"} and original["reasoning_effort"] == "low"
    assert original["max_tokens"] == 980
    assert repair["thinking"] == {"type": "disabled"} and "reasoning_effort" not in repair
    usage = runtime.usage()
    assert usage.measured_tokens == 360 and usage.totals.invocation_count == 2
    assert usage.totals.cached_input_tokens == 57 and usage.totals.reasoning_tokens == 120
    assert usage.totals.estimated_cost_inr is None and usage.totals.retry_count == 1
    assert all(item.provider == "deepseek" for item in usage.invocations)
    assert "private-transient" not in usage.model_dump_json()


@pytest.mark.parametrize("failure,attempts", [
    # A sent timeout without usage consumes the reservation. A second complete
    # specialist draft cannot fit in the remaining technical allowance.
    (httpx.ReadTimeout("private"), 1), (httpx.Response(429, headers={"Retry-After": "0"}), 2),
    (httpx.Response(401, text="direct-key"), 1), (httpx.Response(403), 1),
])
def test_direct_retry_budget(failure, attempts):
    c = direct()
    runtime = WorkflowExecution(c, ProviderGate(c))
    with patch("app.core.llm._client") as client, runtime.active(), runtime.agent():
        client.return_value.post.side_effect = [failure, reply(VALID)]
        result, errors = managed_draft(c)
    assert runtime.usage().llm_calls == client.return_value.post.call_count == attempts
    assert (result is not None) == (attempts == 2)
    assert "direct-key" not in str((result, errors))


def test_direct_multiturn_tools_on_pro_are_transient():
    c = direct(deepseek_role_models={"fundamental": "deepseek-v4-pro"},
               deepseek_stages={"tool_selection": {"effort": "low", "max_tokens": 1200}})
    calls = [call("a", "financial_data", ticker="AAPL", frequency="quarterly"),
             call("b", "market_data", ticker="MSFT")]
    with patch("app.core.llm._client") as client:
        client.return_value.post.side_effect = [reply(calls=calls, finish="tool_calls"), reply("READY"),
            reply('{"claims":[{"statement":"Earnings were reported","evidence_ids":["ev-fin-quarterly"]}]}')]
        result, _ = run_specialist(FUNDAMENTAL_SPEC, _brief(), settings=c, tools=_mock_tools())
    first, observation, final = [req.kwargs["json"] for req in client.return_value.post.call_args_list]
    assert first["model"] == final["model"] == "deepseek-v4-pro"
    assert first["tools"] and first["thinking"]["type"] == "enabled"
    assert observation["messages"][-3]["reasoning_content"] == "private-transient"
    assert [msg["tool_call_id"] for msg in observation["messages"][-2:]] == ["a", "b"]
    assert result.claims and "private-transient" not in json.dumps(final) + result.model_dump_json()
