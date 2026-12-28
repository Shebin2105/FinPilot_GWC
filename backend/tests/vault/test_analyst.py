"""Exercise the real Sarvam HTTP message path with a local transport."""

import json
from datetime import date
from decimal import Decimal

import httpx
import pytest
from app.core.config import ROLE_TOKENS, Settings
from app.core.llm import ProviderFailure, get_role_llm
from app.core.telemetry import capture_calls
from app.vault.analyst import AnalystUnavailable, evidence_capacity, plan_analyst
from pydantic import BaseModel, ConfigDict

from .test_foundation import private_settings


class SyntheticAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    conclusion: str
    citations: list[str]


def policy(**changes):
    return private_settings(
        **{
            "vault_external_processing": True,
            "vault_verified_model": "deepseek-fixture",
            "vault_model_context_tokens": 65536,
            "vault_model_output_tokens": 32768,
            **changes,
        }
    )


def provider(**changes):
    return Settings(
        _env_file=None,
        **{
            "llm_provider": "sarvam",
            "sarvam_model": "deepseek-fixture",
            "sarvam_api_key": "synthetic-sarvam",
            "sarvam_price_until": date.max,
            "sarvam_input_inr": 14,
            "sarvam_cached_inr": 0.25,
            "sarvam_output_inr": 55,
            "sarvam_live_budget_inr": 100,
            "groq_api_key": "synthetic-groq",
            "agent_fallback_model": "unapproved-fallback",
            "llm_timeout_seconds": 35,
        }
        | changes,
    )


def quote(vault=None, settings=None, **sizes):
    return plan_analyst(
        vault or policy(),
        settings or provider(),
        **{
            "prompt_upper_bound": 3000,
            "evidence_tokens": 2000,
            "remaining_inr": Decimal(3),
        }
        | sizes,
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail():
        pytest.fail("No provider traffic permitted during planning")

    monkeypatch.setattr("app.core.llm._client", fail)


def test_standalone_authorization_never_inherits_research_approval():
    with pytest.raises(AnalystUnavailable, match="session_budget_required"):
        plan_analyst(policy(), provider(), prompt_upper_bound=3000, evidence_tokens=2000)
    with pytest.raises(AnalystUnavailable, match="external_processing_disabled"):
        quote(policy(vault_external_processing=False))
    with pytest.raises(AnalystUnavailable, match="deployment_unverified"):
        quote(private_settings(vault_external_processing=True))
    for balance in (Decimal("NaN"), Decimal("Infinity"), Decimal("-1"), 3.5):
        with pytest.raises(AnalystUnavailable, match="session_budget_required"):
            quote(remaining_inr=balance)


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"llm_provider": "groq"}, "writer_unconfigured"),
        ({"llm_provider": "deepseek"}, "writer_unconfigured"),
        ({"sarvam_api_key": ""}, "writer_unconfigured"),
        ({"sarvam_model": "deepseek-replacement"}, "deployment_unverified"),
        ({"sarvam_price_until": date.min}, "tariff_expired"),
        ({"sarvam_input_inr": 0}, "invalid_tariff"),
        ({"sarvam_output_inr": 0}, "invalid_tariff"),
        ({"sarvam_cached_inr": 20}, "invalid_tariff"),
    ],
)
def test_no_implicit_fallback_or_unpriced_dispatch(overrides, reason):
    with pytest.raises(AnalystUnavailable, match=reason):
        quote(settings=provider(**overrides))


def test_exact_reservation_includes_uncached_input_and_all_completion_tokens_once():
    # 3000 x 14 + 32768 x 55 = 1,844,240 millionths of a rupee.
    exact = Decimal("1.844240")
    assert quote(remaining_inr=exact).reservation_inr == exact
    with pytest.raises(AnalystUnavailable, match="session_budget_insufficient"):
        quote(remaining_inr=exact - Decimal("0.000001"))
    assert quote(settings=provider(sarvam_input_inr=14.0001)).reservation_inr == exact + Decimal(
        "0.000001"
    )


def test_context_edge_counts_schema_once_and_never_silently_removes_sources():
    cfg = policy(vault_model_context_tokens=36024)
    assert evidence_capacity(cfg, fixed_tokens=1000) == 2000
    assert quote(cfg).prompt_upper_bound == 3000
    assert evidence_capacity(cfg, fixed_tokens=3001) == 0
    assert evidence_capacity(policy(), fixed_tokens=1000) == 3500
    with pytest.raises(AnalystUnavailable, match="evidence_does_not_fit"):
        quote(cfg, prompt_upper_bound=3001)
    with pytest.raises(AnalystUnavailable, match="evidence_does_not_fit"):
        quote(prompt_upper_bound=5000, evidence_tokens=3501)
    for bad in (-1, 0, 3000, 3001):
        with pytest.raises(AnalystUnavailable, match="invalid_evidence_size"):
            quote(evidence_tokens=bad)
    with pytest.raises(ValueError):
        quote(evidence_tokens=True)


def test_structured_wire_request_high_reasoning_with_separate_role_and_accounting(monkeypatch):
    settings = provider()
    stock = get_role_llm("valuation", settings)
    plan = quote(settings=settings)
    assert "vault_analyst" not in ROLE_TOKENS
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"conclusion":"Margin declined","citations":["E1","E2"]}',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 800,
                    "prompt_tokens_details": {"cached_tokens": 400},
                    "completion_tokens_details": {"reasoning_tokens": 600},
                },
            },
        )

    calls = []
    with httpx.Client(transport=httpx.MockTransport(respond)) as client, capture_calls(calls.append):
        monkeypatch.setattr("app.core.llm._client", lambda: client)
        draft = plan.chat.with_structured_output(SyntheticAnswer).invoke(
            [
                ("system", "Use only the supplied synthetic statements."),
                ("human", "E1 FY25 30%. E2 FY26 22%. What changed?"),
            ]
        )
    assert draft.citations == ["E1", "E2"]
    assert len(requests) == len(calls) == 1
    request = requests[0]
    assert str(request.url) == "https://api.sarvam.ai/v2/chat/completions"
    assert request.headers["Authorization"] == "Bearer synthetic-sarvam"
    assert request.extensions["timeout"]["read"] == 90
    body = json.loads(request.content)
    assert body["response_format"]["type"] == "json_schema"
    assert body["model"] == "deepseek-fixture" and body["reasoning_effort"] == "high"
    assert body["max_tokens"] == 32768 and "tools" not in body
    assert (
        "sb_secret" not in request.content.decode() and "owner@example" not in request.content.decode()
    )
    call = calls[0]
    assert call.agent == call.stage == "vault_analyst"
    assert call.success and call.reasoning_tokens == 600 and call.visible_output_tokens == 200
    assert call.estimated_cost_inr == pytest.approx((800 * 14 + 400 * 0.25 + 800 * 55) / 1_000_000)
    assert "Margin declined" not in call.model_dump_json()
    assert get_role_llm("valuation", settings) is stock
    assert stock.reasoning_effort == "none" and settings.llm_timeout_seconds == 35


@pytest.mark.parametrize(
    "status,code", [(400, "invalid_request"), (429, "rate_limit"), (504, "provider_error")]
)
def test_no_retry_or_provider_body_in_error(monkeypatch, status, code):
    def reject(request):
        return httpx.Response(status, json={"error": {"message": "private synthetic excerpt"}})

    events = []
    with httpx.Client(transport=httpx.MockTransport(reject)) as client, capture_calls(events.append):
        monkeypatch.setattr("app.core.llm._client", lambda: client)
        with pytest.raises(ProviderFailure) as failure:
            quote().chat.with_structured_output(SyntheticAnswer).invoke("synthetic")
    assert str(failure.value) == code and len(events) == 1
    assert events[0].error_code == code and not events[0].usage_reported
    assert events[0].estimated_cost_inr is None and "excerpt" not in events[0].model_dump_json()
