"""Local preflight for the standalone document analyst. No network or job side effects."""

from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal

from app.core.config import Settings
from app.core.llm import ManagedChat, sarvam_chat
from app.core.telemetry import estimate_charge
from app.vault.config import VaultSettings


class AnalystUnavailable(Exception):
    """Safe reason for falling back to local evidence before model dispatch."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class AnalystPlan:
    """A quote for one request. The session ledger must reserve it before use."""

    chat: ManagedChat = field(repr=False, compare=False)
    prompt_upper_bound: int
    reservation_inr: Decimal


def evidence_capacity(policy: VaultSettings, *, fixed_tokens: int) -> int:
    """Budget the question, schema and message framing once, outside the excerpts."""
    if type(fixed_tokens) is not int or fixed_tokens <= 0:
        raise ValueError("Expected positive framing and question size")
    room = (
        policy.vault_model_context_tokens
        - policy.vault_model_output_tokens
        - policy.vault_context_headroom_tokens
        - fixed_tokens
    )
    return max(0, min(room, policy.vault_evidence_token_cap))


def plan_analyst(
    policy: VaultSettings,
    provider: Settings,
    *,
    prompt_upper_bound: int,
    evidence_tokens: int,
    remaining_inr: Decimal = Decimal(0),
) -> AnalystPlan:
    """Quote a complete, serialized prompt against a server-side session balance.

    Token estimates include framing and schema. Reasoning shares the provider's
    completion allowance. Never shrink a complete bundle to fit a role budget.
    No request, retry or debit takes place here.
    """
    if not (policy.finpilot_auth_enabled and policy.vault_enabled and policy.vault_external_processing):
        raise AnalystUnavailable("external_processing_disabled")
    if not isinstance(remaining_inr, Decimal) or not remaining_inr.is_finite() or remaining_inr <= 0:
        raise AnalystUnavailable("session_budget_required")
    if provider.llm_provider != "sarvam" or not provider.sarvam_api_key.get_secret_value().strip():
        raise AnalystUnavailable("writer_unconfigured")
    if (
        policy.vault_verified_model != provider.sarvam_model
        or not provider.sarvam_model.lower().startswith("deepseek")
    ):
        raise AnalystUnavailable("deployment_unverified")
    if type(prompt_upper_bound) is not int or type(evidence_tokens) is not int:
        raise ValueError("Token counts must be integers")
    if not 0 < evidence_tokens < prompt_upper_bound:
        raise AnalystUnavailable("invalid_evidence_size")
    capacity = evidence_capacity(policy, fixed_tokens=prompt_upper_bound - evidence_tokens)
    if evidence_tokens > capacity:
        raise AnalystUnavailable("evidence_does_not_fit")

    # Do not anticipate a cache hit. Also guard against a misconfigured cached
    # rate that would make an all-uncached estimate lower than the maximum.
    if (
        provider.sarvam_input_inr <= 0
        or provider.sarvam_output_inr <= 0
        or provider.sarvam_cached_inr > provider.sarvam_input_inr
    ):
        raise AnalystUnavailable("invalid_tariff")
    cost = estimate_charge(provider, prompt_upper_bound, 0, policy.vault_model_output_tokens)
    if cost is None:
        raise AnalystUnavailable("tariff_expired")
    reserve = cost.quantize(Decimal("0.000001"), rounding=ROUND_CEILING)
    if reserve > remaining_inr:
        raise AnalystUnavailable("session_budget_insufficient")

    # Do not enter the stock role router, its fallback chain or its reservation pool.
    config = provider.model_copy(update={"llm_timeout_seconds": policy.vault_analyst_timeout_seconds})
    chat = sarvam_chat(
        config,
        role="vault_analyst",
        stage="vault_analyst",
        max_tokens=policy.vault_model_output_tokens,
        effort="high",
    )
    return AnalystPlan(chat=chat, prompt_upper_bound=prompt_upper_bound, reservation_inr=reserve)
