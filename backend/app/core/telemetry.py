"""Content-free accounting for individual provider requests."""
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from app.core.config import Settings


class Invocation(BaseModel):
    task_id: str | None = None
    budget_bucket: str | None = None
    # Older reports and unbudgeted intake calls may omit these diagnostics.
    role_tokens_before: int | None = None
    estimated_input_tokens: int | None = None
    granted_output_tokens: int | None = None
    model_config = ConfigDict(frozen=True)
    agent: str
    provider: str
    model: str
    stage: str = ""
    reasoning_effort: str | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_reported: bool = False
    visible_output_tokens: int | None = None
    latency_ms: float = 0
    tool_calls: int = 0
    retry_count: int = 0
    finish_reason: str | None = None
    estimated_cost_inr: float | None = None
    success: bool = True
    error_code: str | None = None
    usage_reported: bool = False


_observers: ContextVar[tuple[Callable[[Invocation], None], ...]] = ContextVar("observers", default=())
retry_index: ContextVar[int] = ContextVar("retry_index", default=0)


@contextmanager
def capture_calls(callback: Callable[[Invocation], None]):
    token = _observers.set((*_observers.get(), callback))
    try:
        yield
    finally:
        _observers.reset(token)


def emit(record: Invocation):
    for observer in _observers.get():
        observer(record)


def estimate_charge(config: Settings, inputs: int, cached: int, outputs: int) -> Decimal | None:
    """Use the same dated INR tariff for preflight reservations and metered calls."""
    if config.llm_provider != "sarvam" or datetime.now(ZoneInfo("Asia/Kolkata")).date() > config.sarvam_price_until:
        return None
    if not 0 <= cached <= inputs or outputs < 0:
        return None
    cost = ((inputs - cached) * Decimal(str(config.sarvam_input_inr))
            + cached * Decimal(str(config.sarvam_cached_inr))
            + outputs * Decimal(str(config.sarvam_output_inr)))
    return cost / 1_000_000


def estimate(config: Settings, inputs: int, cached: int, outputs: int) -> float | None:
    """Keep the numeric field used in existing job and report JSON."""
    cost = estimate_charge(config, inputs, cached, outputs)
    return float(cost) if cost is not None else None


def usage_fields(config: Settings, usage: dict) -> dict:
    inputs = int(usage.get("prompt_tokens") or 0)
    outputs = int(usage.get("completion_tokens") or 0)
    prompt_details = usage.get("prompt_tokens_details") or {}
    details = usage.get("completion_tokens_details") or {}
    # DeepSeek reports cache hits separately. Never add this subset to the input total.
    cached = prompt_details.get("cached_tokens")
    if config.llm_provider == "deepseek" or cached is None:
        cached = usage.get("prompt_cache_hit_tokens", cached)
    cached = int(cached or 0)
    reasoning = details.get("reasoning_tokens", usage.get("reasoning_tokens"))
    reported = usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None
    return dict(input_tokens=inputs, cached_input_tokens=cached, output_tokens=outputs,
                reasoning_tokens=int(reasoning or 0), reasoning_reported=reasoning is not None,
                usage_reported=reported,
                visible_output_tokens=outputs-int(reasoning) if reported and reasoning is not None
                and 0 <= int(reasoning) <= outputs else None,
                # Direct DeepSeek bills USD with a time-based tariff. No inferred INR conversion.
                estimated_cost_inr=estimate(config, inputs, cached, outputs) if reported else None)
