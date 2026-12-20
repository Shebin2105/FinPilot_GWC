"""Valuation research specialist agent."""

from collections.abc import Callable
from typing import Any

from app.agents.specialist_base import (
    SpecialistSpec,
    ToolCache,
    run_specialist,
    specialist_node_update,
)
from app.core.config import Settings
from app.models.schemas import AgentUsageRecord, ResearchBrief, SpecialistOutput
from app.workflow.state import ResearchState


def _prefetch(brief: ResearchBrief) -> list[tuple[str, dict[str, Any]]]:
    return [
        ("market_data", {"ticker": brief.ticker}),
        ("financial_data", {"ticker": brief.ticker, "frequency": "annual"}),
    ]


VALUATION_SPEC = SpecialistSpec(
    name="valuation",
    allowed_tools=frozenset({"market_data", "financial_data", "financial_metric", "dcf"}),
    system_prompt=(
        "You are FinPilot's Valuation Analyst. Evaluate valuation multiples (P/E, EV multiples) "
        "and intrinsic value using deterministic tools (`financial_metric`, `dcf`). "
        "State every DCF input, currency unit, discount rate, and terminal growth assumption explicitly. "
        "Set cash_flow_basis=fcff only for unlevered flows discounted at WACC, or fcfe for equity flows "
        "discounted at cost of equity. Never compare enterprise value with market cap or share price. "
        "Never perform mental arithmetic for valuation numbers or fabricate fair values."
    ),
    prefetch_fn=_prefetch,
    max_followup_turns=2,
)


def run_valuation_specialist(
    brief: ResearchBrief,
    *,
    attempt: int = 1,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
    research_id: str | None = None,
) -> tuple[SpecialistOutput, AgentUsageRecord]:
    return run_specialist(
        VALUATION_SPEC,
        brief,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
        research_id=research_id,
    )


def run_valuation(
    state: ResearchState,
    *,
    attempt: int = 1,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
) -> dict[str, Any]:
    return specialist_node_update(
        VALUATION_SPEC,
        state,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
    )
