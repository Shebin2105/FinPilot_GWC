"""Technical analysis specialist agent."""

from collections.abc import Callable
from typing import Any

from app.agents.specialist_base import (
    SpecialistSpec,
    ToolCache,
    history_window,
    run_specialist,
    specialist_node_update,
)
from app.core.config import Settings
from app.models.schemas import AgentUsageRecord, ResearchBrief, SpecialistOutput
from app.workflow.state import ResearchState


def _prefetch(brief: ResearchBrief) -> list[tuple[str, dict[str, Any]]]:
    start, end = history_window(brief)
    return [
        ("market_data", {"ticker": brief.ticker}),
        ("historical_prices", {"ticker": brief.ticker, "start": start, "end": end}),
        ("technical_indicators", {"ticker": brief.ticker, "start": start, "end": end}),
    ]


TECHNICAL_SPEC = SpecialistSpec(
    name="technical",
    allowed_tools=frozenset(
        {"market_data", "historical_prices", "technical_indicators", "financial_metric"}
    ),
    system_prompt=(
        "You are FinPilot's Technical Analyst. Evaluate price trend, support/resistance context, "
        "volume behavior, and indicators (SMA, EMA, RSI, MACD) strictly from tool outputs. "
        "Use `financial_metric` for return/CAGR if needed. Never invent price levels or signals."
    ),
    prefetch_fn=_prefetch,
    max_followup_turns=1,
)


def run_technical_specialist(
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
        TECHNICAL_SPEC,
        brief,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
        research_id=research_id,
    )


def run_technical(
    state: ResearchState,
    *,
    attempt: int = 1,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
) -> dict[str, Any]:
    return specialist_node_update(
        TECHNICAL_SPEC,
        state,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
    )
