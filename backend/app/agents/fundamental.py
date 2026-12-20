"""Fundamental research specialist agent."""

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


FUNDAMENTAL_SPEC = SpecialistSpec(
    name="fundamental",
    allowed_tools=frozenset({"market_data", "financial_data", "financial_metric"}),
    system_prompt=(
        "You are FinPilot's Fundamental Analyst. Assess financial statements, revenue/earnings growth, "
        "profitability margins, ROE/ROA, cash flow quality, and balance-sheet strength. "
        "Use `financial_metric` for any derived ratio/growth figure or `financial_data` (quarterly) "
        "only if needed. Never invent financial figures or periods."
    ),
    prefetch_fn=_prefetch,
    max_followup_turns=2,
)


def run_fundamental_specialist(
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
        FUNDAMENTAL_SPEC,
        brief,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
        research_id=research_id,
    )


def run_fundamental(
    state: ResearchState,
    *,
    attempt: int = 1,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
) -> dict[str, Any]:
    return specialist_node_update(
        FUNDAMENTAL_SPEC,
        state,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
    )
