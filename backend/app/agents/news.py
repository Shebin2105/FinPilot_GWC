"""News and catalyst research specialist agent."""

from collections.abc import Callable
from typing import Any

from app.agents.specialist_base import (
    SpecialistSpec,
    ToolCache,
    news_window,
    run_specialist,
    specialist_node_update,
)
from app.core.config import Settings
from app.models.schemas import AgentUsageRecord, ResearchBrief, SpecialistOutput
from app.workflow.state import ResearchState


def _prefetch(brief: ResearchBrief) -> list[tuple[str, dict[str, Any]]]:
    start, end = news_window(brief, days=30)
    return [
        ("market_data", {"ticker": brief.ticker}),
        ("news_search", {"ticker": brief.ticker, "start": start, "end": end}),
    ]


NEWS_SPEC = SpecialistSpec(
    name="news",
    allowed_tools=frozenset({"market_data", "news_search"}),
    system_prompt=(
        "You are FinPilot's News & Catalyst Analyst. Summarize recent verified developments, "
        "directional sentiment, and near-term catalysts/headwinds strictly from retrieved news items. "
        "Flag coverage gaps clearly if few or no recent items were returned. Never invent headlines or URLs."
    ),
    prefetch_fn=_prefetch,
    # Both permitted tools are prefetched deterministically to conserve free-tier tokens.
    allow_followup_tools=False,
    max_followup_turns=0,
)


def run_news_specialist(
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
        NEWS_SPEC,
        brief,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
        research_id=research_id,
    )


def run_news(
    state: ResearchState,
    *,
    attempt: int = 1,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
) -> dict[str, Any]:
    return specialist_node_update(
        NEWS_SPEC,
        state,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
    )
