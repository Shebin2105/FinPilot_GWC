"""Risk research specialist agent."""

from collections.abc import Callable
from typing import Any

from app.agents.prompts import ROLES
from app.agents.specialist_base import (
    SpecialistSpec,
    ToolCache,
    history_window,
    news_window,
    run_specialist,
    specialist_node_update,
)
from app.core.config import Settings
from app.models.schemas import AgentUsageRecord, ResearchBrief, SpecialistOutput
from app.workflow.state import ResearchState


def _prefetch(brief: ResearchBrief) -> list[tuple[str, dict[str, Any]]]:
    h_start, h_end = history_window(brief)
    n_start, n_end = news_window(brief, days=30)
    requirements = [r for r in brief.checklist if r.owner == "risk"]
    market = any(r.frequency == "daily" for r in requirements)
    frequencies = list(dict.fromkeys(r.frequency for r in requirements if r.frequency in {"annual", "quarterly"}))
    statements = [("financial_data", {"ticker": brief.ticker, "frequency": f}) for f in frequencies or ["annual"]]
    if frequencies and all(r.frequency in frequencies and r.owner == "risk" for r in brief.checklist):
        return statements
    window = {"ticker": brief.ticker, "start": h_start, "end": h_end}
    if market and all(r.owner == "risk" and r.frequency == "daily" for r in brief.checklist):
        return [("historical_prices", window), ("technical_indicators", window)]
    return [
        ("market_data", {"ticker": brief.ticker}),
        *statements,
        ("historical_prices", window),
        *([("technical_indicators", window)] if market else []),
        ("news_search", {"ticker": brief.ticker, "start": n_start, "end": n_end}),
    ]


RISK_SPEC = SpecialistSpec(
    name="risk",
    allowed_tools=ROLES["risk"].tools,
    prefetch_fn=_prefetch,
    max_followup_turns=1,
)


def run_risk_specialist(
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
        RISK_SPEC,
        brief,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
        research_id=research_id,
    )


def run_risk(
    state: ResearchState,
    *,
    attempt: int = 1,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    tools: list[Any] | None = None,
    tool_cache: ToolCache | None = None,
) -> dict[str, Any]:
    return specialist_node_update(
        RISK_SPEC,
        state,
        attempt=attempt,
        settings=settings,
        llm_factory=llm_factory,
        tools=tools,
        tool_cache=tool_cache,
    )
