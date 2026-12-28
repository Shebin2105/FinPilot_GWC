"""Valuation research specialist agent."""

from collections.abc import Callable
from typing import Any

from app.agents.prompts import ROLES
from app.agents.specialist_base import (
    SpecialistSpec,
    ToolCache,
    run_specialist,
    specialist_node_update,
)
from app.core.config import Settings
from app.models.schemas import AgentUsageRecord, ResearchBrief, SpecialistOutput
from app.workflow.state import ResearchState
from app.workflow.sectors import profile


def _prefetch(brief: ResearchBrief) -> list[tuple[str, dict[str, Any]]]:
    sector = profile(brief)
    periods = ("annual", "quarterly") if sector and sector.name in {"Banking", "NBFC"} else ("annual",)
    return [
        ("market_data", {"ticker": brief.ticker}),
        *(("financial_data", {"ticker": brief.ticker, "frequency": period}) for period in periods),
    ]


VALUATION_SPEC = SpecialistSpec(
    name="valuation",
    allowed_tools=ROLES["valuation"].tools,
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
