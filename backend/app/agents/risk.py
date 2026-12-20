"""Risk research specialist agent."""

from collections.abc import Callable
from typing import Any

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
    return [
        ("market_data", {"ticker": brief.ticker}),
        ("financial_data", {"ticker": brief.ticker, "frequency": "annual"}),
        ("historical_prices", {"ticker": brief.ticker, "start": h_start, "end": h_end}),
        ("news_search", {"ticker": brief.ticker, "start": n_start, "end": n_end}),
    ]


RISK_SPEC = SpecialistSpec(
    name="risk",
    allowed_tools=frozenset(
        {"market_data", "financial_data", "historical_prices", "news_search", "financial_metric"}
    ),
    system_prompt=(
        "You are FinPilot's Risk Analyst. Identify financial (leverage, liquidity, coverage), "
        "market (volatility, drawdown), business (demand, competition and concentration), operational "
        "(delivery, supply chain and continuity), and regulatory risks grounded strictly in "
        "retrieved statements, price range/history, and recent news. Set risk_category on specific findings. "
        "Mark unevidenced categories as unavailable. Use `financial_metric` for "
        "leverage/coverage ratios if needed. Document missing disclosures clearly."
    ),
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
