"""Shared execution, date scoping, and prompt packing for research tools."""

from _thread import LockType
from datetime import date, datetime, timezone
import json
import re
from time import monotonic
from threading import Lock
from typing import Any

from app.agents.guardrails import (
    AgentBudget, canonical_call_key, execute_guarded_tool, log_agent_event, make_error,
    wrap_untrusted,
)
from app.core.config import Settings
from app.core.execution import execution_context, record_control
from app.models.orchestration import DecisionSummary, ResearchGap
from app.models.schemas import EvidenceConflict, ResearchError


def unrequested_fiscal_year(detail: str, requested: str, cutoff_year: int) -> bool:
    """Ignore provider gaps in old fiscal years unless the research scope includes them."""
    horizon = re.search(r"\b(\d+)\s*[- ]?years?\b", requested, re.I)
    earliest = cutoff_year - (int(horizon.group(1)) if horizon else 2)
    years = [int(year) for year in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", detail)]
    return any(year < earliest and str(year) not in requested for year in years) and bool(
        re.search(r"\b(?:FY\s*\d|\d{4}-\d\d-\d\d|fiscal year)", detail, re.I)
    )


def think_tool(
    agent: str,
    evidence_ids: list[str],
    gaps: list[ResearchGap],
    conflicts: list[EvidenceConflict],
    *,
    can_research: bool,
    planning: list[str] | None = None,
) -> DecisionSummary:
    """Return an auditable action from available evidence and open requirements."""
    record_control(agent, "think_tool")
    if planning:
        return DecisionSummary(agent=agent, action="continue", requirements=list(dict.fromkeys(planning))[:5],
                               evidence_ids=evidence_ids[:8])
    open_items = [gap.detail for gap in gaps] + [conflict.description for conflict in conflicts]
    target = next((gap for gap in gaps if gap.actionable), None)
    if can_research and (not evidence_ids or any(gap.actionable for gap in gaps) or conflicts):
        action = "follow_up" if agent == "supervisor" else "continue"
    else:
        action = "finish_partial" if open_items or not evidence_ids else "finish"
    return DecisionSummary(
        agent=agent, action=action, requirements=list(dict.fromkeys(open_items))[:5],
        target=target.specialist if target and action in {"follow_up", "continue"} else None,
        evidence_ids=list(dict.fromkeys([*(target.evidence_ids if target else []), *evidence_ids]))[:8],
    )


class SessionToolCache:
    """Share raw provider responses without fetching the same key concurrently."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._expires: dict[str, float] = {}
        self._key_locks: dict[str, LockType] = {}

    def key_lock(self, key: str) -> LockType:
        with self._lock:
            return self._key_locks.setdefault(key, Lock())

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            if monotonic() >= self._expires.get(key, 0):
                return None
            return self._entries.get(key)

    def set(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = value
            self._expires[key] = monotonic() + (180 if value.get("data") else 5)


ToolCache = SessionToolCache | dict[str, dict[str, Any]]


def run_cached_tool(
    tool_map: dict[str, Any], allowlist: frozenset[str], name: str, args: dict[str, Any],
    budget: AgentBudget, config: Settings, cache: ToolCache | None, *, scope: str = "",
) -> tuple[dict[str, Any] | None, ResearchError | None]:
    key = canonical_call_key(name, args)
    cache_key = f"{scope}:{key}" if scope else key
    stage = budget.agent

    def retrieve():
        if (
            cache is not None and not budget.is_timed_out()
            and name in allowlist and name in tool_map and key not in budget.seen_calls
        ):
            cached = cache.get(cache_key)
            if cached is not None:
                budget.seen_calls.add(key)
                if execution := execution_context.get():
                    execution.record_cache_hit(stage, name)
                log_agent_event(stage, "tool_cache_hit", config=config, research_id=budget.research_id, tool=name)
                return cached, None
        payload, error = execute_guarded_tool(tool_map, allowlist, name, args, budget, stage=stage, config=config)
        if cache is not None and payload is not None and (payload.get("data") or not payload.get("errors")):
            if isinstance(cache, SessionToolCache):
                cache.set(cache_key, payload)
            else:
                cache[cache_key] = payload
        return payload, error

    if not isinstance(cache, SessionToolCache) or name not in allowlist or name not in tool_map:
        return retrieve()
    lock = cache.key_lock(cache_key)
    if not lock.acquire(timeout=max(0, budget.remaining_seconds())):
        return None, make_error(stage, "timeout", "Timed out waiting for a shared tool result", config=config)
    try:
        return retrieve()
    finally:
        lock.release()


def observation_date(value: Any) -> date | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).date() if value.tzinfo else value.date()
    return value if isinstance(value, date) else None


def scope_tool_payload(name: str, payload: dict[str, Any], ticker: str, as_of: date,
                       *, frequency: str | None = None) -> dict[str, Any]:
    """Keep financial observations supported by the requested security and date."""
    if name not in {"valuation_recovery", "valuation_benchmarks", "market_data", "financial_data", "news_search", "tavily_search", "company_inv_rel", "historical_prices", "technical_indicators"}:
        return payload
    historical = as_of < date.today()
    raw_evidence = {
        ev["evidence_id"]: ev for ev in payload.get("evidence") or []
        if isinstance(ev, dict) and isinstance(ev.get("evidence_id"), str)
    }
    rows, evidence = [], []
    excluded = False
    retained_ids = set()
    for row in payload.get("data") or []:
        if not isinstance(row, dict) or str(row.get("ticker", "")).strip().upper() != ticker:
            excluded = True
            continue
        record = raw_evidence.get(row.get("evidence_id"))
        if record is None:
            excluded = True
            continue
        source = record.get("source")
        if not isinstance(source, dict) or source.get("listing") not in (None, ticker):
            excluded = True
            continue
        release = observation_date(source.get("published_on"))
        if release and release >= as_of:
            excluded = True
            continue
        period = record.get("period")
        if period is not None and not isinstance(period, dict):
            excluded = True
            continue
        if name == "financial_data" and frequency and (
            row.get("frequency") not in (None, frequency)
            or (period or {}).get("label") not in (None, frequency)
            or any(not isinstance(p, dict) or not isinstance(p.get("period"), dict)
                   or p["period"].get("label") != frequency
                   for p in record.get("observations") or [])
        ):
            excluded = True
            continue
        published = observation_date(row.get("published_at")) or (
            observation_date(source.get("published_at")) if isinstance(source, dict) else None
        )
        period_end = observation_date(row.get("end")) or (
            observation_date(period.get("end")) if isinstance(period, dict) else None
        )
        if any(day is not None and day > as_of for day in (
            published, period_end, observation_date(source.get("published_at")),
            observation_date((period or {}).get("end")),
        )):
            excluded = True
            continue
        if (
            (name == "valuation_benchmarks" and historical)
            or (name == "financial_data" and historical and ((published is None and release is None) or period_end is None))
            or (name in {"news_search", "tavily_search", "company_inv_rel"} and historical and published is None and release is None)
            or (name == "technical_indicators" and historical and period_end is None)
            or (name == "historical_prices" and any(
                not isinstance(bar, dict) or (day := observation_date(bar.get("date"))) is None or day > as_of
                for bar in row.get("bars") or []
            ))
        ):
            excluded = True
            continue
        if name == "market_data":
            quote_day = observation_date(row.get("as_of"))
            omit = {"market_cap", "volume", "multiples"} if historical else set()
            if (row.get("session_status") == "unconfirmed" or (historical and quote_day is None)
                    or (quote_day is not None and quote_day > as_of)):
                omit.update(("multiples", "price", "as_of", "timing", "delay_minutes", "market_cap", "volume"))
            if omit.intersection(row):
                excluded |= any(row.get(key) is not None for key in omit - {"timing", "delay_minutes"})
                row = {key: value for key, value in row.items() if key not in omit}
                if not any(row.get(key) is not None for key in ("company", "exchange", "currency", "price")):
                    continue
                record = {**record, "observation": f"{ticker} security profile and eligible quote data"}
                record["observations"] = [] if "price" in omit else [
                    obs for obs in record.get("observations", [])
                    if not historical or obs.get("metric") == "Quote price"
                ]
        rows.append(dict(row))
        if record["evidence_id"] not in retained_ids:
            evidence.append(record)
            retained_ids.add(record["evidence_id"])

    unavailable = list(payload.get("unavailable_data") or [])
    if excluded:
        unavailable.append({
            "item": name,
            "reason": f"Excluded data outside {ticker} or without verified availability by {as_of.isoformat()}",
        })
    return {**payload, "data": rows, "evidence": evidence, "unavailable_data": unavailable}


def _technical_context(batches: list[dict[str, Any]], max_chars: int):
    """Prioritize citable indicator and closing-price inputs over optional quote metadata.

    Project into smaller whole rows before packing. Never invent an ID or put an
    omitted record into the set of references the draft is allowed to use.
    """
    compact = []
    for batch in batches:
        tool = batch["tool"]
        rows = []
        for row in batch["data"]:
            if tool == "historical_prices" and "last_bar" in row:
                projected = {k: row[k] for k in ("evidence_id", "currency", "bar_count") if k in row}
                for field in ("first_bar", "last_bar"):
                    bar = row.get(field) or {}
                    projected[field] = {k: bar[k] for k in ("date", "close") if k in bar}
                rows.append(projected)
            elif tool == "technical_indicators" and not row.get("benchmark"):
                projected = {k: row[k] for k in ("evidence_id", "currency", "end") if k in row}
                keys = ["sma20", "ema20", "rsi14", "histogram", "volume_change"]
                if max_chars >= 1200:
                    keys += ["macd", "signal", "support", "resistance", "annual_volatility", "max_drawdown"]
                projected["metrics"] = {k: (row.get("metrics") or {})[k] for k in keys
                                        if (row.get("metrics") or {}).get(k) is not None}
                projected["units"] = {k:v for k,v in (row.get("units") or {}).items()
                                      if k in projected["metrics"] or k == "price_indicators"}
                rows.append(projected)
            else:
                rows.append(row)
        compact.append({"tool": tool, "data": rows})
    # The general packer visits the last batch first for each row.
    priority = {"technical_indicators": 2, "historical_prices": 1}
    return sorted(compact, key=lambda batch: priority.get(batch["tool"], 0))


def pack_tool_context(batches: list[dict[str, Any]], max_chars: int, *, role: str = "") -> tuple[str, set[str]]:
    """Fit whole rows across tools, giving each tool a turn before adding more rows."""
    def encode(value):
        return json.dumps(value, default=str, separators=(",", ":"))

    if role == "technical" and max_chars <= 3200:
        batches = _technical_context(batches, max_chars)
    packed = []
    for batch in batches:
        header = {**batch, "data": []}
        if len(encode([*packed, header])) > max_chars:
            header = {"tool": batch.get("tool"), "data": []}
        if len(encode([*packed, header])) > max_chars:
            break
        packed.append(header)

    evidence_ids = set()
    for index in range(max((len(batch["data"]) for batch in batches), default=0)):
        for batch, target in reversed(list(zip(batches, packed))):
            if index >= len(batch["data"]):
                continue
            row = batch["data"][index]
            target["data"].append(row)
            if len(encode(packed)) > max_chars:
                target["data"].pop()
            elif isinstance(row.get("evidence_id"), str):
                evidence_ids.add(row["evidence_id"])
    return encode(packed), evidence_ids


def fence_tool_context(content: str) -> str:
    # The JSON packer already enforces a size limit. Fencing must preserve complete rows.
    return wrap_untrusted("tool_output", content, max_chars=len(content))
