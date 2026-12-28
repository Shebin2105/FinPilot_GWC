"""Shared workflow admission, provider pacing and deadline enforcement."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
from threading import BoundedSemaphore, Event, Lock
from time import monotonic
from typing import Any, TypeVar

from app.core.config import GLOBAL_TOKEN_LIMIT, INTAKE_ROLES, ROLE_TOKENS, Settings
from app.core.llm import extract_token_usage
from app.core.telemetry import Invocation, capture_calls
from app.models.orchestration import ProviderTotals, ResearchEvent, WorkflowUsage

T = TypeVar("T")


class ExecutionLimit(RuntimeError):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code = code
        self.detail = detail


class ProviderGate:
    """Share concurrent request slots and rate-limit feedback across sessions."""

    def __init__(self, config: Settings):
        self._slots = BoundedSemaphore(config.workflow_llm_concurrency)
        self._lock = Lock()
        self._interval = config.workflow_llm_interval_seconds
        self._next = 0.0
        self._cooldown: dict[str, float] = {}

    @staticmethod
    def _retry_seconds(response: Any) -> float:
        headers = getattr(response, "headers", None) or {}
        value = getattr(response, "retry_after", None) or headers.get("retry-after", headers.get("Retry-After", "1"))
        try:
            seconds = float(value)
        except (ValueError, TypeError):
            try:
                seconds = (parsedate_to_datetime(str(value)) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return 1
        return max(0.0, seconds) if isfinite(seconds) else 1

    def invoke(
        self, operation: Callable[[], T], deadline: float, *, model: str, cancelled: Event | None = None,
    ) -> T:
        stop = cancelled or Event()
        while not stop.is_set():
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ExecutionLimit("timeout")
            if not self._slots.acquire(timeout=min(0.1, remaining)):
                continue
            try:
                with self._lock:
                    now = monotonic()
                    delay = max(self._next, self._cooldown.get(model, 0.0)) - now
                    if now + max(0, delay) >= deadline:
                        raise ExecutionLimit("timeout")
                    if delay <= 0:
                        self._next = now + self._interval
                if delay <= 0:
                    if stop.is_set():
                        raise ExecutionLimit("cancelled")
                    return operation()
            except Exception as exc:
                response = getattr(exc, "response", None)
                status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
                if status == 429 or "rate limit" in str(exc).lower():
                    until = monotonic() + self._retry_seconds(response if response is not None else exc)
                    with self._lock:
                        self._cooldown[model] = max(self._cooldown.get(model, 0.0), until)
                raise
            finally:
                self._slots.release()
            # A cooled-down model must never occupy another model's execution slot.
            stop.wait(delay)
        raise ExecutionLimit("cancelled")


class WorkflowExecution:
    """Admit outgoing calls atomically while parallel specialist attempts run."""

    def __init__(self, config: Settings, gate: ProviderGate):
        self.config = config
        self.gate = gate
        # Snapshot the limit at job creation, including unvalidated settings copies.
        self.token_limit = min(GLOBAL_TOKEN_LIMIT, config.workflow_token_budget)
        self._lock = Lock()
        self._active_started: float | None = None
        self._elapsed = 0.0
        self._llm_calls = self._tool_calls = self._charged_tokens = self._reserved_tokens = self._measured = 0
        self._pool: ThreadPoolExecutor | None = None
        self.events: list[ResearchEvent] = []
        self.cancelled = Event()
        self._invocations: list[Invocation] = []
        self._source_requests: dict[str, int] = {}
        self._document_searches = 0
        self._allocations = dict.fromkeys(ROLE_TOKENS, 0)
        self._limits = dict(ROLE_TOKENS)
        self._cache_hits = 0

    def allow_data_request(self, provider: str, *, discovery: bool = False) -> bool:
        """One admission per SDK operation or direct HTTP request, including retries."""
        with self._lock:
            if (self._pool is None or self.remaining_seconds() <= 0 or
                    sum(self._source_requests.values()) >= self.config.workflow_data_limit):
                return False
            if provider == "Tavily" and self._source_requests.get(provider, 0) >= self.config.tavily_credit_limit:
                return False
            if discovery:
                if self._document_searches >= min(2, self.config.tavily_credit_limit):
                    return False
                self._document_searches += 1
            self._source_requests[provider] = self._source_requests.get(provider, 0) + 1
            return True

    def record_cache_hit(self, agent: str, name: str):
        self._event(agent, "tool_cache_hit", name)
        with self._lock:
            self._cache_hits += 1

    def remaining_seconds(self) -> float:
        if self.cancelled.is_set():
            return 0
        active = monotonic() - self._active_started if self._active_started is not None else 0
        return max(0.0, self.config.workflow_timeout_seconds - self._elapsed - active)

    @contextmanager
    def active(self):
        self._active_started = monotonic()
        self._pool = ThreadPoolExecutor(max_workers=self.config.workflow_concurrency + self.config.workflow_llm_concurrency)
        try:
            yield
        finally:
            self._elapsed += monotonic() - self._active_started
            self._active_started = None
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    @contextmanager
    def agent(self, task_id: str | None = None):
        if self.cancelled.is_set():
            raise ExecutionLimit("cancelled")
        active = execution_context.set(self)
        task = task_context.set(task_id)
        try:
            yield
        finally:
            task_context.reset(task)
            execution_context.reset(active)

    def _event(self, agent: str, event: str, code: str | None = None):
        item = ResearchEvent(stage=agent, event=event, at=datetime.now(timezone.utc), task_id=task_context.get(), code=code)
        with self._lock:
            self.events.append(item)

    def progress_events(self) -> list[ResearchEvent]:
        with self._lock:
            return list(self.events)

    def _invoke(self, operation: Callable[[], T], timeout: float,
                request_deadline: Callable[[], float] | None = None) -> T:
        if self.cancelled.is_set():
            raise ExecutionLimit("cancelled")
        if self._pool is None or timeout <= 0:
            raise ExecutionLimit("timeout")
        deadline = monotonic() + timeout
        future = self._pool.submit(copy_context().run, operation)
        while not self.cancelled.is_set():
            end = min(deadline, request_deadline()) if request_deadline else deadline
            remaining = end - monotonic()
            if remaining <= 0:
                break
            if wait([future], timeout=min(remaining, 0.1)).done:
                return future.result()
        future.cancel()
        raise ExecutionLimit("cancelled" if self.cancelled.is_set() else "timeout")

    def _remaining_locked(self, agent: str) -> int:
        if agent == "answering":
            # The graph has joined the specialist branches. Keep accounting for
            # outstanding reservations (including any late provider responses).
            writer = min(self.config.report_token_budget, self._limits["report_generator"])
            hold = max(0, writer - self._allocations["report_generator"])
            return max(0, self.token_limit - self._charged_tokens - self._reserved_tokens - hold)
        return max(0, self._limits[agent] - self._allocations[agent])

    def role_remaining(self, agent: str) -> int:
        """Return the balance available for the next request, including pending holds."""
        with self._lock:
            return self._remaining_locked(agent)

    def model(self, operation: Callable[[], T], *, agent: str, model: str, reserve: int, timeout: float,
              estimated_input: int | None = None) -> T:
        """Atomically admit one attempt and settle it against the originating role."""
        intake = agent in INTAKE_ROLES
        if not intake and agent not in self._limits:
            raise ExecutionLimit("budget_exhausted", "Unknown research allocation")
        if reserve < 0 or (estimated_input is not None and not 0 <= estimated_input <= reserve):
            raise ValueError("Invalid token reservation")
        if intake:
            reserve = 0
        role_balance = None
        timeout = min(timeout, self.remaining_seconds())
        with self._lock:
            if self.cancelled.is_set():
                raise ExecutionLimit("cancelled")
            if timeout <= 0:
                raise ExecutionLimit("timeout")
            if self._llm_calls >= self.config.workflow_llm_limit:
                raise ExecutionLimit("llm_limit_reached")
            if not intake:
                role_balance = self._remaining_locked(agent)
                if reserve > role_balance:
                    raise ExecutionLimit("budget_exhausted", "Role allocation exhausted")
                if agent == "answering":
                    self._limits[agent] = self._allocations[agent] + role_balance
                if self._charged_tokens + self._reserved_tokens + reserve > self.token_limit:
                    raise ExecutionLimit("budget_exhausted", "Workflow token reservation exceeded the remaining allowance")
                self._allocations[agent] += reserve
            self._llm_calls += 1
            self._reserved_tokens += reserve

        measured = 0
        recorded = started = rejected = False
        settled = False
        charged = 0
        deadline = monotonic() + timeout
        request_end = deadline

        def settle_locked():
            # A provider can return after cancellation or timeout. Replace the
            # provisional charge with its actual usage exactly once, under lock.
            nonlocal charged
            amount = (measured or reserve) if started and not intake and not rejected else 0
            # Missing usage retains the same conservative charge in both ledgers.
            delta = amount - charged
            self._charged_tokens += delta
            if not intake:
                self._allocations[agent] += delta
            charged = amount

        def record(call: Invocation):
            nonlocal recorded, measured
            with self._lock:
                recorded = True
                self._invocations.append(call.model_copy(update={
                    "task_id": task_context.get(), "budget_bucket": None if intake else agent,
                    "role_tokens_before": role_balance, "estimated_input_tokens": estimated_input,
                }))
                measured = call.input_tokens + call.output_tokens
                self._measured += measured
                if settled and measured:
                    settle_locked()

        def send():
            nonlocal started, request_end
            with self._lock:
                if settled or self.cancelled.is_set() or monotonic() >= deadline:
                    raise ExecutionLimit("cancelled" if self.cancelled.is_set() else "timeout")
                started = True
                request_end = min(deadline, monotonic() + self.config.llm_timeout_seconds)
            with capture_calls(record):
                return operation()

        self._event(agent, "model_call")
        try:
            response = self._invoke(
                lambda: self.gate.invoke(send, deadline, model=model, cancelled=self.cancelled),
                timeout, lambda: request_end,
            )
            raw = response.get("raw") if isinstance(response, dict) else response
            measured = measured or extract_token_usage(raw)["total_tokens"]
            return response
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(exc, "status_code", None)
            rejected = status in {400, 401, 403, 404, 422, 429, 502, 503, 504} and not measured
            raise
        finally:
            with self._lock:
                if not recorded:
                    self._measured += measured
                self._reserved_tokens -= reserve
                if not intake:
                    self._allocations[agent] -= reserve
                settle_locked()
                settled = True

    def tool(self, operation: Callable[[], T], *, agent: str, name: str, timeout: float) -> T:
        with self._lock:
            if self.cancelled.is_set():
                raise ExecutionLimit("cancelled")
            if min(timeout, self.remaining_seconds()) <= 0:
                raise ExecutionLimit("timeout")
            if self._tool_calls >= self.config.workflow_tool_limit:
                raise ExecutionLimit("tool_limit_reached")
            self._tool_calls += 1
        self._event(agent, "tool_call", name)
        try:
            result = self._invoke(operation, min(timeout, self.remaining_seconds()))
        except Exception:
            self._event(agent, "tool_failed", name)
            raise
        if isinstance(result, dict):
            status = "tool_data" if result.get("data") else "tool_failed" if result.get("errors") else "tool_empty"
            self._event(agent, status, name)
        return result

    def usage(self) -> WorkflowUsage:
        with self._lock:
            calls = self._invocations.copy()
            by_agent: dict[str, list[Invocation]] = {}
            for call in calls:
                by_agent.setdefault(call.agent, []).append(call)
            active = monotonic() - self._active_started if self._active_started is not None else 0
            return WorkflowUsage(
                token_limit=self.token_limit, bucket_limits=dict(self._limits), bucket_tokens=dict(self._allocations),
                bucket_overruns={k: n - self._limits[k] for k, n in self._allocations.items() if n > self._limits[k]},
                data_requests=sum(self._source_requests.values()), source_requests=dict(self._source_requests),
                cache_hits=self._cache_hits, llm_calls=self._llm_calls, tool_calls=self._tool_calls,
                measured_tokens=self._measured, charged_tokens=self._charged_tokens,
                remaining_llm_calls=self.config.workflow_llm_limit - self._llm_calls,
                remaining_tool_calls=self.config.workflow_tool_limit - self._tool_calls,
                remaining_tokens=max(0, self.token_limit - self._charged_tokens - self._reserved_tokens),
                remaining_seconds=round(self.remaining_seconds(), 3),
                elapsed_seconds=round(self._elapsed + active, 3),
                invocations=calls, totals=ProviderTotals.from_calls(calls),
                by_agent={role: ProviderTotals.from_calls(rows) for role, rows in by_agent.items()},
            )


def record_control(agent: str, name: str) -> None:
    """Local decisions do not consume a provider request or an external tool slot."""
    if runtime := execution_context.get():
        runtime._event(agent, "control_tool", name)


execution_context: ContextVar[WorkflowExecution | None] = ContextVar("workflow_execution", default=None)
task_context: ContextVar[str | None] = ContextVar("research_task", default=None)
