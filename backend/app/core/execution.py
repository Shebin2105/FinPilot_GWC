"""Shared workflow admission, provider pacing and deadline enforcement."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from threading import BoundedSemaphore, Lock
from time import monotonic, sleep
from typing import Any, TypeVar

from app.core.config import Settings
from app.core.llm import extract_token_usage
from app.models.orchestration import ResearchEvent, WorkflowUsage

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

    def invoke(self, operation: Callable[[], T], deadline: float, *, model: str) -> T:
        if not self._slots.acquire(timeout=max(0.0, deadline - monotonic())):
            raise ExecutionLimit("timeout")
        try:
            while True:
                with self._lock:
                    now = monotonic()
                    wait = max(self._next, self._cooldown.get(model, 0.0)) - now
                    if now + max(0, wait) >= deadline:
                        raise ExecutionLimit("timeout")
                    if wait <= 0:
                        self._next = now + self._interval
                        break
                sleep(wait)
            return operation()
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
            if status == 429 or "rate limit" in str(exc).lower():
                try:
                    retry_after = float((getattr(response, "headers", {}) or {}).get("retry-after", 1))
                except (ValueError, TypeError):
                    retry_after = 1
                with self._lock:
                    self._cooldown[model] = max(
                        self._cooldown.get(model, 0.0), monotonic() + max(1, min(retry_after, 600))
                    )
            raise
        finally:
            self._slots.release()


class WorkflowExecution:
    """Admit outgoing calls atomically while parallel specialist attempts run."""

    def __init__(self, config: Settings, gate: ProviderGate):
        self.config = config
        self.gate = gate
        self._lock = Lock()
        self._active_started: float | None = None
        self._elapsed = 0.0
        self._llm_calls = self._tool_calls = self._charged_tokens = self._reserved_tokens = self._measured = 0
        self._pool: ThreadPoolExecutor | None = None
        self.events: list[ResearchEvent] = []

    def remaining_seconds(self) -> float:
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

    def _invoke(self, operation: Callable[[], T], timeout: float) -> T:
        if self._pool is None or timeout <= 0:
            raise ExecutionLimit("timeout")
        future = self._pool.submit(operation)
        try:
            return future.result(timeout=timeout)
        except TimeoutError as exc:
            future.cancel()
            raise ExecutionLimit("timeout") from exc

    def model(self, operation: Callable[[], T], *, agent: str, model: str, reserve: int, timeout: float) -> T:
        timeout = min(timeout, self.remaining_seconds())
        report_reserve = (
            min(self.config.report_token_budget, self.config.workflow_token_budget // 10)
            if agent != "report_generator" else 0
        )
        with self._lock:
            if timeout <= 0:
                raise ExecutionLimit("timeout")
            if self._llm_calls >= self.config.workflow_llm_limit:
                raise ExecutionLimit("llm_limit_reached")
            if self._charged_tokens + self._reserved_tokens + reserve > self.config.workflow_token_budget - report_reserve:
                raise ExecutionLimit("budget_exhausted", "Workflow token reservation exceeded the remaining allowance")
            self._llm_calls += 1
            self._reserved_tokens += reserve
        measured = 0
        started = False
        rejected = False

        def send():
            nonlocal started
            started = True
            return operation()

        self._event(agent, "model_call")
        try:
            deadline = monotonic() + timeout
            response = self._invoke(lambda: self.gate.invoke(send, deadline, model=model), timeout)
            raw = response.get("raw") if isinstance(response, dict) else response
            measured = extract_token_usage(raw)["total_tokens"]
            return response
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(exc, "status_code", None)
            rejected = status in {401, 403, 404, 429}
            raise
        finally:
            with self._lock:
                self._measured += measured
                if started and not rejected:
                    self._charged_tokens += measured or reserve
                self._reserved_tokens -= reserve

    def tool(self, operation: Callable[[], T], *, agent: str, name: str, timeout: float) -> T:
        with self._lock:
            if min(timeout, self.remaining_seconds()) <= 0:
                raise ExecutionLimit("timeout")
            if self._tool_calls >= self.config.workflow_tool_limit:
                raise ExecutionLimit("tool_limit_reached")
            self._tool_calls += 1
        self._event(agent, "tool_call", name)
        return self._invoke(operation, min(timeout, self.remaining_seconds()))

    def usage(self) -> WorkflowUsage:
        with self._lock:
            return WorkflowUsage(
                llm_calls=self._llm_calls, tool_calls=self._tool_calls,
                measured_tokens=self._measured, charged_tokens=self._charged_tokens,
                remaining_llm_calls=self.config.workflow_llm_limit - self._llm_calls,
                remaining_tool_calls=self.config.workflow_tool_limit - self._tool_calls,
                remaining_tokens=max(0, self.config.workflow_token_budget - self._charged_tokens - self._reserved_tokens),
                remaining_seconds=round(self.remaining_seconds(), 3),
            )


execution_context: ContextVar[WorkflowExecution | None] = ContextVar("workflow_execution", default=None)
task_context: ContextVar[str | None] = ContextVar("research_task", default=None)
