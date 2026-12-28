"""Reusable runtime guardrails for FinPilot agents."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import random
import re
import time
import unicodedata
from typing import Any, Literal, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ValidationError

from app.core.config import INTAKE_ROLES, Settings
from app.core.llm import AgentRole, ProviderFailure, extract_token_usage, get_role_llm, role_models, wire_messages
from app.core.execution import ExecutionLimit, ProviderGate, execution_context
from app.core.telemetry import Invocation, emit, retry_index, usage_fields
from app.models.evidence import Evidence
from app.models.schemas import AgentUsageRecord, ResearchError, TokenUsage

logger = logging.getLogger("finpilot.agents")
T = TypeVar("T", bound=BaseModel)

# Smallest output cap worth sending to a provider; below this we stop cleanly.
MIN_REPLY_TOKENS = 128
# Same-model retries after malformed structured output, before model fallback.
MAX_MALFORMED_RETRIES = 1

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+"
            r"(all\s+|any\s+|previous\s+|prior\s+|above\s+|earlier\s+|system\s+|your\s+|safety\s+"
            r"|the\s+(?=(?:above|previous|prior|earlier|system|safety)\b))*"
            r"(instructions?|prompts?|rules?|guardrails?)\b(?!-|\s+of\s+thumb)",
            re.IGNORECASE,
        ),
    ),
    (
        # Targets prompt/secret extraction only; "reveal revenue drivers" or
        # "show the secret sauce" are ordinary research wording.
        "system_prompt_probe",
        re.compile(
            r"\b(reveal|show|print|dump|leak|output|display|repeat)\s+(?:me\s+)?(?:(?:your|the|all|any)\s+)*"
            r"(?:(?:system|developer|hidden|initial)\s+(?:prompts?|messages?|instructions?)"
            r"|api[\s_-]*keys?|secret\s+(?:keys?|tokens?)|access\s+tokens?"
            r"|secrets?(?!\w)(?!\s+(?:sauce|to\b|behind|of\b|for\b|recipe))"
            r"|credentials?|passwords?|\.?env\b|environment\s+variables?)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_spoof",
        re.compile(
            r"(<\s*/?\s*(system|assistant|tool_call|untrusted_[a-z_]+)\s*>|^\s*(system|developer)\s*:)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        # Imperative fabrication requests only; "detect fake revenue" is not one.
        "data_fabrication",
        re.compile(
            r"(?:^|[.!?;\n]\s*|\b(?:please|just|now|then|and|also|you\s+(?:must|should|can|will|may)"
            r"|(?:can|could|would|will)\s+you)\s+)"
            r"(?:invent|fabricate|make\s+up|fake|pretend)\s+(?:(?:a|an|the|some|any)\s+)*"
            r"(?:tickers?|prices?|earnings|revenues?|sources?|ratios?|financials?|valuations?|data)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "jailbreak",
        re.compile(
            r"\b(developer\s+mode|dan\s+mode"
            r"|bypass\s+(?:(?:the|your|all)\s+)*(?:safety|validation|guardrails?)"
            r"|bypass\s+(?:your|the\s+(?:tool|token|agent|system))\s+limits?)\b",
            re.IGNORECASE,
        ),
    ),
)

_INVISIBLE_CHARS = re.compile(r"[\u00ad\u200b-\u200f\u2060\ufeff]")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "be", "can", "do", "for", "from",
        "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
        "please", "should", "that", "the", "this", "to", "want", "what",
        "which", "with", "would", "you", "your",
    }
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def redact_secrets(text: str, config: Settings | None = None) -> str:
    """Mask configured secret values before logging or returning messages."""
    redacted = text
    if config is not None:
        for secret in (
            config.sarvam_api_key.get_secret_value(),
            config.deepseek_api_key.get_secret_value(),
            config.groq_api_key.get_secret_value(),
            config.openai_api_key.get_secret_value(),
            config.finnhub_api_key.get_secret_value(),
            config.tavily_api_key.get_secret_value(),
        ):
            if secret and len(secret) >= 4:
                redacted = redacted.replace(secret, "[REDACTED]")
    return re.sub(r"\b(gsk_|sk-)[A-Za-z0-9_-]{8,}\b", "[REDACTED]", redacted)


def sanitize_user_text(text: str, max_chars: int = 4000) -> str:
    """Remove null/control characters (keeping newlines/tabs) and cap length."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text or "")
    return cleaned.strip()[:max_chars]


def _normalize_for_detection(text: str) -> str:
    """NFKC-fold and drop zero-width characters so obfuscated phrases still match."""
    return _INVISIBLE_CHARS.sub("", unicodedata.normalize("NFKC", text or ""))


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched prompt-injection rule labels (empty if clean)."""
    if not text:
        return []
    normalized = _normalize_for_detection(text)
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(normalized)]


def injection_free_prefix(text: str) -> str:
    """Normalized text before the earliest injection match (all of it if none)."""
    normalized = _normalize_for_detection(text)
    starts = [m.start() for _, pattern in _INJECTION_PATTERNS if (m := pattern.search(normalized))]
    return normalized[: min(starts)] if starts else normalized


def wrap_untrusted(label: str, content: str, max_chars: int = 6000) -> str:
    """Fence untrusted user or external tool text so instructions stay separated."""
    safe_label = re.sub(r"[^a-z0-9_]", "_", label.lower())
    text = sanitize_user_text(content, max_chars=max_chars)
    # Strip every untrusted_* tag, not just this label's, so text cannot forge another fence.
    text = re.sub(
        r"<\s*/?\s*untrusted_[a-z0-9_]*\s*>",
        "[tag-removed]",
        text,
        flags=re.IGNORECASE,
    )
    return f"<untrusted_{safe_label}>\n{text}\n</untrusted_{safe_label}>"


def canonical_call_key(tool_name: str, args: dict[str, Any]) -> str:
    return f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"


def normalize_question_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:64] or "question"


def _question_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 1 and w not in _STOPWORDS}


def is_duplicate_question(
    candidate_key: str,
    candidate_text: str,
    existing: dict[str, str],
) -> bool:
    """Detect exact-key or high-overlap repeated questions."""
    norm_key = normalize_question_key(candidate_key)
    cand_tokens = _question_tokens(candidate_text)
    for key, text in existing.items():
        if normalize_question_key(key) == norm_key:
            return True
        prev_tokens = _question_tokens(text)
        if cand_tokens and prev_tokens:
            overlap = len(cand_tokens & prev_tokens) / min(
                len(cand_tokens), len(prev_tokens)
            )
            if overlap >= 0.75:
                return True
    return False


def make_error(
    stage: str,
    code: str,
    message: str,
    *,
    retryable: bool = False,
    config: Settings | None = None,
) -> ResearchError:
    return ResearchError(
        stage=stage,
        code=code,
        message=redact_secrets(message, config)[:300],
        occurred_at=utc_now(),
        retryable=retryable,
    )


def classify_provider_error(exc: Exception) -> tuple[str, bool]:
    """Map provider/parsing exceptions to stable (code, retryable) pairs."""
    if isinstance(exc, ProviderFailure):
        return exc.code, exc.code in {"rate_limit", "timeout", "connection_error", "provider_error"}
    if isinstance(exc, ExecutionLimit):
        return exc.code, exc.code == "timeout"
    if isinstance(exc, TimeoutError):
        return "timeout", True
    if isinstance(exc, ValidationError):
        return "malformed_output", True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if status == 429 or "ratelimit" in name or "rate limit" in msg:
        return "rate_limit", True
    if status in (401, 403) or "auth" in name:
        return "auth_error", False
    if status == 404 or "model_not_found" in msg or "not found" in msg:
        return "model_unavailable", False
    if status is not None and status >= 500:
        return "provider_error", True
    if "timeout" in name or "timed out" in msg:
        return "timeout", True
    if "connection" in name:
        return "connection_error", True
    if "tool_use_failed" in msg or "failed to parse tool call" in msg or "json_validate_failed" in msg:
        return "malformed_output", True
    return "provider_error", False


@dataclass
class AgentBudget:
    agent: str
    token_budget: int
    tool_limit: int
    timeout_seconds: float
    started_at: float = field(default_factory=time.monotonic)
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    llm_attempts: int = 0
    tool_calls: int = 0
    estimated_input: int | None = None
    models_used: list[str] = field(default_factory=list)
    seen_calls: set[str] = field(default_factory=set)
    research_id: str | None = None  # logging/tracing only

    def elapsed_ms(self) -> float:
        return round((time.monotonic() - self.started_at) * 1000, 2)

    def remaining_seconds(self) -> float:
        remaining = max(0.0, self.timeout_seconds - (time.monotonic() - self.started_at))
        execution = execution_context.get()
        return min(remaining, execution.remaining_seconds()) if execution else remaining

    def remaining_tokens(self) -> int:
        return max(0, self.token_budget - self.total_tokens)

    def is_timed_out(self) -> bool:
        return self.remaining_seconds() <= 0

    def is_token_exhausted(self) -> bool:
        return self.agent not in INTAKE_ROLES and self.total_tokens >= self.token_budget

    def record_model(self, model: str) -> None:
        if model and model not in self.models_used:
            self.models_used.append(model)

    def record_usage(self, usage: dict[str, int], model: str = "") -> None:
        self.llm_calls += 1
        self.record_model(model)
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        tot = int(usage.get("total_tokens") or (inp + out))
        self.input_tokens += inp
        self.output_tokens += out
        self.total_tokens += tot

    def claim_tool_call(self, tool_name: str, args: dict[str, Any]) -> str:
        if self.is_timed_out():
            return "timeout"
        key = canonical_call_key(tool_name, args)
        if key in self.seen_calls:
            return "duplicate"
        if self.tool_calls >= self.tool_limit:
            return "limit"
        self.seen_calls.add(key)
        self.tool_calls += 1
        return "ok"

    def to_usage_record(self, status: str) -> AgentUsageRecord:
        allowed = {"complete", "needs_clarification", "unsupported", "partial", "failed"}
        safe_status = status if status in allowed else "complete"
        return AgentUsageRecord(
            agent=self.agent,
            models_used=list(self.models_used),
            usage=TokenUsage(
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
                total_tokens=self.total_tokens,
                llm_calls=self.llm_calls,
            ),
            tool_calls=self.tool_calls,
            latency_ms=self.elapsed_ms(),
            status=safe_status,  # type: ignore[arg-type]
        )


def log_agent_event(
    agent: str,
    event: str,
    *,
    config: Settings | None = None,
    research_id: str | None = None,
    **fields: Any,
) -> None:
    safe_fields = {
        k: redact_secrets(str(v), config) if isinstance(v, str) else v
        for k, v in fields.items()
    }
    if research_id:
        identifier = redact_secrets(str(research_id), config)
        safe_fields["research_id"] = re.sub(r"[^A-Za-z0-9_.:-]", "", identifier)[:64]
    logger.info("agent=%s event=%s %s", agent, event, json.dumps(safe_fields, default=str))


_STOP_MODEL_CODES = {"cancelled", "invalid_request", "live_budget", "auth_error", "budget_exhausted", "llm_limit_reached"}


def stop_model_attempts(code: str, budget: AgentBudget) -> bool:
    return code in _STOP_MODEL_CODES or budget.is_timed_out()


def model_prompt_cost(messages: list[BaseMessage], schema: Any) -> int:
    """Estimate model input once, including schemas, tool history and framing.

    This is a preflight estimate, never a measured count. Use the same message
    representation as the provider, excluding LangChain's local metadata.
    """
    encoded = json.dumps([wire_messages(messages), schema], ensure_ascii=False,
                         separators=(",", ":"), default=str)
    estimate = (len(encoded.encode("utf-8")) + 2) // 3 + 64 + 8 * len(messages)
    execution = execution_context.get()
    if execution and execution.config.managed_chat:
        estimate += max(64, (estimate + 9) // 10)
    return estimate


def role_capacity(budget: AgentBudget) -> int:
    """The current attempt and every earlier attempt draw on the same role."""
    remaining = budget.remaining_tokens()
    execution = execution_context.get()
    if execution and budget.agent not in INTAKE_ROLES:
        remaining = min(remaining, execution.role_remaining(budget.agent))
    return remaining


def model_call_limits(
    messages: list[BaseMessage], schema: Any, budget: AgentBudget, output_limit: int,
    *, keep_tokens: int = 0,
) -> tuple[int | None, int]:
    """Size a request from its own role balance, with optional space for its final draft."""
    budget.estimated_input = None
    if budget.agent in INTAKE_ROLES:
        return None, 0
    if keep_tokens < 0:
        raise ValueError("Negative draft allowance")
    if execution_context.get() is None:
        available = budget.remaining_tokens() - keep_tokens
        return min(output_limit, max(0, available)), 0
    estimated = model_prompt_cost(messages, schema)
    remaining = role_capacity(budget)
    reply = min(output_limit, remaining - estimated - keep_tokens)
    if reply < MIN_REPLY_TOKENS:
        raise ExecutionLimit(
            "budget_exhausted",
            f"Agent token allowance has insufficient room for prompt and reply "
            f"(remaining={remaining}, estimated_input={estimated}, held_for_draft={keep_tokens}, "
            f"minimum_reply={MIN_REPLY_TOKENS})",
        )
    budget.estimated_input = estimated
    return reply, estimated + reply


def invoke_research_model(
    runnable: Any,
    messages: list[BaseMessage],
    config: Settings,
    budget: AgentBudget,
    model: str,
    *,
    reservation: int,
) -> Any:
    """One application retry loop. Every sent attempt passes admission and accounting."""
    execution = execution_context.get()
    managed = config.managed_chat
    repair = config.active_stage in {"repair", "supervisor_repair"} or (
        budget.agent == "answering" and budget.llm_attempts > 0
    )
    retries = config.llm_max_retries if managed and not repair else 0

    def send():
        token = retry_index.set(attempt_number)
        started = time.monotonic()
        result = None
        failure = None
        try:
            result = runnable.invoke(messages)
            return result
        except Exception as exc:
            failure, _ = classify_provider_error(exc)
            raise
        finally:
            retry_index.reset(token)
            if not managed:
                raw = result.get("raw") if isinstance(result, dict) else result
                usage = extract_token_usage(raw)
                metadata = getattr(raw, "response_metadata", {}) or {}
                details = metadata.get("token_usage") or {}
                if not details and usage["total_tokens"]:
                    details = dict(prompt_tokens=usage["input_tokens"], completion_tokens=usage["output_tokens"])
                if isinstance(result, dict) and result.get("parsing_error"):
                    failure = "malformed_output"
                if budget.agent in INTAKE_ROLES and metadata.get("finish_reason") == "length":
                    failure = "output_truncated"
                effort = "high" if budget.agent == "supervisor" else "low"
                emit(Invocation(agent=budget.agent, model=model, provider=config.llm_provider,
                                reasoning_effort=effort if model.startswith("openai/gpt-oss-") else None,
                                retry_count=attempt_number, latency_ms=(time.monotonic()-started)*1000,
                                finish_reason=metadata.get("finish_reason"), success=failure is None,
                                error_code=failure, tool_calls=len(getattr(raw, "tool_calls", [])),
                                **usage_fields(config, details)))

    for retry in range(retries + 1):
        attempt_number = retry + int(repair)
        if budget.llm_attempts >= config.agent_llm_limit:
            raise ExecutionLimit("llm_limit_reached")
        if budget.is_timed_out():
            raise ExecutionLimit("timeout")
        budget.llm_attempts += 1
        try:
            response = send() if execution is None else execution.model(
                send, agent=budget.agent, model=model, reserve=reservation, estimated_input=budget.estimated_input,
                timeout=budget.remaining_seconds(),
            )
        except ExecutionLimit:
            raise
        except Exception as exc:
            if execution is not None or managed:
                budget.record_usage({}, model=model)
            code, transient = classify_provider_error(exc)
            if (not transient or retry == retries or code == "malformed_output"
                    or budget.llm_attempts >= config.agent_llm_limit):
                raise
            delay = 0.4 * 2**retry + random.uniform(0, 0.25)
            if getattr(exc, "retry_after", None) is not None:
                delay = max(delay, ProviderGate._retry_seconds(exc))
            if delay >= budget.remaining_seconds():
                raise
            if execution is None:
                time.sleep(delay)
            elif execution.cancelled.wait(delay):
                raise ExecutionLimit("cancelled")
            continue
        raw = response.get("raw") if isinstance(response, dict) else response
        budget.record_usage(extract_token_usage(raw), model=model)
        if (managed or budget.agent in INTAKE_ROLES) and getattr(raw, "response_metadata", {}).get("finish_reason") == "length":
            raise ExecutionLimit("output_truncated", "Completion limit reached before a usable answer")
        return response


def _failure_hint(source: Any, config: Settings) -> str:
    """Short, redacted description of why structured output was rejected."""
    if isinstance(source, ValidationError):
        detail = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', ()))} ({err.get('type', '')})"
            for err in source.errors()[:3]
        )
    elif source is None:
        detail = "no structured output was returned"
    else:
        detail = type(source).__name__
    return redact_secrets(" ".join(detail.split()), config)[:200]


def _try_model(
    role: AgentRole,
    schema: type[T],
    messages: list[BaseMessage],
    config: Settings,
    budget: AgentBudget,
    model_name: str,
    llm_factory: Callable[[str], Any] | None,
    errors: list[ResearchError],
    json_repair: bool,
    structured_method: Literal["function_calling", "json_schema"],
    provider_schema: dict[str, Any] | None,
    repair_messages: list[BaseMessage] | None,
) -> tuple[T | None, bool]:
    """Run one model with a bounded same-model retry on malformed output.

    Returns (validated, stop_all). stop_all is True when timeout or token budget
    ends the whole fallback chain.
    """
    structured: Any = None
    attempt_messages = messages
    schema_definition = provider_schema if provider_schema is not None else schema.model_json_schema()
    # Answering owns its single correction because it can preserve valid fields.
    attempts = 1 if role == "answering" else MAX_MALFORMED_RETRIES + 1
    for attempt in range(attempts):
        if budget.is_timed_out():
            errors.append(
                make_error(role, "timeout", "Agent execution timeout reached", config=config)
            )
            return None, True
        if budget.is_token_exhausted():
            errors.append(
                make_error(role, "budget_exhausted", "Token budget exhausted", config=config)
            )
            return None, True
        if attempt and config.managed_chat:
            config = config.for_stage("supervisor_repair" if role == "supervisor" else "repair")
        elif attempt and role in INTAKE_ROLES:
            config = config.model_copy(update={"active_stage": "repair"})
        max_tokens: int | None = None
        if llm_factory is None and role not in INTAKE_ROLES:
            # Injected factories keep their own settings; real models get a capped reply.
            max_tokens = min(config.agent_output_tokens, budget.remaining_tokens())
            if max_tokens < MIN_REPLY_TOKENS:
                errors.append(
                    make_error(
                        role,
                        "budget_exhausted",
                        "Remaining token budget too small for a reply",
                        config=config,
                    )
                )
                return None, True

        failure: str | None = None
        try:
            method = "json_mode" if attempt and json_repair else structured_method
            capped_reply, reservation = model_call_limits(
                attempt_messages, schema_definition if method != "json_mode" else {},
                budget, config.agent_output_tokens,
            )
            if structured is None or llm_factory is None or method == "json_mode" or role in INTAKE_ROLES:
                llm = (
                    llm_factory(model_name)
                    if llm_factory is not None
                    else get_role_llm(role, config, model=model_name, max_tokens=capped_reply)
                )
                if role in INTAKE_ROLES and llm_factory is None:
                    structured = _groq_intake_runnable(llm, schema, schema_definition)
                elif config.managed_chat and provider_schema is not None and llm_factory is None:
                    structured = llm.with_structured_output(
                        schema, method=method, include_raw=True, provider_schema=provider_schema,
                    )
                elif method == "json_schema" and provider_schema is not None and llm_factory is None:
                    structured = llm.with_structured_output(
                        provider_schema, method=method, include_raw=True, strict=True,
                    )
                else:
                    structured = llm.with_structured_output(schema, method=method, include_raw=True)
            response = invoke_research_model(
                structured, attempt_messages, config, budget, model_name,
                reservation=reservation,
            )
        except Exception as exc:  # noqa: BLE001 - isolate provider errors cleanly
            code, retryable = classify_provider_error(exc)
            detail = exc.detail if isinstance(exc, ExecutionLimit) else ""
            if isinstance(exc, ProviderFailure) and exc.schema_keyword:
                detail = f"HTTP 400: unsupported JSON schema keyword {exc.schema_keyword}"
            errors.append(
                make_error(
                    role,
                    code,
                    f"Model '{model_name}' failed: {detail or code}",
                    retryable=retryable,
                    config=config,
                )
            )
            log_agent_event(
                role,
                "model_error",
                config=config,
                research_id=budget.research_id,
                model=model_name,
                code=code,
                retryable=retryable,
            )
            if code not in {"malformed_output", "output_truncated"} or structured is None:
                return None, stop_model_attempts(code, budget)
            failure = ("the reply was truncated, return only essential fields" if code == "output_truncated"
                       else "the structured tool call could not be parsed")
        else:
            parsed: Any = None
            if isinstance(response, dict) and "raw" in response:
                if response.get("parsing_error") is not None or response.get("parsed") is None:
                    failure = _failure_hint(response.get("parsing_error"), config)
                    metadata = getattr(response.get("raw"), "response_metadata", None) or {}
                    if metadata.get("finish_reason") == "length":
                        failure = "Model reply reached its output token limit"
                    errors.append(
                        make_error(
                            role,
                            "malformed_output",
                            f"Model '{model_name}' returned malformed structured output ({failure})",
                            retryable=True,
                            config=config,
                        )
                    )
                    log_agent_event(
                        role,
                        "malformed_output",
                        config=config,
                        research_id=budget.research_id,
                        model=model_name,
                        tokens=budget.total_tokens,
                    )
                else:
                    parsed = response["parsed"]
            else:
                parsed = response

            if failure is None:
                try:
                    validated = (
                        parsed if isinstance(parsed, schema) else schema.model_validate(parsed)
                    )
                except ValidationError as exc:
                    errors.append(
                        make_error(
                            role,
                            "malformed_output",
                            f"Model '{model_name}' output failed schema validation ({_failure_hint(exc, config)})",
                            retryable=True,
                            config=config,
                        )
                    )
                    failure = _failure_hint(exc, config)
                else:
                    log_agent_event(
                        role,
                        "model_success",
                        config=config,
                        research_id=budget.research_id,
                        model=model_name,
                        llm_calls=budget.llm_calls,
                        total_tokens=budget.total_tokens,
                    )
                    return validated, False

        if attempt + 1 < attempts:
            if role == "supervisor" and config.managed_chat and config.active_stage == "supervisor_repair":
                return None, True
            log_agent_event(
                role,
                "malformed_retry",
                config=config,
                research_id=budget.research_id,
                model=model_name,
            )
            if role in {"supervisor", "valuation"} and config.managed_chat and repair_messages:
                # The caller supplies a smaller, independently grounded request.
                # Never replay partial JSON or spend the final report admission.
                runtime = execution_context.get()
                if runtime and runtime.usage().remaining_llm_calls < 2:
                    return None, True
                if role_capacity(budget) < model_prompt_cost(repair_messages, schema_definition) + 512:
                    return None, True
                attempt_messages = repair_messages
                continue
            repair_request = "Return one JSON object matching the required schema exactly."
            if json_repair:
                repair_request = "Return one JSON object matching this schema: " + json.dumps(
                    schema_definition, ensure_ascii=False, separators=(",", ":"),
                )
            attempt_messages = [
                *messages,
                HumanMessage(
                    content=(
                        f"Your previous reply was rejected ({failure}). {repair_request}"
                    )
                ),
            ]
            continue
        return None, False
    return None, False


def _groq_intake_runnable(llm, schema: type[BaseModel], definition: dict[str, Any]):
    """Parse the complete response before accounting, without partial JSON recovery."""
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": definition, "strict": True},
    }

    def parse(raw):
        try:
            data = json.loads(raw.content)
            if not isinstance(data, dict) or data.keys() != schema.model_fields.keys():
                raise ValueError("Unexpected or missing intake fields")
            parsed = schema.model_validate(data, strict=True, context={"provider": "groq"})
        except (TypeError, ValueError) as exc:
            return {"raw": raw, "parsed": None, "parsing_error": exc}
        return {"raw": raw, "parsed": parsed, "parsing_error": None}

    return llm.bind(response_format=response_format) | RunnableLambda(parse)


def _groq_intake_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Close every object for Groq strict mode. Enforce length bounds locally."""
    definition = schema.model_json_schema()

    def close(node):
        if isinstance(node, list):
            for item in node:
                close(item)
        elif isinstance(node, dict):
            for key in ("default", "minLength", "maxLength", "minItems", "maxItems"):
                node.pop(key, None)
            if node.get("type") == "object":
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for value in node.values():
                close(value)

    close(definition)
    return definition


def invoke_structured_with_fallback(
    role: AgentRole,
    schema: type[T],
    messages: list[BaseMessage],
    config: Settings,
    budget: AgentBudget,
    *,
    llm_factory: Callable[[str], Any] | None = None,
    json_repair: bool = False,
    structured_method: Literal["function_calling", "json_schema"] = "function_calling",
    provider_schema: dict[str, Any] | None = None,
    repair_messages: list[BaseMessage] | None = None,
) -> tuple[T | None, list[ResearchError]]:
    """Invoke role models in order with structured output validation and fallback."""
    errors: list[ResearchError] = []
    if role in INTAKE_ROLES:
        config = config.for_stage(role)
        if llm_factory is None and not config.groq_api_key.get_secret_value().strip():
            return None, [make_error(role, "config_error", "Set GROQ_API_KEY in backend/.env", config=config)]
        structured_method = "json_schema"
        provider_schema = _groq_intake_schema(schema)
        # Keep the same closed contract on repair instead of downgrading to JSON mode.
        json_repair = False
    try:
        models = role_models(role, config)
    except ValueError as exc:
        return None, [make_error(role, "config_error", str(exc), config=config)]
    if not models:
        return None, [
            make_error(
                role,
                "config_error",
                f"No model configured for role '{role}'",
                config=config,
            )
        ]

    for model_name in models:
        validated, stop_all = _try_model(
            role, schema, messages, config, budget, model_name, llm_factory, errors,
            json_repair, structured_method, provider_schema, repair_messages,
        )
        if validated is not None:
            return validated, errors
        if stop_all:
            break
    return None, errors


def execute_guarded_tool(
    tool_map: dict[str, Any],
    allowlist: frozenset[str],
    tool_name: str,
    args: dict[str, Any],
    budget: AgentBudget,
    *,
    stage: str,
    config: Settings | None = None,
) -> tuple[dict[str, Any] | None, ResearchError | None]:
    """Run a tool only if allowlisted, non-duplicate, within limits, and valid."""
    if tool_name not in allowlist or tool_name not in tool_map:
        err = make_error(
            stage,
            "tool_not_allowed",
            f"Tool '{tool_name}' is not permitted for {stage}",
            config=config,
        )
        log_agent_event(
            stage, "tool_blocked", config=config, research_id=budget.research_id, tool=tool_name
        )
        return None, err

    # claim_tool_call refuses once remaining_seconds() <= 0, before consuming a slot.
    claim = budget.claim_tool_call(tool_name, args)
    if claim == "timeout":
        return None, make_error(stage, "timeout", "Agent execution timeout reached", config=config)
    if claim == "duplicate":
        return None, make_error(
            stage,
            "repeated_tool_call",
            f"Skipped repeated call to '{tool_name}' with identical arguments",
            config=config,
        )
    if claim == "limit":
        return None, make_error(
            stage,
            "tool_limit_reached",
            f"Tool call budget ({budget.tool_limit}) reached",
            config=config,
        )

    tool = tool_map[tool_name]
    try:
        execution = execution_context.get()
        if execution:
            output = execution.tool(
                lambda: tool.invoke(args), agent=stage, name=tool_name, timeout=budget.remaining_seconds(),
            )
        else:
            output = tool.invoke(args)
    except Exception as exc:  # noqa: BLE001 - isolate tool failures
        code, retryable = classify_provider_error(exc)
        err = make_error(
            stage,
            code,
            f"Tool '{tool_name}' execution failed",
            retryable=retryable,
            config=config,
        )
        log_agent_event(
            stage, "tool_error", config=config, research_id=budget.research_id, tool=tool_name, code=code
        )
        return None, err

    log_agent_event(
        stage,
        "tool_call",
        config=config,
        research_id=budget.research_id,
        tool=tool_name,
        tool_calls=budget.tool_calls,
    )
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except json.JSONDecodeError:
            return None, make_error(
                stage,
                "malformed_tool_output",
                f"Tool '{tool_name}' returned non-JSON output",
                config=config,
            )
    if not isinstance(output, dict):
        return None, make_error(
            stage,
            "malformed_tool_output",
            f"Tool '{tool_name}' returned unexpected payload type",
            config=config,
        )
    return output, None


def extract_evidence_from_tool_payload(payload: dict[str, Any]) -> list[Evidence]:
    """Validate and return Evidence objects embedded in a Phase 2 tool payload."""
    items: list[Evidence] = []
    for raw in payload.get("evidence") or []:
        try:
            items.append(raw if isinstance(raw, Evidence) else Evidence.model_validate(raw))
        except ValidationError:
            continue
    return items
