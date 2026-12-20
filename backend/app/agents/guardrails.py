"""Reusable runtime guardrails for FinPilot agents."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import re
import time
import unicodedata
from typing import Any, Literal, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.llm import AgentRole, extract_token_usage, get_role_llm, role_models
from app.core.execution import ExecutionLimit, execution_context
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
            config.groq_api_key.get_secret_value(),
            config.openai_api_key.get_secret_value(),
            config.finnhub_api_key.get_secret_value(),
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
        return self.total_tokens >= self.token_budget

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


_STOP_MODEL_CODES = {"auth_error", "budget_exhausted", "llm_limit_reached"}


def stop_model_attempts(code: str, budget: AgentBudget) -> bool:
    return code in _STOP_MODEL_CODES or budget.is_timed_out()


def model_prompt_cost(messages: list[BaseMessage], schema: Any) -> tuple[int, int]:
    """Estimate local input tokens and compute a conservative workflow reservation."""
    payload = [message.model_dump(mode="json", exclude_none=True) for message in messages]
    encoded = json.dumps([payload, schema], ensure_ascii=False, separators=(",", ":"), default=str)
    byte_count = len(encoded.encode("utf-8"))
    framing = 256 + 32 * len(messages)
    return (byte_count + 2) // 3 + framing // 4, byte_count + framing


def model_call_limits(
    messages: list[BaseMessage], schema: Any, budget: AgentBudget, output_limit: int,
    *, keep_tokens: int = 0,
) -> tuple[int, int]:
    """Cap a reply while leaving any requested reserve for the final specialist draft."""
    if execution_context.get() is None and not keep_tokens:
        return min(output_limit, budget.remaining_tokens()), 0
    estimated, reservation = model_prompt_cost(messages, schema) if execution_context.get() else (0, 0)
    max_tokens = min(output_limit, budget.remaining_tokens() - estimated - keep_tokens)
    if max_tokens < MIN_REPLY_TOKENS:
        raise ExecutionLimit("budget_exhausted", "Agent token allowance has insufficient room for prompt and reply")
    return max_tokens, reservation + max_tokens if reservation else 0


def invoke_research_model(
    runnable: Any,
    messages: list[BaseMessage],
    config: Settings,
    budget: AgentBudget,
    model: str,
    *,
    reservation: int,
) -> Any:
    """Route Phase 5 model attempts through shared admission and count actual responses."""
    execution = execution_context.get()
    if execution is not None and budget.llm_attempts >= config.agent_llm_limit:
        raise ExecutionLimit("llm_limit_reached")
    budget.llm_attempts += 1
    try:
        if execution is None:
            response = runnable.invoke(messages)
        else:
            response = execution.model(
                lambda: runnable.invoke(messages),
                agent=budget.agent, model=model, reserve=reservation,
                timeout=min(budget.remaining_seconds(), config.llm_timeout_seconds),
            )
    except ExecutionLimit:
        raise
    except Exception:
        if execution is not None:
            budget.record_usage({}, model=model)
        raise
    raw = response.get("raw") if isinstance(response, dict) else response
    budget.record_usage(extract_token_usage(raw), model=model)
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
) -> tuple[T | None, bool]:
    """Run one model with a bounded same-model retry on malformed output.

    Returns (validated, stop_all). stop_all is True when timeout or token budget
    ends the whole fallback chain.
    """
    structured: Any = None
    attempt_messages = messages
    schema_definition = provider_schema if provider_schema is not None else schema.model_json_schema()
    for attempt in range(MAX_MALFORMED_RETRIES + 1):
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
        max_tokens: int | None = None
        if llm_factory is None:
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
            if structured is None or llm_factory is None or method == "json_mode":
                llm = (
                    llm_factory(model_name)
                    if llm_factory is not None
                    else get_role_llm(role, config, model=model_name, max_tokens=capped_reply)
                )
                if method == "json_schema" and provider_schema is not None and llm_factory is None:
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
            if code != "malformed_output" or structured is None:
                return None, stop_model_attempts(code, budget)
            failure = "the structured tool call could not be parsed"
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

        if attempt < MAX_MALFORMED_RETRIES:
            log_agent_event(
                role,
                "malformed_retry",
                config=config,
                research_id=budget.research_id,
                model=model_name,
            )
            repair_request = "Reply again using only the required structured output, matching the schema exactly."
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
) -> tuple[T | None, list[ResearchError]]:
    """Invoke role models in order with structured output validation and fallback."""
    errors: list[ResearchError] = []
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
            json_repair, structured_method, provider_schema,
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
