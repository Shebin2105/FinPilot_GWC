"""Construct the configured chat model without sending a request."""

from functools import lru_cache
import json
from time import monotonic
from typing import Any, get_args

import httpx
from langchain_core.messages import AIMessage, convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq

from app.core.config import INTAKE_ROLES, AgentRole, DeepSeekModel, Settings, get_settings
from app.core.telemetry import Invocation, emit, retry_index, usage_fields


@lru_cache(maxsize=1)
def _client() -> httpx.Client:
    # A thread-safe pool for LangGraph's bounded worker threads. No SDK retries.
    return httpx.Client(follow_redirects=False, limits=httpx.Limits(max_connections=16))


class ProviderFailure(RuntimeError):
    """Keep response bodies, prompts and authorization headers out of errors."""

    def __init__(self, code: str, status: int | None = None, retry_after: str | None = None,
                 *, schema_keyword: str | None = None):
        super().__init__(code)
        self.code, self.status_code, self.retry_after = code, status, retry_after
        self.schema_keyword = schema_keyword


def _unsupported_keyword(response: httpx.Response) -> str | None:
    """Return a known keyword only. Error messages can echo private request content."""
    if response.status_code != 400 or len(response.content) > 16384:
        return None
    try:
        body = response.json()
    except (ValueError, RecursionError):
        return None
    error = body.get("error", body) if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    if not isinstance(message, str) or "not supported by xgrammar" not in message.lower():
        return None
    for keyword in ("uniqueItems", "minItems", "maxItems", "minLength", "maxLength",
                    "pattern", "patternProperties", "$ref", "contains", "oneOf", "anyOf", "allOf"):
        if f"`{keyword}`" in message:
            return keyword
    return None


def wire_messages(messages):
    wire = convert_to_openai_messages(messages)
    for message, entry in zip(messages, wire, strict=True):
        if isinstance(message, AIMessage) and message.tool_calls:
            # Replay only inside this tool conversation, never in shared state.
            if "reasoning_content" in message.additional_kwargs:
                entry["reasoning_content"] = message.additional_kwargs["reasoning_content"]
    return wire


class ManagedChat(BaseChatModel):
    """Shared message handling with endpoint, credentials and format bound to the provider."""
    settings: Settings = Field(exclude=True, repr=False)
    role: str
    model: str
    max_tokens: int
    reasoning_effort: str

    @property
    def _llm_type(self):
        return self.settings.llm_provider

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools],
                         tool_choice=tool_choice or "auto", **kwargs)

    def with_structured_output(self, schema, *, include_raw=False, method="json_schema", **kwargs):
        definition = kwargs.get("provider_schema") or (
            schema if isinstance(schema, dict) else schema.model_json_schema()
        )
        direct = self.settings.llm_provider == "deepseek"
        response_format = {"type": "json_object"} if direct or method == "json_mode" else {
            "type": "json_schema", "json_schema": {
                "name": getattr(schema, "__name__", "StructuredResponse"), "schema": definition,
            },
        }

        def invoke(messages):
            raw = self.invoke(messages, response_format=response_format, validator=schema,
                              json_definition=definition if direct else None)
            try:
                parsed = json.loads(raw.content)
                if not isinstance(schema, dict):
                    parsed = schema.model_validate(parsed)
            except (ValueError, TypeError) as exc:
                if not include_raw:
                    raise ProviderFailure("malformed_output") from None
                return {"raw": raw, "parsed": None, "parsing_error": exc}
            return {"raw": raw, "parsed": parsed, "parsing_error": None} if include_raw else parsed

        return RunnableLambda(invoke)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        config = self.settings
        validator = kwargs.pop("validator", None)
        wire = wire_messages(messages)
        body = dict(model=self.model, messages=wire, max_tokens=self.max_tokens)
        if config.llm_provider == "deepseek":
            endpoint, key = "https://api.deepseek.com", config.deepseek_api_key
            thinking = self.reasoning_effort != "none"
            body["thinking"] = {"type": "enabled" if thinking else "disabled"}
            if thinking:
                body["reasoning_effort"] = self.reasoning_effort
            definition = kwargs.get("json_definition")
            if definition is not None:
                # Direct JSON mode is syntax-only. Send the same contract we validate
                # locally, once, including the restricted citation set when supplied.
                contract = json.dumps(definition, ensure_ascii=False, separators=(",", ":"))
                if not wire or contract not in str(wire[-1].get("content")):
                    instruction = "Return one JSON object matching this schema: " + contract
                    if wire and wire[0]["role"] == "system" and isinstance(wire[0]["content"], str):
                        wire[0]["content"] += "\n" + instruction
                    else:
                        wire.insert(0, {"role": "system", "content": instruction})
        elif config.llm_provider == "sarvam":
            endpoint, key = config.sarvam_base_url, config.sarvam_api_key
            body["reasoning_effort"] = self.reasoning_effort
        else:
            raise ValueError("Unsupported chat transport")
        for option in ("response_format", "tools", "tool_choice"):
            if option in kwargs:
                body[option] = kwargs[option]
        started = monotonic()
        record = dict(agent=self.role, stage=config.active_stage or self.role,
                      provider=config.llm_provider, model=self.model, reasoning_effort=self.reasoning_effort,
                      retry_count=retry_index.get(), granted_output_tokens=self.max_tokens)
        error = "provider_error"
        try:
            res = _client().post(endpoint + "/chat/completions",
                                 headers={"Authorization": "Bearer " + key.get_secret_value()},
                                 json=body, timeout=config.llm_timeout_seconds)
            if not res.is_success:
                error = {401: "auth_error", 403: "auth_error", 404: "model_unavailable",
                         408: "timeout", 429: "rate_limit"}.get(
                             res.status_code, "provider_error" if res.status_code >= 500 else "invalid_request")
                raise ProviderFailure(error, res.status_code, res.headers.get("retry-after"),
                                      schema_keyword=_unsupported_keyword(res))
            data = res.json()
            usage = data.get("usage") or {}
            record.update(usage_fields(config, usage))
            choice = data["choices"][0]
            message = choice["message"]
            finish = choice.get("finish_reason")
            text = message.get("content") or ""
            calls = message.get("tool_calls") or []
            record.update(finish_reason=finish, tool_calls=len(calls))
            error = "output_truncated" if finish == "length" else None
            extra = {}
            if calls and not error:
                extra["tool_calls"] = calls
                if message.get("reasoning_content") is not None:
                    extra["reasoning_content"] = message["reasoning_content"]
            raw = AIMessage(
                content=text, additional_kwargs=extra,
                response_metadata={"finish_reason": finish, "token_usage": usage},
                usage_metadata={"input_tokens": record["input_tokens"], "output_tokens": record["output_tokens"],
                                "total_tokens": record["input_tokens"] + record["output_tokens"]},
            )
            if not error and (raw.invalid_tool_calls or (not text.strip() and not calls)):
                error = "malformed_output"
            if validator is not None and not error:
                try:
                    parsed = json.loads(text)
                    if not isinstance(validator, dict):
                        validator.model_validate(parsed)
                except (TypeError, ValueError):
                    error = "malformed_output"
            return ChatResult(generations=[ChatGeneration(message=raw)])
        except ProviderFailure:
            raise
        except httpx.HTTPError as exc:
            error = "timeout" if isinstance(exc, httpx.TimeoutException) else "connection_error"
            raise ProviderFailure(error) from None
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            error = "malformed_output"
            raise ProviderFailure(error) from None
        finally:
            emit(Invocation(**record, success=error is None, error_code=error,
                            latency_ms=round((monotonic() - started) * 1000, 2)))


@lru_cache(maxsize=64)
def _sarvam_model(role, stage, limit, effort, key, url, model, timeout, rates):
    config = Settings(_env_file=None, llm_provider="sarvam", active_stage=stage,
                      sarvam_api_key=key, sarvam_model=model, sarvam_base_url=url, llm_timeout_seconds=timeout,
                      sarvam_input_inr=rates[0], sarvam_cached_inr=rates[1], sarvam_output_inr=rates[2],
                      sarvam_price_until=rates[3])
    return ManagedChat(settings=config, role=role, model=model, max_tokens=limit, reasoning_effort=effort)


def sarvam_chat(config: Settings, *, role: str, stage: str, max_tokens: int, effort: str) -> ManagedChat:
    """Bind a single deployment without sharing agent prompts, tools or job state."""
    if config.llm_provider != "sarvam" or not config.sarvam_api_key.get_secret_value().strip():
        raise ValueError("Set SARVAM_API_KEY in backend/.env")
    if max_tokens <= 0:
        raise ValueError("Expected a positive completion limit")
    return _sarvam_model(
        role, stage, max_tokens, effort, config.sarvam_api_key, config.sarvam_base_url,
        config.sarvam_model, config.llm_timeout_seconds,
        (config.sarvam_input_inr, config.sarvam_cached_inr, config.sarvam_output_inr,
         config.sarvam_price_until),
    )


@lru_cache(maxsize=8)
def _groq_intake_model(key, model, temperature, timeout, effort):
    """Reuse SDK connections. Tool bindings and response formats stay per request."""
    return ChatGroq(api_key=key, model=model, temperature=temperature, timeout=timeout,
                    max_retries=0, max_tokens=None, reasoning_effort=effort)


def _groq_id(value: str) -> str:
    model = value.strip()
    if model in get_args(DeepSeekModel):
        raise ValueError("Direct DeepSeek model IDs cannot be sent to Groq")
    return model


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    config = settings or get_settings()
    if config.managed_chat:
        return get_role_llm("fundamental", config)
    if config.llm_provider != "groq":
        raise ValueError("Unsupported inference provider")
    if (
        not config.groq_api_key.get_secret_value().strip()
        or not config.llm_model.strip()
    ):
        raise ValueError("Set GROQ_API_KEY and LLM_MODEL in backend/.env")
    return ChatGroq(
        api_key=config.groq_api_key,
        model=_groq_id(config.llm_model),
        temperature=config.llm_temperature,
        timeout=config.llm_timeout_seconds,
        max_retries=0,
        max_tokens=config.llm_max_output_tokens,
    )


def role_models(role: AgentRole, config: Settings) -> list[str]:
    if role in INTAKE_ROLES:
        config = config.for_stage(role)
    role_map = {
        "clarifier": config.clarification_model,
        "briefing": config.briefing_model,
        "fundamental": config.fundamental_model,
        "technical": config.technical_model,
        "news": config.news_model,
        "valuation": config.valuation_model,
        "risk": config.risk_model,
        "supervisor": config.supervisor_model,
        "answering": config.report_model.strip() or config.supervisor_model,
        "report_generator": config.report_model.strip() or config.supervisor_model,
    }
    if role not in role_map:
        raise ValueError(f"Unknown agent role: {role}")
    if config.llm_provider == "deepseek":
        return [config.deepseek_role_models.get(role, config.deepseek_model)]
    if config.llm_provider == "sarvam":
        return [config.sarvam_model]
    primary = role_map[role].strip() or config.llm_model
    return list(
        dict.fromkeys(
            model.strip()
            for model in (primary, config.agent_fallback_model)
            if model.strip()
        )
    )


def get_role_llm(
    role: AgentRole,
    settings: Settings | None = None,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
) -> BaseChatModel:
    config = settings or get_settings()
    if role in INTAKE_ROLES:
        config = config.for_stage(role)
    if config.llm_provider == "deepseek":
        if not config.deepseek_api_key.get_secret_value().strip():
            raise ValueError("Set DEEPSEEK_API_KEY in backend/.env")
        selected = role_models(role, config)[0]
        if model and model != selected:
            raise ValueError("Model is not configured for direct DeepSeek")
        stage = config.active_stage or ("supervisor_plan" if role == "supervisor" else role)
        policy = config.chat_policy(role, stage)
        return ManagedChat(settings=config, role=role, model=selected,
                           max_tokens=min(max_tokens or policy.max_tokens, policy.max_tokens),
                           reasoning_effort=policy.effort)
    if config.llm_provider == "sarvam":
        if model and model != config.sarvam_model:
            raise ValueError("Model is not configured for Sarvam")
        stage = config.active_stage or ("supervisor_plan" if role == "supervisor" else role)
        policy = config.chat_policy(role, stage)
        return sarvam_chat(config, role=role, stage=stage, effort=policy.effort,
                           max_tokens=min(max_tokens or policy.max_tokens, policy.max_tokens))
    if config.llm_provider != "groq":
        raise ValueError("Unsupported inference provider")
    if not config.groq_api_key.get_secret_value().strip():
        raise ValueError("Set GROQ_API_KEY in backend/.env")
    candidates = role_models(role, config)
    selected = (model or (candidates[0] if candidates else "")).strip()
    if not selected:
        raise ValueError(f"No model configured for role '{role}'")
    reasoning_effort = None
    if selected in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
        reasoning_effort = "high" if role == "supervisor" else "low"
    if role in INTAKE_ROLES:
        if selected not in candidates:
            raise ValueError("Unconfigured intake model")
        return _groq_intake_model(config.groq_api_key, _groq_id(selected), config.llm_temperature,
                                  config.llm_timeout_seconds, reasoning_effort)
    return ChatGroq(
        api_key=config.groq_api_key,
        model=_groq_id(selected),
        temperature=config.llm_temperature,
        timeout=config.llm_timeout_seconds,
        max_retries=0,
        max_tokens=max_tokens or config.agent_output_tokens,
        reasoning_effort=reasoning_effort,
    )


def extract_token_usage(message: Any) -> dict[str, int]:
    """Read token counts from a LangChain AIMessage without assuming provider shape."""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        total = int(usage.get("total_tokens") or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}
    meta = getattr(message, "response_metadata", None) or {}
    token_usage = meta.get("token_usage") if isinstance(meta, dict) else None
    if isinstance(token_usage, dict):
        inp = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
        out = int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)
        total = int(token_usage.get("total_tokens") or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
