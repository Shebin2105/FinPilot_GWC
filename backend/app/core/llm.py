"""Construct the configured chat model without sending a request."""

from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq

from app.core.config import Settings, get_settings

AgentRole = Literal[
    "clarifier",
    "briefing",
    "fundamental",
    "technical",
    "news",
    "valuation",
    "risk",
    "supervisor",
    "report_generator",
]


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    config = settings or get_settings()
    if config.llm_provider != "groq":
        raise ValueError("Only Groq is currently configured for inference")
    if (
        not config.groq_api_key.get_secret_value().strip()
        or not config.llm_model.strip()
    ):
        raise ValueError("Set GROQ_API_KEY and LLM_MODEL in backend/.env")
    return ChatGroq(
        api_key=config.groq_api_key,
        model=config.llm_model.strip(),
        temperature=config.llm_temperature,
        timeout=config.llm_timeout_seconds,
        max_retries=config.llm_max_retries,
        max_tokens=config.llm_max_output_tokens,
    )


def role_models(role: AgentRole, config: Settings) -> list[str]:
    role_map = {
        "clarifier": config.clarification_model,
        "briefing": config.briefing_model,
        "fundamental": config.fundamental_model,
        "technical": config.technical_model,
        "news": config.news_model,
        "valuation": config.valuation_model,
        "risk": config.risk_model,
        "supervisor": config.supervisor_model,
        "report_generator": config.report_model.strip() or config.supervisor_model,
    }
    if role not in role_map:
        raise ValueError(f"Unknown agent role: {role}")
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
    if config.llm_provider != "groq":
        raise ValueError("Only Groq is currently configured for inference")
    if not config.groq_api_key.get_secret_value().strip():
        raise ValueError("Set GROQ_API_KEY in backend/.env")
    candidates = role_models(role, config)
    selected = (model or (candidates[0] if candidates else "")).strip()
    if not selected:
        raise ValueError(f"No model configured for role '{role}'")
    reasoning_effort = "low" if role == "report_generator" and selected in {
        "openai/gpt-oss-20b", "openai/gpt-oss-120b",
    } else None
    return ChatGroq(
        api_key=config.groq_api_key,
        model=selected,
        temperature=config.llm_temperature,
        timeout=config.llm_timeout_seconds,
        max_retries=config.llm_max_retries,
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
