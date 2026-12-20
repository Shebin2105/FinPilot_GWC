"""Backend configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["openai", "groq"] = "groq"
    llm_temperature: float = Field(default=0, ge=0, le=2)
    finnhub_api_key: SecretStr = SecretStr("")
    data_timeout_seconds: float = Field(default=10, gt=0, le=60)
    data_retries: int = Field(default=1, ge=0, le=3)
    clarification_model: str = ""
    briefing_model: str = ""
    fundamental_model: str = ""
    technical_model: str = ""
    news_model: str = ""
    valuation_model: str = ""
    risk_model: str = ""
    supervisor_model: str = ""
    report_model: str = ""
    agent_fallback_model: str = ""
    agent_token_budget: int = Field(default=16000, ge=100, le=100000)
    agent_output_tokens: int = Field(default=2000, ge=64, le=4096)
    specialist_token_budget: int = Field(default=6000, ge=256, le=50000)
    specialist_output_tokens: int = Field(default=2000, ge=128, le=4096)
    specialist_tool_limit: int = Field(default=5, ge=1, le=12)
    agent_tool_limit: int = Field(default=6, ge=1, le=12)
    clarification_round_limit: int = Field(default=3, ge=1, le=6)
    agent_timeout_seconds: float = Field(default=45, gt=0, le=120)
    supervisor_output_tokens: int = Field(default=1600, ge=256, le=4096)
    report_token_budget: int = Field(default=10000, ge=256, le=50000)
    report_output_tokens: int = Field(default=1200, ge=256, le=4096)
    supervisor_review_limit: int = Field(default=2, ge=1, le=4)
    workflow_followup_limit: int = Field(default=3, ge=0, le=10)
    workflow_concurrency: int = Field(default=3, ge=1, le=5)
    workflow_llm_concurrency: int = Field(default=2, ge=1, le=5)
    workflow_llm_interval_seconds: float = Field(default=0.25, ge=0, le=30, allow_inf_nan=False)
    workflow_timeout_seconds: float = Field(default=180, gt=0, le=600, allow_inf_nan=False)
    workflow_token_budget: int = Field(default=120000, ge=100, le=1000000)
    workflow_llm_limit: int = Field(default=32, ge=1, le=100)
    workflow_tool_limit: int = Field(default=48, ge=1, le=150)
    agent_llm_limit: int = Field(default=6, ge=1, le=16)
    llm_model: str = ""
    openai_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    llm_timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_output_tokens: int = Field(default=4096, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
