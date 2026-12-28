"""Backend configuration."""

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

INTAKE_ROLES = frozenset({"clarifier", "briefing"})
ROLE_TOKENS = {
    # Fixed for research and publication. The answering entry sizes the overall
    # workflow only. At handoff it can also use unspent research allowances.
    "supervisor": 19_000, "fundamental": 9_500, "technical": 5_000,
    "news": 5_500, "valuation": 8_000, "risk": 7_500, "report_generator": 6_500, "answering": 25_000,
}
GLOBAL_TOKEN_LIMIT = sum(ROLE_TOKENS.values())

DeepSeekModel = Literal["deepseek-flash", "deepseek-v4-pro"]
AgentRole = Literal[
    "clarifier", "briefing", "fundamental", "technical", "news",
    "valuation", "risk", "supervisor", "report_generator", "answering",
]


class StagePolicy(BaseModel):
    effort: Literal["none", "low", "high", "max"]
    max_tokens: int = Field(ge=128, le=32000)


def default_policies() -> dict[str, StagePolicy]:
    return {
        stage: StagePolicy(effort=effort, max_tokens=limit)
        for stage, effort, limit in (
            ("clarifier", "low", 2000), ("briefing", "low", 3000),
            # Analysis and repair can use the role's entire remaining allowance.
            # Keep routing bounded so tool selection leaves room for synthesis.
            ("supervisor_plan", "high", ROLE_TOKENS["supervisor"]),
            ("supervisor_review", "high", ROLE_TOKENS["supervisor"]),
            ("supervisor_followup", "low", ROLE_TOKENS["supervisor"]),
            ("supervisor_reconcile", "low", ROLE_TOKENS["supervisor"]),
            ("supervisor_repair", "none", ROLE_TOKENS["supervisor"]),
            ("answering", "high", 32_000),  # common per-response transport ceiling
            *((role, "low" if role == "fundamental" else "none", limit)
              for role, limit in ROLE_TOKENS.items() if role not in {"supervisor", "answering"}),
            ("tool_selection", "none", 1200), ("repair", "none", ROLE_TOKENS["supervisor"]),
        )
    }


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["openai", "groq", "sarvam", "deepseek"] = "sarvam"
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_model: DeepSeekModel = "deepseek-flash"
    deepseek_role_models: dict[AgentRole, DeepSeekModel] = Field(default_factory=dict)
    deepseek_stages: dict[str, StagePolicy] = Field(default_factory=dict)
    deepseek_escalate_conflicts: bool = False
    sarvam_api_key: SecretStr = SecretStr("")
    sarvam_base_url: Literal["https://api.sarvam.ai/v2"] = "https://api.sarvam.ai/v2"
    sarvam_model: str = Field(default="deepseekv4.1-flash-1214", pattern=r"^[a-zA-Z0-9._-]+$")
    sarvam_stages: dict[str, StagePolicy] = Field(default_factory=dict)
    sarvam_input_inr: float = Field(default=14, ge=0, allow_inf_nan=False)
    sarvam_cached_inr: float = Field(default=0.25, ge=0, allow_inf_nan=False)
    sarvam_output_inr: float = Field(default=55, ge=0, allow_inf_nan=False)
    sarvam_price_until: date = date(2026, 12, 31)
    sarvam_escalate_conflicts: bool = False
    active_stage: str = Field(default="", exclude=True)
    sarvam_live_budget_inr: float = Field(default=0, ge=0, allow_inf_nan=False)

    llm_temperature: float = Field(default=0, ge=0, le=2)
    sec_user_agent: str = Field(default="", max_length=180, repr=False)
    india_results_dir: str = ""
    sarvam_target_tokens: int = Field(default=60000, ge=1000, le=1000000)
    tavily_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    tavily_credit_limit: int = Field(default=5, ge=0, le=5)
    investor_relations_urls: dict[str, list[str]] = Field(default_factory=dict)
    investor_relations_enabled: bool = True
    finnhub_api_key: SecretStr = SecretStr("")
    data_timeout_seconds: float = Field(default=10, gt=0, le=60)
    data_retries: int = Field(default=1, ge=0, le=3)
    groq_intake_model: Literal["openai/gpt-oss-120b", "openai/gpt-oss-20b"] = "openai/gpt-oss-120b"
    groq_intake_fallback: Literal["openai/gpt-oss-120b", "openai/gpt-oss-20b", ""] = "openai/gpt-oss-20b"
    clarification_model: str = ""
    briefing_model: str = ""
    fundamental_model: str = ""
    technical_model: str = ""
    news_model: str = ""
    valuation_model: str = ""
    risk_model: str = ""
    supervisor_model: str = ""
    report_model: str = ""
    answering_enabled: bool = True
    answering_timeout_seconds: float = Field(default=45, gt=0, le=120)
    agent_fallback_model: str = ""
    agent_token_budget: int = Field(default=16000, ge=100, le=100000)
    agent_output_tokens: int = Field(default=2000, ge=64, le=32000)
    specialist_token_budget: int = Field(default=6000, ge=256, le=50000)
    specialist_output_tokens: int = Field(default=2000, ge=128, le=32000)
    specialist_tool_limit: int = Field(default=5, ge=1, le=12)
    agent_tool_limit: int = Field(default=6, ge=1, le=12)
    clarification_round_limit: int = Field(default=3, ge=1, le=6)
    agent_timeout_seconds: float = Field(default=120, gt=0, le=120)
    supervisor_output_tokens: int = Field(default=1600, ge=256, le=32000)
    # Local ceiling also applies outside a workflow.
    report_token_budget: int = Field(
        default=ROLE_TOKENS["report_generator"], ge=256, le=50000,
    )
    report_output_tokens: int = Field(default=1200, ge=256, le=32000)
    supervisor_review_limit: int = Field(default=3, ge=1, le=4)
    workflow_followup_limit: int = Field(default=3, ge=0, le=10)
    workflow_concurrency: int = Field(default=3, ge=1, le=5)
    workflow_llm_concurrency: int = Field(default=2, ge=1, le=5)
    workflow_llm_interval_seconds: float = Field(default=0.25, ge=0, le=30, allow_inf_nan=False)
    workflow_timeout_seconds: float = Field(default=480, gt=0, le=600, allow_inf_nan=False)
    workflow_token_budget: int = Field(default=GLOBAL_TOKEN_LIMIT, ge=100, le=1000000)
    workflow_llm_limit: int = Field(default=32, ge=1, le=100)
    workflow_data_limit: int = Field(default=40, ge=1, le=200)
    workflow_tool_limit: int = Field(default=48, ge=1, le=150)
    agent_llm_limit: int = Field(default=6, ge=1, le=16)
    llm_model: str = ""
    openai_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    llm_timeout_seconds: float = Field(default=75, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_output_tokens: int = Field(default=4096, gt=0)

    @property
    def managed_chat(self) -> bool:
        """Providers using our HTTP transport, admission and retry handling."""
        return self.llm_provider in {"deepseek", "sarvam"}

    @model_validator(mode="after")
    def provider_defaults(self):
        self.workflow_token_budget = min(GLOBAL_TOKEN_LIMIT, self.workflow_token_budget)
        policies = default_policies()
        if unknown := self.sarvam_stages.keys() - policies.keys():
            raise ValueError(f"Unknown Sarvam stages: {sorted(unknown)}")
        self.sarvam_stages = policies | self.sarvam_stages
        if unknown := self.deepseek_stages.keys() - policies.keys():
            raise ValueError(f"Unknown DeepSeek stages: {sorted(unknown)}")
        self.deepseek_stages = policies | self.deepseek_stages
        if self.managed_chat and "specialist_token_budget" not in self.model_fields_set:
            self.specialist_token_budget = 16000
        return self

    def chat_policy(self, role: str, stage: str) -> StagePolicy:
        """Keep valuation in direct-answer mode even on shared tool and repair stages."""
        policies = self.deepseek_stages if self.llm_provider == "deepseek" else self.sarvam_stages
        policy = policies[stage]
        if role == "answering":
            return policy.model_copy(update={"effort": "high"})
        if role == "valuation" or stage == "valuation":
            return policy.model_copy(update={"effort": "none"})
        return policy

    def for_stage(self, stage: str, *, conflict: bool = False) -> "Settings":
        if stage in INTAKE_ROLES and self.llm_provider != "groq":
            # Isolate intake from research credentials, model overrides and repair policies.
            return self.model_copy(update={
                "llm_provider": "groq", "active_stage": stage,
                "clarification_model": self.groq_intake_model, "briefing_model": self.groq_intake_model,
                "agent_fallback_model": self.groq_intake_fallback,
            })
        if not self.managed_chat:
            return self
        direct = self.llm_provider == "deepseek"
        policies = self.deepseek_stages if direct else self.sarvam_stages
        policy = policies[stage]
        escalate = self.deepseek_escalate_conflicts if direct else self.sarvam_escalate_conflicts
        if stage in {"supervisor_repair", "valuation"}:
            # A retry must not repeat a reasoning-only failure, even with an old stage override.
            policies = {**policies, stage: policy.model_copy(update={"effort": "none"})}
        elif conflict and escalate and policy.effort in {"none", "low"}:
            policies = {**policies, stage: policy.model_copy(update={"effort": "high"})}
        return self.model_copy(update={
            ("deepseek_stages" if direct else "sarvam_stages"): policies,
            "active_stage": stage, "agent_output_tokens": policy.max_tokens,
            "specialist_output_tokens": policy.max_tokens, "report_output_tokens": policy.max_tokens,
            "supervisor_output_tokens": policy.max_tokens,
        })


@lru_cache
def get_settings() -> Settings:
    return Settings()
