"""Startup policy for account-scoped research and optional external processing."""

import re
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

from app.core.config import Settings
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _origin(value: str, *, supabase: bool) -> bool:
    """Accept only a project origin or an explicit loopback development origin."""
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        return False
    if (
        not url.hostname
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or any(c.isspace() or ord(c) < 32 or c in "\\?#" for c in value)
    ):
        return False
    if url.hostname in {"localhost", "127.0.0.1", "::1"}:
        return url.scheme in {"http", "https"} and bool(port)
    if url.scheme != "https" or port not in (None, 443):
        return False
    if supabase:
        return bool(re.fullmatch(r"[a-z0-9]+\.supabase\.co", url.hostname))
    return all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label) for label in url.hostname.split(".")
    )


class VaultSettings(BaseSettings):
    """Keep account keys out of stock Settings, LangGraph state and LLM clients."""

    model_config = SettingsConfigDict(
        env_file=Settings.model_config["env_file"],
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )
    finpilot_auth_enabled: bool = False
    finpilot_allowed_emails: str = Field(default="", repr=False, exclude=True)
    vault_quota_bytes: int = Field(default=250 * 1024 * 1024, gt=0)
    vault_enabled: bool = False
    vault_external_processing: bool = False
    vault_session_budget_inr: Decimal = Field(
        default=Decimal(0), ge=0, allow_inf_nan=False, decimal_places=6
    )
    frontend_url: str = "http://localhost:5173"
    finpilot_owner_email: SecretStr = Field(default=SecretStr(""), repr=False, exclude=True)
    supabase_url: str = Field(default="", repr=False, exclude=True)
    supabase_publishable_key: SecretStr = Field(default=SecretStr(""), repr=False, exclude=True)
    supabase_secret_key: SecretStr = Field(default=SecretStr(""), repr=False, exclude=True)
    supabase_storage_bucket: str = Field(default="research-vault", pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")

    vault_max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0, le=20 * 1024 * 1024)
    vault_max_pages: int = Field(default=300, ge=1, le=300)
    vault_max_selected_docs: int = Field(default=5, ge=1, le=5)
    vault_embed_model_path: str = Field(default="", exclude=True, repr=False)
    vault_encoder_batch: int = Field(default=8, ge=1, le=64)
    vault_chunk_tokens: int = Field(default=320, ge=32, le=2048)
    vault_overlap_tokens: int = Field(default=48, ge=0)
    vault_lexical_k: int = Field(default=20, ge=1, le=100)
    vault_dense_k: int = Field(default=20, ge=1, le=100)
    vault_rrf_k: int = Field(default=60, ge=1)
    vault_rerank_k: int = Field(default=12, ge=1)
    vault_final_k: int = Field(default=6, ge=1, le=8)
    vault_evidence_token_cap: int = Field(default=3500, gt=0)
    vault_max_local_search_retries: int = Field(default=1, ge=0, le=1)

    # A deployment tuple is a local attestation. Never guess a context size or
    # silently reuse an old verification after the configured Sarvam model changes.
    vault_verified_model: str = ""
    vault_model_context_tokens: int = Field(default=0, ge=0)
    vault_model_output_tokens: int = Field(default=0, ge=0)
    vault_context_headroom_tokens: int = Field(default=256, ge=1)
    vault_analyst_timeout_seconds: float = Field(default=90, gt=0, le=300, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_policy(self) -> "VaultSettings":
        if self.vault_external_processing and not self.vault_enabled:
            raise ValueError("External document processing requires the Vault")
        if self.vault_enabled and not self.finpilot_auth_enabled:
            raise ValueError("Vault requires authenticated FinPilot accounts")
        if self.finpilot_auth_enabled:
            self._check_identity()
        if self.vault_overlap_tokens >= self.vault_chunk_tokens:
            raise ValueError("Vault overlap must be smaller than the chunk size")
        if (
            not self.vault_final_k
            <= self.vault_rerank_k
            <= min(self.vault_lexical_k, self.vault_dense_k)
        ):
            raise ValueError("Vault shortlist must fit either search path and cover the final selection")
        deployment = (
            self.vault_verified_model.strip(),
            self.vault_model_context_tokens,
            self.vault_model_output_tokens,
        )
        if any(deployment):
            if not all(deployment) or not re.fullmatch(r"[a-zA-Z0-9._-]+", self.vault_verified_model):
                raise ValueError("Set the verified model, context and output limits together")
            if (
                self.vault_model_output_tokens + self.vault_context_headroom_tokens
                >= self.vault_model_context_tokens
            ):
                raise ValueError("The verified deployment has no space left for a prompt")
        return self

    def _check_identity(self) -> None:
        if not _origin(self.frontend_url, supabase=False) or not _origin(
            self.supabase_url, supabase=True
        ):
            raise ValueError("Invalid application or Supabase project origin")
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", self.finpilot_owner_email.get_secret_value()):
            raise ValueError("Configure the verified owner email for account bootstrap")
        if not self.supabase_publishable_key.get_secret_value().startswith("sb_publishable_"):
            raise ValueError("Configure the Supabase publishable key")
        if not self.supabase_secret_key.get_secret_value().startswith("sb_secret_"):
            raise ValueError("Configure the server-only Supabase secret key")

    @property
    def auth_callback_url(self) -> str:
        return self.frontend_url.rstrip("/") + "/api/v1/auth/callback"

    def local_encoder_directory(self) -> Path | None:
        """Return only a provisioned local directory. Never resolve a remote model ID."""
        if not self.vault_enabled or not self.vault_embed_model_path.strip():
            return None
        path = Path(self.vault_embed_model_path)
        if not path.is_absolute() or str(path).startswith(("\\\\", "//")):
            return None
        try:
            return path.resolve(strict=True) if path.is_dir() else None
        except (OSError, RuntimeError):
            return None

    def chunk_content_limit(self, *, encoder_limit: int, prefix_tokens: int, special_tokens: int) -> int:
        """Size the text after headings and special tokens to prevent silent truncation."""
        if encoder_limit <= 0 or min(prefix_tokens, special_tokens) < 0:
            raise ValueError("Invalid encoder metadata")
        limit = min(self.vault_chunk_tokens, encoder_limit - prefix_tokens - special_tokens)
        if limit <= self.vault_overlap_tokens:
            raise ValueError("Encoder window cannot advance beyond the overlap")
        return limit
