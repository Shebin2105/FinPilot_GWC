import pytest
from app.main import create_app
from app.vault.config import VaultSettings
from fastapi.testclient import TestClient
from pydantic import ValidationError


def private_settings(**overrides):
    return VaultSettings(
        _env_file=None,
        **{
            "finpilot_auth_enabled": True,
            "vault_enabled": True,
            "supabase_url": "https://fixture.supabase.co",
            "supabase_publishable_key": "sb_publishable_fixture",
            "supabase_secret_key": "sb_secret_fixture",
            "finpilot_owner_email": "owner@example.org",
            **overrides,
        },
    )


def test_stock_startup_has_no_private_or_external_side_effects(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Disabled startup tried to open a private resource")

    monkeypatch.setattr("app.core.llm._client", forbidden)
    monkeypatch.setattr("app.vault.config.VaultSettings.local_encoder_directory", forbidden)
    # Windows asyncio uses a local socket pair to wake the event loop.
    # Block real HTTP transports without interfering with that loopback pair.
    monkeypatch.setattr("httpx.HTTPTransport.handle_request", forbidden)
    monkeypatch.setattr("httpx.AsyncHTTPTransport.handle_async_request", forbidden)
    with TestClient(create_app(vault=VaultSettings(_env_file=None))) as client:
        for path in ("/health", "/api/v1/health"):
            assert client.get(path).json() == {"status": "ok"}
        assert client.post("/api/v1/vault/questions", json={}).status_code == 404
        assert client.post("/api/v1/vault/documents", content=b"secret").status_code == 404
        assert client.get("/api/v1/auth/callback").status_code == 404
        assert client.get("/api/v1/analysis/jobs/unknown").status_code == 404


def test_no_anonymous_workspace_even_when_an_operator_sets_both_flags():
    with pytest.raises(ValueError, match="authenticated"):
        VaultSettings(_env_file=None, vault_enabled=True)
    with pytest.raises(ValueError, match="requires the Vault"):
        VaultSettings(_env_file=None, vault_external_processing=True)
    for enabled in (False, True):
        with TestClient(
            create_app(vault=private_settings(vault_enabled=enabled), run_worker=False)
        ) as client:
            assert client.get("/api/v1/analysis/jobs/unknown").status_code == 401
            assert client.get("/api/v1/vault/documents").status_code == (401 if enabled else 404)
            assert client.get("/api/v1/auth/session").json() == {"mode": "login"}


def test_dotenv_callback_and_serialization_exclude_account_data(tmp_path):
    env = tmp_path / "synthetic.env"
    env.write_text(
        "FINPILOT_AUTH_ENABLED=1\nVAULT_ENABLED=true\nFRONTEND_URL=http://localhost:5173/\n"
        "SUPABASE_URL=https://fixture.supabase.co\nSUPABASE_SECRET_KEY=sb_secret_private\n"
        "SUPABASE_PUBLISHABLE_KEY=sb_publishable_private\nFINPILOT_OWNER_EMAIL=owner@example.org\n"
        "VAULT_EMBED_MODEL_PATH=private-model\nSARVAM_API_KEY=unrelated\n",
        encoding="utf-8",
    )
    settings = VaultSettings(_env_file=env)
    assert settings.auth_callback_url == "http://localhost:5173/api/v1/auth/callback"
    assert settings.vault_enabled and not settings.vault_external_processing
    for output in (repr(settings), settings.model_dump_json()):
        for marker in (
            "sb_secret_",
            "sb_publishable_",
            "fixture.supabase.co",
            "example.org",
            "private-model",
            "unrelated",
        ):
            assert marker not in output


@pytest.mark.parametrize(
    "origin",
    [
        "https://fixture.supabase.co.example.org",
        "https://fixture.supabase.co@evil.example",
        "https://fixture.supabase.co/path",
        "https://fixture.supabase.co#fragment",
        "http://fixture.supabase.co",
        "https://fixture.supabase.co:9000",
        "https://fixture.supabase.co/?redirect=https://evil.example",
        "http://[",
    ],
)
def test_invalid_service_origin_never_receives_server_key(origin):
    with pytest.raises(ValidationError) as error:
        private_settings(supabase_url=origin)
    assert "sb_secret_fixture" not in str(error.value)


@pytest.mark.parametrize(
    "changes",
    [
        {"supabase_publishable_key": "sb_secret_wrong_slot"},
        {"supabase_secret_key": "sb_publishable_wrong_slot"},
        {"finpilot_owner_email": "untrusted"},
        {"frontend_url": "http://public.example"},
        {"frontend_url": "https://portal.example/redirect"},
        {"supabase_storage_bucket": "../other"},
        {"vault_max_selected_docs": 0},
        {"vault_max_selected_docs": 6},
        {"vault_max_pages": 301},
        {"vault_max_upload_bytes": 20 * 1024 * 1024 + 1},
        {"vault_chunk_tokens": 48},
        {"vault_final_k": 13},
        {"vault_lexical_k": 11},
        {"vault_dense_k": 9},
        {"vault_max_local_search_retries": 2},
        {"vault_verified_model": "synthetic-incomplete"},
        {
            "vault_verified_model": "synthetic",
            "vault_model_context_tokens": 2048,
            "vault_model_output_tokens": 1792,
        },
    ],
)
def test_bad_boundary_config_fails_before_accepting_requests(changes):
    with pytest.raises(ValidationError):
        private_settings(**changes)


def test_model_resolution_is_explicit_local_and_optional(tmp_path):
    missing = tmp_path / "no-weights"
    assert private_settings(vault_embed_model_path=str(missing)).local_encoder_directory() is None
    assert private_settings(vault_embed_model_path="vendor/model").local_encoder_directory() is None
    assert private_settings(vault_embed_model_path=r"\\server\share").local_encoder_directory() is None
    directory = str(tmp_path.resolve())
    assert (
        private_settings(vault_embed_model_path=directory).local_encoder_directory()
        == tmp_path.resolve()
    )
    assert (
        private_settings(vault_enabled=False, vault_embed_model_path=directory).local_encoder_directory()
        is None
    )


def test_chunking_respects_encoder_after_heading_and_special_tokens():
    settings = private_settings()
    assert settings.chunk_content_limit(encoder_limit=256, prefix_tokens=14, special_tokens=2) == 240
    assert settings.chunk_content_limit(encoder_limit=512, prefix_tokens=14, special_tokens=2) == 320
    with pytest.raises(ValueError, match="overlap"):
        settings.chunk_content_limit(encoder_limit=64, prefix_tokens=14, special_tokens=2)
    with pytest.raises(ValueError):
        settings.chunk_content_limit(encoder_limit=256, prefix_tokens=-1, special_tokens=2)
