from app.core.config import Settings
from app.core.llm import role_models


def test_models():
    cfg = Settings(_env_file=None, llm_provider="groq",llm_model="small", briefing_model="large",
                   clarification_model="",agent_fallback_model="large")
    assert role_models("clarifier",cfg) == ["small","large"]
    assert role_models("briefing",cfg) == ["large"]


def test_supervisor_override_and_whitespace_inheritance():
    cfg = Settings(
        _env_file=None, llm_provider="groq", llm_model="small", supervisor_model=" large ",
        fundamental_model="   ", agent_fallback_model="backup",
    )
    assert role_models("supervisor", cfg) == ["large", "backup"]
    assert role_models("fundamental", cfg) == ["small", "backup"]
