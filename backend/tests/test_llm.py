from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq

from app.core.config import Settings
from app.core.llm import get_llm, get_role_llm
from app.models.schemas import ResearchRequest


def test_groq():
    config = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_model="test",
        groq_api_key="mock",
        llm_temperature=0.2,
    )
    model = get_llm(config)
    assert model.temperature == 0.2
    assert (
        model.bind_tools([ResearchRequest]).kwargs["tools"][0]["function"]["name"]
        == "ResearchRequest"
    )
    reply = AIMessage(
        content="",
        tool_calls=[
            {"name": "ResearchRequest", "args": {"query": "Example"}, "id": "call_1"}
        ],
    )
    parser = model.with_structured_output(ResearchRequest, method="function_calling")
    with patch.object(ChatGroq, "invoke", return_value=reply):
        assert parser.invoke("Example").query == "Example"


def test_missing_credentials():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        get_llm(Settings(_env_file=None, llm_provider="groq", groq_api_key=""))


def test_reporter_uses_low_reasoning_for_supported_gpt_oss_models():
    config = Settings(_env_file=None, llm_provider="groq", groq_api_key="mock", llm_model="openai/gpt-oss-120b")
    assert get_role_llm("report_generator", config, max_tokens=1200).reasoning_effort == "low"
    assert get_role_llm("supervisor", config).reasoning_effort == "high"
    assert get_role_llm("report_generator", config, model="custom-model").reasoning_effort is None
