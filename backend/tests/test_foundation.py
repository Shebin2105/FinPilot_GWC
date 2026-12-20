from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from app.core.config import Settings
from app.main import app
from app.models.evidence import Evidence, Source
from app.models.schemas import Claim, ResearchRequest, SpecialistOutput
from app.workflow.state import ResearchState

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_health_and_settings():
    assert TestClient(app).get("/health").json() == {"status": "ok"}
    settings = Settings(_env_file=None, openai_api_key="test-secret")
    assert "test-secret" not in settings.model_dump_json()
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_timeout_seconds=-1)


def test_evidence_validation():
    source = Source(name="Source", url="https://example.org", retrieved_at=NOW)
    evidence = Evidence(evidence_id="e1", source=source, observation="Revenue",
                        value="10", unit="USD million")
    result = SpecialistOutput(
        specialist="fundamental", status="complete", completed_at=NOW,
        claims=[Claim(claim_id="c1", statement="Revenue", evidence_ids=["e1"])],
        evidence=[evidence],
    )
    assert SpecialistOutput.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        Evidence(evidence_id="e2", source=source, observation="Revenue", value=10)
    with pytest.raises(ValidationError):
        SpecialistOutput(specialist="risk", status="failed", completed_at=NOW)
    with pytest.raises(ValidationError):
        SpecialistOutput(specialist="news", status="complete", completed_at=NOW,
                         claims=[Claim(claim_id="c", statement="x", evidence_ids=["missing"])])


def test_parallel_updates():
    graph = StateGraph(ResearchState)
    for name in ("fundamental", "risk"):
        def node(state, specialist=name):
            return {"specialist_outputs": [SpecialistOutput(
                specialist=specialist, status="complete", completed_at=NOW
            )]}
        graph.add_node(name, node)
        graph.add_edge(START, name)
        graph.add_edge(name, END)
    result = graph.compile().invoke({
        "research_id": "job-1",
        "request": ResearchRequest(query="Research a company"),
    })
    assert {item.specialist for item in result["specialist_outputs"]} == {"fundamental", "risk"}
