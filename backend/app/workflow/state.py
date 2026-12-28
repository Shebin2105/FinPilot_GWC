"""LangGraph state contract. Reduced lists retain each concurrent update."""
import json
from operator import add
from typing import Annotated, Literal

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel
from typing_extensions import NotRequired, TypedDict

from app.agents.report_generator import ReportDraft, ReportMaterial
from app.models.assessment import AnswerPlan
from app.models.evidence import Evidence
from app.models.orchestration import (
    DecisionSummary, ResearchAssignment, ResearchEvent, ResearchGap, ResearchPlan,
    ReviewedResearch, ReviewDecision, WorkflowUsage,
)
from app.models.schemas import (
    AgentUsageRecord, Clarification, EvidenceConflict, FinalReport, ResearchBrief,
    ResearchError, ResearchRequest, SpecialistOutput,
)
from app.workflow.aggregation import AggregatedResearch


def merge_evidence(
    existing: list[Evidence], updates: list[Evidence]
) -> list[Evidence]:
    """Append concurrent evidence updates while keeping evidence IDs unique."""
    merged = {item.evidence_id: item for item in existing}
    for item in updates:
        merged.setdefault(item.evidence_id, item)
    return list(merged.values())


class ResearchState(TypedDict):
    research_id: str
    request: ResearchRequest
    clarification: NotRequired[Clarification]
    brief: NotRequired[ResearchBrief]
    specialist_outputs: NotRequired[Annotated[list[SpecialistOutput], add]]
    evidence: NotRequired[Annotated[list[Evidence], merge_evidence]]
    usage: NotRequired[Annotated[list[AgentUsageRecord], add]]
    errors: NotRequired[Annotated[list[ResearchError], add]]
    report: NotRequired[FinalReport]
    status: NotRequired[Literal["running", "needs_clarification", "complete", "partial", "failed", "unsupported"]]
    execution_status: NotRequired[Literal["completed", "waiting", "failed"]]
    clarification_turns: NotRequired[int]
    questions: NotRequired[dict[str, str]]
    answers: NotRequired[dict[str, str]]
    plan: NotRequired[ResearchPlan]
    assignments: NotRequired[Annotated[list[ResearchAssignment], add]]
    wave: NotRequired[list[ResearchAssignment]]
    iteration: NotRequired[int]
    review_round: NotRequired[int]
    followup_count: NotRequired[int]
    review_history: NotRequired[Annotated[list[ReviewDecision], add]]
    decisions: NotRequired[Annotated[list[DecisionSummary], add]]
    gaps: NotRequired[list[ResearchGap]]
    conflicts: NotRequired[list[EvidenceConflict]]
    events: NotRequired[Annotated[list[ResearchEvent], add]]
    workflow_usage: NotRequired[WorkflowUsage]
    research: NotRequired[ReviewedResearch]
    aggregation: NotRequired[AggregatedResearch]
    report_material: NotRequired[ReportMaterial]
    answer_plan: NotRequired[AnswerPlan]
    report_draft: NotRequired[ReportDraft | None]
    report_exposed: NotRequired[list[str]]
    report_feedback: NotRequired[list[str]]
    report_errors: NotRequired[list[ResearchError]]
    report_attempts: NotRequired[int]


class ResearchCheckpointSerializer(JsonPlusSerializer):
    """Store research channels in JSON mode so Pydantic URLs round-trip."""

    def __init__(self):
        super().__init__(allowed_msgpack_modules=None)
        self._models = {model.__name__: model for model in (
            ResearchRequest, Clarification, ResearchBrief, ResearchPlan, ResearchAssignment,
            SpecialistOutput, Evidence, ResearchError, ResearchEvent, WorkflowUsage, AgentUsageRecord,
            ResearchGap, EvidenceConflict, ReviewDecision, DecisionSummary, ReviewedResearch,
            AggregatedResearch, ReportMaterial, AnswerPlan, ReportDraft, FinalReport,
        )}

    def dumps_typed(self, value):
        many = isinstance(value, list) and bool(value) and all(isinstance(item, BaseModel) for item in value)
        if isinstance(value, BaseModel) or many:
            models = value if many else [value]
            content = [(type(item).__name__, item.model_dump(mode="json")) for item in models]
            return "finpilot", json.dumps((many, content), ensure_ascii=False).encode("utf-8")
        return super().dumps_typed(value)

    def loads_typed(self, data):
        kind, payload = data
        if kind == "finpilot":
            many, models = json.loads(payload)
            records = [self._models[name].model_validate(item) for name, item in models]
            return records if many else records[0]
        return super().loads_typed(data)
