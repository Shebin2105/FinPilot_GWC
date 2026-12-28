"""Contracts for Phase 5 planning, handoffs, progress and reviewed findings."""

from math import fsum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, model_validator

from app.core.telemetry import Invocation
from app.models.evidence import Evidence, Text
from app.models.schemas import (
    Claim, EvidenceConflict, ResearchBrief, ResearchError, Specialist, SpecialistOutput,
    SpecialistTask, validate_references,
)


class PlannedTask(SpecialistTask):
    objective: Text = Field(max_length=240)
    required_evidence: list[Text] = Field(default_factory=list, max_length=4)
    key_questions: list[Text] = Field(default_factory=list, max_length=3)
    depends_on: list[Specialist] = Field(default_factory=list, max_length=4)


class ResearchPlan(BaseModel):
    tasks: list[PlannedTask] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def check_dependencies(self):
        pending = {task.specialist: set(task.depends_on) for task in self.tasks}
        if len(pending) != len(self.tasks):
            raise ValueError("A plan must contain one task per selected specialist")
        completed = set()
        while pending:
            ready = {specialist for specialist, deps in pending.items() if deps <= completed}
            if not ready:
                raise ValueError("Task dependencies must be selected and acyclic")
            completed.update(ready)
            for specialist in ready:
                del pending[specialist]
        return self


class ResearchGap(BaseModel):
    specialist: Specialist
    code: Text = Field(max_length=64)
    detail: Text = Field(max_length=240)
    evidence_ids: list[Text] = Field(default_factory=list, max_length=6)
    actionable: bool = True


class FollowUp(BaseModel):
    specialist: Specialist
    objective: Text = Field(max_length=240)
    evidence_ids: list[Text] = Field(default_factory=list, max_length=6)


class GapResolution(BaseModel):
    specialist: Specialist
    code: Text = Field(max_length=64)
    evidence_ids: list[Text] = Field(min_length=1, max_length=6)


class ReviewDecision(BaseModel):
    followups: list[FollowUp] = Field(default_factory=list, max_length=3)
    gaps: list[ResearchGap] = Field(default_factory=list)
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    resolutions: list[GapResolution] = Field(default_factory=list, max_length=5)


class PeerFinding(BaseModel):
    task_id: Text
    specialist: Specialist
    claim: Claim
    evidence: list[Evidence] = Field(min_length=1)


class ResearchAssignment(BaseModel):
    task_id: Text
    task: PlannedTask
    attempt: int = Field(ge=1)
    iteration: int = Field(ge=0)
    depends_on: list[Text] = Field(default_factory=list)
    gap: ResearchGap | None = None
    peers: list[PeerFinding] = Field(default_factory=list, max_length=4)


class DecisionSummary(BaseModel):
    agent: Text
    action: Literal["continue", "follow_up", "finish", "finish_partial"]
    target: Specialist | None = None
    requirements: list[Text] = Field(default_factory=list, max_length=5)
    evidence_ids: list[Text] = Field(default_factory=list, max_length=8)


class ResearchEvent(BaseModel):
    stage: Text
    event: Text
    at: AwareDatetime
    task_id: Text | None = None
    iteration: int | None = None
    code: Text | None = None


class ProviderTotals(BaseModel):
    """Sum transport attempts, never reservations. Latency is cumulative across branches."""

    invocation_count: int = 0
    failed_calls: int = 0
    retry_count: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    visible_output_tokens: int | None = 0
    tool_calls: int = 0
    latency_ms: float = 0
    known_cost_inr: float = 0
    estimated_cost_inr: float | None = 0

    @classmethod
    def from_calls(cls, calls: list[Invocation]) -> "ProviderTotals":
        costs = [call.estimated_cost_inr for call in calls if call.estimated_cost_inr is not None]
        visible = [call.visible_output_tokens for call in calls if call.visible_output_tokens is not None]
        return cls(
            invocation_count=len(calls),
            failed_calls=sum(not call.success for call in calls),
            retry_count=sum(call.retry_count > 0 for call in calls),
            input_tokens=sum(call.input_tokens for call in calls),
            cached_input_tokens=sum(call.cached_input_tokens for call in calls),
            output_tokens=sum(call.output_tokens for call in calls),
            reasoning_tokens=sum(call.reasoning_tokens for call in calls),
            visible_output_tokens=sum(visible) if len(visible) == len(calls) else None,
            tool_calls=sum(call.tool_calls for call in calls),
            latency_ms=fsum(call.latency_ms for call in calls),
            known_cost_inr=fsum(costs),
            estimated_cost_inr=fsum(costs) if len(costs) == len(calls) else None,
        )


class WorkflowUsage(BaseModel):
    token_limit: int | None = None
    bucket_limits: dict[str, int] = Field(default_factory=dict)
    bucket_tokens: dict[str, int] = Field(default_factory=dict)
    released_tokens_by_bucket: dict[str, int] = Field(default_factory=dict)
    reallocated_tokens_by_agent: dict[str, int] = Field(default_factory=dict)
    emergency_tokens_by_agent: dict[str, int] = Field(default_factory=dict)
    bucket_overruns: dict[str, int] = Field(default_factory=dict)
    data_requests: int = Field(default=0, ge=0)
    source_requests: dict[str, int] = Field(default_factory=dict)
    cache_hits: int = Field(default=0, ge=0)
    llm_calls: int
    tool_calls: int
    measured_tokens: int
    charged_tokens: int
    remaining_llm_calls: int
    remaining_tool_calls: int
    remaining_tokens: int
    remaining_seconds: float
    elapsed_seconds: float = 0
    invocations: list[Invocation] = Field(default_factory=list)
    totals: ProviderTotals = Field(default_factory=ProviderTotals)
    by_agent: dict[str, ProviderTotals] = Field(default_factory=dict)


class ReviewedResearch(BaseModel):
    research_id: Text
    brief: ResearchBrief
    status: Literal["complete", "partial", "failed"]
    findings: list[SpecialistOutput] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    gaps: list[ResearchGap] = Field(default_factory=list)
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    errors: list[ResearchError] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_references(self):
        ids = validate_references([c for o in self.findings for c in o.claims], self.evidence)
        if any(not ids.issuperset(conflict.evidence_ids) for conflict in self.conflicts):
            raise ValueError("Conflict references missing research evidence")
        if any(not ids.issuperset(gap.evidence_ids) for gap in self.gaps):
            raise ValueError("Gap references missing research evidence")
        return self
