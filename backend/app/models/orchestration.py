"""Contracts for Phase 5 planning, handoffs, progress and reviewed findings."""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, model_validator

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


class WorkflowUsage(BaseModel):
    llm_calls: int
    tool_calls: int
    measured_tokens: int
    charged_tokens: int
    remaining_llm_calls: int
    remaining_tool_calls: int
    remaining_tokens: int
    remaining_seconds: float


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
