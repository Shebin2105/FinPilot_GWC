"""Deterministic handoff from reviewed research to report generation."""

from collections import defaultdict
from collections.abc import Sequence
import json
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.models.evidence import Evidence, Text
from app.models.orchestration import ResearchGap, ReviewedResearch
from app.models.schemas import (
    Claim, EvidenceConflict, ResearchBrief, ResearchError, Specialist, SpecialistTask,
    UnavailableData, validate_references,
)


class FindingGroup(BaseModel):
    specialist: Specialist
    objective: Text
    status: Literal["complete", "partial", "failed"]
    task_id: Text | None = None
    attempt: int = Field(default=1, ge=1)
    claims: list[Claim] = Field(default_factory=list)
    evidence_ids: list[Text] = Field(default_factory=list)
    assumptions: list[Text] = Field(default_factory=list)
    unavailable_data: list[UnavailableData] = Field(default_factory=list)


class AggregatedResearch(BaseModel):
    research_id: Text
    brief: ResearchBrief
    status: Literal["complete", "partial", "failed"]
    groups: list[FindingGroup] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    evidence_aliases: dict[Text, Text] = Field(default_factory=dict)
    gaps: list[ResearchGap] = Field(default_factory=list)
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    errors: list[ResearchError] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_registry(self):
        ids = validate_references([claim for group in self.groups for claim in group.claims], self.evidence)
        if len({group.specialist for group in self.groups}) != len(self.groups):
            raise ValueError("An aggregation must contain at most one reviewed group per specialist")
        for item in [*self.groups, *self.gaps, *self.conflicts, self.brief]:
            if not ids.issuperset(item.evidence_ids):
                raise ValueError("Aggregation references evidence outside its registry")
        for alias, target in self.evidence_aliases.items():
            if alias in ids or target not in ids:
                raise ValueError("Invalid evidence alias")
        return self


def aggregate_research(
    research: ReviewedResearch, tasks: Sequence[SpecialistTask] | None = None,
) -> AggregatedResearch:
    """Normalize identical records, retaining separate evidence when a conflict needs both IDs."""
    research = ReviewedResearch.model_validate(research.model_dump(mode="python"))
    findings = {output.specialist: output for output in research.findings}
    requested = {
        task.specialist: task.objective
        for task in (research.brief.specialist_tasks if tasks is None else tasks)
    }
    if tasks is None and findings:
        requested = {role: requested.get(role, research.brief.objectives[0]) for role in findings}
    for role in [*findings, *(gap.specialist for gap in research.gaps)]:
        requested.setdefault(role, research.brief.objectives[0])

    conflict_peers: dict[str, set[str]] = defaultdict(set)
    for conflict in research.conflicts:
        for eid in conflict.evidence_ids:
            conflict_peers[eid].update(set(conflict.evidence_ids) - {eid})
    evidence: dict[str, Evidence] = {}
    remap: dict[str, str] = {}
    identical: dict[str, list[set[str]]] = defaultdict(list)
    records = [
        *research.evidence, *research.brief.evidence,
        *(item for output in research.findings for item in output.evidence),
    ]
    for item in records:
        eid = item.evidence_id
        if eid in remap:
            if item != evidence[remap[eid]].model_copy(update={"evidence_id": eid}):
                raise ValueError("The same evidence ID identifies conflicting records")
            continue
        fingerprint = json.dumps(item.model_dump(mode="json", exclude={"evidence_id"}), sort_keys=True)
        group = next((group for group in identical[fingerprint] if group.isdisjoint(conflict_peers[eid])), None)
        if group is None:
            evidence[eid] = item
            remap[eid] = eid
            identical[fingerprint].append({eid})
        else:
            remap[eid] = remap[next(iter(group))]
            group.add(eid)

    def references(ids: list[str]) -> list[str]:
        return list(dict.fromkeys(remap[eid] for eid in ids if eid in remap))

    def distinct_claims(claims: list[Claim]) -> list[Claim]:
        unique = {}
        for claim in claims:
            normalized = claim.model_copy(update={"evidence_ids": references(claim.evidence_ids)})
            fingerprint = json.dumps(normalized.model_dump(exclude={"claim_id"}), sort_keys=True)
            unique.setdefault(fingerprint, normalized)
        return list(unique.values())

    gaps = [gap.model_copy(update={"evidence_ids": references(gap.evidence_ids)}) for gap in research.gaps]
    groups = []
    for role, objective in requested.items():
        output = findings.get(role)
        if output is None:
            groups.append(FindingGroup(specialist=role, objective=objective, status="failed"))
            if not any(gap.specialist == role for gap in gaps):
                gaps.append(ResearchGap(
                    specialist=role, code="missing_output", detail="No reviewed findings were returned",
                    actionable=False,
                ))
            continue
        groups.append(FindingGroup(
            specialist=role, objective=objective, status=output.status, task_id=output.task_id,
            attempt=output.attempt, assumptions=output.assumptions, unavailable_data=output.unavailable_data,
            evidence_ids=references([item.evidence_id for item in output.evidence]),
            claims=distinct_claims(output.claims),
        ))

    brief_ids = references([*research.brief.evidence_ids, *(item.evidence_id for item in research.brief.evidence)])
    brief = research.brief.model_copy(update={"evidence": [evidence[eid] for eid in brief_ids], "evidence_ids": brief_ids})
    status = research.status
    if status == "complete" and (gaps or research.conflicts or any(group.status != "complete" for group in groups)):
        status = "partial"
    return AggregatedResearch(
        research_id=research.research_id, brief=brief, status=status, groups=groups,
        evidence=list(evidence.values()), evidence_aliases={eid: canonical for eid, canonical in remap.items() if eid != canonical},
        conflicts=[conflict.model_copy(update={"evidence_ids": references(conflict.evidence_ids)}) for conflict in research.conflicts],
        gaps=gaps, errors=list({
            error.model_dump_json(): error
            for error in [*research.errors, *(e for output in research.findings for e in output.errors)]
        }.values()),
    )
