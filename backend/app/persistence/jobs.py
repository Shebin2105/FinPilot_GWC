"""In-memory job execution for one backend process."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.models.orchestration import ResearchEvent, WorkflowUsage
from app.models.schemas import FinalReport, ResearchBrief, ResearchError, ResearchRequest
from app.workflow.graph import ResearchSession, ResearchWorkflow

JobStatus = Literal["queued", "running", "needs_clarification", "complete", "partial", "failed", "unsupported"]


class JobBrief(BaseModel):
    company: str
    ticker: str
    exchange: str | None = None
    investment_horizon: str | None = None
    objectives: list[str]

    @classmethod
    def from_brief(cls, brief: ResearchBrief | None):
        return cls.model_validate(brief, from_attributes=True) if brief and brief.status == "complete" else None


class JobView(BaseModel):
    id: str
    status: JobStatus
    created_at: datetime
    query: str
    finished_at: datetime | None = None
    brief: JobBrief | None = None
    usage: WorkflowUsage | None = None
    evidence_count: int | None = None
    claim_count: int | None = None
    questions: dict[str, str] = Field(default_factory=dict)
    answers: dict[str, str] = Field(default_factory=dict)
    events: list[ResearchEvent] = Field(default_factory=list)
    errors: list[ResearchError] = Field(default_factory=list)
    report_available: bool = False
    specialist_statuses: dict[str, Literal["complete", "partial", "failed"]] = Field(default_factory=dict)


class JobError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


@dataclass
class Job:
    view: JobView
    request: ResearchRequest
    session: ResearchSession | None = None
    report: FinalReport | None = None


class JobStore:
    def __init__(self, workflow: ResearchWorkflow | None = None):
        self.workflow = workflow
        self.jobs: dict[str, Job] = {}
        self.keys: dict[str, str] = {}
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="research-job")

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _get(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise JobError(404, "job_not_found", "Research job was not found in this server session.")
        return self.jobs[job_id]

    def create(self, request: ResearchRequest, key: str | None) -> JobView:
        if len(request.query) > 4000:
            raise JobError(422, "invalid_query", "Enter a research query of at most 4,000 characters.")
        with self.lock:
            if key and key in self.keys:
                job = self._get(self.keys[key])
                if job.request != request:
                    raise JobError(409, "key_conflict", "This submission key is already used for another request.")
                return job.view.model_copy(deep=True)
            for job in self.jobs.values():
                if job.request == request and job.view.status in {"queued", "running", "needs_clarification"}:
                    if key:
                        self.keys[key] = job.view.id
                    return job.view.model_copy(deep=True)
            if sum(j.view.status in {"queued", "running", "needs_clarification"} for j in self.jobs.values()) >= 20:
                raise JobError(503, "job_queue_full", "The research queue is full. Try again later.")
            if len(self.jobs) >= 100:
                oldest = next(j for j, entry in self.jobs.items() if entry.view.status not in {
                    "queued", "running", "needs_clarification",
                })
                del self.jobs[oldest]
                self.keys = {k: v for k, v in self.keys.items() if v != oldest}
            job_id = uuid4().hex
            job = Job(JobView(id=job_id, status="queued", query=request.query,
                              created_at=datetime.now(timezone.utc)), request)
            self.jobs[job_id] = job
            if key:
                self.keys[key] = job_id
            self.pool.submit(self._run, job)
            return job.view.model_copy(deep=True)

    def _run(self, job: Job, answers: dict[str, str] | None = None):
        with self.lock:
            job.view.status = "running"
        try:
            if answers is None:
                with self.lock:
                    if self.workflow is None:
                        self.workflow = ResearchWorkflow()
                    job.session = self.workflow.session()
                state = job.session.start(job.request, research_id=job.view.id)
            else:
                assert job.session is not None
                state = job.session.resume(answers)
            with self.lock:
                job.report = state.get("report")
                job.view.status = state.get("status", "failed")
                job.view.brief = JobBrief.from_brief(state.get("brief"))
                job.view.usage = state.get("workflow_usage")
                if job.view.status != "needs_clarification":
                    job.view.finished_at = datetime.now(timezone.utc)
                job.view.questions = state.get("questions", {}) if job.view.status == "needs_clarification" else {}
                job.view.events = state.get("events", [])
                job.view.errors = state.get("errors", [])
                job.view.report_available = job.report is not None
                if job.report:
                    job.view.evidence_count = len(job.report.evidence)
                    job.view.claim_count = len(job.report.claims)
                    job.view.specialist_statuses = {
                        section.specialist: "partial" if section.status == "failed" and section.references else section.status
                        for section in job.report.sections
                    }
        except Exception:
            with self.lock:
                job.view.status = "failed"
                job.view.finished_at = datetime.now(timezone.utc)
                job.view.errors.append(ResearchError(stage="workflow", code="execution_failed",
                    message="Research execution failed.", occurred_at=datetime.now(timezone.utc)))

    def view(self, job_id: str) -> JobView:
        with self.lock:
            job = self._get(job_id)
            view = job.view.model_copy(deep=True)
            session = job.session if view.status == "running" else None
        if session is not None:
            state = session.progress_state()
            view.events = state["events"]
            view.brief = JobBrief.from_brief(state.get("brief"))
        return view

    def clarify(self, job_id: str, answers: dict[str, str]) -> JobView:
        with self.lock:
            job = self._get(job_id)
            if job.view.status != "needs_clarification":
                raise JobError(409, "invalid_job_state", "This job is not waiting for clarification.")
            if not answers or set(answers) != set(job.view.questions):
                raise JobError(422, "invalid_answers", "Answer each current clarification question.")
            job.view.status = "queued"
            job.view.answers.update(answers)
            job.view.questions = {}
            self.pool.submit(self._run, job, answers)
            return job.view.model_copy(deep=True)

    def report(self, job_id: str) -> FinalReport:
        with self.lock:
            report = self._get(job_id).report
            if report is None:
                raise JobError(409, "report_unavailable", "This job has no report available.")
            return report
