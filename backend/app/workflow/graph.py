"""Phase 5 research graph and a resumable in-memory research session."""

from collections.abc import Callable
import re
from threading import Lock
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import ValidationError

from app.agents.briefing import run_briefing
from app.agents.clarifier import run_clarifier
from app.agents.fundamental import run_fundamental
from app.agents.guardrails import AgentBudget, make_error, sanitize_user_text, utc_now
from app.agents.report_generator import (
    REPORT_ATTEMPTS, build_report, draft_report, prepare_report, retain_valid_analysis, validate_draft,
)
from app.agents.news import run_news
from app.agents.research_tools import SessionToolCache
from app.agents.risk import run_risk
from app.agents.supervisor import latest_findings, plan_research, review_research
from app.agents.technical import run_technical
from app.agents.valuation import run_valuation
from app.core.config import Settings, get_settings
from app.core.execution import ProviderGate, WorkflowExecution
from app.models.orchestration import (
    PeerFinding, PlannedTask, ResearchAssignment, ResearchEvent, ResearchGap, ReviewedResearch,
)
from app.models.schemas import ResearchBrief, ResearchRequest, Specialist, SpecialistOutput
from app.workflow.aggregation import aggregate_research
from app.workflow.state import ResearchCheckpointSerializer, ResearchState

_RUNNERS = {
    "fundamental": run_fundamental, "technical": run_technical, "news": run_news,
    "valuation": run_valuation, "risk": run_risk,
}
_PRIORITY = {"high": 0, "medium": 1, "low": 2}


class SpecialistWork(TypedDict):
    research_id: str
    brief: dict[str, Any]
    assignment: dict[str, Any]


def _event(stage: str, event: str, assignment: ResearchAssignment | None = None) -> ResearchEvent:
    return ResearchEvent(
        stage=stage, event=event, at=utc_now(),
        task_id=assignment.task_id if assignment else None,
        iteration=assignment.iteration if assignment else None,
    )


def _peers(
    state: ResearchState, roles: set[Specialist], preferred_ids: list[str],
) -> list[PeerFinding]:
    evidence = {item.evidence_id: item for item in state.get("evidence", [])}
    candidates = []
    for output in latest_findings(state.get("specialist_outputs", [])).values():
        if not output.task_id:
            continue
        for claim in output.claims:
            cited = set(claim.evidence_ids)
            if output.specialist in roles or cited.intersection(preferred_ids):
                records = [evidence[eid] for eid in claim.evidence_ids if eid in evidence]
                if records:
                    candidates.append((not bool(cited.intersection(preferred_ids)), PeerFinding(
                        task_id=output.task_id, specialist=output.specialist, claim=claim, evidence=records,
                    )))
    return [finding for _, finding in sorted(candidates, key=lambda pair: pair[0])[:4]]


class ResearchWorkflow:
    """Create isolated research sessions that share one provider rate gate."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm_factory: Callable[[str, str], Any] | None = None,
        briefing_tools: list[Any] | None = None,
        specialist_tools: list[Any] | None = None,
    ):
        self.settings = (settings or get_settings()).model_copy(update={"llm_max_retries": 0})
        self.provider_gate = ProviderGate(self.settings)
        self.llm_factory = llm_factory
        self.briefing_tools = briefing_tools
        self.specialist_tools = specialist_tools

    def session(self) -> "ResearchSession":
        return ResearchSession(self)


class ResearchSession:
    """One graph, checkpoint and cache scoped to a single research request."""

    def __init__(self, workflow: ResearchWorkflow):
        self.workflow = workflow
        self.settings = workflow.settings
        self.execution = WorkflowExecution(self.settings, workflow.provider_gate)
        self.cache = SessionToolCache()
        self._lock = Lock()
        self._state: ResearchState | None = None
        self._report_budget: AgentBudget | None = None
        self._config = {
            "configurable": {"thread_id": uuid4().hex},
            "max_concurrency": self.settings.workflow_concurrency,
            "recursion_limit": 48 + 5 * self.settings.clarification_round_limit,
        }
        self._graph = self._build_graph()

    def _factory(self, role: str):
        factory = self.workflow.llm_factory
        if factory is None:
            return None
        return lambda model: factory(role, model)

    def progress(self) -> list[ResearchEvent]:
        """Read completed graph steps and actual calls while the job is running."""
        return self.progress_state()["events"]

    def progress_state(self) -> ResearchState:
        state = self._graph.get_state(self._config).values
        return {**state, "events": sorted(
            [*state.get("events", []), *self.execution.progress_events()], key=lambda event: event.at,
        )}

    def start(self, request: ResearchRequest, *, research_id: str | None = None) -> ResearchState:
        request = ResearchRequest.model_validate(request)
        if len(request.query) > 4000:
            raise ValueError("Research queries must contain at most 4,000 characters")
        with self._lock:
            if self._state is not None:
                raise ValueError("This research session has already started")
            return self._advance({"research_id": research_id or uuid4().hex, "request": request})

    def resume(self, answers: dict[str, str]) -> ResearchState:
        with self._lock:
            if self._state is None or self._state.get("status") != "needs_clarification":
                raise ValueError("This research session is not waiting for clarification")
            questions = self._state.get("questions", {})
            if not isinstance(answers, dict) or not answers or set(answers) - set(questions):
                raise ValueError("Provide answers using the current clarification question keys")
            if any(not isinstance(value, str) or not value.strip() or len(value) > 600 for value in answers.values()):
                raise ValueError("Clarification answers must contain 1–600 characters")
            self.cache = SessionToolCache()
            return self._advance(Command(resume=answers))

    def _advance(self, value: dict[str, Any] | Command) -> ResearchState:
        with self.execution.active():
            result = self._graph.invoke(value, config=self._config)
        result.pop("__interrupt__", None)
        result["execution_status"] = (
            "waiting" if result.get("status") == "needs_clarification"
            else "failed" if result.get("status") == "failed" and "report" not in result
            else "completed"
        )
        result["workflow_usage"] = self.execution.usage()
        result["events"] = sorted(
            [*result.get("events", []), *self.execution.events], key=lambda event: event.at,
        )
        self._state = result
        return dict(result)

    def _clarify(self, state: ResearchState) -> dict[str, Any]:
        with self.execution.agent():
            update = run_clarifier(
                state, new_answers=state.get("answers"), settings=self.settings, llm_factory=self._factory("clarifier"),
            )
        clarification = update["clarification"]
        return {
            **update, "answers": {}, "questions": dict(clarification.questions),
            "status": clarification.status if clarification.status in {"failed", "unsupported", "needs_clarification"} else "running",
            "events": [_event("clarifier", clarification.status)],
        }

    def _brief(self, state: ResearchState) -> dict[str, Any]:
        with self.execution.agent():
            update = run_briefing(
                state, settings=self.settings, llm_factory=self._factory("briefing"),
                tools=self.workflow.briefing_tools, tool_cache=self.cache,
            )
        brief = update["brief"]
        return {
            **update, "questions": dict(brief.clarification_questions),
            "status": brief.status if brief.status != "complete" else "running",
            "events": [_event("briefing", brief.status)],
        }

    @staticmethod
    def _after_gate(state: ResearchState, success: str):
        if state.get("status") == "needs_clarification":
            return "clarification_gate"
        return success if state.get("status") == "running" else "finish"

    def _clarification_gate(self, state: ResearchState) -> dict[str, Any]:
        if state.get("questions") and state.get("clarification_turns", 0) < self.settings.clarification_round_limit:
            return {"events": [_event("clarification", "waiting_for_answers")]}
        error = make_error("clarification", "clarification_limit", "Research stopped with unresolved clarification requirements")
        return {"status": "failed", "errors": [error]}

    def _await_answers(self, state: ResearchState) -> dict[str, Any]:
        answers = interrupt({"questions": state["questions"]})
        request = state["request"]
        ticker = str(answers.get("ticker") or answers.get("ticker_selection") or "").strip().upper()
        if ticker and not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", ticker) and state.get("brief"):
            matches = {
                candidate.ticker for candidate in state["brief"].candidate_matches
                if re.search(rf"(?<![A-Z0-9.-]){re.escape(candidate.ticker)}(?![A-Z0-9.-])", ticker, re.I)
            }
            if len(matches) == 1:
                ticker = matches.pop()
        # Briefing's ambiguity question can be resolved with an exact ticker.
        if re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", ticker):
            request = request.model_copy(update={"ticker": ticker})
        return {
            "request": request, "answers": answers, "questions": {}, "status": "running",
            "clarification_turns": state.get("clarification_turns", 0) + 1,
            "events": [_event("clarification", "answers_received")],
        }

    def _plan(self, state: ResearchState) -> dict[str, Any]:
        with self.execution.agent():
            plan, usage, errors = plan_research(
                state["request"], state["brief"], self.settings, state["research_id"],
                llm_factory=self._factory("supervisor"),
            )
        return {"plan": plan, "usage": [usage], "errors": errors, "events": [_event("supervisor", "planned")]}

    def _schedule(self, state: ResearchState) -> dict[str, Any]:
        previous = {assignment.task.specialist: assignment.task_id for assignment in state.get("assignments", [])}
        finished = {out.task_id for out in state.get("specialist_outputs", [])}
        tasks = sorted(state["plan"].tasks, key=lambda task: _PRIORITY[task.priority])
        wave = [
            ResearchAssignment(
                task_id=f"{task.specialist}:1", task=task, attempt=1, iteration=0,
                depends_on=[previous[role] for role in task.depends_on],
                peers=_peers(state, set(task.depends_on), []),
            )
            for task in tasks
            if task.specialist not in previous and all(previous.get(role) in finished for role in task.depends_on)
        ]
        usage = self.execution.usage()
        if not usage.remaining_seconds or not usage.remaining_llm_calls or not usage.remaining_tokens:
            wave = []
        return {"wave": wave, "assignments": wave, "workflow_usage": usage}

    @staticmethod
    def _dispatch(state: ResearchState, empty: str):
        if not state.get("wave"):
            return empty
        return [
            Send("research", {
                "research_id": state["research_id"], "brief": state["brief"].model_dump(mode="json"),
                "assignment": task.model_dump(mode="json"),
            })
            for task in state["wave"]
        ]

    def _research(self, work: SpecialistWork) -> dict[str, Any]:
        assignment = ResearchAssignment.model_validate(work["assignment"])
        role = assignment.task.specialist
        brief = ResearchBrief.model_validate(work["brief"]).model_copy(update={"specialist_tasks": [assignment.task]})
        started = _event(role, "specialist_started", assignment)
        errors = []
        update: dict[str, Any] = {}
        try:
            with self.execution.agent(assignment.task_id):
                update = _RUNNERS[role](
                    {"research_id": work["research_id"], "request": ResearchRequest(query=assignment.task.objective),
                     "brief": brief, "wave": [assignment]},
                    attempt=assignment.attempt, settings=self.settings, llm_factory=self._factory(role),
                    tools=self.workflow.specialist_tools, tool_cache=self.cache,
                )
            result, = update["specialist_outputs"]
            if result.specialist != role or result.attempt != assignment.attempt:
                raise ValueError("Specialist response does not match the assigned role and attempt")
            data = result.model_dump(mode="python")
            data.update(
                task_id=assignment.task_id, specialist=role, attempt=assignment.attempt,
                claims=[{**claim, "claim_id": f"{assignment.task_id}:{claim['claim_id']}"} for claim in data["claims"]],
            )
            output = SpecialistOutput.model_validate(data)
        except (ValidationError, KeyError, TypeError, ValueError):
            errors = [make_error(role, "invalid_specialist_output", "Specialist did not return a valid evidence-linked result")]
        except Exception:
            errors = [make_error(role, "specialist_failure", "Specialist execution failed")]
        if errors:
            output = SpecialistOutput(
                specialist=role, task_id=assignment.task_id, attempt=assignment.attempt,
                completed_at=utc_now(), status="failed", errors=errors,
            )
        return {
            "specialist_outputs": [output], "usage": update.get("usage", []),
            "evidence": list(output.evidence), "errors": list(output.errors),
            "decisions": update.get("decisions", []),
            "events": [started, _event(role, output.status, assignment)],
        }

    def _review(self, state: ResearchState) -> dict[str, Any]:
        round_number = state.get("review_round", 0) + 1
        remaining = self.settings.workflow_followup_limit - state.get("followup_count", 0)
        usage_before = self.execution.usage()
        available = bool(usage_before.remaining_seconds and usage_before.remaining_llm_calls and usage_before.remaining_tokens)
        can_follow_up = available and remaining > 0 and round_number < self.settings.supervisor_review_limit
        outputs = state.get("specialist_outputs", [])
        contextual = available and bool(outputs) and (
            len(state["plan"].tasks) > 1 or bool(state["brief"].requirements) or any(out.status != "complete" for out in outputs)
        )
        with self.execution.agent():
            decision, thought, usage, errors = review_research(
                state["request"], state["brief"], state["plan"], outputs, state.get("evidence", []),
                self.settings, state["research_id"], can_follow_up=can_follow_up,
                contextual=contextual, prior_gaps=state.get("gaps"), llm_factory=self._factory("supervisor"),
            )
        latest = latest_findings(outputs)
        attempted = {assignment.task.specialist for assignment in state.get("assignments", []) if assignment.attempt > 1}
        plans: dict[Specialist, PlannedTask] = {task.specialist: task for task in state["plan"].tasks}
        iteration = state.get("iteration", 0) + 1
        wave = []
        current_budget = self.execution.usage()
        for followup in decision.followups:
            if len(wave) >= remaining or not current_budget.remaining_llm_calls or not current_budget.remaining_seconds:
                break
            role = followup.specialist
            previous = latest.get(role)
            if role in attempted or previous is None or not previous.task_id:
                continue
            candidates = [gap for gap in decision.gaps if gap.specialist == role and gap.actionable]
            gap = next((gap for gap in candidates if gap.detail == followup.objective), None)
            if gap is None and candidates:
                gap = next((gap for gap in candidates if set(gap.evidence_ids) & set(followup.evidence_ids)), candidates[0])
            if gap is None:
                continue
            task = plans[role].model_copy(update={"objective": sanitize_user_text(followup.objective, 240), "priority": "high"})
            peers = _peers(state, {role, *task.depends_on}, followup.evidence_ids)
            wave.append(ResearchAssignment(
                task_id=f"{role}:2", task=task, attempt=2, iteration=iteration,
                depends_on=list(dict.fromkeys([previous.task_id, *(peer.task_id for peer in peers)])),
                gap=gap, peers=peers,
            ))
        events = [_event("supervisor", "reviewed")]
        events.extend(_event("supervisor", "targeted_research", task) for task in wave)
        if not wave and thought.action == "follow_up":
            thought = thought.model_copy(update={"action": "finish_partial", "target": None})
        elif wave:
            thought = thought.model_copy(update={"target": wave[0].task.specialist})
        conflicts = list({
            frozenset(item.evidence_ids): item
            for item in [*state.get("conflicts", []), *decision.conflicts]
        }.values())
        return {
            "wave": wave, "assignments": wave, "iteration": iteration if wave else iteration - 1,
            "review_round": round_number, "followup_count": state.get("followup_count", 0) + len(wave),
            "gaps": decision.gaps, "conflicts": conflicts, "review_history": [decision],
            "decisions": [thought], "events": events, "errors": errors, "usage": [usage],
            "workflow_usage": current_budget,
        }

    def _finish(self, state: ResearchState) -> dict[str, Any]:
        usage = self.execution.usage()
        if not state.get("plan"):
            status = state.get("status", "failed")
            return {"status": status, "workflow_usage": usage, "events": [_event("workflow", status)]}
        findings = list(latest_findings(state.get("specialist_outputs", [])).values())
        available_ids = {ev.evidence_id for ev in state.get("evidence", [])}
        gaps = list(state.get("gaps", []))
        limit_codes = {"budget_exhausted", "llm_limit_reached", "tool_limit_reached", "timeout"}
        budget_reached = not all((
            usage.remaining_seconds, usage.remaining_tokens, usage.remaining_llm_calls, usage.remaining_tool_calls,
        ))
        work_missing = len(findings) < len(state["plan"].tasks) or bool(gaps) or any(
            error.code in limit_codes for error in state.get("errors", [])
        )
        if budget_reached and work_missing:
            gaps.append(ResearchGap(
                specialist=state["plan"].tasks[0].specialist, code="workflow_budget_limit",
                detail="The workflow reached its execution budget", actionable=False,
            ))
        conflicts = state.get("conflicts", [])
        brief = state["brief"]
        referenced = {
            *brief.evidence_ids, *(eid for out in findings for claim in out.claims for eid in claim.evidence_ids),
            *(eid for issue in [*gaps, *conflicts] for eid in issue.evidence_ids),
        } & available_ids
        status = "complete"
        if not any(output.claims for output in findings):
            status = "failed"
        elif gaps or conflicts:
            status = "partial"
        research = ReviewedResearch(
            research_id=state["research_id"], brief=brief, findings=findings, status=status,
            evidence=[item for item in state.get("evidence", []) if item.evidence_id in referenced],
            gaps=gaps, conflicts=conflicts, errors=state.get("errors", []),
        )
        return {
            "status": status, "research": research, "gaps": gaps,
            "workflow_usage": usage, "events": [_event("research_handoff", status)],
        }

    def _aggregate(self, state: ResearchState) -> dict[str, Any]:
        try:
            aggregated = aggregate_research(state["research"], state["plan"].tasks)
            material = prepare_report(aggregated)
        except ValueError:
            error = make_error("aggregation", "invalid_reviewed_research", "Reviewed research could not be aggregated")
            return {"status": "failed", "errors": [error], "events": [_event("aggregation", "failed")]}
        self._report_budget = AgentBudget(
            "report_generator", self.settings.report_token_budget, 0,
            self.settings.agent_timeout_seconds, research_id=state["research_id"],
        )
        return {"aggregation": aggregated, "report_material": material, "events": [_event("aggregation", "completed")]}

    def _generate_report(self, state: ResearchState) -> dict[str, Any]:
        assert self._report_budget is not None
        current = self.execution.usage()
        draft, exposed, errors = None, [], []
        if current.remaining_seconds and current.remaining_llm_calls and current.remaining_tokens:
            with self.execution.agent():
                draft, exposed, errors = draft_report(
                    state["request"].query, state["aggregation"], state["report_material"],
                    self.settings, self._report_budget, self._factory("report_generator"),
                    feedback=state.get("report_feedback"),
                )
        return {
            "report_draft": draft, "report_exposed": exposed,
            "report_attempts": state.get("report_attempts", 0) + 1,
            "report_errors": [*state.get("report_errors", []), *errors],
            "events": [_event("report_generation", "drafted" if draft else "deterministic_fallback")],
        }

    def _validate_report(self, state: ResearchState) -> dict[str, Any]:
        budget = self._report_budget
        assert budget is not None
        draft = state.get("report_draft")
        errors = list(state.get("report_errors", []))
        if draft is not None:
            draft, rejected = retain_valid_analysis(draft, state["aggregation"], state["report_material"], state["report_exposed"])
            if rejected:
                errors.append(make_error(
                    "report_validation", "unsupported_report_paragraph",
                    "Individual paragraphs omitted from: " + ", ".join(rejected),
                ))
            feedback = validate_draft(draft, state["aggregation"], state["report_material"], state["report_exposed"])
            if feedback:
                errors.append(make_error("report_validation", "unsupported_report_draft", " ".join(feedback)))
                remaining = self.execution.usage()
                if (
                    state["report_attempts"] < REPORT_ATTEMPTS
                    and budget.llm_attempts < min(self.settings.agent_llm_limit, REPORT_ATTEMPTS)
                    and not budget.is_timed_out() and not budget.is_token_exhausted()
                    and remaining.remaining_llm_calls and remaining.remaining_tokens and remaining.remaining_seconds
                ):
                    return {
                        "report_draft": None, "report_errors": errors, "report_feedback": feedback,
                        "events": [_event("report_validation", "correction_requested")],
                    }
                draft = None
        usage = budget.to_usage_record("complete" if draft or not errors else "partial")
        try:
            report = build_report(state["aggregation"], state["report_material"], draft, usage=usage, report_errors=errors)
        except ValueError:
            errors.append(make_error("report_validation", "invalid_final_report", "The report did not pass evidence validation"))
            return {
                "status": "failed", "report_feedback": [], "errors": errors,
                "usage": [usage], "events": [_event("report_validation", "failed")],
            }
        return {
            "report": report, "report_feedback": [], "status": report.status, "usage": [usage], "errors": errors,
            "events": [_event("report_validation", "validated"), _event("workflow", report.status)],
        }

    def _build_graph(self):
        graph = StateGraph(ResearchState)
        graph.add_node("clarify", self._clarify)
        graph.add_node("briefing", self._brief)
        graph.add_node("clarification_gate", self._clarification_gate)
        graph.add_node("await_answers", self._await_answers)
        graph.add_node("plan", self._plan)
        graph.add_node("schedule", self._schedule)
        graph.add_node("research", self._research, input_schema=SpecialistWork)
        graph.add_node("review", self._review)
        graph.add_node("finish", self._finish)
        graph.add_node("aggregate", self._aggregate)
        graph.add_node("generate_report", self._generate_report)
        graph.add_node("validate_report", self._validate_report)
        graph.add_edge(START, "clarify")
        graph.add_conditional_edges("clarify", lambda state: self._after_gate(state, "briefing"))
        graph.add_conditional_edges("briefing", lambda state: self._after_gate(state, "plan"))
        graph.add_conditional_edges("clarification_gate", lambda s: "await_answers" if s["status"] == "needs_clarification" else "finish")
        graph.add_edge("await_answers", "clarify")
        graph.add_edge("plan", "schedule")
        graph.add_conditional_edges("schedule", lambda state: self._dispatch(state, "review"))
        graph.add_edge("research", "schedule")
        graph.add_conditional_edges("review", lambda state: self._dispatch(state, "finish"))
        graph.add_conditional_edges("finish", lambda state: "aggregate" if state.get("research") else END)
        graph.add_conditional_edges("aggregate", lambda state: "generate_report" if state.get("aggregation") else END)
        graph.add_edge("generate_report", "validate_report")
        graph.add_conditional_edges("validate_report", lambda state: "generate_report" if state.get("report_feedback") else END)
        return graph.compile(checkpointer=InMemorySaver(serde=ResearchCheckpointSerializer()))
