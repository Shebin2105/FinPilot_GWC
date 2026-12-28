"""Explicit, ordered paid probes. Keep a single run directory across stages."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from threading import Lock
from time import monotonic
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agents.briefing import create_research_brief
from app.agents.clarifier import clarify_request
from app.agents.fundamental import FUNDAMENTAL_SPEC
from app.agents.news import NEWS_SPEC
from app.agents.report_generator import render_markdown
from app.agents.research_tools import SessionToolCache
from app.agents.specialist_base import run_specialist
from app.agents.technical import TECHNICAL_SPEC
from app.core.config import get_settings
from app.core.execution import ExecutionLimit, ProviderGate, WorkflowExecution
from app.core.llm import _client
from app.core.telemetry import estimate, usage_fields
from app.models.schemas import Clarification, FinalReport, ResearchBrief, ResearchRequest
from app.workflow.graph import ResearchWorkflow

QUESTION = ("Analyze NVIDIA's financial performance, technical trends, competitive position, recent "
            "developments, valuation and material risks. Provide a three-year evidence-supported research outlook.")
REQUEST = ResearchRequest(query=QUESTION, ticker="NVDA")
STAGES = ["clarify", "brief", "specialist", "parallel", "full"]


class Meter:
    """Reserve before each send, even for concurrent branches and failed requests."""

    def __init__(self, config, directory, stage):
        self.config = config
        self.path = directory / "spend.json"
        self.stage = stage
        self.lock = Lock()
        self.records = json.loads(self.path.read_text()) if self.path.exists() else []
        self.post = _client().post

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.records, indent=2))
        tmp.replace(self.path)

    def send(self, url, **options):
        payload = options["json"]
        if url != "https://api.sarvam.ai/v2/chat/completions" or payload["model"] != self.config.sarvam_model:
            raise ExecutionLimit("invalid_request")
        # Conservative UTF-8 upper estimate with additional chat-template framing room.
        size = len(json.dumps(payload, ensure_ascii=False).encode()) + 2048
        reserve = estimate(self.config, size, 0, payload["max_tokens"])
        with self.lock:
            spent = sum(row["held_inr"] for row in self.records)
            if reserve is None or spent + reserve > self.config.sarvam_live_budget_inr:
                raise ExecutionLimit("live_budget", "Verification spending cap reached or prices expired")
            row = dict(stage=self.stage, held_inr=reserve, status="reserved")
            self.records.append(row)
            self.save()
        try:
            response = self.post(url, **options)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            with self.lock:
                row.update(status="connection_failed", held_inr=0)
                self.save()
            raise
        with self.lock:
            row["status"] = response.status_code
            if response.is_success:
                usage = usage_fields(self.config, response.json().get("usage") or {})
                if usage["estimated_cost_inr"] is not None:
                    row["held_inr"] = usage["estimated_cost_inr"]
                    row["measured"] = True
            self.save()
        return response


@contextmanager
def stage_lock(directory):
    lock = directory / "active.lock"
    lock.touch(exist_ok=False)
    try:
        yield
    finally:
        lock.unlink()


def run(stage, directory, config):
    runtime = WorkflowExecution(config, ProviderGate(config))
    cache = SessionToolCache()
    details = {}
    if stage == "full":
        session = ResearchWorkflow(config).session()
        state = session.start(REQUEST)
        runtime = session.execution
        report = state.get("report")
        if report:
            FinalReport.model_validate_json(report.model_dump_json())
            (directory / "NVDA.json").write_text(report.model_dump_json(indent=2), encoding="utf8")
            (directory / "NVDA.md").write_text(render_markdown(report), encoding="utf8")
            details.update(mode=report.generation_mode, claims=len(report.claims), evidence=len(report.evidence),
                           metrics=len(report.metrics), coverage=report.coverage.model_dump(mode="json") if report.coverage else None,
                           specialists={s.specialist: s.status for s in report.sections})
        details.update(status=state["status"], errors=[(e.stage, e.code) for e in state.get("errors", [])])
    else:
        def specialist(spec, brief):
            with runtime.agent():
                result, _ = run_specialist(spec, brief, settings=config, tool_cache=cache)
                return dict(status=result.status, claims=len(result.claims), errors=[e.code for e in result.errors])

        with runtime.active(), runtime.agent():
            if stage == "clarify":
                result, _ = clarify_request(REQUEST, settings=config)
                details.update(status=result.status, errors=[e.code for e in result.errors])
                (directory / "clarification.json").write_text(result.model_dump_json(), encoding="utf8")
            elif stage == "brief":
                clar = Clarification.model_validate_json((directory / "clarification.json").read_bytes())
                result, _ = create_research_brief(REQUEST.model_copy(update={"ticker": None, "company": "NVIDIA"}), clar, settings=config, tool_cache=cache)
                details.update(status=result.status, ticker=result.ticker, errors=[e.code for e in result.errors])
                (directory / "research-brief.json").write_text(result.model_dump_json(), encoding="utf8")
            else:
                brief = ResearchBrief.model_validate_json((directory / "research-brief.json").read_bytes())
                if brief.status != "complete" or brief.ticker != "NVDA":
                    raise SystemExit("Stop. Inspect the verified NVIDIA listing before continuing.")
                if stage == "specialist":
                    brief = brief.model_copy(update={"objectives": [
                        "Retrieve quarterly financial data for NVDA and contrast the last two eligible quarters "
                        "with annual revenue, margins and operating cash generation."]})
                    details.update(specialist(FUNDAMENTAL_SPEC, brief))
                else:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        work = {s.name: pool.submit(specialist, s, brief) for s in (TECHNICAL_SPEC, NEWS_SPEC)}
                        details.update({name: future.result() for name, future in work.items()})
    return details, runtime.usage()


def main(stage, directory):
    config = get_settings()
    if (config.llm_provider != "sarvam" or not config.sarvam_api_key.get_secret_value()
            or not config.sarvam_live_budget_inr or config.sarvam_model != "deepseekv4.1-flash-1214"):
        raise SystemExit("Set Sarvam credentials, model and explicit verification budget first")
    # The old local .env may still have the 30-second Groq timeout.
    config = config.model_copy(update={"llm_timeout_seconds": 75, "llm_max_retries": 1})
    directory.mkdir(parents=True, exist_ok=True)
    index = STAGES.index(stage)
    with stage_lock(directory):
        meter = Meter(config, directory, stage)
        if index and not (directory / (STAGES[index-1] + ".json")).exists():
            raise SystemExit("Previous stage missing")
        if any(r["stage"] == stage and r["status"] != "connection_failed" for r in meter.records):
            raise SystemExit("Stage already attempted. Inspect the recorded result.")
        start = monotonic()
        with patch.object(_client(), "post", side_effect=meter.send):
            details, usage = run(stage, directory, config)
        details["elapsed"] = round(monotonic() - start, 3)
        details["cumulative_held_inr"] = sum(r["held_inr"] for r in meter.records)
        (directory / (stage + ".json")).write_text(json.dumps(
            dict(details=details, usage=usage.model_dump(mode="json")), indent=2), encoding="utf8")
        print({k: v for k, v in details.items() if k != "coverage"})
        print(usage.totals.model_dump(), "tools", usage.tool_calls)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
