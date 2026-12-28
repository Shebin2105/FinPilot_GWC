"""Single authorized end-to-end sample. Never run automatically or as a pytest fixture."""
from pathlib import Path
import json
import sys
from time import monotonic
from unittest.mock import patch
from types import SimpleNamespace

from verify_sarvam import Meter, _client, get_settings, ResearchWorkflow, ResearchRequest, FinalReport, estimate
from app.api.v1.analysis import report as resource

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/tests"))
from report_replay import QUERY

OUT = ROOT / "publication-audit"
RUN = OUT / "reliance-sample"


def run():
    cfg = get_settings()
    if (cfg.llm_provider != "sarvam" or cfg.sarvam_model != "deepseekv4.1-flash-1214"
            or not cfg.sarvam_api_key.get_secret_value() or cfg.workflow_token_budget > 60000
            or cfg.tavily_credit_limit > 5 or estimate(cfg, 1000000, 0, 0) != 14
            or estimate(cfg, 1000000, 1000000, 0) != .25 or estimate(cfg, 0, 0, 1000000) != 55):
        raise SystemExit("Check provider, price validity and limits first")
    cfg = cfg.model_copy(update={"sarvam_live_budget_inr":3.30})
    RUN.mkdir(exist_ok=False)
    meter = Meter(cfg, RUN, "one-reliance-report")
    session = ResearchWorkflow(cfg).session()
    started = monotonic()
    try:
        with patch.object(_client(), "post", side_effect=meter.send):
            state = session.start(ResearchRequest(query=QUERY, ticker="RELIANCE.NS"))
    finally:
        usage = session.execution.usage()
        (RUN / "usage.json").write_text(usage.model_dump_json(indent=2),encoding="utf8")
        print(round(monotonic()-started,2), usage.totals.model_dump(), usage.source_requests,
              "held",sum(r["held_inr"] for r in meter.records))
    print(state.get("status"), [(e.stage,e.code) for e in state.get("errors",[])])
    for key in ["research", "aggregation", "report_material", "report_draft", "report"]:
        if state.get(key):
            (RUN / (key+".json")).write_text(state[key].model_dump_json(indent=2),encoding="utf8")
    if not state.get("report"):
        raise SystemExit("No report produced. Do not repeat the paid run.")
    result = FinalReport.model_validate_json(state["report"].model_dump_json())
    with patch("app.api.v1.analysis.store",return_value=SimpleNamespace(report=lambda _:result)):
        view = resource(result.research_id,None)
    obj = dict(id=result.research_id, ticker=result.brief.ticker, company=result.brief.company,
               query=QUERY, report=view.model_dump(mode="json"))
    (OUT / "live.json").write_text(json.dumps(obj,indent=2),encoding="utf8")
    print(result.status, len(result.evidence), len(result.metrics), len(result.claims),
          {r.specialist:r.status for r in result.sections})


if __name__ == "__main__" and sys.argv[1:] == ["--one-paid-sample"]:
    run()

