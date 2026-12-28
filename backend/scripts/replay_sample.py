"""Offline publication replay from the single sample. Original evidence and API response stay intact."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.api.v1.analysis import report as resource
from app.agents.report_generator import ReportDraft, prepare_report, build_report, validate_draft, render_markdown
from app.agents.publication_lint import audit_publication
from app.workflow.aggregation import AggregatedResearch
from app.models.schemas import FinalReport

out = ROOT / "publication-audit"
directory = out / "reliance-sample"


def replay(*, trend=False):
    envelope = json.loads((out / "live.json").read_text(encoding="utf8"))
    original = envelope["report"]
    aggregated = AggregatedResearch.model_validate_json((directory / "aggregation.json").read_text(encoding="utf8"))
    material = prepare_report(aggregated)
    reviewed = FinalReport.model_validate({**original, "publication":None})
    refs = {p.metric_id for p in material.metrics} | {c.claim_id for c in material.claims}
    draft = ReportDraft.model_validate_json((directory / "report_draft.json").read_text(encoding="utf8"))
    notes = []
    for note in reviewed.analysis:
        if note in draft.analysis and set(note.references) <= refs:
            test = ReportDraft(highlights=note.references[:1],analysis=[note])
            if not validate_draft(test, aggregated, material, list(refs)):
                notes.append(note)
    accepted = ReportDraft(highlights=notes[0].references[:1],analysis=notes) if notes else None
    report = build_report(aggregated,material,accepted,usage=reviewed.usage,
                          report_errors=[e for e in reviewed.errors if e not in aggregated.errors])
    report.generated_at = reviewed.generated_at
    report = FinalReport.model_validate_json(report.model_dump_json())
    assert report.chart_series == reviewed.chart_series
    assert {(p.metric_id,p.value,p.unit) for p in reviewed.metrics} <= {(p.metric_id,p.value,p.unit) for p in report.metrics}
    with patch("app.api.v1.analysis.store",return_value=SimpleNamespace(report=lambda _:report)):
        result = resource(report.research_id,None)
    assert result.price_history == resource_history(original)
    envelope["report"] = result.model_dump(mode="json")
    name = "trend" if trend else "reviewed"
    if trend:
        trend_note = next(item for item in report.publication.sections if item.id == "recent_trend")
        assert not audit_publication(report)["issues"]
        print(trend_note.text)
    (out / f"{name}.json").write_text(json.dumps(envelope,indent=2),encoding="utf8")
    (out / f"{name}.md").write_text(render_markdown(report),encoding="utf8")
    print(audit_publication(report))
    print(report.publication.caveat,len(report.metrics),len(report.evidence),len(report.claims))
    print([i.id for i in report.publication.sections])
    print([c.statement[:65] for c in report.claims if c.kind=="source_observation"])


def resource_history(obj):
    from app.api.v1.analysis import PriceHistory
    if obj.get("price_history"):
        return PriceHistory.model_validate(obj["price_history"])


if __name__ == "__main__":
    replay(trend='--trend' in sys.argv)

