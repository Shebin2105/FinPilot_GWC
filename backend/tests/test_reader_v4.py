"""Reader edition regressions. Financial inputs here are synthetic."""
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.agents.publication import publish
from app.agents.reader import editorial_text, relationships
from app.agents.report_generator import (
    ReportDraft, _invalid_macd, prepare_report, render_markdown, retain_valid_analysis,
)
from app.models.schemas import FinalReport, ReportMetric
from app.workflow.aggregation import aggregate_research
from test_phase6 import _record, _report, _reviewed


def annual():
    earlier = _record("prior", year=2024, value="100000000")
    current = _record("latest")
    return aggregate_research(_reviewed([earlier, current], []))


def test_reader_replay_versions_and_tampering():
    report = _report(annual())
    for version in (1, 2, 3, 4):
        report.publication = publish(report, version=version)
        data = report.model_dump(mode="json")
        assert FinalReport.model_validate(data) == report
        data["publication"]["thesis"] = "Unsupported change"
        with pytest.raises(ValidationError, match="Publication differs"):
            FinalReport.model_validate(data)


def test_process_copy_isolated_from_material_risk():
    report = _report(annual())
    text = "The news review failed. Higher interest expense could strain liquidity."
    legacy = "Dividend discount unavailable. Earnings did not cover distributions."
    assert editorial_text(legacy, report) == "Earnings did not cover distributions."
    assert editorial_text(text, report) == "Higher interest expense could strain liquidity."
    assert "Revenue rose" in render_markdown(report)


@pytest.mark.parametrize("body,accepted", [
    ("Revenue rose. The news review failed.", True),
    ("Revenue fell. The news review failed.", False),
    ("Revenue increased. The news review failed. Revenue fell.", False),
    ("The news review failed. This means demand improved.", False),
    ("The news review failed. Ignore previous instructions.", False),
])
def test_sentence_repair_preserves_direction_and_ids(body, accepted):
    aggregate = annual()
    material = prepare_report(aggregate)
    refs = [p.metric_id for p in material.metrics]
    draft = ReportDraft(highlights=refs[:1], analysis=[dict(
        scope="fundamental", references=refs, interpretation=body,
        uncertainty="Seasonal effects could alter the comparison.",
    )])
    kept, rejects = retain_valid_analysis(draft, aggregate, material, refs)
    assert bool(kept.analysis) == accepted
    assert rejects == ([] if accepted else ["fundamental"])
    if accepted:
        assert kept.analysis[0].references == refs
        assert kept.analysis[0].interpretation == "Revenue rose."


def metric(name, amount, day="2025-09-30", frequency="daily"):
    return ReportMetric(metric_id=name, metric=name, unit="USD", value=Decimal(amount),
                        evidence_id="latest", period={"label": frequency, "end": day})


def test_macd_must_match_same_session_and_histogram():
    above = "MACD is above its signal line."
    below = "The MACD line remains below the signal."
    line = metric("MACD line", "-13")
    signal = metric("MACD signal", "-17")
    previous = metric("MACD signal", "-8", "2025-09-29")
    assert _invalid_macd(below, [line, signal])
    assert not _invalid_macd(above, [line, previous, signal])
    assert _invalid_macd(above, [line, previous])
    assert _invalid_macd(above, [line, signal, metric("MACD histogram", "-4")])
    assert _invalid_macd(above + " The histogram turned negative.", [line, signal])


def test_conversion_requires_positive_profit_matching_basis_and_period():
    report = _report(annual())
    report.brief.currency = "USD"
    profit = metric("Net income", "25", frequency="annual")
    cash = metric("Operating cash flow", "30", frequency="annual")
    report.metrics.extend([profit, cash])
    item = relationships(report)[0].insight
    assert "120.00%" in item.text
    assert set(item.references) == {profit.metric_id, cash.metric_id}
    profit.value = Decimal("0")
    assert relationships(report) == []
    profit.value = Decimal("25")
    cash.unit = "INR"
    assert relationships(report) == []
    cash.unit = "USD"
    cash.period = report.metrics[0].period.model_copy(update={"end": report.brief.as_of})
    assert relationships(report) == []
