from decimal import Decimal as D
from uuid import uuid4

import pytest
from app.vault.finance import analyze, calculate
from app.vault.query import SearchRequest, plan
from app.vault.retrieval import EvidenceHit, SearchResult

from .test_parsing import chunks

ANNUAL = """Lumen Demo | FY2025 | consolidated | INR crore | revenue 100 | net income 30 | free cash flow 20
Lumen Demo | FY2026 | consolidated | INR crore | revenue 125 | net income 27.5 | free cash flow 17"""
QUESTION = "Did revenue growth improve earnings and free cash flow?"


def research(text=ANNUAL, question=QUESTION):
    blocks, rows = chunks(text)
    evidence = []
    for c in rows:
        b = blocks.blocks[c.block]
        evidence.append(
            EvidenceHit(
                id=c.id,
                revision=c.revision,
                generation="g",
                document="d",
                name="sample",
                source=b,
                excerpt=b.raw[c.start : c.end],
                start=c.start,
                end=c.end,
                required=[blocks.blocks[i] for i in c.required],
                facts=list(c.facts),
                flags=list(c.flags),
            )
        )
    return SearchResult(
        plan=plan(SearchRequest(revision_ids=[uuid4()], question=question), analytical=True),
        status="retrieved",
        evidence=evidence,
        warnings=[],
        gaps=[],
        mode="lexical",
    )


def test_exact_profit_reconciliation_and_cell_replay():
    r = research()
    a = analyze(r)
    assert not a.issues and not a.conflicts
    sources = {f"E{i}": h for i, h in enumerate(r.evidence, 1)}
    for c in a.calculations:
        assert c.replay(sources)
        assert not c.model_copy(update={"value": c.value + 1}).replay(sources)
    assert a.select("growth", "net_income")[0].display == "-8.33%"
    assert a.select("growth", "free_cash_flow")[0].display == "-15.00%"
    assert a.select("margin_change")[0].value == -8
    sales = a.select("revenue_effect")[0]
    margin = a.select("margin_effect")[0]
    assert sales.value == 75000000 and margin.value == -100000000
    assert sales.value + margin.value == a.select("change", "net_income")[0].value
    assert not sales.replay({"E1": sources["E2"], "E2": sources["E1"]})
    with pytest.raises(ValueError, match="wrong_metric"):
        calculate("K2", "margin", sales.inputs[:2])


@pytest.mark.parametrize("before,after", [("-4", "(7)"), ("4", "7")])
def test_capex_sign_cash_bridge_and_ratios(before, after):
    r = research(
        f"""Lumen | FY2024 | consolidated | USD million | CFO 42 | capex {before} | net income 21
Lumen | FY2026 | consolidated | USD million | CFO 39 | capex {after} | net income 26""",
        "Compare free cash flow and cash conversion and earnings CAGR",
    )
    a = analyze(r)
    assert [c.value for c in a.select("fcf")] == [38000000, 32000000]
    assert [c.value for c in a.select("cash_conversion")] == [2, D("1.5")]
    assert a.select("fcf_change")[0].value == -6000000
    assert a.select("capex_change")[0].value == 3000000
    assert a.select("cagr", "net_income")[0].display == "11.27%"


@pytest.mark.parametrize("amount", ["0", "-100"])
def test_zero_and_negative_bases_keep_absolute_change(amount):
    a = analyze(research(ANNUAL.replace("revenue 100", "revenue " + amount)))
    assert not a.select("growth", "revenue") and not a.select("margin_change")
    assert a.select("change", "revenue")[0].value == (125 - D(amount)) * 10000000


@pytest.mark.parametrize(
    "old,new",
    [
        ("FY2025", "Q1 FY2025"),
        ("FY2025", "FY2025 restated"),
        ("consolidated", "standalone"),
        ("INR crore", "USD million"),
        ("INR crore", "INR crore forecast"),
        ("Lumen Demo", "Other Inc"),
        ("revenue 100", "net sales 100"),
    ],
)
def test_do_not_bridge_mismatched_periods_units_entities_or_labels(old, new):
    a = analyze(research(ANNUAL.replace(old, new, 1)))
    assert not a.select("growth", "revenue") and not a.select("margin_change")


def test_liquidity_positive_denominator_and_eligible_cash():
    data = "Lumen | FY2025 | consolidated | USD million | total debt 20 | cash and cash equivalents 12 | current assets 14 | current liabilities 7"
    question = "What's the current ratio and net debt?"
    a = analyze(research(data, question))
    assert a.select("net_debt")[0].value == 8000000
    assert a.select("current_ratio")[0].value == 2
    b = analyze(
        research(data.replace(" 7", " 0").replace("cash and cash equivalents", "cash"), question)
    )
    assert not b.select("net_debt") and not b.select("current_ratio")


def test_conflict_suppresses_only_dependent_calculations():
    r = research(
        ANNUAL + "\nLumen Demo | FY2026 | consolidated | INR crore | revenue 120 | net income 27.5"
    )
    a = analyze(r)
    assert a.conflicts == ("revenue FY2026",)
    assert not a.select("margin_change") and not a.select("growth", "revenue")
    assert a.select("growth", "net_income")


def test_derived_cash_does_not_override_a_reported_definition():
    data = "Lumen | FY2026 | consolidated | USD million | CFO 40 | capex -10 | free cash flow 25"
    result = analyze(research(data, "Free cash flow?"))
    assert result.conflicts == ("free_cash_flow FY2026",)
    assert result.select("fcf")[0].value == 30000000
    assert result.select("observed", "free_cash_flow")[0].value == 25000000
