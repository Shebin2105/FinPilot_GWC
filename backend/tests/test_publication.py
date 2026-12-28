from datetime import date
from decimal import Decimal as D
import json
import pytest

from app.agents.derived_insights import derive
from app.agents.publication import publish
from app.agents.publication_lint import audit_copy, audit_publication
from app.models.publication_format import money, multiple, pct, day
from app.models.schemas import FinalReport
from app.models.evidence import DailyBar
from app.tools.news_events import distinct, relevant_headline
from app.tools.company_inv_rel import _table
from app.tools.technical_indicators import _relative_observations
from report_replay import load_partial, fixture, FIX, AUDIT


@pytest.mark.parametrize("ticker", ["RELIANCE.NS", "SOFI"])
def test_reconstructed_operands(ticker):
    report = load_partial(ticker)
    report.publication = publish(report)
    assert not audit_publication(report)["issues"]
    assert set(p.evidence_id for p in report.metrics) <= {e.evidence_id for e in report.evidence}
    insights = {i.id:i for i in derive(report)}
    assert "drawdown" not in insights and "multiple_change" not in insights
    if ticker == "RELIANCE.NS":
        assert "−20.74%" in insights["divergence"].text and "+15.98%" in insights["divergence"].text
        assert "−0.19 pp" in insights["margins"].text and "+0.40 pp" in insights["margins"].text
        assert "+28.57%" in insights["quarterly_growth"].text and "+40.69%" in insights["quarterly_growth"].text
        assert insights["fcf_bridge"].value == D(30461)*10**7
        assert "more than half" in insights["fcf_bridge"].text
        assert round(insights["fcf_yield"].value*100,2) == D("4.14")
        assert insights["quarterly_leverage"].value == D("2.24")*10**12
        assert "average" in insights["book_return"].text
        assert "just above" in insights["rsi"].text
        assert "operating_profit" in insights
        assert not any(r.id=="multiple_change" for r in report.publication.sections)


@pytest.mark.parametrize("name",["AAPL","RELIANCE.NS","SOFI","META"])
def test_detect_offline_reports(name):
    mode, data = fixture(name)
    if mode in {"report only","handoff"}:
        r = FinalReport.model_validate(data)
        if mode == "handoff":
            assert r.publication
            assert not audit_publication(r)["issues"]
            changed = json.loads(r.model_dump_json())
            changed["publication"]["thesis"] = "Revenue doubled."
            with pytest.raises(ValueError, match="Publication differs"):
                FinalReport.model_validate(changed)
    elif mode == "synthetic":
        assert data["brief"]["ticker"].startswith("SYNTH-")
    else:
        assert mode == "reconstructed-from-PDF, partial"


def test_golden_format_and_lint():
    assert money(69648*10**7, "INR") == "₹69,648 crore"
    assert money(10**12, "INR") == "₹1 lakh crore"
    assert money(1235, "INR/share") == "₹1,235.00"
    assert money(123000000, "USD") == "$123.00M"
    assert multiple(D("1.75")) == "1.8×"
    assert pct(D("-0.123")) == "−12.30%"
    assert day("2026-12-24") == "24 Dec 2026"
    issues = audit_copy(["This means the the market_data quote of 3.98T INR on 2025-01-01 [1][2][3][4]."])["issues"]
    assert len(issues) >= 6
    assert audit_copy(["Net income rose as borrowing costs eased."] * 3)["issues"]["duplicate sentences"]
    for name in ["RELIANCE.NS","SOFI"]:
        path = AUDIT / f"{name}-original.txt"
        if path.exists() and name=="RELIANCE.NS":
            assert audit_copy(path.read_text(encoding="utf8").splitlines())["issues"]["internal language"]


def test_segment_earnings_and_news_filter():
    rows = [["Consolidated segment results INR crore"],["Quarter ended"],["Particulars","30 Sep 2026"],
            ["Segment revenue"],["Retail","2,000"],["Segment EBITDA"],["Retail","250"]]
    facts = dict((p.metric,p.value) for _,p in _table(rows,date(2026,11,1),"INR"))
    assert facts == {"Segment revenue · Retail": 2000*10**7, "Segment EBITDA · Retail": 250*10**7}
    assert not list(_table(rows,date(2026,11,1),"USD"))
    assert not relevant_headline("Who is the executive director of Example?")
    assert relevant_headline("Example announces quarterly results")


def test_distinct_payment_headlines_and_unrelated_dispute():
    rows = [dict(headline=t, published_at="2026-11-02") for t in [
        "Example to pay $1.8bn in gas dispute",
        "Example settles long running gas dispute for $1.8 billion",
        "Other settles gas dispute for $1.8 billion",
        "Example to pay $1.8bn in tax dispute"]]
    assert distinct(rows) == [rows[0], *rows[2:]]
    assert not relevant_headline("Example Ltd Share Price Today | Earnings")


def test_relative_series_requires_matched_sessions():
    def bars(prices):
        return [DailyBar(date=date(2025, 6, day),close=value) for day,value in enumerate(prices,2)]
    a,b = bars([100,120,110,115,125]),bars([100,110,105,110,110])
    ratios = _relative_observations("EXM","^GSPC",a,b,"USD")
    assert ratios[0].value == D(".15") and len(ratios)==3
    assert ratios[2].value < 0
    assert not _relative_observations("EXM","^GSPC",a,b[1:],"USD")



def test_rendered_lint_rejects_leaks_and_unresolved_sources():
    from app.agents.publication_lint import audit_rendered
    bad = "market_data\nExport PDF\n[1][2][3][4]\nEvidence register\n[1] Source"
    assert not audit_rendered("[1]   [2]   [3]   [4]")
    assert audit_rendered("[1] [2] [3] [4]")["citation cluster"] == 1
    assert audit_rendered(bad, pdf=True) == {
        "internal language": 1, "citation cluster": 1, "browser controls": 1, "unresolved citation": 3}


@pytest.mark.parametrize("name", ["AAPL", "SOFI", "RELIANCE.NS", "META", "reviewed", "trend"])
def test_rendered_publication(name):
    import pdfplumber
    from app.agents.publication_lint import audit_rendered
    pdf = AUDIT / f"{name}-after.pdf"
    if not pdf.exists():
        pytest.skip("Local render unavailable. Run scripts/publication_browser.py first.")
    web = pdf.with_suffix(".txt").read_text(encoding="utf8")
    assert not audit_rendered(web)
    checks = json.loads((AUDIT / f"{name}-after-browser.json").read_text(encoding="utf8"))
    assert {(c["width"], c["mode"]) for c in checks} == {
        (w, m) for w in (1440,1280,768,390) for m in ("light","charcoal")}
    assert all(c["overflow"] <= 0 and not c["broken"] for c in checks)
    with pdfplumber.open(pdf) as document:
        pages = [page.extract_text() for page in document.pages]
        layout = '\n'.join(page.extract_text(layout=True) for page in document.pages)
    for index, page in enumerate(pages, 1):
        assert page.count(f"Page {index} of {len(pages)}") == 1
    assert not audit_rendered(layout, pdf=True)
    if name == "trend":
        for text in (web, " ".join("\n".join(pages).split())):
            assert "5.37% below" in text and "₹1,305.12" in text
            assert "No separate technical review was completed" in text
            assert all(value in text for value in ("−0.40%", "−10.11%", "−32.23%"))
    if name in {"reviewed", "trend"}:
        assert 9 <= len(pages) <= 11
        assert all(x in pages[0] for x in ("Key figures", "Main risks", "What would change", "−20.74%", "+15.98%"))
        assert "Historical drawdown only" in "\n".join(pages)
