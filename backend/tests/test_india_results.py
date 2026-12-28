"""Synthetic exchange-style XBRL instances for the local results importer."""
from datetime import date
from decimal import Decimal
import hashlib
import json

import pytest

from app.tools.india_results import indian_financials


def write_filing(directory, ticker="EXAMPLE.NS", start="2025-04-01", end="2025-06-30",
                 published="2025-07-18", revenue="110000000", profit="12000000",
                 basis="Consolidated", transform=None):
    nse = ticker.endswith(".NS")
    host = "nsearchives.nseindia.com" if nse else "www.bseindia.com"
    tag = "Symbol" if nse else "ScripCode"
    xml = f"""<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
        xmlns:iso4217="http://www.xbrl.org/2003/iso4217" xmlns:in-capmkt="urn:synthetic:ind-as">
      <xbrli:context id="D">
        <xbrli:entity><xbrli:identifier scheme="https://example.invalid">INE000000001</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:unit id="R"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-capmkt:{tag} contextRef="D">{ticker[:-3]}</in-capmkt:{tag}>
      <in-capmkt:StandaloneOrConsolidated contextRef="D">{basis}</in-capmkt:StandaloneOrConsolidated>
      <in-capmkt:RevenueFromOperations unitRef="R" contextRef="D" decimals="-3">{revenue}</in-capmkt:RevenueFromOperations>
      <in-capmkt:ProfitLoss unitRef="R" contextRef="D" decimals="0">{profit}</in-capmkt:ProfitLoss>
    </xbrli:xbrl>"""
    raw = (transform(xml) if transform else xml).encode()
    digest = hashlib.sha256(raw).hexdigest()
    (directory / f"{digest}.xml").write_bytes(raw)
    index = directory / f"{ticker}.json"
    filings = json.loads(index.read_text()) if index.exists() else []
    filings.append(dict(sha256=digest, entity="INE000000001", end=end, published_on=published,
                        url=f"https://{host}/corporate/{digest}.xml", namespace="urn:synthetic:ind-as",
                        symbol_tag=tag, basis_tag="StandaloneOrConsolidated"))
    index.write_text(json.dumps(filings))
    return index


def read(directory, cutoff="2025-08-01", ticker="EXAMPLE.NS", exchange="NSI", frequency="quarterly"):
    return indian_financials(ticker, frequency, date.fromisoformat(cutoff), exchange=exchange, directory=str(directory))


def test_consolidated_import_with_direct_lineage(tmp_path):
    write_filing(tmp_path)
    result = read(tmp_path)
    assert not result.errors
    assert result.data[0]["metrics"]["revenue"] == 110000000
    record, = result.evidence
    assert record.source.reporting_basis == "consolidated"
    assert record.source.published_on == date(2025, 7, 18)
    assert record.period.start == date(2025, 4, 1)
    revenue, income = record.observations
    assert (revenue.metric, revenue.unit, revenue.original_label) == ("Revenue", "INR", "RevenueFromOperations")
    assert income.value == Decimal("12000000")
    assert not read(tmp_path, cutoff="2025-07-18").data
    assert not read(tmp_path, exchange="BSE").data
    assert not read(tmp_path, frequency="annual").data
    assert read(tmp_path).evidence[0].evidence_id == record.evidence_id


def test_coexisting_bases_and_revisions(tmp_path):
    write_filing(tmp_path)
    write_filing(tmp_path, basis="Standalone", revenue="90")
    write_filing(tmp_path, published="2025-08-10", revenue="120000000")
    assert [r["metrics"]["revenue"] for r in read(tmp_path).data] == [110000000]
    revised = read(tmp_path, cutoff="2025-08-11")
    assert [r["metrics"]["revenue"] for r in revised.data] == [120000000]


def test_bse_annual_and_no_ytd_as_quarter(tmp_path):
    write_filing(tmp_path, ticker="500000.BO", start="2024-04-01", end="2025-03-31", published="2025-05-01")
    annual = read(tmp_path, ticker="500000.BO", exchange="BSE", frequency="annual")
    assert annual.evidence[0].source.name == "BSE India"
    write_filing(tmp_path, start="2025-01-01")
    assert not read(tmp_path).data


@pytest.mark.parametrize("transform", [
    lambda s: s.replace("EXAMPLE", "WRONG"),
    lambda s: s.replace("INE000000001", "ANOTHER"),
    lambda s: s.replace("iso4217:INR", "iso4217:USD"),
    lambda s: s.replace("2003/iso4217", "2003/forged"),
    lambda s: s.replace("Consolidated", "Standalone"),
    lambda s: s.replace("</xbrli:context>", "<xbrli:scenario/></xbrli:context>"),
    lambda s: '<!DOCTYPE malicious [<!ENTITY x "attack">]>' + s,
    lambda s: s.replace('contextRef="D"', 'contextRef="unknown"'),
])
def test_rejected_instance(tmp_path, transform):
    write_filing(tmp_path, transform=transform)
    result = read(tmp_path)
    assert not result.data and result.unavailable_data


def test_retains_good_fields(tmp_path):
    write_filing(tmp_path, profit="NaN")
    result = read(tmp_path)
    assert [o.metric for o in result.evidence[0].observations] == ["Revenue"]
    assert result.unavailable_data


def test_manifest_origin_integrity_and_error_privacy(tmp_path):
    path = write_filing(tmp_path)
    entries = json.loads(path.read_text())
    path.write_text(json.dumps([{**entries[0], "url": "https://nsearchives.nseindia.com@evil.invalid/a.xml"}]))
    assert not read(tmp_path).data
    path.write_text(json.dumps(entries))
    next(tmp_path.glob("*.xml")).write_bytes(b"edited")
    rejected = read(tmp_path)
    assert not rejected.data and rejected.errors and tmp_path.name not in rejected.model_dump_json()


def test_same_day_disagreement_keeps_both_records(tmp_path):
    write_filing(tmp_path)
    write_filing(tmp_path, revenue="120000000")
    records = read(tmp_path).evidence
    assert len({ev.evidence_id for ev in records}) == 2
    assert {ev.observations[0].value for ev in records} == {110000000, 120000000}


def test_historical_archive_tool_keeps_instant_separate(tmp_path, monkeypatch):
    from app.core.config import Settings
    from app.models.schemas import ResearchBrief
    from app.tools.source_selection import bind_sources

    extra = """
    <xbrli:context id="I">
      <xbrli:entity><xbrli:identifier scheme="https://example.invalid">INE000000001</xbrli:identifier></xbrli:entity>
      <xbrli:period><xbrli:instant>2025-06-30</xbrli:instant></xbrli:period>
    </xbrli:context>
    <in-capmkt:Assets unitRef="R" contextRef="I" decimals="0">250000000</in-capmkt:Assets>
    <in-capmkt:Assets unitRef="R" contextRef="D" decimals="0">100</in-capmkt:Assets>
    <in-capmkt:ProfitLoss unitRef="R" contextRef="I" decimals="0">999</in-capmkt:ProfitLoss>"""
    write_filing(tmp_path, transform=lambda s: s.replace("</xbrli:xbrl>", extra + "</xbrli:xbrl>"))
    from app.tools import financial_data as financial_module
    monkeypatch.setattr(financial_module.yf, "Ticker", lambda *args: pytest.fail("Unexpected Yahoo call"))
    brief = ResearchBrief(company="Example", ticker="EXAMPLE.NS", exchange="NSE", as_of=date(2025, 8, 1),
                          objectives=["Quarterly performance"])
    tools = bind_sources({}, brief, Settings(_env_file=None, india_results_dir=str(tmp_path)))
    payload = tools["financial_data"].invoke(dict(ticker=brief.ticker, frequency="quarterly"))
    revenue, income, assets, margin = payload["evidence"][0]["observations"]
    assert margin["metric"] == "Net margin" and margin["period"] == income["period"]
    assert margin["operands"] == {"net income": "12000000", "revenue": "110000000"}
    assert float(margin["value"]) == pytest.approx(12 / 110)
    assert revenue["original_label"] == "RevenueFromOperations" and income["value"] == "12000000"
    assert assets["period"]["start"] is None and assets["value"] == "250000000"


def test_operator_approved_release_namespace_and_explicit_lineage(tmp_path):
    def new_release(xml):
        return xml.replace("<xbrli:xbrl ", '<xbrli:xbrl xmlns:financial="urn:synthetic:v2" ').replace(
            "in-capmkt:RevenueFromOperations", "financial:ExampleRevenue")

    path = write_filing(tmp_path, transform=new_release)
    assert "revenue" not in read(tmp_path).data[0]["metrics"]
    item, = json.loads(path.read_text())
    item.update(entity_scheme="https://example.invalid",
                concepts={"RevenueFromOperations": {"namespace": "urn:synthetic:v2", "tag": "ExampleRevenue"}})
    path.write_text(json.dumps([item]))
    imported = read(tmp_path)
    assert imported.data[0]["metrics"]["revenue"] == 110000000
    assert imported.evidence[0].observations[0].original_label == "ExampleRevenue"
    item["concepts"]["ProfitLoss"] = item["concepts"]["RevenueFromOperations"]
    path.write_text(json.dumps([item]))
    assert not read(tmp_path).data


@pytest.mark.parametrize("update", [
    {"entity_scheme": "https://wrong.invalid"},
    {"published_on": 1000},
    {"url": "https://nsearchives.nseindia.com/path/%2e%2e/secret.xml"},
    {"concepts": {"unknown": {"namespace": "urn:synthetic:v2", "tag": "ExampleRevenue"}}},
])
def test_untrusted_file_metadata_rejected(tmp_path, update):
    path = write_filing(tmp_path)
    item, = json.loads(path.read_text())
    path.write_text(json.dumps([{**item, **update}]))
    assert read(tmp_path).errors[0].code == "invalid_filing"


@pytest.mark.parametrize("transform", [
    lambda xml: xml.replace("</xbrli:period>", "<xbrli:endDate>2025-07-31</xbrli:endDate></xbrli:period>"),
    lambda xml: xml.replace("</xbrli:entity>", "<xbrli:segment/></xbrli:entity>"),
    lambda xml: xml.replace("</xbrli:entity>", "<xbrli:identifier>OTHER</xbrli:identifier></xbrli:entity>"),
    lambda xml: xml.replace("</xbrli:period>", "<xbrli:instant>2025-06-30</xbrli:instant></xbrli:period>"),
])
def test_malformed_or_dimensional_context_never_becomes_group_results(tmp_path, transform):
    write_filing(tmp_path, transform=transform)
    assert not read(tmp_path).data


def test_one_document_cannot_have_two_publication_dates(tmp_path):
    path = write_filing(tmp_path)
    entry, = json.loads(path.read_text())
    path.write_text(json.dumps([entry, {**entry, "published_on": "2025-07-19"}]))
    result = read(tmp_path)
    assert not result.evidence and result.errors[0].code == "invalid_filing"


def test_duplicate_manifest_properties_are_ambiguous(tmp_path):
    path = write_filing(tmp_path)
    path.write_text(path.read_text().replace('{"sha256"', '{"published_on":"2025-08-02","sha256"'))
    assert not read(tmp_path).data


def test_metadata_may_be_ytd_but_only_q2_flows_qualify(tmp_path):
    def include_ytd(xml):
        fiscal = """
        <xbrli:context id="YTD">
          <xbrli:entity><xbrli:identifier scheme="https://example.invalid">INE000000001</xbrli:identifier></xbrli:entity>
          <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2025-09-30</xbrli:endDate></xbrli:period>
        </xbrli:context>
        <in-capmkt:RevenueFromOperations unitRef="R" contextRef="YTD" decimals="0">300000000</in-capmkt:RevenueFromOperations>"""
        return xml.replace('contextRef="D"', 'contextRef="YTD"', 2).replace("</xbrli:xbrl>", fiscal + "</xbrli:xbrl>")

    write_filing(tmp_path, start="2025-07-01", end="2025-09-30", published="2025-10-10", transform=include_ytd)
    result = read(tmp_path, cutoff="2025-10-11")
    assert result.data[0]["metrics"]["revenue"] == 110000000
    assert result.evidence[0].source.fiscal_quarter == "Q2"
