from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from app.vault.chunks import build_chunks, normalize
from app.vault.extract import ExtractionError, extract
from app.vault.parser_process import isolated_extract
from docx import Document
from pypdf import PdfWriter


def chunks(text):
    doc = extract("md", text.encode(), 300)
    return doc, build_chunks("rev", doc, size=320, overlap=48)


def test_original_markdown_lines_period_units_and_required_note():
    text = (
        "# Fictional Issuer\nConsolidated INR crore\n| Measure | FY2025 | FY2026 |\n"
        "|---|---|---|\n| Revenue | 100 | 1,25,000 |\n| Capex | (2.5) | — |\n"
        "| EPS | 4 | 5 |\n| Net margin | 22% | 19% |\nNote 1: prior year restated."
    )
    doc, items = chunks(text)
    sales = next(c for c in items if c.facts and c.facts[0].metric == "revenue")
    assert sales.facts[1].amount == "1250000000000"
    assert sales.facts[0].scope == "consolidated" and sales.facts[0].period == "FY2025"
    assert sales.facts[1].column == 3
    assert {0, 1, 2, 8} <= set(sales.required)
    assert doc.blocks[sales.block].line == 5
    outflows = [f for c in items for f in c.facts if f.metric == "capital_expenditure"]
    assert len(outflows) == 1 and outflows[0].amount == "-25000000.0"
    assert [f.amount for c in items for f in c.facts if f.metric == "eps"] == ["4", "5"]
    assert [f.amount for c in items for f in c.facts if f.unit == "percent"] == ["22", "19"]


def test_ambiguous_period_mixed_currency_and_dashes_block_math():
    for row in [
        "USD million INR crore\n|Metric|FY2025|\n|Revenue|50|",
        "USD million\n|Metric|FY2025 FY2026|\n|Revenue|50|",
        "USD million\n|Metric|FY2025|\n|Revenue|—|",
        "USD million\n|Revenue|60|",
        "USD million\n|Metric|FY2025|\n|Revenue|1,2,3|",
    ]:
        _, items = chunks(row)
        assert not any(x.facts for x in items)
        assert any("ambiguous_cells" in x.flags for x in items)


def test_reversible_spans_overlap_and_speaker_boundaries():
    raw = "CFO:    Revenue did not fall ₹2. ﬁnal"
    value, mapping = normalize(raw)
    assert raw[mapping[value.index("₹")]] == "₹" and "did not" in value
    doc, items = chunks("# Prepared remarks\n" + raw + "\n# Questions\nAnalyst: Why?")
    assert doc.blocks[1].speaker == "CFO" and "Questions" not in items[0].search
    content = " ".join("word" + str(i) for i in range(850))
    parsed, pieces = chunks(content)
    assert len(pieces) == 3
    assert content[pieces[1].start : pieces[0].end].split() == content.split()[272:320]
    assert pieces == build_chunks("rev", parsed, size=320, overlap=48)
    assert pieces[0].id != build_chunks("changed", parsed, size=320, overlap=48)[0].id


def test_docx_paragraph_table_order_and_exact_coordinates():
    d = Document()
    d.add_heading("Standalone USD millions", level=1)
    table = d.add_table(rows=2, cols=3)
    for row, values in zip(
        table.rows, [["Performance", "FY2024", "FY2025"], ["Net income", "25", "(30)"]]
    ):
        for cell, value in zip(row.cells, values):
            cell.text = value
    d.add_paragraph("Note 1: discontinued activity.")
    data = BytesIO()
    d.save(data)
    parsed = isolated_extract("docx", data.getvalue(), 10)
    assert [b.kind for b in parsed.blocks] == ["heading", "row", "row", "note"]
    assert parsed.blocks[2].row == 2 and parsed.blocks[2].page is None
    first = build_chunks("doc", parsed, size=100, overlap=10)[0]
    assert first.facts[1].amount == "-30000000" and first.facts[1].column == 3
    assert first.required == (0, 1, 3)


def test_reference_pdf_and_compact_rows():
    zip_path = Path(__file__).resolve().parents[3] / "FinPilot-Research-Vault-Prototype-Tests.zip"
    if not zip_path.exists():
        pytest.skip("Reference archive missing")
    with ZipFile(zip_path) as archive:
        data = archive.read("FinPilot-Research-Vault/samples/annual.pdf")
    parsed = isolated_extract("pdf", data, 4)
    assert parsed.pages == parsed.pages_with_text == 4
    assert parsed.blocks[0].box and parsed.blocks[1].page == 2
    points = [f for c in build_chunks("pdf", parsed, size=320, overlap=48) for f in c.facts]
    assert [p.amount for p in points if p.metric == "revenue"] == ["1000000000", "1250000000"]
    with pytest.raises(ExtractionError, match="page_limit"):
        extract("pdf", data, 2)


def test_notes_after_long_table_and_no_cross_table_leakage():
    source = (
        "Consolidated USD million\n|Metric|FY2025|\n|Revenue|18|\n"
        + "|Other|10|\n" * 65
        + "Note 1: Includes discontinued activities.\n"
        + "Consolidated USD million\n|Metric|FY2026|\n|Revenue|22|\nNote 2: Excludes disposals."
    )
    _, without_unit = chunks(
        source.replace("Consolidated USD million\n|Metric|FY2026", "|Metric|FY2026")
    )
    assert not any(f.period == "FY2026" for r in without_unit for f in r.facts)
    parsed, rows = chunks(source)
    sales = [r for r in rows if r.facts]
    assert len(sales) == 2
    assert [
        [parsed.blocks[i].raw for i in r.required if parsed.blocks[i].kind == "note"] for r in sales
    ] == [["Note 1: Includes discontinued activities."], ["Note 2: Excludes disposals."]]


def test_blank_pdf_and_invalid_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    buf = BytesIO()
    writer.write(buf)
    with pytest.raises(ExtractionError, match="no_extractable"):
        extract("pdf", buf.getvalue(), 1)
    with pytest.raises(ExtractionError, match="invalid_document"):
        extract("pdf", b"%PDF-invalid%%EOF", 10)


def test_bom_crlf_byte_offsets():
    payload = "\ufeff# Résumé\r\n₹12 million\r\n".encode()
    doc = extract("txt", payload, 1)
    assert payload[doc.blocks[1].byte_start :].decode().strip() == doc.blocks[1].raw
