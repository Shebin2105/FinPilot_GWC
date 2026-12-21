"""Apply the supplied report rendering changes after checking all anchors."""
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")


def replace(old, new):
    global text
    if text.count(old) != 1:
        sys.exit(f"Anchor not found exactly once; nothing written:\n{old}")
    text = text.replace(old, new)


def cut(start, end):
    global text
    if text.count(start) != 1 or end not in text[text.index(start):]:
        sys.exit(f"Block not found; nothing written:\n{start}")
    a = text.index(start)
    text = text[:a] + text[text.index(end, a):]


replace("executive_summary, format_value, metric_label, technical_context",
        "executive_summary, format_value, metric_label")
replace('{"Annualized volatility", "Maximum drawdown", "Unadjusted closing price"}',
        '{"Annualized volatility", "Maximum drawdown"}')
replace('"## Executive summary", "", safe(report.summary), "",', '"## Executive summary", "",')
replace('for ref in report.executive_highlights]), "",',
        'for ref in report.executive_highlights]), "",\n        safe(report.summary), "",')
replace("    for section in report.sections:\n        lines.extend([\"\", f\"## ",
        "    summarized = {ref for item in report.executive_summary for ref in item.references}\n"
        "    for section in report.sections:\n        lines.extend([\"\", f\"## ")
replace('            lines.extend([change_text(change), ""])',
        '            if not set(change.references) <= summarized:\n'
        '                lines.extend([change_text(change), ""])')
replace("        if section.specialist in paragraphs:\n",
        "        if section.specialist in paragraphs and not (\n"
        "            report.generation_mode == \"deterministic\" and section.specialist in {\"technical\", \"news\"}\n"
        "        ):\n")
cut('        if section.specialist == "technical":\n            by_metric = {}',
    '        if section.specialist == "risk" and report.coverage:')
cut('        if section.specialist == "risk" and report.coverage:',
    '        rows = [metrics[ref] for ref in section.references')
cut('        unresolved = next(', '    if report.insights or report.conflicts')
replace('    if report.insights or report.conflicts or "synthesis" in paragraphs:',
        '    extra = [item for item in report.insights if item.kind != "observed_change"]\n'
        '    if extra or report.conflicts or "synthesis" in paragraphs:')
replace('for insight in [] if "synthesis" in paragraphs else report.insights:',
        'for insight in [] if "synthesis" in paragraphs else extra:')
replace('    outlook = paragraph(paragraphs["outlook"]) if "outlook" in paragraphs else safe(report.outlook or report.summary)\n'
        '    lines.extend(["", "## Investment outlook", "", outlook])\n',
        '    if "outlook" in paragraphs:\n'
        '        lines.extend(["", "## Investment outlook", "", paragraph(paragraphs["outlook"])])\n')
compile(text, str(path), "exec")
path.write_text(text, encoding="utf-8")
print("Updated", path)
