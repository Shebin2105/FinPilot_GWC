"""Checks for reader-facing copy. Do not apply prose policy to original sources or user questions."""
from collections import Counter
import re
from app.agents.publication import LEAK, Sentences


def audit_copy(paragraphs):
    issues = Counter()
    seen = Sentences()
    counts = []
    duplicates = 0
    for text in paragraphs:
        if LEAK.search(text):
            issues["internal language"] += 1
        if re.search(r"\b\d+(?:\.\d+)?[TBM]\s*INR\b|\.00 (?:lakh )?crore\b|(?<![\w-])-[₹$\d]", text):
            issues["financial format"] += 1
        if re.search(r"\b20\d\d-\d\d-\d\d\b|\b\d\d?/\d\d?/\d{4}\b", text):
            issues["date format"] += 1
        if re.search(r"(?:\[\d+\]\s*){4,}", text):
            issues["citation cluster"] += 1
        if re.search(r"\b(?:roa|roe)\b|\b([A-Za-z]+)\s+\1\b", text):
            issues["capitalisation or repeated word"] += 1
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
            n = len(sentence.split())
            if not n:
                continue
            counts.append(n)
            if n > 40:
                issues["sentence over 40 words"] += 1
            if re.match(r"^(?:This|It|That) (?:means|shows|suggests|is|could)\b", sentence):
                issues["ambiguous subject"] += 1
            if n > 5 and not LEAK.search(sentence) and n <= 40 and not seen.keep(sentence):
                duplicates += 1
    ratio = duplicates / max(1,len(counts))
    if ratio > .1:
        issues["duplicate sentences"] += duplicates
    if sum(counts) > 22 * len(counts):
        issues["average sentence length"] += 1
    return dict(issues=issues, duplication=round(ratio,4), sentences=len(counts))


def audit_publication(report):
    view = report.publication
    rows = [*view.findings,*view.risks,*view.sections]
    checks = audit_copy([view.thesis, view.caveat, *view.conditions, *view.monitors, *view.limitations,
                         *view.assumptions, *(s for item in rows for s in [item.text, *item.caveats])])
    known = {p.metric_id for p in report.metrics} | {c.claim_id for c in report.claims}
    if not known.issuperset(view.thesisReferences) or any(not known.issuperset(r.references) for r in rows):
        checks["issues"]["missing reference"] += 1
    if any(re.search("missing|unavailable|unverified", x, re.I) for x in view.monitors):
        checks["issues"]["gap in monitoring"] += 1
    return checks



def audit_rendered(text: str, *, pdf: bool = False):
    """Check visible output. Prose-only checks run before tables and source titles are interleaved."""
    issues = Counter()
    # Keep physical column gaps in layout-preserving PDF extraction. References
    # on the same baseline in adjacent table cells are independent citations.
    text = re.sub(r"(?<!\])[ \t]{2,}", " ", text)
    body = re.split(r"(?m)^[ \t]*Evidence register[ \t]*$", text, maxsplit=1)[0]
    for line in body.splitlines():
        if LEAK.search(line):
            issues["internal language"] += 1
        if re.search(r"\b\d+(?:\.\d+)?[TBM]\s+INR\b|\.00 (?:lakh )?crore\b", line):
            issues["financial format"] += 1
        if re.search(r"(?:\[\d+\] ?){4,}", line):
            issues["citation cluster"] += 1
        if re.search(r"\b(?:roa|roe)\b", line):
            issues["unexpanded ratio"] += 1
        if pdf and re.search(r"localhost:\d+|Export PDF|Hide charts|Show charts|Skip to content", line):
            issues["browser controls"] += 1
    if pdf:
        register = set(re.findall(r"(?m)^[ \t]*\[(\d+)\] ", text[len(body):]))
        missing = set(re.findall(r"\[(\d+)\]", body)) - register
        if missing:
            issues["unresolved citation"] = len(missing)
    return issues
