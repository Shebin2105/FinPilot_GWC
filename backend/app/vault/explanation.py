"""Reader-facing analysis that remains available if a writer is disabled or interrupted."""

import re
from dataclasses import dataclass

from app.vault.finance import Analysis, Calculation, period_key
from app.vault.packet import SENSITIVE, Depth, Status, local_sources
from app.vault.query import growth_quality, revision_question, subjects
from app.vault.retrieval import SearchResult
from app.vault.verification import Point, cited, is_attribution


@dataclass(frozen=True)
class Reading:
    status: Status
    points: list[Point]
    follow_up: str | None
    gaps: list[str]


def _plain(kind, text, refs=()):
    return Point(kind=kind, text=text, refs=tuple(refs), tool="local")


def _movement(c: Calculation) -> str:
    label = c.metric.replace("_", " ")
    if not c.value:
        return label + " was unchanged"
    if c.operation == "cagr":
        return label + " compounded at " + c.display + " per year"
    return label + (" rose by " if c.value > 0 else " fell by ") + c.display.removeprefix("-")


def movement_point(rows: list[Calculation], lead: str = "") -> Point:
    changes = [_movement(row) for row in rows]
    wording = (
        ", ".join(changes[:-1]) + (", and " if len(changes) > 2 else " and ") + changes[-1]
        if len(changes) > 1
        else changes[0]
    )
    text = "From " + " to ".join(rows[0].periods) + ", " + wording + "."
    return cited("finding", lead + " " + text if lead else text, rows)


def _conversion(book: Analysis, periods: tuple[str, ...]) -> Point | None:
    rows = [c for c in book.select("cash_conversion") if c.periods[0] in periods]
    if len(rows) != 2 or len({c.periods for c in rows}) != 2:
        return None
    rows.sort(key=lambda c: periods.index(c.periods[0]))
    before, after = rows
    if before.value == after.value:
        reading = "Operations generated the same cash per unit of net income."
    elif after.value < before.value:
        reading = "Less operating cash backed each unit of profit. Check receivables, inventories and payment timing before attributing the shortfall to weaker demand."
    else:
        reading = "More operating cash backed each unit of profit. Check whether collections improved or payments were deferred."
    text = (
        f"Operating cash flow per unit of net income went from {before.display} in {periods[0]} "
        f"to {after.display} in {periods[-1]}. " + reading
    )
    return cited("implication", text, rows)


def _growth_reading(book: Analysis, depth: Depth, quality: bool) -> list[Point]:
    # Prefer reported growth for the headline. An absolute cash-flow bridge
    # belongs in the explanation and must not replace the percentage movement.
    movement = {}
    for operation in ("growth", "margin_change", "fcf_change", "change"):
        for c in book.select(operation):
            movement.setdefault(c.metric, c)
    sales = movement.get("revenue")
    profit = movement.get("net_income")
    margin = movement.get("net_margin")
    free = movement.get("free_cash_flow")
    points = []
    if (
        sales
        and profit
        and margin
        and profit.periods == sales.periods == margin.periods
        and len(book.select("margin_effect")) == 1
    ):
        rows = [sales, profit, margin]
        if sales.value > 0 and profit.value < 0:
            lead = "Higher sales produced less profit."
        elif sales.value > 0 and margin.value < 0:
            lead = "The company kept a smaller share of each sale as profit."
        elif sales.value > 0 and profit.value > 0 and margin.value > 0:
            lead = "Sales growth translated into both higher earnings and a wider net margin."
        elif sales.value < 0 and profit.value > 0:
            lead = "The business earned more despite lower sales."
        else:
            lead = (
                "The change in sales and the change in profitability tell different parts of the story."
            )
        if free and free.periods == sales.periods:
            rows.append(free)
        points.append(movement_point(rows, lead))
        if depth != "quick":
            sales_effect = book.select("revenue_effect")[0]
            margin_effect = book.select("margin_effect")[0]

            def verb(c):
                return (
                    ("added " if c.value > 0 else "removed ") + c.display.removeprefix("-")
                    if c.value
                    else "had no effect"
                )

            margins = sorted(book.select("margin"), key=lambda c: period_key(c.periods[0]))
            opening, closing = margins[0], margins[-1]
            delta = book.select("change", "net_income")[0]
            text = (
                f"At the earlier net margin of {opening.display}, the change in sales would have "
                + verb(sales_effect)
                + f". The shift to a {closing.display} margin "
                + verb(margin_effect)
                + ". The net effect was a change of "
                + delta.display
                + " in profit."
            )
            points.append(
                cited("implication", text, [opening, closing, sales_effect, margin_effect, delta])
            )
    else:
        groups = {}
        for row in movement.values():
            groups.setdefault(row.periods, []).append(row)
        for rows in groups.values():
            points.append(movement_point(rows))
    if depth != "quick":
        cfo = book.select("change", "operating_cash_flow")
        capex = book.select("capex_change")
        bridge = book.select("fcf_change")
        if bridge and cfo and capex:
            cfo = cfo[0]
            spending = capex[0]
            term = "rose" if spending.value > 0 else "fell" if spending.value < 0 else "was unchanged"
            text = (
                "Operating cash flow changed by "
                + cfo.display
                + ". Capital spending "
                + term
                + ((" by " + spending.display.removeprefix("-")) if spending.value else "")
                + ". Subtracting the change in spending from the cash movement gives a free cash flow change of "
                + bridge[0].display
                + "."
            )
            points.append(cited("implication", text, [cfo, spending, bridge[0]]))
        elif (
            free
            and sales
            and profit
            and free.periods == profit.periods == sales.periods
            and sales.value > 0
            and free.value < 0
        ):
            points.append(
                cited(
                    "implication",
                    "Despite higher sales, less free cash remained after investment. Compare operating cash flow with capital spending to distinguish weaker cash generation from higher investment.",
                    [sales, free],
                )
            )
        if quality and profit and (conversion := _conversion(book, profit.periods)):
            points.append(conversion)
        for c in book.select("cagr"):
            points.append(
                cited("finding", "Across " + " to ".join(c.periods) + ", " + _movement(c) + ".", [c])
            )
    return points


# A verified input is not an answer to a question about an unavailable ratio.
# Each objective can be satisfied either by a bound disclosure or its own calculation.
MEASURES = {
    "net_debt": (
        r"\bnet debt\b",
        "net debt",
        "total debt and cash and cash equivalents on the same balance sheet",
    ),
    "current_ratio": (
        r"\bcurrent ratio\b",
        "current ratio",
        "current assets and positive current liabilities on the same date",
    ),
    "cash_conversion": (
        r"\b(?:cash conversion|earnings quality)\b",
        "cash conversion",
        "operating cash flow and positive net income for the same period",
    ),
    "margin": (
        r"\b(?:net margin|net profit margin|profit margin)\b",
        "net margin",
        "net income and positive revenue on the same reporting basis",
    ),
    "fcf": (
        r"\b(?:free cash flow|fcf)\b",
        "free cash flow",
        "a reported figure or operating cash flow and capital expenditure for the same period",
    ),
}


def _measure_coverage(book: Analysis, result: SearchResult):
    levels = []
    missing = {}
    for op, (pattern, name, needs) in MEASURES.items():
        if not re.search(pattern, result.plan.question, re.I):
            continue
        metric = name.replace(" ", "_")
        rows = book.select("observed", metric)
        seen = {(r.periods, r.inputs[0].cell.issuer, r.inputs[0].cell.scope) for r in rows}
        rows.extend(
            r
            for r in book.select(op)
            if (r.periods, r.inputs[0].cell.issuer, r.inputs[0].cell.scope) not in seen
        )
        periods = {r.periods[0] for r in rows}
        if (
            not rows
            or set(result.plan.periods) - periods
            or (result.plan.intent == "compare" and len(periods) < 2 and len(result.plan.entities) < 2)
        ):
            missing[metric] = (name, needs)
        levels.extend(rows)
    return levels, missing


def _levels(book: Analysis, result: SearchResult, depth: Depth) -> list[Point]:
    text = result.plan.question.lower()
    selected, _ = _measure_coverage(book, result)
    if not selected and re.search("liquidity", text):
        selected = book.select("current_ratio")
    if (
        not selected
        and re.search(r"\b(?:margin|profitability)\b", text)
        and "operating_margin" not in result.plan.topics
    ):
        selected = book.select("margin")
    if not selected:
        rows = book.select("observed")
        focus = set(subjects(text))
        selected = [c for c in rows if c.metric in focus] or rows
    points = []
    ordered = sorted(selected, key=lambda c: period_key(c.periods[0]) or ("", 0), reverse=True)
    for c in ordered[: 1 if depth == "quick" else 6]:
        fact = c.inputs[0].cell
        label = c.metric.replace("_", " ").capitalize()
        source = " ".join(x for x in (fact.issuer, fact.scope, c.periods[0]) if x)
        intro = f"{source} · {label} was {c.display}."
        if c.operation == "cash_conversion":
            intro += " This compares cash generated by operations with reported net income."
        elif c.operation == "fcf":
            intro += " This subtracts capital spending from cash generated by operations."
        elif c.operation == "current_ratio":
            intro += " It compares current assets with obligations due in the short term."
        elif c.operation == "net_debt" and c.value < 0:
            intro += " Cash and cash equivalents exceeded the reported debt."
        points.append(cited("finding", intro, [c]))
    return points


def _disclosure(result: SearchResult, refs: dict) -> list[Point]:
    rows = []
    for ref, h in refs.items():
        if h.source.kind not in {"text", "note"} or SENSITIVE.search(h.excerpt) or len(h.excerpt) > 620:
            continue
        if h.start != 0 or h.end != len(h.source.raw):
            continue
        rows.append((ref, h.excerpt))
    if result.plan.intent == "risk" and "customer_concentration" in result.plan.topics:
        concentration = next(((k, s) for k, s in rows if "customer_concentration" in subjects(s)), None)
        if concentration:
            ref, excerpt = concentration
            observations = [_plain("passage", excerpt, [ref])]
            if not re.search(
                r"\b(no|not|never|none|without)\b[^.]*\b(?:exposure|reliance|buyer|customer)\b",
                excerpt,
                re.I,
            ):
                observations.append(
                    _plain(
                        "risk",
                        "A reduction in orders from this customer could weaken sales if other buyers did not replace them. The reported exposure does not predict the amount that would be lost.",
                        [ref],
                    )
                )
            for k, s in rows:
                if k != ref and "mitigation" in subjects(s):
                    observations.append(_plain("passage", s, [k]))
            return observations
    return [_plain("passage", s, [ref]) for ref, s in rows[:3]]


def _revised(result, refs, book):
    # The current marker comes from the database snapshot, never from similarity rank.
    revisions = {h.revision for h in refs.values()}
    if (
        len(revisions) != 2
        or len({h.document for h in refs.values()}) != 1
        or {h.current for h in refs.values()} != {False, True}
    ):
        return Reading(
            "insufficient",
            [
                _plain(
                    "limit",
                    "I need the current filing and one earlier revision of the same document to identify what changed.",
                )
            ],
            "Can you select those two revisions?",
            ["revision_pair"],
        )
    pairs = {}
    for c in book.select("observed"):
        f = c.inputs[0].cell
        if not f.scope:
            continue
        key = (f.issuer, f.scope, f.period, f.label.casefold(), f.currency, f.unit)
        pairs.setdefault(key, {}).setdefault(refs[c.refs[0]].current, []).append(c)
    changes = []
    for key, pair in pairs.items():
        if len(pair.get(True, [])) != 1 or len(pair.get(False, [])) != 1:
            continue
        old, new = pair[False][0], pair[True][0]
        if old.value == new.value:
            continue
        changes.append(
            cited(
                "finding",
                f"For {key[2]}, the earlier revision showed {old.display} for {key[3]}. The current revision shows {new.display}.",
                [old, new],
            )
        )
    if not changes:
        return Reading(
            "insufficient",
            [
                _plain(
                    "limit",
                    "I could not verify a changed figure on a matching basis across the selected revisions.",
                    refs,
                )
            ],
            "Which line item should I compare?",
            ["revision_pair"],
        )
    changed_refs = dict.fromkeys(ref for change in changes for ref in change.refs)
    changes.append(
        _plain(
            "limit",
            "This is a revision to a figure for the same period. Check the correction note before treating the difference as a change in operating performance.",
            changed_refs,
        )
    )
    return Reading(
        "partial", changes, "What reason does the correction note give?", ["revision_explanation"]
    )


def unreadable(result: SearchResult) -> bool:
    return any(
        w.startswith(("needs_ocr", "page_error", "blank_or_unreadable", "outside_body"))
        for w in result.warnings
    )


def explain(result: SearchResult, book: Analysis, depth: Depth) -> Reading:
    plan = result.plan
    refs = local_sources(result)
    if plan.clarification:
        return Reading("needs_clarification", [_plain("question", plan.clarification)], None, [])
    if not refs:
        subject = ", ".join(t.replace("_", " ") for t in plan.topics) or "that information"
        points = [_plain("limit", f"I couldn't locate {subject} in the selected material.")]
        gaps = list(result.gaps)
        if unreadable(result):
            points.append(
                _plain(
                    "limit",
                    "Some source content could not be read, so the search could have missed this information.",
                )
            )
            gaps.append("partial_extraction")
        return Reading(
            "insufficient",
            points,
            "Can you select a readable statement or note that covers this question?",
            gaps,
        )
    if revision_question(plan.question):
        return _revised(result, refs, book)
    if book.conflicts or result.status == "conflict":
        points = []
        for conflict in book.conflicts:
            rows = [
                c
                for c in book.calculations
                if c.operation in {"observed", "margin", "fcf"}
                and c.metric + " " + c.periods[0] == conflict
            ]
            if len(rows) > 1:
                values = [
                    ("reported " if c.operation == "observed" else "calculated ") + c.display
                    for c in rows
                ]
                text = (
                    "The figures disagree on "
                    + conflict.replace("_", " ")
                    + ". I found "
                    + " and ".join(values)
                    + ". Check the definitions before using this figure to measure a change."
                )
                points.append(cited("limit", text, rows))
        if not points:
            points = [
                _plain(
                    "limit",
                    "The selected disclosures disagree. Check their reporting scope and any corrections before using the figures together.",
                    refs,
                )
            ]
        return Reading(
            "conflict",
            points,
            "Which disclosure explicitly corrects or supersedes the earlier figure?",
            list(book.conflicts),
        )
    gaps = list(book.issues)
    for gap in result.gaps:
        metric = gap.split(" ")[0]
        if (
            metric == "net_margin"
            and book.select("margin")
            and (plan.intent != "compare" or book.select("margin_change"))
        ):
            continue
        if (
            metric in {"operating_cash_flow", "capital_expenditure"}
            and book.select("observed", "free_cash_flow")
            and "cash" not in subjects(plan.question)
            and not growth_quality(plan.question)
        ):
            if not re.search(
                r"capex|operating cash flow|bridge|cash from operations", plan.question, re.I
            ):
                continue
        if (
            metric == "free_cash_flow"
            and book.select("fcf")
            and (plan.intent != "compare" or book.select("fcf_change"))
        ):
            continue
        gaps.append(gap)
    points = []
    question = plan.question.lower()
    follow = None
    if plan.intent in {"compare", "explain"} and not any(
        k in gaps
        for k in (
            "multiple_entities",
            "incompatible_basis",
            "incompatible_period",
            "missing_period",
            "different_definition",
        )
    ):
        points = _growth_reading(book, depth, growth_quality(question))
    levels, missing = _measure_coverage(book, result)
    if not points:
        points = _levels(book, result, depth)
    elif levels:
        # A movement in an operand does not answer how the resulting ratio changed.
        shown = {
            row.metric for row in book.calculations if any(row.id in p.calculations for p in points)
        }
        by_id = {row.id: row for row in levels}
        points.extend(
            p
            for p in _levels(book, result, depth)
            if all(k in by_id and by_id[k].metric not in shown for k in p.calculations)
        )
    if missing:
        for metric, (name, needed) in missing.items():
            gaps.append(metric + " inputs")
            points.append(
                _plain("limit", f"I couldn't verify {name} for the full request. It requires {needed}.")
            )
        follow = "Can you select a statement showing " + next(iter(missing.values()))[1] + "?"
        if all(p.kind == "limit" for p in points):
            return Reading("insufficient", points, follow, list(dict.fromkeys(gaps)))
    if not points:
        points = _disclosure(result, refs)
        if points and not any(c.kind == "risk" for c in points):
            gaps.append("source_passages_only")
    if not points:
        return Reading(
            "insufficient",
            [
                _plain(
                    "limit",
                    "I couldn't verify a usable statement for this question in the selected passages.",
                )
            ],
            "Can you select a statement with the period, scope and units shown?",
            gaps,
        )
    if growth_quality(question) and not any(c.operation == "cash_conversion" for c in book.calculations):
        gaps.append("cash conversion")
        points.append(
            _plain(
                "limit",
                "The figures do not establish how much operating cash backed the earnings. Free cash flow also reflects investment spending.",
            )
        )
        follow = "Can you select the cash flow statement showing operating cash flow and the corresponding earnings?"
    if "nonpositive_base" in gaps:
        points.append(
            _plain(
                "limit",
                "An opening value was zero or negative. The absolute change is more informative than percentage growth for that measure.",
                refs,
            )
        )
    if any(
        code in gaps
        for code in (
            "incompatible_basis",
            "incompatible_period",
            "missing_period",
            "multiple_entities",
            "different_definition",
            "debt_definition",
        )
    ):
        points.append(
            _plain(
                "limit",
                "I kept the figures separate because their periods, reporting definitions or entities could not be matched.",
                refs,
            )
        )
        follow = "Can you select disclosures with the same reporting basis for both periods?"
    if plan.intent == "explain":
        reasons = [
            (k, h)
            for k, h in refs.items()
            if is_attribution(h.excerpt, plan, book)
            and not SENSITIVE.search(h.excerpt)
            and h.source.kind == "text"
            and h.start == 0
            and h.end == len(h.source.raw)
            and len(h.excerpt) < 460
            and set(plan.topics) & set(subjects(h.excerpt))
        ]
        if reasons:
            key, reason = reasons[0]
            points.append(_plain("attribution", reason.excerpt, [key]))
        else:
            gaps.append("documented explanation")
            points.append(
                _plain(
                    "limit",
                    "The figures show the movement. I couldn't establish its cause from the selected passages.",
                    refs,
                )
            )
            follow = "What do the expense, pricing and tax notes say about this change?"
    if plan.intent == "risk" and "mitigating factors" in gaps:
        points.append(_plain("limit", "I couldn't verify how much of the exposure is protected.", refs))
        follow = (
            "What do the contract terms say about renewals and minimum purchases?"
            if "customer_concentration" in plan.topics
            else "Which controls does the filing describe for this exposure?"
        )
    if plan.intent == "outlook":
        points.append(
            _plain(
                "limit",
                "Read forward-looking statements as expectations. Historical figures alone cannot establish future results.",
                refs,
            )
        )
        follow = "Which assumptions would change management's expectations?"
    if "forecast" in gaps:
        points.append(_plain("limit", "I excluded forecasts from the historical comparison.", refs))
    if unreadable(result):
        points.append(
            _plain(
                "limit",
                "Some source content could not be read. Additional details may change this interpretation.",
                refs,
            )
        )
        gaps.append("partial_extraction")
    if result.sections_total and "summary_is_sampled" in result.warnings:
        points.append(
            _plain(
                "limit",
                f"The excerpts cover {result.sections_represented} of {result.sections_total} indexed sections. Other passages may qualify these findings.",
                refs,
            )
        )
        gaps.append("sampled")
    if "cagr" in question and not book.select("cagr"):
        gaps.append("annual endpoints")
    if gaps and not follow:
        follow = "Can you provide the matching period and supporting statement notes?"
    return Reading("partial" if gaps else "answered", points, follow, list(dict.fromkeys(gaps)))
