"""Independent action checks. Only verified points and server-owned citations can leave this layer."""

import re
from typing import Literal

from app.vault.chunks import METRICS, period_labels
from app.vault.finance import Analysis, Calculation
from app.vault.packet import SENSITIVE, Action, AnalystDraft, Packet
from app.vault.query import QuestionPlan, subjects
from app.vault.retrieval import EvidenceHit
from pydantic import BaseModel, ConfigDict

HANDLE = re.compile(r"\{\{(K[1-9]\d*)\}\}")
UNSAFE = re.compile(
    r"(?i)(?:[<>]|(?:\w+://)|\b(?:buy|sell|strong buy|guarantee\w*|price target|system prompt|function call|tool call)\b|"
    r"\[[^\]]+\]\(|\b(?:page|line|source|table)\s*\d|\b[AEK]\d+\b|[\x00-\x08\x0b-\x1f])"
)
CAUSAL = re.compile(
    r"(?i)\b(?:caus\w*|because|led to|result\w* (?:in|from)|driv\w*|drove|explains?|due to|owing to|attribut\w*|responsible for|proves?|confirms?|therefore)\b"
)
RISING = re.compile(
    r"(?i)\b(?:rose|grew|increased|gained|expanded|improved|climbed|widened|up|higher|added)\b"
)
FALLING = re.compile(
    r"(?i)\b(?:fell|shrank|declined|decreased|dropped|lost|narrowed|contracted|down|lower|reduced|subtracted)\b"
)
CONDITION = re.compile(
    r"(?i)\b(?:if|may|could|might|would|depends on|watch|monitor|check|unclear|uncertain|cannot|can't)\b"
)
SPECIAL = {
    "net_debt": ("net debt",),
    "current_ratio": ("current ratio",),
    "cash_conversion": ("cash conversion", "operating cash conversion"),
    "net_income": (*METRICS["net_income"], "profit"),
    "revenue_effect": ("revenue component", "sales effect", "revenue effect", "sales component"),
    "margin_effect": ("net margin effect", "margin component", "margin effect"),
}
TOOLS = {
    "read_cell": {"observed", "margin", "fcf", "cash_conversion", "net_debt", "current_ratio"},
    "compare": {"growth", "change", "cagr", "margin_change", "capex_change", "fcf_change"},
    "explain_bridge": {"margin_effect", "revenue_effect", "fcf_change", "capex_change", "change"},
}


class Point(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal[
        "finding", "implication", "attribution", "risk", "outlook", "limit", "question", "passage"
    ]
    text: str
    refs: tuple[str, ...] = ()
    calculations: tuple[str, ...] = ()
    tool: str


def cited(kind: str, text: str, rows: list[Calculation], tool="calculate") -> Point:
    return Point(
        kind=kind,
        text=text,
        tool=tool,
        refs=tuple(dict.fromkeys(r for c in rows for r in c.refs)),
        calculations=tuple(dict.fromkeys(c.id for c in rows)),
    )


def is_attribution(text: str, plan: QuestionPlan, book: Analysis) -> bool:
    """A business explanation must apply to the metric and period under discussion."""
    explicit = set(subjects(plan.question))
    if not explicit and "margin" in plan.question.casefold():
        explicit = {"net_margin"}
    metrics = explicit or set(plan.topics)
    target = metrics & set(subjects(text))
    if metrics and not target:
        return False
    periods = set(period_labels(text))
    if plan.periods and not periods.intersection(plan.periods):
        return False
    changes = [c for c in book.calculations if c.metric in target and len(c.periods) == 2]
    if changes and not any(c.periods[-1] in periods for c in changes):
        return False
    if plan.scope and any(s in text.lower() and s != plan.scope for s in ("standalone", "consolidated")):
        return False
    return bool(
        re.search(r"\b(?:management|the company|the cfo|chief financial officer)\b", text, re.I)
        and CAUSAL.search(text)
        and not re.search(r"\b(?:no|not|never|may|could|might|would)\b", text, re.I)
    )


def _render_numeric(point: Action, rows: list[Calculation]) -> str:
    if (
        point.kind != "finding"
        or not rows
        or any(row.operation not in TOOLS[point.tool] for row in rows)
    ):
        raise ValueError("tool_contract")
    found = HANDLE.findall(point.text)
    if sorted(found) != sorted(point.calculations):
        raise ValueError("placeholder_mismatch")
    by_key = {r.id: r for r in rows}
    text = ""
    offset = 0
    for match in HANDLE.finditer(point.text):
        row = by_key[match[1]]
        fragment = point.text[offset : match.start()]
        offset = match.end()
        if re.search(r"[\d{}%₹$×−+\-]", fragment) or CAUSAL.search(fragment):
            raise ValueError("unbound_fact")
        subject = row.operation if row.operation in {"margin_effect", "revenue_effect"} else row.metric
        aliases = SPECIAL.get(subject, METRICS.get(subject, ()))
        label = "|".join(re.escape(x) for x in sorted(aliases, key=len, reverse=True))
        match_label = re.fullmatch(
            r"[\s,;.]*?(?:(?:but|and|while|whereas|the|reported|calculated|consolidated|standalone)\s+)*"
            rf"(?:{label})\s+(?P<verb>[a-z ]*?)",
            fragment,
            re.I,
        )
        if not match_label:
            raise ValueError("wrong_metric")
        qualifier = fragment.casefold()
        if ("reported" in qualifier and row.operation != "observed") or (
            "calculated" in qualifier and row.operation == "observed"
        ):
            raise ValueError("wrong_provenance")
        basis = row.inputs[0].cell.scope
        if any(word in fragment.lower() and word != basis for word in ("standalone", "consolidated")):
            raise ValueError("wrong_basis")
        verb = match_label["verb"].strip().lower()
        level = point.tool == "read_cell"
        if level:
            if verb not in {"", "was", "stood at", "is", "totaled", "amounted to", "came to"}:
                raise ValueError("level_as_movement")
        elif verb not in {
            "changed by",
            "moved by",
            "contributed",
            "was",
            "cagr was",
        } and not re.fullmatch(
            r"(?:rose|grew|increased|gained|expanded|climbed|widened|added|fell|shrank|declined|decreased|dropped|narrowed|contracted|reduced|subtracted)(?: by)?",
            verb,
        ):
            raise ValueError("unsupported_relation")
        if ("cagr" in verb) != (row.operation == "cagr"):
            raise ValueError("wrong_operation")
        if (RISING.search(verb) and row.value <= 0) or (FALLING.search(verb) and row.value >= 0):
            raise ValueError("wrong_direction")
        if not level and verb == "was" and row.operation not in {"margin_effect", "revenue_effect"}:
            raise ValueError("movement_as_level")
        text += fragment + (row.display.removeprefix("-") if FALLING.search(verb) else row.display)
    if point.text[offset:].strip() not in {"", ".", "!"}:
        raise ValueError("unsupported_tail")
    return text.strip() + "."


def _interpret(
    point: Action, rows: list[Calculation], hits: list[EvidenceHit], parents: list[Point]
) -> str:
    text = point.text.strip()
    if point.kind not in {"risk", "outlook", "limit", "implication"} or not parents:
        raise ValueError("needs_premise")
    if not set(point.refs).issuperset(r for p in parents for r in p.refs):
        raise ValueError("missing_premise")
    if re.search(
        r"[\d{}$₹%×]|\b(?:million|billion|crore|percent|doubled|halved|tripled|always|will|certainly|completed|launched|announced)\b",
        text,
        re.I,
    ) or CAUSAL.search(text):
        raise ValueError("unsupported_interpretation")
    if not CONDITION.search(text):
        raise ValueError("unqualified_inference")
    if len(re.findall(r"[.!?](?:\s|$)", text)) > 1:
        raise ValueError("split_claim")
    available = set()
    for hit in hits:
        available.update(subjects(hit.excerpt))
    available.update(c.metric for c in rows)
    if set(subjects(text)) - available:
        raise ValueError("unknown_subject")
    if not re.match(r"(?i)^(?:if |check |monitor |watch |it is unclear |it remains unclear )", text):
        raise ValueError("unsupported_premise")
    # An inference can add an implication, never a new past event or named actor.
    if re.search(r"\b(?:was|were|has|had|did|[a-z]{3,}ed)\b", text, re.I) or re.search(
        r"\b[A-Z][A-Za-z]+\b", text[1:]
    ):
        raise ValueError("unsupported_history")
    return text


def verify(
    draft: AnalystDraft, packet: Packet, sources: dict[str, EvidenceHit], book: Analysis
) -> tuple[list[Point], list[str]]:
    operations = {c.id: c for c in book.calculations if c.id in packet.handles}
    accepted = {}
    rejected = []
    for action in draft.points:
        try:
            if not set(action.depends_on) <= accepted.keys():
                raise ValueError("lost_premise")
            if (
                not set(action.refs) <= set(packet.refs)
                or not set(action.calculations) <= operations.keys()
            ):
                raise ValueError("unknown_handle")
            hits = [sources[r] for r in action.refs]
            if SENSITIVE.search(action.text) or UNSAFE.search(HANDLE.sub("", action.text)):
                raise ValueError("unsafe_text")
            rows = [operations[k] for k in action.calculations]
            required = {r for c in rows for r in c.refs}
            if not required <= set(action.refs) or not all(c.replay(sources) for c in rows):
                raise ValueError("missing_operand")
            if action.tool in TOOLS:
                if set(action.refs) != required or len({c.periods for c in rows}) != 1:
                    raise ValueError("misaligned_citations")
                if (
                    len(
                        {
                            (
                                c.inputs[0].cell.issuer or sources[c.refs[0]].document,
                                c.inputs[0].cell.scope,
                                c.inputs[0].cell.currency,
                                c.inputs[0].cell.basis,
                            )
                            for c in rows
                        }
                    )
                    != 1
                ):
                    raise ValueError("incompatible_basis")
                text = _render_numeric(action, rows)
                text = " to ".join(rows[0].periods) + " · " + text
            elif action.tool == "cite_passage":
                if (
                    len(hits) != 1
                    or rows
                    or hits[0].source.kind not in {"text", "note"}
                    or action.text != hits[0].excerpt
                    or hits[0].start != 0
                    or hits[0].end != len(hits[0].source.raw)
                ):
                    raise ValueError("unsupported_quote")
                if (action.kind == "attribution" or CAUSAL.search(action.text)) and not is_attribution(
                    action.text, packet.plan, book
                ):
                    raise ValueError("unsupported_cause")
                if action.kind not in {"finding", "attribution", "limit"}:
                    raise ValueError("misclassified_quote")
                text = "“" + action.text + "”"
            else:
                text = _interpret(action, rows, hits, [accepted[key] for key in action.depends_on])
            accepted[action.id] = Point(
                kind=action.kind,
                text=text,
                refs=tuple(action.refs),
                calculations=tuple(action.calculations),
                tool=action.tool,
            )
        except ValueError as error:
            rejected.append(str(error))
    return list(accepted.values()), rejected
