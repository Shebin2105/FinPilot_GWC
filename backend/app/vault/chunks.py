"""Build searchable children without changing the source text or accounting basis."""

import re
import unicodedata
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from hashlib import sha256

from app.vault.extract import Block, Extraction, ExtractionError
from pydantic import BaseModel, ConfigDict

CHUNKER = "cells-3"
METRICS = {
    "free_cash_flow": ("free cash flow", "fcf"),
    "operating_cash_flow": (
        "operating cash flow",
        "cash from operations",
        "cash flow from operations",
        "cfo",
    ),
    "investing_cash_flow": (
        "cash flow from investing activities",
        "investing cash flows",
        "cash from investing",
        "investing cash flow",
    ),
    "capital_expenditure": ("capital expenditure", "capital expenditures", "capex"),
    "net_margin": ("net profit margin", "net margin"),
    "operating_margin": ("operating profit margin", "operating margin"),
    "net_income": ("net income", "net profit", "profit after tax", "pat", "earnings"),
    "operating_profit": ("operating profit", "operating income", "ebit"),
    "revenue": ("revenue from operations", "total revenue", "net sales", "revenue", "sales", "turnover"),
    "eps": ("earnings per share", "diluted eps", "basic eps", "eps"),
    "debt": ("total debt", "borrowings"),
    "cash": ("cash and cash equivalents", "cash equivalents", "cash"),
    "current_assets": ("current assets",),
    "current_liabilities": ("current liabilities",),
    "dividend_yield": ("dividend yield",),
}
PERIOD = re.compile(
    r"\b(?:(?:Q[1-4]|H[12]|9M)\s*)?(?:FY\s*['’]?(?:20)?\d{2}(?:[-/]\d{2})?|20\d{2}(?:-\d\d-\d\d)?)\b",
    re.IGNORECASE,
)
NUMBER = re.compile(
    r"^\s*([(\-−+]?)\s*(?:₹|\$|INR|USD)?\s*([0-9][\d,]*(?:\.\d+)?)\s*(%)?\s*(\)?)\s*([*†‡]|\[\d+\])?\s*$",
    re.IGNORECASE,
)
TOKEN = re.compile(r"\w+|[^\s\w]", re.UNICODE)
Offsets = Callable[[str], list[tuple[int, int]]]


def offsets(text: str):
    return [m.span() for m in TOKEN.finditer(text)]


def normalize(raw: str) -> tuple[str, list[int]]:
    text = []
    positions = []
    for i, c in enumerate(raw):
        for ch in unicodedata.normalize("NFKC", c):
            if ch.isspace():
                if not text or text[-1] == " ":
                    continue
                ch = " "
            text.append(ch)
            positions.append(i)
    value = "".join(text).rstrip()
    return value, positions[: len(value)]


def period_labels(text: str):
    return list(dict.fromkeys(re.sub(r"[\s'’]", "", m[0]).upper() for m in PERIOD.finditer(text)))


def metric_name(name: str):
    label = re.sub(r"\s+", " ", name.casefold()).strip(" :*†")
    return next((k for k, values in METRICS.items() if label in values), None)


class Fact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    column: int
    raw: str
    metric: str
    label: str
    period: str
    currency: str | None
    scale: int
    unit: str
    amount: str
    scope: str | None
    issuer: str | None
    basis: str
    forecast: bool


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    revision: str
    ordinal: int
    block: int
    heading: tuple[str, ...] = ()
    start: int
    end: int
    search: str
    token_count: int
    required: tuple[int, ...]
    facts: tuple[Fact, ...] = ()
    flags: tuple[str, ...] = ()


def fact(label, raw, period, context, column, issuer=None):
    metric = metric_name(label)
    match = NUMBER.fullmatch(raw)
    if not metric or not match or not period or bool(match[1] == "(") != bool(match[4]):
        return None
    number = match[2]
    if "," in number and not re.fullmatch(
        r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d+)?", number
    ):
        return None
    try:
        value = Decimal(number.replace(",", ""))
    except InvalidOperation:
        return None
    if len(value.as_tuple().digits) > 18:
        return None
    if match[1] in ("(", "-", "−"):
        value = -value
    text = (context + " " + raw).casefold()
    scopes = set(re.findall(r"\b(?:consolidated|standalone)\b", text))
    currencies = [
        k for k, v in (("INR", r"\binr\b|₹|\brs\.? "), ("USD", r"\busd\b|\$")) if re.search(v, text)
    ]
    scale_options = [
        n
        for term, n in (
            ("crore", 10**7),
            ("lakh", 10**5),
            ("million", 10**6),
            ("billion", 10**9),
            ("thousand", 1000),
        )
        if re.search(r"\b" + term + r"s?\b", text)
    ]
    percent = bool(match[3] or "%" in label)
    if len(scopes) > 1 or len(currencies) > 1 or len(set(scale_options)) > 1:
        return None
    if metric.endswith(("_margin", "_yield")) != percent:
        return None
    if not percent and not currencies:
        return None
    scale = 1 if percent or metric == "eps" else next(iter(scale_options), 1)
    basis = "restated" if "restated" in text else "reported"
    return Fact(
        column=column,
        raw=raw,
        metric=metric,
        label=label,
        period=period,
        issuer=issuer,
        unit="percent" if percent else "per_share" if metric == "eps" else "money",
        currency=None if percent else currencies[0],
        scale=scale,
        amount=str(value * scale),
        scope=next(iter(scopes), None),
        basis=basis,
        forecast=bool(re.search(r"\b(?:forecast|estimated?|projected|guidance)\b", text)),
    )


def row_facts(row: Block, header: Block | None, context: str):
    if len(row.cells) < 2:
        return []
    cells = row.cells
    # Compact rows carry their own issuer, period, reporting basis and units.
    if len(cells) >= 5 and PERIOD.fullmatch(cells[1].strip()):
        parsed = []
        for col, cell in enumerate(cells[4:], 5):
            m = re.fullmatch(r"(.+?)\s+([₹$()\d.,+\-−% ]+)", cell.strip())
            if m and (
                point := fact(
                    m[1], m[2], period_labels(cells[1])[0], " ".join(cells[2:4]), col, cells[0]
                )
            ):
                parsed.append(point)
        return parsed
    if not header or header.id == row.id or len(header.cells) != len(cells):
        return []
    result = []
    for col, raw in enumerate(cells[1:], 1):
        periods = period_labels(header.cells[col])
        if len(periods) != 1:
            continue
        point = fact(cells[0], raw, periods[0], context + " " + header.cells[col], col + 1)
        if point:
            result.append(point)
    return result


def table_notes(blocks: tuple[Block, ...]) -> dict[int, tuple[int, ...]]:
    """Walk once from the end so even the first row keeps the table's trailing notes."""
    result = {}
    active = None
    following = ()
    for block in reversed(blocks):
        if block.kind == "furniture":
            continue
        if block.cells:
            table = block.page, block.table
            if active and active != table:
                following = ()
            active = table
            if following:
                result[block.id] = following
        elif block.kind == "note" or re.match(
            r"(?:unverified draft|restatement|exceptional item)", block.raw, re.IGNORECASE
        ):
            if active:
                following = ()
                active = None
            following = (block.id, *following[:12])
        else:
            active = None
            following = ()
    return result


def build_chunks(
    revision: str,
    parsed: Extraction,
    *,
    size: int,
    overlap: int,
    tokenize: Offsets = offsets,
    max_chunks=8000,
) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Invalid chunk window")
    blocks = parsed.blocks
    notes = table_notes(blocks)
    chunks = []
    headers = {}
    context_ids = []
    section = ()
    previous_header = None
    for block in blocks:
        if block.kind == "furniture":
            continue
        if block.kind == "heading" or block.heading != section:
            section = block.heading
            context_ids = []
            previous_header = None
        if block.kind == "heading":
            context_ids.append(block.id)
            continue
        table_key = (block.page, block.table)
        text = block.raw.strip()
        required = []
        flags = []
        facts = []
        if block.cells:
            if all(re.fullmatch("[-: ]*", x) for x in block.cells):
                continue
            if (
                not metric_name(block.cells[0])
                and any(period_labels(v) for v in block.cells[1:])
                and not (
                    len(block.cells) >= 5
                    and PERIOD.fullmatch(block.cells[1].strip())
                    and re.search(r"consolidated|standalone", block.raw, re.IGNORECASE)
                )
            ):
                headers[table_key] = previous_header = block
                continue
            header = headers.get(table_key)
            if (
                not header
                and previous_header
                and block.page
                and previous_header.page == block.page - 1
                and block.row == 1
            ):
                # A continuation without repeated column labels is evidence for review only.
                flags.append("unconfirmed_continuation")
            dependencies = [i for i in context_ids if blocks[i].kind == "heading" or block.id - i <= 12]
            if header:
                dependencies.append(header.id)
            required.extend(dependencies)
            context = " ".join(
                [
                    *section,
                    *(blocks[i].raw for i in dependencies if not header or i != header.id),
                    header.cells[0] if header else "",
                ]
            )
            facts = row_facts(block, header, context)
            if not facts and metric_name(block.cells[0]):
                flags.append("ambiguous_cells")
            linked = notes.get(block.id, ())
            required.extend(linked[:12])
            if len(linked) > 12:
                flags.append("qualification_limit")
        elif (
            re.search(
                r"\b(?:INR|USD|crores?|lakhs?|millions?|billions?|consolidated|standalone)\b",
                text,
                re.IGNORECASE,
            )
            and len(text) < 120
        ):
            context_ids = [i for i in context_ids if blocks[i].kind == "heading"] + [block.id]
        prefix = " ".join(
            [*section, *(blocks[i].raw for i in required if blocks[i].kind not in ("heading", "note"))]
        )
        raw, positions = normalize(block.raw)
        spans = tokenize(raw)
        if not spans:
            continue
        prefix_tokens = tokenize(prefix)
        if len(prefix_tokens) > size // 3:
            prefix = prefix[: prefix_tokens[max(0, size // 3 - 1)][1]]
        prefix = (prefix.strip() + "\n") if prefix.strip() else ""
        room = size - len(tokenize(prefix))
        if room <= overlap:
            raise ExtractionError("chunk_overlap")
        start = 0
        while start < len(spans):
            end = min(start + room, len(spans))
            while end > start:
                left = spans[start][0]
                right = spans[end - 1][1]
                search = prefix + raw[left:right]
                count = len(tokenize(search))
                if count <= size:
                    break
                end -= max(1, count - size)
            if end <= start or (end < len(spans) and end - start <= overlap):
                raise ExtractionError("chunk_window")
            a, b = positions[left], positions[right - 1] + 1
            identity = f"{revision}:{parsed.parser}:{CHUNKER}:{block.id}:{a}:{b}:{len(chunks)}"
            chunks.append(
                Chunk(
                    id=sha256(identity.encode()).hexdigest()[:32],
                    revision=revision,
                    block=block.id,
                    heading=block.heading,
                    ordinal=len(chunks),
                    start=a,
                    end=b,
                    search=search,
                    token_count=count,
                    required=tuple(dict.fromkeys(required)),
                    facts=tuple(facts) if start == 0 and end == len(spans) else (),
                    flags=tuple(flags),
                )
            )
            if len(chunks) > max_chunks:
                raise ExtractionError("chunk_limit")
            if end == len(spans):
                break
            start = end - overlap
    if not chunks:
        raise ExtractionError("no_searchable_text")
    return chunks
