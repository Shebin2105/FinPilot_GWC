"""One selected-revision question. The caller owns authentication and durable request identity."""

import json
from decimal import Decimal
from threading import Lock
from time import monotonic
from typing import Callable, Literal, Protocol
from uuid import UUID

from app.core.config import Settings
from app.core.llm import ProviderFailure
from app.core.telemetry import Invocation, capture_calls, estimate_charge
from app.persistence.jobs import JobError
from app.vault.analyst import AnalystUnavailable, plan_analyst
from app.vault.cloud import Cloud
from app.vault.encoder import Encoder
from app.vault.explanation import explain, movement_point
from app.vault.finance import Calculation, analyze
from app.vault.packet import (
    PROMPT_VERSION,
    AnalystDraft,
    Question,
    Status,
    local_sources,
    pack,
)
from app.vault.retrieval import retrieve
from app.vault.verification import Point, verify
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, model_validator


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    ref: str
    number: int
    revision: str
    generation: str
    evidence_id: str
    page: int | None
    printed: str | None
    line: int | None
    paragraph: int | None
    table: int | None
    row: int | None
    heading: tuple[str, ...]
    notes: tuple[str, ...]


class Audit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt_version: str = PROMPT_VERSION
    retrieval: str
    candidates: int
    excerpts: int
    retries: int
    input_estimate_bytes: int | None = None
    evidence_estimate_bytes: int | None = None
    reserved_inr: Decimal | None = None
    calls: list[Invocation]
    rejected: list[str]
    operation_ids: tuple[str, ...] = ()
    selected_tools: tuple[str, ...] = ()
    timings_ms: dict[str, int]
    reason: str | None = None


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal[1] = 1
    status: Status
    mode: Literal["analyst", "local", "passages", "clarification", "insufficient"]
    context_id: UUID | None
    points: list[Point]
    citations: list[Citation]
    calculations: list[Calculation]
    follow_up: str | None
    gaps: list[str]
    warnings: list[str]
    audit: Audit

    @model_validator(mode="after")
    def validate_references(self):
        """Require a closed evidence graph on both assembly and deserialization."""
        if not self.points:
            raise ValueError("empty_answer")
        refs = {c.ref for c in self.citations}
        if len(refs) != len(self.citations) or any(
            c.number != i for i, c in enumerate(self.citations, 1)
        ):
            raise ValueError("invalid_citation_registry")
        operations = {c.id: c for c in self.calculations}
        if len(operations) != len(self.calculations) or tuple(operations) != self.audit.operation_ids:
            raise ValueError("invalid_operation_registry")
        used = set()
        for calculation in self.calculations:
            used.update(calculation.refs)
        for point in self.points:
            citations = set(point.refs)
            if not citations and point.kind not in {"limit", "question"}:
                raise ValueError("uncited_point")
            used.update(citations)
            for key in point.calculations:
                if key not in operations or not citations.issuperset(operations[key].refs):
                    raise ValueError("broken_calculation_reference")
        if used != refs:
            raise ValueError("broken_citation_reference")
        return self


class Balance(Protocol):
    def available(self, actor: str) -> Decimal: ...
    def reserve(self, actor: str, run_id: UUID, amount: Decimal) -> None: ...
    def settle(self, reservation: Decimal, actual: Decimal | None) -> None: ...


class SessionBalance:
    """Server-owned approval. Never populate this from the question body."""

    def __init__(self, actor: str, rupees: Decimal):
        if not isinstance(rupees, Decimal) or not rupees.is_finite() or rupees <= 0:
            raise ValueError("A positive INR approval is required")
        self.actor = actor
        self._remaining = rupees
        self._lock = Lock()
        self._uncertain = False
        self._used = set()

    def _check(self, actor):
        if self.actor != actor or self._uncertain:
            raise AnalystUnavailable("session_unavailable")

    def available(self, actor: str) -> Decimal:
        with self._lock:
            self._check(actor)
            return self._remaining

    def reserve(self, actor: str, run_id: UUID, amount: Decimal):
        with self._lock:
            self._check(actor)
            if run_id in self._used:
                raise AnalystUnavailable("duplicate_dispatch")
            if amount <= 0 or amount > self._remaining:
                raise AnalystUnavailable("session_budget_insufficient")
            self._remaining -= amount
            self._used.add(run_id)

    def settle(self, reservation: Decimal, actual: Decimal | None):
        with self._lock:
            if actual is None or actual < 0 or actual > reservation:
                self._uncertain = True
            else:
                self._remaining += reservation - actual


def _unique(entries):
    result = {}
    for key, value in entries:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def _dispatch(provider, packet, quote, balance, actor, run_id, audit, recheck):
    balance.reserve(actor, run_id, quote.reservation_inr)
    # The reservation itself is a remote operation. Reauthorize after it returns.
    # Release only a provably unsent request. Unknown provider costs stay reserved.
    try:
        recheck()
    except Exception:
        balance.settle(quote.reservation_inr, Decimal(0))
        raise
    try:
        with capture_calls(audit.calls.append), tracing_context(enabled=False):
            # Use the shared wire transport directly. Do not enter a global chat cache
            # or attach trace callbacks to a private document request.
            response = quote.chat._generate(
                list(packet.messages),
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "AnalystDraft", "schema": packet.schema},
                },
                validator=AnalystDraft,
            )
        message = response.generations[0].message
        if message.response_metadata.get("finish_reason") != "stop" or message.additional_kwargs.get(
            "tool_calls"
        ):
            raise AnalystUnavailable("unfinished_draft")
        if not isinstance(message.content, str) or len(message.content) > 32000:
            raise AnalystUnavailable("malformed_output")
        return AnalystDraft.model_validate(json.loads(message.content, object_pairs_hook=_unique))
    except ProviderFailure as error:
        raise AnalystUnavailable(error.code) from None
    except (IndexError, TypeError, ValueError, RecursionError):
        raise AnalystUnavailable("malformed_output") from None
    finally:
        actual = None
        if len(audit.calls) == 1:
            record = audit.calls[0]
            if record.usage_reported and record.input_tokens > 0:
                actual = estimate_charge(
                    provider, record.input_tokens, record.cached_input_tokens, record.output_tokens
                )
        balance.settle(quote.reservation_inr, actual)


def _merge(baseline, validated, depth, book):
    if not validated:
        return baseline
    # References can support several distinct calculations. Remove only covered operations.
    by_id = {c.id: c for c in book.calculations}
    covered = {key for point in validated if point.kind == "finding" for key in point.calculations}
    paragraphs = [point for point in validated if point.kind == "finding"]
    for point in baseline:
        if point.kind == "passage" and any(
            p.tool == "cite_passage" and p.refs == point.refs for p in validated
        ):
            continue
        if point.kind == "finding" and point.calculations:
            remaining = [by_id[key] for key in point.calculations if key not in covered]
            if not remaining:
                continue
            if len(remaining) < len(point.calculations):
                point = movement_point(remaining)
        if point.kind == "implication" and point.calculations and set(point.calculations) <= covered:
            continue
        if point.text not in {p.text for p in paragraphs}:
            paragraphs.append(point)
    paragraphs.extend(
        p for p in validated if p.kind != "finding" and p.text not in {x.text for x in paragraphs}
    )
    if depth == "quick" and paragraphs:
        return [paragraphs[0], *(p for p in paragraphs[1:] if p.kind == "limit")]
    return paragraphs


def _citations(sources, points, operations):
    used = dict.fromkeys([r for p in points for r in p.refs] + [r for c in operations for r in c.refs])
    citations = []
    for n, ref in enumerate(used, 1):
        hit = sources[ref]
        b = hit.source
        citations.append(
            Citation(
                ref=ref,
                number=n,
                revision=hit.revision,
                generation=hit.generation,
                evidence_id=hit.id,
                page=b.page,
                printed=b.printed,
                line=b.line,
                paragraph=b.paragraph,
                table=b.table,
                row=b.row,
                heading=b.heading,
                notes=tuple(
                    note.raw
                    for note in hit.required
                    if note.kind == "note" or (note.kind == "text" and note.id > b.id)
                ),
            )
        )
    return citations


def answer_document(
    store: Cloud,
    actor: str,
    request: Question,
    *,
    encoder: Encoder | None = None,
    provider: Settings | None = None,
    balance: Balance | None = None,
    expected_pins: dict[str, str] | None = None,
    run_id: UUID | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Answer:
    """A scoped analysis service. Local is the default even if an API key is present."""
    start = monotonic()

    def guard():
        if cancelled and cancelled():
            raise JobError(409, "cancelled", "This question was cancelled.")

    guard()
    revisions = [str(r) for r in request.revision_ids]
    pins = {
        x["revision"]: x["generation"]
        for x in store.rpc(actor, "index_resolve", revisions=revisions)["items"]
    }
    if expected_pins is not None and expected_pins != pins:
        raise JobError(409, "stale", "The selected revisions changed before analysis.")
    if set(pins) != set(revisions):
        raise JobError(404, "missing", "One or more selected sources are unavailable.")
    result = retrieve(store, actor, request, encoder, analytical=True)
    sources = local_sources(result)
    if any(pins.get(h.revision) != h.generation for h in sources.values()):
        raise JobError(409, "stale", "The selected material changed. Repeat the question.")

    def recheck():
        guard()
        if result.context_id:
            store.rpc(actor, "search_context", pins=pins, context_id=result.context_id)
        else:
            latest = store.rpc(actor, "index_resolve", revisions=revisions)["items"]
            if pins != {x["revision"]: x["generation"] for x in latest}:
                raise JobError(409, "stale", "The selected material changed.")
        guard()

    retrieved = monotonic()
    book = analyze(result)
    if not all(c.replay(sources) for c in book.calculations):
        raise JobError(409, "stale", "The evidence could not be verified.")
    reading = explain(result, book, request.depth)
    audit = Audit(
        retrieval=result.mode,
        candidates=result.candidates,
        excerpts=len(sources),
        retries=result.retries,
        calls=[],
        rejected=[],
        timings_ms={
            "retrieval": round(1000 * (retrieved - start)),
            "analysis": round(1000 * (monotonic() - retrieved)),
        },
    )
    approved = []
    if request.processing == "sarvam":
        try:
            if (
                reading.status in {"conflict", "insufficient", "needs_clarification"}
                or "revision_explanation" in reading.gaps
            ):
                raise AnalystUnavailable("local_resolution")
            if not store.config.vault_external_processing:
                raise AnalystUnavailable("external_processing_disabled")
            if not provider or balance is None or run_id is None:
                raise AnalystUnavailable("session_budget_required")
            if not isinstance(run_id, UUID):
                raise AnalystUnavailable("missing_run_id")
            packet = pack(store.config, result, book, request.depth, gaps=reading.gaps)
            audit.input_estimate_bytes = packet.bound
            audit.evidence_estimate_bytes = packet.evidence_bound
            quote = plan_analyst(
                store.config,
                provider,
                prompt_upper_bound=packet.bound,
                evidence_tokens=packet.evidence_bound,
                remaining_inr=balance.available(actor),
            )
            audit.reserved_inr = quote.reservation_inr
            recheck()
            dispatched = monotonic()
            try:
                draft = _dispatch(provider, packet, quote, balance, actor, run_id, audit, recheck)
            finally:
                audit.timings_ms["writer"] = round(1000 * (monotonic() - dispatched))
            recheck()
            verification_start = monotonic()
            approved, audit.rejected = verify(draft, packet, sources, book)
            audit.timings_ms["verification"] = round(1000 * (monotonic() - verification_start))
            if not any(
                p.kind in {"finding", "attribution", "risk", "implication", "outlook"} for p in approved
            ):
                approved = []
                audit.reason = "unverified_draft"
        except AnalystUnavailable as err:
            audit.reason = err.code
    points = _merge(reading.points, approved, request.depth, book)
    mode = "analyst" if approved else "local"
    if reading.status == "insufficient":
        mode = "insufficient"
    elif reading.status == "needs_clarification":
        mode = "clarification"
    elif (
        not approved
        and all(p.kind in {"passage", "limit"} for p in points)
        and reading.status != "conflict"
    ):
        mode = "passages"
    used = {key for p in points for key in p.calculations}
    operations = [c for c in book.calculations if request.depth == "deep" or c.id in used]
    citations = _citations(sources, points, operations)
    audit.operation_ids = tuple(c.id for c in operations)
    audit.selected_tools = tuple(dict.fromkeys(p.tool for p in points))
    recheck()
    audit.timings_ms["total"] = round((monotonic() - start) * 1000)
    return Answer(
        status=reading.status,
        mode=mode,
        context_id=result.context_id,
        points=points,
        citations=citations,
        calculations=operations,
        follow_up=reading.follow_up,
        gaps=reading.gaps,
        warnings=result.warnings,
        audit=audit,
    )
