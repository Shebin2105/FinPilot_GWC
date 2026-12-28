"""Hybrid retrieval restricted to an authenticated set of immutable index generations."""

import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from decimal import Decimal
from math import isfinite
from time import monotonic
from typing import Literal

from app.persistence.jobs import JobError
from app.vault.chunks import CHUNKER, METRICS, Chunk, Fact, period_labels
from app.vault.cloud import Cloud
from app.vault.encoder import Encoder, unit_vector
from app.vault.extract import PARSER, Block
from app.vault.query import ALIASES, QuestionPlan, SearchRequest, plan, subjects, words
from pydantic import BaseModel, ConfigDict, Field


class EvidenceHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    revision: str
    document: str
    generation: str
    current: bool = True
    name: str
    source: Block
    start: int
    end: int
    excerpt: str
    required: list[Block]
    facts: list[Fact]
    flags: list[str]


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["retrieved", "partial", "conflict", "insufficient", "needs_clarification"]
    plan: QuestionPlan
    mode: Literal["lexical", "hybrid", "none"]
    context_id: str | None = None
    evidence: list[EvidenceHit]
    gaps: list[str]
    warnings: list[str]
    sections_total: int | None = None
    sections_represented: int | None = None
    omitted_sections: list[str] = Field(default_factory=list)
    retries: int = 0
    candidates: int = 0
    elapsed_ms: int = 0


def fuse(lists: list[list[Chunk]], k: int):
    """One contribution per position per list. Scores are internal ordering only."""
    scores = defaultdict(float)
    chunks = {}
    for ranked in lists:
        unique = {c.id: c for c in ranked}
        for rank, (key, c) in enumerate(unique.items(), 1):
            if key in chunks and chunks[key] != c:
                raise JobError(409, "stale", "Conflicting index generations. Refresh the selection.")
            chunks[key] = c
            scores[key] += 1 / (k + rank) / len(lists)
    return sorted(
        ((scores[key], c) for key, c in chunks.items()),
        key=lambda x: (-x[0], x[1].revision, x[1].ordinal),
    )


def _periods(chunk: Chunk):
    return {f.period for f in chunk.facts} or set(period_labels(chunk.search))


def _topics(chunk: Chunk):
    if chunk.facts:
        return {f.metric for f in chunk.facts}
    return set(subjects(chunk.search))


def _slots(chunk: Chunk, query: QuestionPlan):
    topics = _topics(chunk)
    dates = _periods(chunk)
    slots = {("document", chunk.revision)}
    if query.intent == "summary":
        slots.add(("section", chunk.revision, chunk.heading))
    slots.update(("metric", m) for m in query.topics if m in topics)
    slots.update(("date", y) for y in query.periods if y in dates)
    if chunk.facts:
        for f in chunk.facts:
            if f.metric in query.topics and f.period in query.periods:
                slots.add(("pair", f.metric, f.period))
            if f.issuer in query.entities:
                slots.add(("issuer", f.issuer))
    else:
        # A heading or accounting-policy paragraph that mentions the year isn't an operand.
        for metric in query.topics:
            if metric in topics and metric not in METRICS:
                slots.update(("pair", metric, y) for y in query.periods if y in dates)
    return slots


def _near_duplicate(a: Chunk, b: Chunk) -> bool:
    if a.revision != b.revision:
        return False
    if a.block == b.block:
        overlap = max(0, min(a.end, b.end) - max(a.start, b.start))
        return overlap > 0.65 * min(a.end - a.start, b.end - b.start)
    return a.search == b.search and a.required == b.required and a.facts == b.facts


def _choose(ranked, query: QuestionPlan, limit: int, shortlist: int, semantic_hits: set[str]):
    selected = []
    desired = set(query.topics)
    asked = words(query.question)
    specifics = (
        asked
        - set().union(*(words(y) for y in query.periods))
        - {"fy", "year", "fiscal", "during", "results", "figure", "latest", "available"}
    )
    candidates = []
    for score, chunk in ranked:
        terms = words(chunk.search)
        topics = _topics(chunk)
        matches = desired & topics
        period_hits = set(query.periods) & _periods(chunk)
        issuers = {f.issuer for f in chunk.facts if f.issuer}
        if query.entities and issuers and issuers.isdisjoint(query.entities):
            continue
        if query.intent != "summary":
            support = (
                query.intent == "risk"
                and "mitigation" in topics
                or query.intent == "outlook"
                and "guidance" in topics
                or query.intent == "explain"
                and re.search(
                    r"\b(?:attribut\w*|because|due to|driven by|resulted from|reflecting)\b",
                    chunk.search,
                    re.IGNORECASE,
                )
            )
            if desired and not matches and not support:
                continue
            if query.periods and not period_hits and not (support and not _periods(chunk)):
                continue
            if (
                not desired
                and not support
                and not (specifics & terms)
                and not query.entities
                and (specifics or not query.periods)
            ):
                if chunk.id not in semantic_hits:
                    continue
            if (
                query.scope
                and chunk.facts
                and all(f.scope and f.scope != query.scope for f in chunk.facts)
            ):
                continue
            if query.scope and not chunk.facts:
                scopes = set(re.findall(r"\b(?:standalone|consolidated)\b", chunk.search.casefold()))
                if scopes and query.scope not in scopes:
                    continue
        relevance = score * 60 + 0.5 * len(matches) + 0.32 * len(period_hits) + 0.15 * len(terms & asked)
        if chunk.facts and matches:
            relevance += 0.3
        if issuers.intersection(query.entities):
            relevance += 0.6
        if chunk.required and matches:
            relevance += 0.12
        if chunk.flags:
            relevance -= 0.25
        candidates.append((relevance, chunk, _slots(chunk, query), terms))
    candidates.sort(key=lambda row: (-row[0], row[1].revision, row[1].ordinal))
    # Reserve a representative for each evidenced leg before clipping the shortlist.
    representatives = []
    other = []
    seen = set()
    for item in candidates:
        if item[2] - seen and len(representatives) < shortlist:
            representatives.append(item)
            seen.update(item[2])
        else:
            other.append(item)
    candidates = representatives + other[: shortlist - len(representatives)]
    covered = set()
    while candidates and len(selected) < limit:

        def value(item):
            score, _, slots, terms = item
            novelty = sum(1 if s[0] != "document" else 1.3 for s in slots - covered)
            overlap = max((len(terms & x[3]) / max(1, len(terms | x[3])) for x in selected), default=0)
            return score + novelty - 0.45 * overlap

        best = max(candidates, key=value)
        selected.append(best)
        covered.update(best[2])
        candidates = [x for x in candidates if not _near_duplicate(x[1], best[1])]
    return [x[1] for x in selected]


def _audit(chunks: list[Chunk], query: QuestionPlan, pins: dict):
    gaps = []
    matches = set().union(*(_slots(c, query) for c in chunks))
    for topic in query.topics:
        if ("metric", topic) not in matches:
            gaps.append(topic)
        else:
            gaps.extend(
                topic + " " + period
                for period in query.periods
                if ("pair", topic, period) not in matches
            )
    if not query.topics:
        gaps.extend(period for period in query.periods if ("date", period) not in matches)
    if query.intent == "compare" and len(query.periods) < 2:
        for topic in query.topics:
            if topic in METRICS:
                coverage = {
                    (f.issuer or c.revision, f.period)
                    for c in chunks
                    for f in c.facts
                    if f.metric == topic
                }
            else:
                coverage = {(c.revision, y) for c in chunks if topic in _topics(c) for y in _periods(c)}
            if len(coverage) < 2:
                gaps.append(topic + " comparison")
    gaps.extend(name for name in query.entities if ("issuer", name) not in matches)
    if query.intent == "compare":
        for topic in query.topics:
            facts = [
                f
                for c in chunks
                for f in c.facts
                if f.metric == topic and (not query.periods or f.period in query.periods)
            ]
            dimensions = {(f.unit, f.currency, f.scope, f.forecast, f.basis) for f in facts}
            if len(dimensions) > 1:
                gaps.append(topic + " incompatible units or reporting basis")
            if query.scope and any(f.scope != query.scope for f in facts):
                gaps.append(topic + " unconfirmed reporting scope")
            if topic == "revenue" and len({f.label.casefold() for f in facts}) > 1:
                gaps.append("revenue definition needs verification")
    if query.intent in {"compare", "summary"} and not query.entities:
        if set(pins) - {c.revision for c in chunks}:
            gaps.append("selected document coverage")
    if query.intent == "explain" and not any(
        re.search(
            r"\b(?:attribut\w*|because|due to|driven by|resulted from|reflecting)\b",
            c.search,
            re.IGNORECASE,
        )
        for c in chunks
    ):
        gaps.append("documented explanation")
    if query.intent == "outlook" and not any(
        "guidance" in _topics(c) or any(f.forecast for f in c.facts) for c in chunks
    ):
        gaps.append("guidance or forecast assumptions")
    if query.intent == "risk" and not any("mitigation" in _topics(c) for c in chunks):
        gaps.append("mitigating factors")
    if not chunks and not gaps:
        gaps.append("relevant evidence")
    return list(dict.fromkeys(gaps))


def _conflicts(items: list[EvidenceHit], metadata: dict):
    groups = defaultdict(set)
    for item in items:
        for f in item.facts:
            # Without an explicit entity, compare only within this document.
            key = (
                f.issuer.casefold() if f.issuer else metadata[item.revision]["document"],
                f.metric,
                f.period,
                f.currency,
                f.unit,
                f.scope,
                f.forecast,
            )
            groups[key].add(Decimal(f.amount))
    return sorted({f"conflicting {k[1]} {k[2]}" for k, values in groups.items() if len(values) > 1})


def _hit(chunk: Chunk, row: dict, meta: dict) -> EvidenceHit:
    block = Block.model_validate(row["source"])
    required = [Block.model_validate(b) for b in row["required"]]
    if (
        block.id != chunk.block
        or not 0 <= chunk.start < chunk.end <= len(block.raw)
        or {b.id for b in required} != set(chunk.required)
        or chunk.revision != meta["revision"]
        or row["id"] != chunk.id
    ):
        raise JobError(409, "stale", "A cited source or required note could not be verified.")
    return EvidenceHit(
        id=chunk.id,
        revision=chunk.revision,
        document=meta["document"],
        generation=meta["generation"],
        current=meta["current"],
        name=meta["name"],
        source=block,
        start=chunk.start,
        end=chunk.end,
        excerpt=block.raw[chunk.start : chunk.end],
        required=required,
        facts=list(chunk.facts),
        flags=list(chunk.flags),
    )


def reopen(store: Cloud, actor: str, revision: str, generation: str, ref: str) -> EvidenceHit:
    selection = store.rpc(actor, "index_resolve", revisions=[revision])["items"]
    if not selection or selection[0]["generation"] != generation:
        raise JobError(409, "stale", "The source changed. Repeat the search to update its references.")
    rows = store.rpc(actor, "search_sources", pins={revision: generation}, ids=[ref])["items"]
    if len(rows) != 1 or rows[0]["id"] != ref:
        raise JobError(404, "missing", "This source is unavailable.")
    return _hit(Chunk.model_validate(rows[0]["chunk"]), rows[0], selection[0])


def _hydrate(store, actor, pins, metadata, chunks):
    if not chunks:
        return []
    resolved = store.rpc(actor, "search_sources", pins=pins, ids=[c.id for c in chunks])
    by_id = {x["id"]: x for x in resolved["items"]}
    results = []
    for c in chunks:
        if c.id not in by_id:
            raise JobError(409, "stale", "Evidence changed during retrieval.")
        row = by_id[c.id]
        if c != Chunk.model_validate(row["chunk"]):
            raise JobError(409, "stale", "The source changed during retrieval.")
        results.append(_hit(c, row, metadata[c.revision]))
    return results


def _context_for_followup(query: QuestionPlan, evidence: list[EvidenceHit]):
    """Carry identifiers supported by this turn. Never treat earlier prose as a source."""
    context = query.context()
    facts = [f for hit in evidence for f in hit.facts if f.metric in query.topics and not f.forecast]
    if not facts:
        return context
    for key, values, limit in (
        ("entities", {f.issuer for f in facts}, 1),
        ("periods", {f.period for f in facts}, 2),
    ):
        if not context[key] and None not in values and len(values) <= limit:
            context[key] = sorted(values)
    scopes = {f.scope for f in facts}
    if len(scopes) == 1 and query.scope is None:
        context["scope"] = next(iter(scopes))
    return context


def retrieve(
    store: Cloud,
    actor: str,
    request: SearchRequest,
    encoder: Encoder | None,
    *,
    analytical: bool = False,
) -> SearchResult:
    started = monotonic()

    def deadline():
        remaining = 30 - (monotonic() - started)
        if remaining <= 0:
            raise JobError(504, "deadline", "Document search took too long.")
        return remaining

    cfg = store.config
    if len(request.revision_ids) > cfg.vault_max_selected_docs:
        raise JobError(422, "selection_limit", "Reduce the number of selected revisions.")
    revisions = [str(x) for x in request.revision_ids]
    metadata = {
        r["revision"]: r for r in store.rpc(actor, "index_resolve", revisions=revisions)["items"]
    }
    if set(metadata) != set(revisions):
        raise JobError(404, "missing", "One or more selected sources are unavailable.")
    pins = {k: v["generation"] for k, v in metadata.items()}
    previous = (
        store.rpc(actor, "search_context", pins=pins, context_id=str(request.context_id))
        if request.context_id
        else None
    )
    policies = [row["policy"] for row in metadata.values()]
    if any(
        p.get("parser") != PARSER or p.get("chunker") != CHUNKER or p.get("schema_version") != 1
        for p in policies
    ):
        raise JobError(
            409, "not_ready", "Reindex the selected documents to use the current extraction rules."
        )
    issuers = tuple(sorted({name for p in policies for name in p.get("issuers", [])}))
    deadline()
    query = plan(request, previous, issuers=issuers, analytical=analytical)
    if query.clarification:
        return SearchResult(
            status="needs_clarification", mode="none", plan=query, evidence=[], gaps=[], warnings=[]
        )
    warnings = {warning for row in metadata.values() for warning in row["warnings"]}
    dense = encoder is not None and all(
        p.get("encoder") == encoder.revision
        and p.get("dimension") == encoder.dimension == 384
        and p.get("normalized")
        and p.get("metric") == "cosine"
        for p in policies
    )
    if any(not row["current"] for row in metadata.values()):
        warnings.add("historical_revision")
    summary = {}
    semantic_hits = set()
    if not dense:
        warnings.add("lexical_only")
    lists = []

    def run(kind, **options):
        deadline()
        data = store.rpc(actor, "search_" + kind, pins=pins, **options)
        deadline()
        if kind == "sections":
            summary.update(data)
        result = []
        for entry in data["items"]:
            c = Chunk.model_validate(entry["chunk"])
            if c.revision not in pins or not isfinite(entry["score"]):
                raise JobError(409, "stale", "The selected index is inconsistent.")
            if kind == "dense" and entry["score"] >= 0.38:
                semantic_hits.add(c.id)
            if kind != "dense" or entry["score"] >= 0.24:
                result.append(c)
        return result

    def round_trip(queries, *, focus=None, period=None):
        nonlocal dense

        def lexical():
            result = []
            if query.intent == "summary" and not summary:
                result.append(run("sections", k=cfg.vault_lexical_k))
            for q in queries:
                terms = sorted(words(q))[:48]
                if terms:
                    result.append(
                        run("lexical", words=terms, k=cfg.vault_lexical_k, focus=focus, period=period)
                    )
            return result

        def semantic():
            if not encoder:
                return []
            vectors = encoder.queries(list(queries))
            if len(vectors) != len(queries):
                raise ValueError("Incomplete query embedding")
            return [
                run("dense", vector=unit_vector(v), encoder=encoder.revision, k=cfg.vault_dense_k)
                for v in vectors
            ]

        if not dense or focus:
            lists.extend(lexical())
            return
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vault-retrieve")
        try:
            lexical_task = pool.submit(lexical)
            dense_task = pool.submit(semantic)
            lists.extend(lexical_task.result(timeout=min(24, deadline())))
            try:
                lists.extend(dense_task.result(timeout=deadline()))
            except (TimeoutError, ValueError, RuntimeError):
                warnings.add("lexical_only")
                dense = False
        except TimeoutError:
            raise JobError(504, "deadline", "Document search took too long.") from None
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def selection():
        ranked = fuse(lists, cfg.vault_rrf_k)
        chosen = _choose(ranked, query, cfg.vault_final_k, cfg.vault_rerank_k, semantic_hits)
        return chosen, _audit(chosen, query, pins), len(ranked)

    round_trip(query.queries)
    chosen, gaps, total = selection()
    retries = 0
    if gaps and cfg.vault_max_local_search_retries and monotonic() - started < 25:
        target = gaps[0].split()[0]
        terms = " ".join(ALIASES.get(target, (target,)))
        gap_query = " ".join([terms, *gaps[:2], *query.periods]).replace("_", " ")
        period = next((p for p in query.periods if gaps[0] == target + " " + p), None)
        focus = target if target in query.topics and period else None
        if focus or gap_query not in query.queries:
            round_trip((gap_query,), focus=focus, period=period)
            retries = 1
            chosen, gaps, total = selection()
    deadline()
    evidence = _hydrate(store, actor, pins, metadata, chosen)
    deadline()
    conflicts = _conflicts(evidence, metadata)
    coverage = {}
    if summary:
        covered = {(hit.revision, hit.source.heading) for hit in evidence}
        missing = [
            metadata[x["revision"]]["name"] + " / " + (" / ".join(x["heading"]) or "Unheaded text")
            for x in summary["sections"]
            if (x["revision"], tuple(x["heading"])) not in covered
        ]
        coverage = dict(
            sections_total=summary["section_count"],
            sections_represented=len(covered),
            omitted_sections=missing,
        )
        if len(covered) < summary["section_count"]:
            gaps.append("unrepresented sections")
        if summary["total"] > len(evidence):
            warnings.add("summary_is_sampled")
    if (
        query.intent != "summary"
        and query.topics
        and not any(set(query.topics) & _topics(c) for c in chosen)
    ):
        evidence = []
    if (
        query.intent != "summary"
        and query.periods
        and not any(set(query.periods) & _periods(c) for c in chosen)
    ):
        evidence = []
    if any(c.flags for c in chosen):
        warnings.add("ambiguous_extraction")
    if not evidence:
        if not gaps:
            gaps.append("relevant evidence")
        status = "insufficient"
    elif conflicts:
        status = "conflict"
    elif gaps or warnings - {"lexical_only"}:
        status = "partial"
    else:
        status = "retrieved"
    context = store.rpc(
        actor, "search_remember", pins=pins, context=_context_for_followup(query, evidence)
    )
    deadline()
    return SearchResult(
        status=status,
        plan=query,
        mode="hybrid" if dense else "lexical",
        evidence=evidence,
        context_id=context["context_id"],
        gaps=gaps,
        warnings=sorted(warnings | set(conflicts)),
        retries=retries,
        candidates=total,
        **coverage,
        elapsed_ms=round((monotonic() - started) * 1000),
    )
