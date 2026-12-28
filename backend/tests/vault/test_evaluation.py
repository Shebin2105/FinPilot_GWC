"""Synthetic holdout. Never use account content or a model provider in this replay."""

import json
import os
import sys
from collections import Counter
from decimal import Decimal
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter

import pytest
from app.vault import research
from app.vault.analyst import AnalystUnavailable
from app.vault.chunks import Chunk
from app.vault.encoder import MiniLM
from app.vault.finance import analyze
from app.vault.packet import Question, local_sources, pack
from app.vault.retrieval import _choose, fuse, reopen

from .conftest import OWNER
from .test_analyst import policy
from .test_finance import research as parse_financial_rows
from .test_search import publish as publish

FROZEN = json.loads(Path(__file__).with_name("evaluation.json").read_text(encoding="utf8"))
DOCS = FROZEN["documents"]
CASES = FROZEN["cases"]
LABELS = {"operating_cash_flow": "operating cash flow", "capital_expenditure": "capex"}


def corpus(doc, *, separate_sections=True):
    rows = []
    for period, values in doc["rows"].items():
        cells = [doc["issuer"], period, doc["basis"], doc["currency"] + " " + doc["unit"]]
        cells += [LABELS.get(k, k.replace("_", " ")) + " " + str(v) for k, v in values.items()]
        rows.append(" | ".join(cells))
    if doc.get("distractors"):
        notes = [
            f"Note {i + 1}. The revenue recognition policy describes invoice timing. "
            "Quarterly sales and earnings estimates depend on customer acceptance. "
            "The appendix contains no updated revenue or net income figures."
            for i in range(doc["distractors"])
        ]
        rows[1:1] = (
            ["# Accounting appendix", *notes, "# Continuing results"] if separate_sections else notes
        )
    return "\n".join(rows)


def test_frozen_labels_contain_only_supported_operands():
    assert len({x["id"] for x in CASES}) == len(CASES) >= 30
    assert all(q["revisions"] and set(q["revisions"]) <= DOCS.keys() for q in CASES)
    for q in CASES:
        amounts = []
        for name, period, metric, value in q["required"]:
            source = DOCS[name]
            assert name in q["revisions"]
            assert source["rows"][period][metric] * source["scale"] == Decimal(value)
            amounts.append(Decimal(value))
        if q["expect"]:
            op, metric, value = q["expect"]
            assert all(r[2] == metric for r in q["required"])
            delta = amounts[-1] - amounts[0]
            expected = {"observed": amounts[0], "change": delta}
            if amounts[0] > 0:
                expected["growth"] = 100 * delta / amounts[0]
            assert Decimal(value) == expected[op]


def test_excessive_attached_footnotes_block_unsafe_calculations():
    case = parse_financial_rows(
        corpus(DOCS["lark-long"], separate_sections=False), "Compare revenue for FY2021 vs FY2022"
    )
    assert any("qualification_limit" in h.flags for h in case.evidence)
    book = analyze(case)
    assert "uncertain_cells" in book.issues and not book.select("growth")


def matching_cells(key, facts):
    d = DOCS[key]
    return {
        (key, f.period, f.metric, Decimal(f.amount))
        for f in facts
        if f.issuer == d["issuer"]
        and f.scope == d["basis"]
        and f.scale == d["scale"]
        and f.currency == d["currency"]
        and f.unit == "money"
        and not f.forecast
        and f.basis == "reported"
    }


def score(rows, gold, names, cfg):
    found = set()
    reciprocal = 0
    remaining = cfg.vault_evidence_token_cap
    rank = 0
    for row in rows:
        if rank >= cfg.vault_final_k:
            break
        # Identical conservative byte budget for all first-pass candidate lists.
        size = len(row.search.encode())
        if size > remaining:
            continue
        remaining -= size
        rank += 1
        found.update(matching_cells(names[row.revision], row.facts) & gold)
        if found and not reciprocal:
            reciprocal = 1 / rank
    return len(found) / len(gold), int(found == gold), reciprocal


def first_pass(captured, cfg, plan):
    lists = {"lexical": [], "dense": []}
    semantic = set()
    for kind, hits in captured:
        rows = []
        for hit in hits:
            chunk = Chunk.model_validate(hit["chunk"])
            if kind == "dense" and hit["score"] >= 0.38:
                semantic.add(chunk.id)
            if kind != "dense" or hit["score"] >= 0.24:
                rows.append(chunk)
        lists[kind].append(rows)
    for mode, ranked in lists.items():
        yield mode, [row for _, row in fuse(ranked, cfg.vault_rrf_k)]
    fused = fuse(lists["lexical"] + lists["dense"], cfg.vault_rrf_k)
    yield "fusion", [row for _, row in fused]
    yield "reranked", _choose(fused, plan, cfg.vault_final_k, cfg.vault_rerank_k, semantic)


def percentile(seq, fraction):
    return sorted(seq)[ceil(len(seq) * fraction) - 1]


def test_real_encoder_holdout(cloud, publish, monkeypatch):
    if not os.getenv("FP_ENCODER_TEST_PATH"):
        pytest.skip("Requires pinned local MiniLM")
    if runtime := os.getenv("FP_ENCODER_RUNTIME"):
        sys.path.append(runtime)
    encoder = MiniLM(Path(os.environ["FP_ENCODER_TEST_PATH"]))
    started = perf_counter()
    ids = {name: publish(corpus(doc), encoder=encoder) for name, doc in DOCS.items()}
    names = {v: k for k, v in ids.items()}
    indexing_ms = round((perf_counter() - started) * 1000)
    original = cloud.rpc
    search = research.retrieve
    captured, selected = [], []

    def record(actor, action, **payload):
        result = original(actor, action, **payload)
        if action in {"search_lexical", "search_dense"}:
            captured.append((action[7:], result["items"]))
        return result

    def read(*args, **kwargs):
        result = search(*args, **kwargs)
        selected.append(result)
        return result

    monkeypatch.setattr(cloud, "rpc", record)
    monkeypatch.setattr(research, "retrieve", read)
    scores = {key: [] for key in ("lexical", "dense", "fusion", "reranked", "guarded")}
    totals = Counter()
    latency, issues = [], {}
    for q in CASES:
        captured.clear()
        selected.clear()
        request = Question(
            question=q["question"], revision_ids=[ids[k] for k in q["revisions"]], depth="deep"
        )
        answer = research.answer_document(cloud, OWNER, request, encoder=encoder)
        (result,) = selected
        assert not answer.audit.calls and result.mode == "hybrid"
        assert all(names[h.revision] in q["revisions"] for h in result.evidence)
        text = " ".join(p.text for p in answer.points).lower()
        assert not any(bad in text for bad in FROZEN["forbidden"])
        latency.append(answer.audit.timings_ms["total"])
        totals["candidates"] += result.candidates
        totals["returned"] += len(result.evidence)
        totals["unique"] += len({(h.revision, h.id) for h in result.evidence})
        sources = local_sources(result)
        for citation in answer.citations:
            h = reopen(cloud, OWNER, citation.revision, citation.generation, citation.evidence_id)
            assert h == sources[citation.ref]
            totals["reopened"] += 1
        assert all(c.replay(sources) for c in answer.calculations)
        notes = []
        if result.plan.intent != q["intent"]:
            notes.append("intent:" + result.plan.intent)
        if answer.status != q["status"]:
            notes.append("status:" + answer.status)
        totals["statuses"] += int(answer.status == q["status"])
        totals["intents"] += int(result.plan.intent == q["intent"])
        gold = {(k, p.replace(" ", ""), m, Decimal(v)) for k, p, m, v in q["required"]}
        if not gold:
            totals["abstentions"] += int(answer.status == "insufficient")
            assert not answer.calculations, q["id"]
        else:
            expected_count = len(result.plan.queries)
            initial = captured[: 2 * expected_count]
            for mode, items in first_pass(initial, cloud.config, result.plan):
                scores[mode].append(score(items, gold, names, cloud.config))
            # Guarded is the actual local evidence set after coverage checks and optional repair.
            actual = {h.id for h in result.evidence}
            index = {h["chunk"]["id"]: h["chunk"] for _, rows in captured for h in rows}
            assert actual <= index.keys()
            ordered = [Chunk.model_validate(index[h.id]) for h in result.evidence]
            scores["guarded"].append(score(ordered, gold, names, cloud.config))
            if scores["guarded"][-1][1] == 0:
                notes.append("incomplete_support")
            if q["status"] == "conflict":
                totals["conflicts"] += int(answer.status == "conflict" and scores["guarded"][-1][1])
                assert not any(c.operation == "growth" for c in answer.calculations)
            else:
                totals["false_abstentions"] += int(answer.status == "insufficient")
                op, metric, value = q["expect"]
                candidates = [c for c in answer.calculations if c.metric == metric and c.operation == op]
                correct = set()
                for c in candidates:
                    bound = set()
                    for operand in c.inputs:
                        bound.update(
                            matching_cells(names[sources[operand.ref].revision], [operand.cell])
                        )
                    if bound == gold and c.value == Decimal(value):
                        correct.add(c.id)
                totals["numeric"] += int(bool(correct))
                cited = set()
                for p in answer.points:
                    if not correct.intersection(p.calculations):
                        continue
                    for ref in p.refs:
                        src = sources[ref]
                        support = matching_cells(names[src.revision], src.facts) & gold
                        totals["links"] += 1
                        totals["supported"] += bool(support)
                        cited.update(support)
                totals["covered"] += int(cited == gold)
                if not correct:
                    notes.append("expected_calculation_missing")
                elif cited != gold:
                    notes.append("expected_result_not_in_narrative")
                try:
                    packet = pack(policy(), result, analyze(result), "deep", gaps=answer.gaps)
                    totals["packets"] += 1
                    totals["packed_targets"] += bool(correct & set(packet.handles))
                    if correct and not correct.intersection(packet.handles):
                        notes.append("expected_calculation_missing_from_packet")
                except AnalystUnavailable as exc:
                    totals["blocked_" + exc.code] += 1
                    notes.append("packet_blocked_" + exc.code)
        if notes:
            issues[q["id"]] = notes

    print(
        json.dumps(
            {
                "questions": len(CASES),
                "indexing_ms": indexing_ms,
                "counts": dict(totals),
                "latency_ms": [percentile(latency, p) for p in (0.5, 0.95)],
                "recall_complete_mrr": {
                    mode: [round(mean(col), 4) for col in zip(*rows, strict=True)]
                    for mode, rows in scores.items()
                },
                "exceptions": issues,
            },
            sort_keys=True,
        )
    )
    assert not issues, issues
    assert totals["unique"] == totals["returned"]
    assert totals["abstentions"] == sum(x["status"] == "insufficient" for x in CASES)
    assert totals["conflicts"] == sum(x["status"] == "conflict" for x in CASES)
    assert totals["numeric"] == sum(bool(x["expect"]) for x in CASES)
    assert totals["packed_targets"] == totals["packets"] == totals["numeric"]
    assert totals["covered"] == totals["numeric"]
    assert totals["false_abstentions"] == 0
    assert totals["links"] > 0 and totals["supported"] == totals["links"]
