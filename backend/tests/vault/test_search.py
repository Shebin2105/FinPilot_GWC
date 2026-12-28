"""End-to-end retrieval over synthetic, explicitly permissioned documents."""

import os
import sys
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import pytest
from app.persistence.jobs import JobError
from app.vault.encoder import MiniLM
from app.vault.indexing import Indexer
from app.vault.ingestion import ingest, purge
from app.vault.query import SearchRequest, plan
from app.vault.retrieval import fuse, retrieve
from pydantic import ValidationError

from .conftest import OTHER, OWNER
from .test_index import TestEncoder as SyntheticEncoder
from .test_parsing import chunks

TABLE = """# Lumen Demo
Consolidated INR crore
| Measure | FY2025 | FY2026 |
|---|---|---|
| Revenue | 100 | 120 |
| Net income | 30 | 28 |
| Operating cash flow | 42 | 39 |
| Capex | 4 | 7 |
| Free cash flow | 38 | 32 |
Note 1: FY2025 includes a discontinued activity.
"""
QUESTION = "Compare consolidated turnover for FY2025 and FY2026."


@pytest.fixture
def publish(cloud):
    pending = []

    def create(text=TABLE, actor=OWNER, encoder=None):
        ticket = ingest(cloud, actor, str(uuid4()), None, "example.md", text.encode())
        pending.append((actor, ticket["document_id"]))
        assert Indexer(cloud, encoder).process_one()
        assert cloud.rpc(actor, "job", job=ticket["id"])["stage"] == ("ready" if encoder else "partial")
        return ticket["revision_id"]

    yield create
    for actor, document in pending:
        purge(cloud, actor, document)


def ask(cloud, ids, question=QUESTION, *, previous=None, encoder=None, actor=OWNER):
    req = SearchRequest(revision_ids=ids, question=question, context_id=previous)
    return retrieve(cloud, actor, req, encoder)


def test_alias_comparison_and_source_navigation(accounts, publish):
    client, login = accounts
    uid = publish()
    other = publish(TABLE.replace("120", "999"), OTHER)
    hidden = publish(TABLE.replace("120", "777"))
    body = dict(question=QUESTION, revision_ids=[uid])
    path = "/api/v1/vault/search"
    assert client.post(path, json=body).status_code == 401
    login("owner")
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "lexical" and result["status"] == "retrieved"
    assert result["plan"]["question"] == QUESTION
    assert result["plan"]["topics"] == ["revenue"]
    item = result["evidence"][0]
    assert item["revision"] == uid and item["source"]["line"] == 5
    assert item["excerpt"] == TABLE.splitlines()[4]
    assert {b["line"] for b in item["required"]} == {1, 2, 3, 10}
    assert [(f["column"], f["period"], f["amount"]) for f in item["facts"]] == [
        (2, "FY2025", "1000000000"),
        (3, "FY2026", "1200000000"),
    ]
    assert hidden not in response.text and "777" not in [f["raw"] for f in item["facts"]]
    locator = f"/api/v1/vault/revisions/{uid}/evidence/{item['id']}"
    assert client.get(locator, params={"generation": item["generation"]}).json() == item
    assert client.get(locator, params={"generation": str(uuid4())}).status_code == 409
    denied = client.post(path, json=body | {"revision_ids": [uid, other]})
    assert denied.status_code == 404 and denied.json()["error"]["code"] == "missing"
    assert denied.json()["error"]["correlation_id"] == denied.headers["X-Request-ID"]
    assert not denied.json()["error"]["retryable"]
    assert client.post(path, json=body | {"actor": OTHER}).status_code == 422
    login("reader")
    assert client.get(locator, params={"generation": item["generation"]}).status_code == 404
    assert client.post(path, json=body).status_code == 404
    assert (
        client.post(
            path, json=body | {"revision_ids": [other], "context_id": result["context_id"]}
        ).status_code
        == 404
    )


def test_followup_scope_and_invalidation(cloud, publish):
    uid = publish()
    other = publish("Other filing, no comparable figures.")
    ambiguous = ask(cloud, [uid], "What about cash?")
    assert ambiguous.status == "needs_clarification" and ambiguous.candidates == 0
    first = ask(cloud, [uid])
    follow = ask(cloud, [uid], "What about cash?", previous=first.context_id)
    assert follow.plan.periods == ("FY2025", "FY2026")
    assert follow.plan.scope == "consolidated"
    assert {"operating_cash_flow", "free_cash_flow", "capital_expenditure"} <= {
        f.metric for hit in follow.evidence for f in hit.facts
    }
    with pytest.raises(JobError) as changed:
        ask(cloud, [other], "Why?", previous=first.context_id)
    assert changed.value.code == "stale"


def test_missing_period_and_unrelated_request(cloud, publish):
    uid = publish()
    result = ask(cloud, [uid], "Compare revenue FY2024 and FY2026")
    assert result.retries == 1 and result.status == "partial"
    assert "revenue FY2024" in result.gaps
    for q in (
        "Dividend yield FY2025?",
        "What was revenue in FY2022?",
        "Standalone revenue FY2025?",
        "Unicorns in FY2025?",
    ):
        missing = ask(cloud, [uid], q)
        assert missing.status == "insufficient" and missing.evidence == [], q


def test_split_comparison_and_contradiction(cloud, publish):
    a = publish("Lumen Demo | FY2025 | consolidated | INR crore | revenue 100 | net income 30")
    b = publish("Lumen Demo | FY2026 | consolidated | INR crore | revenue 120 | net income 28")
    c = publish("Lumen Demo | FY2026 | consolidated | INR crore | revenue 140 | net income 28")
    result = ask(cloud, [a, b])
    assert result.status == "retrieved" and {x.revision for x in result.evidence} == {a, b}
    disputed = ask(cloud, [a, b, c])
    assert disputed.status == "conflict" and "conflicting revenue FY2026" in disputed.warnings
    assert len(disputed.evidence) == 3


def test_ranking_and_bounded_degradation(cloud, publish):
    encoder = SyntheticEncoder()
    uid = publish(
        "Warehouse contract.\nA contract involving capacity for a new warehouse."
        "\nRent payments are made monthly.",
        encoder=encoder,
    )
    result = ask(cloud, [uid], "Warehouse?", encoder=encoder)
    assert result.mode == "hybrid"
    assert result.evidence[0].excerpt == "Warehouse contract."
    encoder.queries = lambda texts: [[0.0] * 384 for _ in texts]
    fallback = ask(cloud, [uid], "Warehouse?", encoder=encoder)
    assert fallback.mode == "lexical" and "lexical_only" in fallback.warnings
    assert len(fallback.evidence) == 2 and fallback.evidence[0].excerpt == "Warehouse contract."


def test_no_selection_no_broadening_and_rank_deduplication():
    uid = uuid4()
    for ids in [[], [uid, uid], [uuid4() for _ in range(6)]]:
        with pytest.raises(ValidationError):
            SearchRequest(revision_ids=ids, question="Why?")
    _, (a, b) = chunks("A sentence\nAnother sentence")
    ranking = fuse([[a, a, b], [b]], 60)
    assert ranking[0][1] == b and ranking[0][0] == pytest.approx((1 / 62 + 1 / 61) / 2)
    assert ranking[1][0] == pytest.approx(1 / 122)
    request = SearchRequest(
        revision_ids=[uid], question="Why did CFO decline in Q1 FY2026 vs Q1 FY2025?"
    )
    parsed = plan(request)
    assert parsed.periods == ("Q1FY2026", "Q1FY2025") and len(parsed.queries) <= 3
    assert parsed.topics == ("operating_cash_flow",) and parsed.intent == "explain"


def test_summary_does_not_claim_every_section(cloud, publish):
    headings = [
        "Performance",
        "Balance sheet",
        "Operating cash flows",
        "Audit",
        "Management discussion",
        "Risks",
        "Commitments",
        "Policy",
    ]
    text = "\n".join(
        "# " + h + "\n" + "\n".join(f"{h} item {i}." for i in range(15 if h == "Performance" else 2))
        for h in headings
    )
    uid = publish(text)
    result = ask(cloud, [uid], "Summarize the entire annual report.")
    assert result.status == "partial" and "summary_is_sampled" in result.warnings
    assert result.sections_total == 8 and result.sections_represented == 6
    assert len(result.omitted_sections) == 2 and "unrepresented sections" in result.gaps
    assert all(hit.source.heading for hit in result.evidence)


def test_followup_carries_named_entity_and_keeps_scopes_distinct(cloud, publish):
    uid = publish(
        "\n".join(
            f"{issuer} | {year} | {basis} | {units} | revenue {value} | free cash flow 2"
            for issuer, year, basis, units, value in [
                ("Lumen Demo", "FY2025", "consolidated", "INR crore", 120),
                ("Lumen Demo", "FY2026", "consolidated", "USD million", 140),
                ("Other Demo", "FY2026", "standalone", "INR crore", 190),
            ]
        )
    )
    answer = ask(cloud, [uid], "Compare Lumen Demo revenue FY2025 and FY2026.")
    assert answer.status == "partial"
    assert "revenue incompatible units or reporting basis" in answer.gaps
    follow = ask(cloud, [uid], "What about cash?", previous=answer.context_id)
    assert follow.plan.entities == ("Lumen Demo",)
    assert all(f.issuer == "Lumen Demo" for hit in follow.evidence for f in hit.facts)


def test_pin_rechecked_after_ranking_before_return(cloud, publish, monkeypatch):
    uid = publish()
    old = cloud.rpc

    def swap(actor, op, **payload):
        if op == "search_remember":
            old(
                actor,
                "delete",
                document=old(actor, "index_resolve", revisions=[uid])["items"][0]["document"],
            )
        return old(actor, op, **payload)

    monkeypatch.setattr(cloud, "rpc", swap)
    with pytest.raises(JobError) as deleted:
        ask(cloud, [uid])
    assert deleted.value.code == "stale"


def test_local_repair_finds_a_period_buried_beyond_the_shortlist(cloud, publish):
    years = ["Lumen Demo | FY2025 | consolidated | INR crore | revenue 100 | net income 30"] * 24
    unrelated = ["FY2026 consolidated revenue recognition policy and revenue forecasts."] * 32
    last = "Lumen Demo | FY2026 | consolidated | INR crore | revenue 120 | " + "detail " * 100
    uid = publish("\n".join(years + unrelated + [last]))
    result = ask(cloud, [uid])
    assert result.retries == 1
    assert result.status == "retrieved"
    assert {f.period for x in result.evidence for f in x.facts} == {"FY2025", "FY2026"}
    assert len(result.evidence) == 2


def test_stale_generation_cannot_be_used_as_a_followup(cloud, publish):
    uid = publish()
    response = ask(cloud, [uid])
    job = cloud.rpc(OWNER, "list")["documents"][0]["job_id"]
    cloud.rpc(OWNER, "index_rebuild", job=job)
    Indexer(cloud, None).process_one()
    with pytest.raises(JobError) as stale:
        ask(cloud, [uid], "What about cash?", previous=response.context_id)
    assert stale.value.code == "missing"
    assert ask(cloud, [uid]).status == "retrieved"


def test_reference_pdf_dispute_unsupported_and_access_control(accounts, cloud):
    path = Path(__file__).resolve().parents[3] / "FinPilot-Research-Vault-Prototype-Tests.zip"
    if not path.exists():
        pytest.skip("Reference archive missing")
    client, login = accounts
    login("owner")
    base = "/api/v1/vault/"
    docs = []
    try:
        with ZipFile(path) as archive:
            for filename in ("annual.pdf", "disputed.md", "other.txt"):
                data = archive.read("FinPilot-Research-Vault/samples/" + filename)
                result = client.post(
                    base + "documents",
                    headers={"Idempotency-Key": str(uuid4())},
                    files={"file": (filename, data)},
                )
                assert result.status_code == 202
                docs.append(result.json())
                assert Indexer(cloud, None).process_one()
        ids = [doc["revision_id"] for doc in docs]
        question = "Did revenue growth improve earnings and free cash flow?"
        body = {"question": question, "revision_ids": ids[:1]}
        answer = client.post(base + "search", json=body).json()
        assert answer["status"] == "retrieved", answer["gaps"]
        amounts = {
            (f["period"], f["metric"]): f["amount"] for row in answer["evidence"] for f in row["facts"]
        }
        assert amounts == {
            ("FY2025", "revenue"): "1000000000",
            ("FY2026", "revenue"): "1250000000",
            ("FY2025", "net_income"): "300000000",
            ("FY2026", "net_income"): "275000000.0",
            ("FY2025", "free_cash_flow"): "200000000",
            ("FY2026", "free_cash_flow"): "170000000",
        }
        pages = {row["source"]["page"] for row in answer["evidence"] if row["facts"]}
        assert pages == {1, 2}
        follow = client.post(
            base + "search",
            json={**body, "question": "What about cash?", "context_id": answer["context_id"]},
        ).json()
        assert follow["plan"]["entities"] == ["Lumen Demo"]
        assert follow["plan"]["periods"] == ["FY2025", "FY2026"]
        assert "operating_cash_flow" in follow["gaps"]
        dispute = client.post(base + "search", json=body | {"revision_ids": ids[:2]}).json()
        assert dispute["status"] == "conflict" and "conflicting revenue FY2026" in dispute["warnings"]
        assert any(
            "Unverified draft" in b["raw"] for row in dispute["evidence"] for b in row["required"]
        )
        unsupported = client.post(
            base + "search", json=body | {"question": "What is the dividend yield?"}
        ).json()
        assert unsupported["status"] == "insufficient" and not unsupported["evidence"]
        login("reader")
        assert client.post(base + "search", json=body).status_code == 404
        print(
            "Synthetic V4 replay",
            answer["plan"],
            "pages",
            sorted(pages),
            "candidates",
            answer["candidates"],
            "hits",
            len(answer["evidence"]),
            "search ms",
            answer["elapsed_ms"],
            dispute["warnings"],
            unsupported["gaps"],
        )
    finally:
        for doc in docs:
            purge(cloud, OWNER, doc["document_id"])


def test_real_dense_search_through_pgvector(cloud, publish):
    if not os.getenv("FP_ENCODER_TEST_PATH"):
        pytest.skip("Requires the local offline MiniLM snapshot")
    if runtime := os.getenv("FP_ENCODER_RUNTIME"):
        sys.path.append(runtime)
    encoder = MiniLM(Path(os.environ["FP_ENCODER_TEST_PATH"]))
    uid = publish(
        "The company relies heavily on a single buyer.\nWarehouse lease payments.", encoder=encoder
    )
    result = ask(cloud, [uid], "Risk of customer concentration", encoder=encoder)
    assert result.mode == "hybrid" and "single buyer" in result.evidence[0].excerpt
    assert "mitigating factors" in result.gaps
    pin = cloud.rpc(OWNER, "index_resolve", revisions=[uid])["items"][0]["generation"]
    raw = cloud.rpc(
        OWNER,
        "search_dense",
        pins={uid: pin},
        encoder=encoder.revision,
        vector=encoder.queries(["Risk of customer concentration"])[0],
        k=2,
    )["items"]
    assert "buyer" in raw[0]["chunk"]["search"]
    assert raw[0]["score"] > 0.24 > raw[1]["score"]
