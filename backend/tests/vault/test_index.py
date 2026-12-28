import os
import sys
from math import inf, nan
from pathlib import Path
from uuid import uuid4

import pytest
from app.persistence.jobs import JobError
from app.vault.chunks import offsets
from app.vault.encoder import MiniLM, unit_vector
from app.vault.indexing import WORKER, Indexer
from app.vault.ingestion import ingest, purge

from .conftest import OTHER, OWNER


class TestEncoder:
    revision = "synthetic-1"
    dimension = 384
    window = 256
    offsets = staticmethod(offsets)

    def documents(self, texts):
        return [[1, 0] + [0] * 382 for _ in texts]

    queries = documents


def add(cloud, raw=b"Working capital rose."):
    return ingest(cloud, OWNER, str(uuid4()), None, "annual.txt", raw)


def resolve(cloud, ticket):
    return cloud.rpc(OWNER, "index_resolve", revisions=[ticket["revision_id"]])["items"][0]


def test_lexical_and_dense_swap_failed_rebuild_keeps_previous_generation(cloud):
    ticket = add(cloud)
    try:
        with pytest.raises(JobError) as missing:
            resolve(cloud, ticket)
        assert missing.value.code == "not_ready"
        assert Indexer(cloud, None).process_one()
        first = resolve(cloud, ticket)
        assert first["warnings"] == ["lexical_only"] and first["current"]
        cloud.rpc(OWNER, "index_rebuild", job=ticket["id"])
        broken = TestEncoder()
        broken.documents = lambda texts: [[nan] * 384]
        assert Indexer(cloud, broken).process_one()
        assert cloud.rpc(OWNER, "job", job=ticket["id"])["stage"] == "failed"
        assert resolve(cloud, ticket)["generation"] == first["generation"]
        cloud.rpc(OWNER, "retry", job=ticket["id"])
        assert Indexer(cloud, TestEncoder()).process_one()
        second = resolve(cloud, ticket)
        assert second["generation"] != first["generation"] and second["warnings"] == []
        assert second["policy"]["dimension"] == 384
        with pytest.raises(JobError) as denied:
            cloud.rpc(OTHER, "index_resolve", revisions=[ticket["revision_id"]])
        assert denied.value.code == "missing"
    finally:
        purge(cloud, OWNER, ticket["document_id"])


def test_cancellation_fences_a_stale_worker_and_rejects_incomplete_publication(cloud):
    ticket = add(cloud)
    try:
        lease = cloud.rpc(WORKER, "index_claim")
        assert lease["job"] == ticket["id"]
        assert not cloud.rpc(WORKER, "index_claim")
        cloud.rpc(OWNER, "cancel", job=ticket["id"])
        with pytest.raises(JobError) as stale:
            cloud.rpc(
                OWNER, "index_progress", job=lease["job"], lease=lease["lease"], stage="extracting"
            )
        assert stale.value.status == 409
        cloud.rpc(OWNER, "retry", job=ticket["id"])
        new = cloud.rpc(WORKER, "index_claim")
        assert new["lease"] != lease["lease"]
        params = dict(job=ticket["id"], lease=new["lease"])
        for stage in ("extracting", "chunking"):
            cloud.rpc(OWNER, "index_progress", stage=stage, **params)
        generation = cloud.rpc(OWNER, "index_stage", policy={}, count=1, blocks=1, **params)[
            "generation"
        ]
        cloud.rpc(OWNER, "index_progress", stage="verifying", **params)
        with pytest.raises(JobError):
            cloud.rpc(
                OWNER, "index_publish", generation=generation, probe="sales", warnings=[], **params
            )
        with pytest.raises(JobError):
            resolve(cloud, ticket)
    finally:
        purge(cloud, OWNER, ticket["document_id"])


def test_storage_integrity_failure_never_publishes(cloud):
    ticket = add(cloud)
    try:
        cloud.blobs[OWNER + "/" + ticket["revision_id"]] = b"Changed bytes."
        Indexer(cloud, None).process_one()
        result = cloud.rpc(OWNER, "job", job=ticket["id"])
        assert result["stage"] == "rejected" and result["error_code"] == "blob_changed"
        with pytest.raises(JobError):
            resolve(cloud, ticket)
    finally:
        purge(cloud, OWNER, ticket["document_id"])


@pytest.mark.parametrize("v", [[0.0] * 384, [1.0, 0.0], [inf] * 384, [nan] * 384])
def test_unusable_vector(v):
    with pytest.raises(ValueError):
        unit_vector(v)


@pytest.mark.parametrize("state", ["after_reservation", "after_object", "during_delete"])
def test_storage_interruption_reconciles_owned_revision(cloud, pg, monkeypatch, state):
    with monkeypatch.context() as patch:
        original = cloud.rpc

        def interrupt(actor, op, **payload):
            if op == "uploaded":
                raise JobError(503, "offline", "Cloud interrupted")
            return original(actor, op, **payload)

        patch.setattr(cloud, "rpc", interrupt)
        with pytest.raises(JobError):
            add(cloud)
    item = cloud.rpc(OWNER, "list")["documents"][0]
    if state == "after_reservation":
        cloud.blobs.clear()
    if state == "during_delete":
        cloud.rpc(OWNER, "delete", document=item["id"])
    worker = Indexer(cloud, None)
    assert worker.reconcile() is False
    pg({"actor": OWNER, "op": "advance_fixture_clock", "payload": {"job": item["job_id"]}})
    assert worker.reconcile()
    if state == "after_object":
        assert cloud.rpc(OWNER, "job", job=item["job_id"])["stage"] == "queued"
        assert worker.process_one()
        assert resolve(cloud, item)["current"]
        purge(cloud, OWNER, item["id"])
    assert cloud.rpc(OWNER, "list")["documents"] == []
    assert not cloud.blobs


def test_real_local_minilm():
    if not os.getenv("FP_ENCODER_TEST_PATH"):
        pytest.skip("Set FP_ENCODER_TEST_PATH to the provisioned MiniLM snapshot")
    if path := os.getenv("FP_ENCODER_RUNTIME"):
        sys.path.append(path)
    encoder = MiniLM(Path(os.environ["FP_ENCODER_TEST_PATH"]))
    question = encoder.queries(["Risk of customer concentration"])[0]
    positive, negative = encoder.documents(
        ["The company relies heavily on a single buyer", "Warehouse lease payments"]
    )

    def similarity(x):
        return sum(a * b for a, b in zip(x, question, strict=True))

    assert len(question) == 384 and similarity(question) == pytest.approx(1)
    assert similarity(positive) > similarity(negative)
    with pytest.raises(ValueError):
        encoder.documents(["sales " * 257])
