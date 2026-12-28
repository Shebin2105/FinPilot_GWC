"""V7 lifecycle failures use real PostgreSQL operations and a synthetic object store."""

from decimal import Decimal
from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import pytest
from app.api.v1.vault_questions import DispatchBalance
from app.main import create_app
from app.persistence.jobs import JobError
from app.vault.extract import ExtractionError
from app.vault.indexing import WORKER, Indexer
from app.vault.ingestion import purge, validate_file
from app.vault.parser_process import isolated_extract
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from .conftest import OTHER, OWNER
from .test_analyst import policy, provider
from .test_finance import ANNUAL
from .test_index import add, resolve
from .test_questions import BASE, Q, T, ask
from .test_research import wire as wire
from .test_search import publish as publish


def test_restricted_and_damaged_containers_are_refused():
    encrypted = BytesIO()
    pdf = PdfWriter()
    pdf.add_blank_page(width=120, height=160)
    pdf.encrypt("synthetic")
    pdf.write(encrypted)
    with pytest.raises(JobError) as denied:
        validate_file("research.pdf", encrypted.getvalue())
    assert denied.value.code == "restricted_pdf"
    damaged = BytesIO()
    with ZipFile(damaged, "w") as doc:
        doc.writestr("word/document.xml", "<synthetic/>")
        doc.writestr("[Content_Types].xml", "<types/>")
        doc.writestr("_rels/.rels", "<rels/>")
    with pytest.raises(JobError):
        validate_file("broken.docx", damaged.getvalue().replace(b"synthetic", b"incorrect"))
    with pytest.raises(ExtractionError, match="parser_timeout"):
        isolated_extract("txt", b"Small sample", 1, timeout=0.001)


@pytest.mark.parametrize("late", ["search_lexical", "search_sources", "index_resolve"])
def test_late_private_search_cannot_be_cached_or_returned(accounts, cloud, publish, monkeypatch, late):
    client, login = accounts
    login("owner")
    uid = publish(ANNUAL)
    now = [0.0]
    seen = []
    original = cloud.rpc

    def slow(actor, action, **kw):
        result = original(actor, action, **kw)
        seen.append(action)
        if action == late:
            now[0] += 31
        return result

    monkeypatch.setattr("app.vault.retrieval.monotonic", lambda: now[0])
    monkeypatch.setattr(cloud, "rpc", slow)
    result = client.post(
        BASE + "search", json={"question": "What was FY2025 revenue?", "revision_ids": [uid]}
    )
    assert result.status_code == 504 and "search_remember" not in seen
    assert result.json()["error"]["code"] == "deadline" and "Lumen" not in result.text


def test_session_and_selection_limits_for_concurrent_work(cloud, publish, accounts, monkeypatch):
    client, login = accounts
    login("owner")
    uid = publish(ANNUAL)
    monkeypatch.setattr("fastapi.BackgroundTasks.add_task", lambda *args, **kwargs: None)
    jobs = [ask(client, [uid]).json()["id"] for _ in range(3)]
    assert ask(client, [uid]).status_code == 429
    assert client.post(Q + "/" + jobs[1] + "/cancel").is_success
    assert ask(client, [uid]).status_code == 202
    assert ask(client, [uid] + [str(uuid4()) for _ in range(5)]).status_code == 422


def state(pg, uid, **opts):
    return pg({"actor": OWNER, "op": "fixture_state", "payload": {"revision": uid, **opts}})


def expire(pg, job):
    pg({"actor": OWNER, "op": "advance_fixture_clock", "payload": {"job": job}})


def stage(cloud, ticket):
    lease = cloud.rpc(WORKER, "index_claim")
    assert lease["job"] == ticket["id"]
    args = dict(job=lease["job"], lease=lease["lease"])
    for step in ("extracting", "chunking"):
        cloud.rpc(OWNER, "index_progress", stage=step, **args)
    cloud.rpc(OWNER, "index_stage", count=1, blocks=1, policy={}, **args)
    return args


def test_expired_lease_restart_fences_old_worker_and_three_crashes_free_artifacts(cloud, pg):
    ticket = add(cloud)
    try:
        for _ in range(3):
            stale = stage(cloud, ticket)
            assert state(pg, ticket["revision_id"])["staged"] == 1
            expire(pg, ticket["id"])
            with pytest.raises(JobError, match="changed"):
                cloud.rpc(OWNER, "index_progress", stage="verifying", **stale)
        assert not Indexer(cloud, None).process_one()
        job = cloud.rpc(OWNER, "job", job=ticket["id"])
        assert (job["stage"], job["attempt"], job["error_code"]) == ("failed", 3, "lease_expired")
        assert not state(pg, ticket["revision_id"])["staged"]
        with pytest.raises(JobError):
            cloud.rpc(OWNER, "retry", job=ticket["id"])
    finally:
        purge(cloud, OWNER, ticket["document_id"])


def test_cancelled_rebuild_preserves_context_then_success_scrubs_old_answer(accounts, cloud, pg):
    client, login = accounts
    login("owner")
    ticket = add(cloud, ANNUAL.encode())
    uid = ticket["revision_id"]
    try:
        assert Indexer(cloud, None).process_one()
        first = resolve(cloud, ticket)
        thread = ask(client, [uid]).json()["thread"]
        cloud.rpc(OWNER, "index_rebuild", job=ticket["id"])
        stage(cloud, ticket)
        cloud.rpc(OWNER, "cancel", job=ticket["id"])
        saved = state(pg, uid)
        assert (saved["staged"], saved["contexts"], saved["visible"]) == (0, 1, 1)
        assert resolve(cloud, ticket)["generation"] == first["generation"]
        again = ask(client, [uid], q="What about cash?", thread_id=thread)
        assert again.status_code == 202
        assert "15.00%" in client.get(Q + "/" + again.json()["id"]).text
        cloud.rpc(OWNER, "retry", job=ticket["id"])
        assert Indexer(cloud, None).process_one()
        assert client.get(T + "/" + thread).status_code == 409
        rebuilt = state(pg, uid)
        assert rebuilt["visible"] == rebuilt["contexts"] == 0 and rebuilt["chunks"] > 0
    finally:
        purge(cloud, OWNER, ticket["document_id"])


def test_storage_outage_denies_immediately_and_restart_purges_after_account_disable(
    cloud, pg, accounts, monkeypatch
):
    client, login = accounts
    login("owner")
    ticket = add(cloud, ANNUAL.encode())
    uid = ticket["revision_id"]
    doc = ticket["document_id"]
    assert Indexer(cloud, None).process_one()
    run = ask(client, [uid]).json()["id"]
    source = Q + "/" + run + "/citations/E1"
    assert client.get(source).is_success and state(pg, uid)["chunks"] > 0

    def offline(*args):
        raise JobError(503, "offline", "Mock object store offline")

    with monkeypatch.context() as m:
        m.setattr(cloud, "blob", offline)
        result = client.delete(BASE + "documents/" + doc)
        assert result.status_code == 202 and result.json()["stage"] == "deleting"
    assert client.get(source).status_code == 404
    assert state(pg, uid) == dict(staged=0, chunks=0, blocks=0, revisions=1, contexts=0, visible=0)
    assert OWNER + "/" + uid in cloud.blobs
    expire(pg, ticket["id"])
    state(pg, uid, enabled=False)
    try:
        assert Indexer(cloud, None).reconcile()
        assert not state(pg, uid)["revisions"] and not cloud.blobs
        assert not Indexer(cloud, None).reconcile()
    finally:
        state(pg, uid, enabled=True)


def test_late_upload_needs_delayed_object_sweep_and_cannot_republish(cloud, pg, monkeypatch):
    ticket = {}
    original = cloud.blob

    def uploading(actor, revision, method, content=None):
        if method == "POST":
            ticket.update(cloud.rpc(actor, "list")["documents"][0])
            assert purge(cloud, actor, ticket["id"])["stage"] == "deleting"
            original(actor, revision, method, content)
            return b""
        if method == "DELETE" and cloud.blobs:
            raise JobError(503, "offline", "Cleanup interrupted")
        return original(actor, revision, method, content)

    with monkeypatch.context() as m, pytest.raises(JobError):
        m.setattr(cloud, "blob", uploading)
        add(cloud)
    assert cloud.blobs and not cloud.rpc(OWNER, "list")["documents"]
    expire(pg, ticket["job_id"])
    assert Indexer(cloud, None).reconcile()
    assert not cloud.blobs and not state(pg, ticket["revision_id"])["revisions"]


def test_no_live_document_can_be_swept_even_with_wrong_actor_or_service_job(cloud, publish):
    uid = publish(ANNUAL)
    doc = cloud.rpc(OWNER, "index_resolve", revisions=[uid])["items"][0]["document"]
    for actor in [OTHER, OWNER, WORKER]:
        with pytest.raises(JobError) as error:
            cloud.rpc(actor, "maintenance_finish", document=doc)
        assert error.value.code == "missing"
    assert cloud.rpc(OWNER, "detail", document=doc)["current_revision"] == uid


def test_unknown_turn_after_restart_expires_without_replaying_or_losing_workspace(
    cloud, accounts, pg, publish, monkeypatch
):
    client, login = accounts
    login("owner")
    uid = publish(ANNUAL)
    key = str(uuid4())
    monkeypatch.setattr("fastapi.BackgroundTasks.add_task", lambda *a, **k: None)
    turn = ask(client, [uid], key=key).json()
    state(pg, uid, abandon=turn["id"])
    with TestClient(create_app(vault=cloud.config, private_store=cloud, run_worker=False)) as restarted:
        restarted.cookies.update(client.cookies)
        resp = restarted.get(T, headers={"x-finpilot-session": client.headers["x-finpilot-session"]})
        assert resp.status_code == 401
    login("owner")
    replay = ask(client, [uid], key=key)
    assert replay.status_code == 200 and replay.json()["id"] == turn["id"]
    restored = client.get(Q + "/" + turn["id"]).json()
    assert restored["stage"] == "failed" and restored["error_code"] == "interrupted"
    assert "answer" not in restored


def test_reservation_followed_by_cancellation_releases_exact_credit_and_never_sends(
    accounts, cloud, publish, wire, monkeypatch
):
    client, login = accounts
    cloud.config = policy(vault_session_budget_inr=3)
    monkeypatch.setattr("app.api.v1.vault_questions.get_settings", provider)
    login("owner")
    uid = publish(ANNUAL)
    debit = DispatchBalance.reserve
    ledger = []

    def interrupt(balance, actor, run_id, amount):
        debit(balance, actor, run_id, amount)
        ledger.append(balance)
        cloud.rpc(actor, "dialog_cancel", run=str(run_id))

    monkeypatch.setattr(DispatchBalance, "reserve", interrupt)
    item = ask(client, [uid], processing="sarvam", confirmed_model="deepseek-fixture")
    assert client.get(Q + "/" + item.json()["id"]).json()["stage"] == "cancelled"
    assert ledger[0].available(OWNER) == Decimal(3) and not wire[0]


def test_logout_before_queued_analysis_prevents_transmission(
    accounts, cloud, publish, wire, monkeypatch
):
    client, login = accounts
    cloud.config = policy(vault_session_budget_inr=3)
    monkeypatch.setattr("app.api.v1.vault_questions.get_settings", provider)
    login("owner")
    pending = []
    monkeypatch.setattr(
        "fastapi.BackgroundTasks.add_task", lambda _, fn, *args: pending.append(lambda: fn(*args))
    )
    result = ask(client, [publish(ANNUAL)], processing="sarvam", confirmed_model="deepseek-fixture")
    assert client.post("/api/v1/auth/logout").is_success
    pending[0]()
    login("owner")
    row = client.get(Q + "/" + result.json()["id"]).json()
    assert row["error_code"] == "cancelled" and not wire[0]


@pytest.mark.parametrize("endpoint", ["questions", "search"])
def test_question_stream_ceiling_precedes_schema_parsing(accounts, endpoint):
    client, login = accounts
    login("owner")
    secret = "DO_NOT_ECHO"
    response = client.post(
        BASE + endpoint,
        content=iter([b" " * 16000, b" " * 18000, secret.encode()]),
        headers={"Content-Type": "application/json", "Idempotency-Key": str(uuid4())},
    )
    assert response.status_code == 413 and secret not in response.text
    assert response.json()["error"]["correlation_id"] == response.headers["X-Request-ID"]
    assert "no-store" in response.headers["Cache-Control"]


def test_chunked_file_limit_and_quota_leave_no_partial_upload(accounts, cloud):
    client, login = accounts
    login("owner")
    cloud.config = cloud.config.model_copy(
        update={"vault_max_upload_bytes": 48, "vault_quota_bytes": 32}
    )
    prefix = b'--test\r\nContent-Disposition: form-data; name="file"; filename="small.txt"\r\n\r\n'
    for length in (20000, 49, 40):
        r = client.post(
            BASE + "documents",
            content=iter([prefix, b"a" * length, b"\r\n--test--\r\n"]),
            headers={
                "Content-Type": "multipart/form-data; boundary=test",
                "Idempotency-Key": str(uuid4()),
            },
        )
        assert r.status_code == 413
    assert not cloud.blobs and not cloud.rpc(OWNER, "list")["documents"]
