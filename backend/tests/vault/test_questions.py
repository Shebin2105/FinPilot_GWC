"""V6 exercises authenticated HTTP, the real migrations and the analyst with intercepted I/O."""

from decimal import Decimal
from uuid import uuid4

import pytest
from app.api.v1.vault_questions import DispatchBalance
from app.vault.analyst import AnalystUnavailable
from app.vault.ingestion import purge

from .conftest import OTHER, OWNER
from .test_analyst import policy, provider
from .test_finance import ANNUAL, QUESTION
from .test_research import wire as wire
from .test_search import publish as publish

BASE = "/api/v1/vault/"
Q = BASE + "questions"
T = BASE + "threads"


def ask(client, revs, q=QUESTION, key=None, **kwargs):
    return client.post(
        Q,
        headers={"Idempotency-Key": key or str(uuid4())},
        json={"question": q, "revision_ids": revs, **kwargs},
    )


def test_answer_source_followup_and_deletion(accounts, publish, wire):
    client, login = accounts
    uid = publish(ANNUAL)
    assert ask(client, [uid]).status_code == 401
    login("owner")
    key = str(uuid4())
    response = ask(client, [uid], key=key)
    assert response.status_code == 202, response.text
    data = response.json()
    url = Q + "/" + data["id"]
    thread = T + "/" + data["thread"]
    saved = client.get(url).json()
    assert saved["stage"] == "complete", saved
    assert "Higher sales" in saved["answer"]["points"][0]["text"]
    assert "audit" not in saved["answer"] and "pins" not in saved
    assert saved["usage"]["writer_called"] is False
    assert not wire[0]
    source = url + "/citations/E1"
    cite = client.get(source).json()
    assert cite["revision"] == uid and cite["excerpt"] in ANNUAL and "source" not in cite
    assert client.get(url + "/citations/E789").status_code == 404
    duplicate = ask(client, [uid], key=key, q="  " + QUESTION)
    assert duplicate.status_code == 200 and duplicate.json()["id"] == data["id"]
    assert ask(client, [uid], key=key, depth="quick").status_code == 409
    assert ask(client, [publish("More notes.")], thread_id=data["thread"]).status_code == 409
    follow = ask(client, [uid], q="What about cash?", thread_id=data["thread"])
    assert follow.status_code == 202
    page = client.get(thread).json()
    assert len(page["items"]) == 2 and page["revision_ids"] == [uid]
    assert "15.00%" in str(page["items"][1]["answer"]["points"])
    login("reader")
    for path in [thread, url, source]:
        assert client.get(path).status_code == 404
    assert client.delete(thread).status_code == 404
    assert client.post(url + "/cancel").status_code == 404
    assert not client.get(T).json()["items"]
    login("owner")
    assert len(client.get(T).json()["items"]) == 1
    assert client.delete(thread).status_code == 200
    assert client.get(source).status_code == 404
    assert ask(client, [uid], key=key).status_code == 404
    assert ask(client, [uid]).status_code == 202


def test_scope_mixed_owners_revocation_and_ambiguity(accounts, publish, cloud):
    client, login = accounts
    login("owner")
    uid = publish(ANNUAL)
    for ids, code in [([], 422), ([uid, uid], 422), ([uid, publish(ANNUAL, OTHER)], 404)]:
        assert ask(client, ids).status_code == code
    for extra in (
        {"actor": OTHER},
        {"context_id": str(uuid4())},
        {"processing": "sarvam"},
        {"budget": 20},
    ):
        assert ask(client, [uid], **extra).status_code == 422
    assert ask(client, [uid], processing="sarvam", confirmed_model="fake").status_code == 409
    for question, status in (
        ("What about cash?", "needs_clarification"),
        ("What is dividend yield?", "insufficient"),
    ):
        r = ask(client, [uid], question).json()
        assert client.get(Q + "/" + r["id"]).json()["answer"]["status"] == status
    doc = cloud.rpc(OWNER, "index_resolve", revisions=[uid])["items"][0]["document"]
    cloud.rpc(OWNER, "delete", document=doc)  # revoke now, fixture purges blobs at teardown
    assert not client.get(T).json()["items"]
    assert client.get(T + "/" + r["thread"]).status_code == 404


def test_charged_replay_and_consent(accounts, publish, cloud, wire, monkeypatch):
    client, login = accounts
    cloud.config = policy(vault_session_budget_inr=3, finpilot_allowed_emails="reader@example.org")
    monkeypatch.setattr("app.api.v1.vault_questions.get_settings", provider)
    login("owner")
    uid = publish(ANNUAL)
    assert client.get(BASE + "capabilities").json()["model"] == "deepseek-fixture"
    assert ask(client, [uid], processing="sarvam", confirmed_model="old").status_code == 409
    assert not wire[0]
    key = str(uuid4())
    opts = dict(key=key, processing="sarvam", confirmed_model="deepseek-fixture")
    a = ask(client, [uid], **opts).json()
    run = client.get(Q + "/" + a["id"]).json()
    assert run.get("answer", {}).get("mode") == "analyst", run
    assert run["usage"]["writer_called"]
    assert len(wire[0]) == 1
    assert ask(client, [uid], **opts).json()["id"] == a["id"]
    assert len(wire[0]) == 1
    login("reader")
    assert not client.get(BASE + "capabilities").json()["writing"]


def test_ledger_unknown_charge_survives_new_session_and_thread_deletion(cloud):
    from app.vault.indexing import Indexer
    from app.vault.ingestion import ingest

    actor = str(uuid4())
    # Exercise the ledger with the configured owner, then reconcile in fixture teardown.
    cloud.config = policy(vault_session_budget_inr=3)
    upload = ingest(cloud, OWNER, str(uuid4()), None, "ledger.txt", ANNUAL.encode())
    assert Indexer(cloud, None).process_one()
    uid = upload["revision_id"]
    generation = cloud.rpc(OWNER, "index_resolve", revisions=[uid])["items"][0]["generation"]
    ticket = cloud.rpc(
        OWNER,
        "dialog_start",
        pins={uid: generation},
        key=str(uuid4()),
        fingerprint="test",
        question=QUESTION,
        depth="standard",
        processing="sarvam",
    )
    one = DispatchBalance(cloud, OWNER, actor)
    one.reserve(OWNER, ticket["id"], Decimal(2))
    try:
        one.settle(Decimal(2), None)
        cloud.rpc(OWNER, "dialog_delete", thread=ticket["thread"])
        for session in (actor, str(uuid4())):
            with pytest.raises(AnalystUnavailable, match="uncertain"):
                DispatchBalance(cloud, OWNER, session).available(OWNER)
    finally:
        one.settle(Decimal(2), Decimal(".5"))
        purge(cloud, OWNER, upload["document_id"])
    assert one.available(OWNER) == Decimal("2.5")


def test_cancel_and_retry_cannot_resurrect_an_answer(accounts, cloud, publish, monkeypatch, wire):
    client, login = accounts
    login("owner")
    uid = publish(ANNUAL)
    queued = []

    def queue(self, fn, *args, **kwargs):
        queued.append(lambda: fn(*args, **kwargs))

    monkeypatch.setattr("fastapi.BackgroundTasks.add_task", queue)
    key = str(uuid4())
    ticket = ask(client, [uid], key=key).json()
    url = Q + "/" + ticket["id"]
    assert client.get(url).json()["stage"] == "running"
    assert ask(client, [uid], key=key).json()["id"] == ticket["id"]
    assert ask(client, [uid], thread_id=ticket["thread"]).status_code == 429
    assert len(queued) == 1 and client.post(url + "/cancel").json()["stage"] == "cancelled"
    queued.pop()()
    assert client.get(url).json()["stage"] == "cancelled" and not wire[0]
    assert not ask(client, [uid], key=key).json()["created"]
    assert not queued
    assert ask(client, [uid], thread_id=ticket["thread"]).status_code == 202
    queued.pop()()
    assert client.get(T + "/" + ticket["thread"]).json()["items"][-1]["stage"] == "complete"


def test_older_version_reopen_and_generation_change(accounts, cloud, publish):
    from app.vault.indexing import Indexer
    from app.vault.ingestion import ingest

    client, login = accounts
    login("owner")
    first = publish(ANNUAL)
    original = cloud.rpc(OWNER, "index_resolve", revisions=[first])["items"][0]
    ticket = ask(client, [first]).json()
    url = T + "/" + ticket["thread"]
    second = ingest(
        cloud,
        OWNER,
        str(uuid4()),
        original["document"],
        "new.txt",
        ANNUAL.replace("125", "145").encode(),
    )
    assert Indexer(cloud, None).process_one()
    saved = client.get(url).json()
    assert saved["documents"] == {first: original["document"]}
    assert second["revision_id"] not in saved["revision_ids"]
    cite = Q + "/" + ticket["id"] + "/citations/E1"
    assert client.get(cite).json()["revision"] == first
    detail = cloud.rpc(OWNER, "detail", document=original["document"])
    job = next(v["job_id"] for v in detail["revisions"] if v["id"] == first)
    assert client.post(BASE + "jobs/" + job + "/reindex").is_success
    assert Indexer(cloud, None).process_one()
    assert client.get(cite).status_code == 409
    assert client.get(url).status_code == 409
    assert not any(t["id"] == ticket["thread"] for t in client.get(T).json()["items"])
    assert client.delete(url).is_success


def test_history_keyset_pagination_retains_order_and_scope(accounts, publish):
    client, login = accounts
    login("owner")
    uid = publish(ANNUAL)
    first = ask(client, [uid], q="What is net income?").json()
    all_ids = [first["id"]]
    for i in range(10):
        item = ask(client, [uid], thread_id=first["thread"], q="Show revenue " + str(i)).json()
        all_ids.append(item["id"])
    url = T + "/" + first["thread"]
    latest = client.get(url).json()
    assert len(latest["items"]) == 10
    older = client.get(url, params={"before": latest["next"]}).json()
    assert older["next"] is None
    assert [t["id"] for t in older["items"] + latest["items"]] == all_ids
    assert client.get(url, params={"before": 0}).status_code == 422
    assert client.delete(url).is_success
