from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import pytest
from app.persistence.jobs import JobError, JobStore
from app.vault.ingestion import validate_file

from .conftest import OTHER, OWNER


def test_oauth_replay_owner_import_cross_account_and_session_logout(accounts):
    c, login = accounts
    assert c.get("/api/v1/auth/callback?code=owner").status_code == 401
    assert login("unapproved").status_code == 403
    assert login("owner").status_code == 303
    assert c.get("/api/v1/auth/callback?code=owner").status_code == 401
    name = "report:" + uuid4().hex
    entry = {
        "name": name,
        "version": 0,
        "legacy": True,
        "value": {"id": name[7:], "report": {"research_id": name[7:]}},
    }
    assert (
        c.put("/api/v1/workspace", json=entry, headers={"Origin": "https://outside.test"}).status_code
        == 403
    )
    assert c.put("/api/v1/workspace", json=entry).json() == {"version": 1}
    assert c.put("/api/v1/workspace", json=entry).status_code == 409
    assert c.get("/api/v1/workspace").json()["entries"][name]["value"] == entry["value"]
    assert c.put("/api/v1/workspace", json={**entry, "value": {"id": "wrong"}}).status_code == 422
    old = c.headers["x-finpilot-session"]
    assert c.post("/api/v1/auth/logout").status_code == 204
    assert c.get("/api/v1/workspace").status_code == 401
    assert login("reader").status_code == 303
    assert c.get("/api/v1/workspace", headers={"X-FinPilot-Session": old}).status_code == 401
    assert name not in c.get("/api/v1/workspace").json()["entries"]
    assert c.put("/api/v1/workspace", json=entry).status_code == 403
    assert c.post("/api/v1/analysis/jobs", json={"query": "Analyze AAPL"}).status_code == 403


def test_stock_jobs_are_isolated_even_with_matching_request_and_key():
    from app.models.schemas import ResearchRequest

    store = JobStore()
    try:
        store.pool.submit = lambda *args: None
        request = ResearchRequest(query="Fictional example")
        job = store.create(request, "same", owner=OWNER)
        assert store.create(request, "same", owner=OTHER).id != job.id
        for method in (store.view, store.cancel, store.report):
            with pytest.raises(JobError) as error:
                method(job.id, owner=OTHER)
            assert error.value.status == 404
        assert store.view(job.id, owner=OWNER).status == "queued"
    finally:
        store.close()


def test_revision_idempotency_owner_visibility_and_delete(accounts, cloud):
    c, login = accounts
    login("owner")
    base = "/api/v1/vault/"

    def upload(text, key="first", url="documents"):
        return c.post(base + url, files={"file": ("test.txt", text)}, headers={"Idempotency-Key": key})

    first = upload(b"synthetic")
    assert first.status_code == 202, first.text
    doc = first.json()["document_id"]
    path = "documents/" + doc
    assert upload(b"synthetic").json()["duplicate"]
    assert upload(b"different").status_code == 409
    revision = upload(b"revision", "second", path + "/revisions").json()
    assert revision["document_id"] == doc and len(cloud.blobs) == 2
    assert len(c.get(base + path).json()["revisions"]) == 2
    job = base + "jobs/" + first.json()["id"]
    assert c.post(job + "/cancel").json()["stage"] == "cancelled"
    assert c.post(job + "/retry").json()["attempt"] == 2
    assert c.post(job + "/retry").json()["attempt"] == 2
    login("reader")
    assert c.get(base + path).status_code == c.get(job).status_code == 404
    assert c.delete(base + path).status_code == 404
    other = upload(b"synthetic").json()
    assert not other["duplicate"] and other["document_id"] != doc
    assert c.delete(base + "documents/" + other["document_id"]).status_code == 200
    login("owner")
    assert c.delete(base + path).json()["stage"] == "deleted"
    assert not cloud.blobs and c.get(job).status_code == 404


@pytest.mark.parametrize(
    "name,content",
    [
        ("bad.pdf", b"text"),
        ("bad.docx", b"PK\x03\x04bad"),
        ("bad.txt", b"MZ\x00"),
        ("file.txt", b"\xff"),
        ("../name.txt", b"data"),
        ("blank.md", b"  "),
        ("file.exe", b"fake"),
        ("x.pdf", b"%PDF-1.7 /Encrypt %%EOF"),
    ],
)
def test_invalid_document(name, content):
    with pytest.raises(JobError):
        validate_file(name, content)


def test_zip_traversal_is_rejected():
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name in ["[Content_Types].xml", "word/document.xml", "_rels/.rels", "../payload"]:
            archive.writestr(name, b"x")
    with pytest.raises(JobError, match="unencrypted"):
        validate_file("example.docx", stream.getvalue())
