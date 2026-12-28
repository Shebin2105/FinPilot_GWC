"""Use real SQL functions and emulate the Supabase HTTP boundary with synthetic data."""

import json
import os
import subprocess
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
import pytest
from app.main import create_app
from app.vault.cloud import Cloud
from fastapi.testclient import TestClient

from .test_foundation import private_settings


@pytest.fixture(scope="session")
def pg():
    if not os.getenv("FINPILOT_PG_TEST"):
        pytest.skip("Set FINPILOT_PG_TEST to the disposable PGlite package directory")
    proc = subprocess.Popen(
        ["node", str(Path(__file__).with_name("pg.mjs"))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    lock = Lock()
    try:
        assert proc.stdout.readline().strip() == "ready"

        def query(data):
            with lock:
                proc.stdin.write(json.dumps(data) + "\n")
                proc.stdin.flush()
                answer = json.loads(proc.stdout.readline())
            assert "failure" not in answer, answer
            return answer

        yield query
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)


OWNER = str(uuid4())
OTHER = str(uuid4())


@pytest.fixture
def cloud(pg):
    cfg = private_settings(finpilot_allowed_emails="reader@example.org")
    blobs = {}
    subjects = {"owner": OWNER, "reader": OTHER}

    def handle(req):
        path = req.url.path
        if path.startswith("/auth/v1/"):
            assert req.headers["apikey"] == "sb_publishable_fixture"
            if path.endswith("/token"):
                data = json.loads(req.read())
                assert len(data["code_verifier"]) >= 43
                return httpx.Response(
                    200,
                    json={
                        "access_token": data["auth_code"],
                        "refresh_token": "test",
                        "expires_in": 3600,
                    },
                )
            if path.endswith("/user"):
                who = req.headers["Authorization"].split()[1]
                email = who + "@example.org"
                return httpx.Response(
                    200,
                    json={
                        "id": subjects.get(who, str(uuid4())),
                        "email": email,
                        "email_confirmed_at": "2026-01-01",
                        "identities": [
                            {
                                "provider": "google",
                                "identity_data": {"email": email, "email_verified": True},
                            }
                        ],
                    },
                )
            return httpx.Response(204)
        assert req.headers["apikey"] == "sb_secret_fixture"
        if path.startswith("/rest/v1/rpc/"):
            return httpx.Response(200, json=pg(json.loads(req.read())))
        assert path.startswith("/storage/v1/object/")
        key = path.split("research-vault/")[1]
        if req.method == "POST":
            assert key not in blobs
            blobs[key] = req.read()
        if req.method == "GET":
            if key not in blobs:
                return httpx.Response(404, json={"code": "NoSuchKey"})
            return httpx.Response(200, content=blobs[key])
        if req.method == "DELETE":
            blobs.pop(key, None)
        return httpx.Response(200)

    instance = Cloud(cfg, httpx.MockTransport(handle))
    instance.blobs = blobs
    for actor in (OWNER, OTHER):
        instance.rpc(actor, "register", owner=actor == OWNER)
    yield instance
    instance.close()


@pytest.fixture
def accounts(cloud):
    with TestClient(
        create_app(vault=cloud.config, private_store=cloud, run_worker=False), follow_redirects=False
    ) as client:

        def login(who):
            client.cookies.clear()
            client.headers.pop("x-finpilot-session", None)
            start = client.get("/api/v1/auth/google")
            assert start.status_code == 303
            params = parse_qs(urlsplit(start.headers["location"]).query)
            assert params["redirect_to"] == [cloud.config.auth_callback_url]
            assert len(params["code_challenge"][0]) == 43
            callback = client.get("/api/v1/auth/callback", params={"code": who})
            if callback.status_code != 303:
                return callback
            session = client.get("/api/v1/auth/session").json()
            client.headers.update(
                {"x-finpilot-session": session["nonce"], "origin": cloud.config.frontend_url}
            )
            return callback

        yield client, login
