"""Supabase transport. Service credentials are restricted to server-owned RPCs and blobs."""

from typing import Any
from uuid import UUID

import httpx
from app.persistence.jobs import JobError
from app.vault.config import VaultSettings


def unavailable() -> JobError:
    return JobError(503, "private_store_unavailable", "Private storage is unavailable. Please retry.")


class Cloud:
    def __init__(self, settings: VaultSettings, transport=None):
        self.config = settings
        self.origin = settings.supabase_url.rstrip("/")
        self.http = httpx.Client(
            base_url=self.origin,
            timeout=20,
            follow_redirects=False,
            transport=transport,
            trust_env=False,
        )

    def close(self):
        self.http.close()

    def _request(self, method, path, *, auth=False, token=None, **kwargs):
        key = self.config.supabase_publishable_key if auth else self.config.supabase_secret_key
        headers = {"apikey": key.get_secret_value(), **kwargs.pop("headers", {})}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            response = self.http.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError:
            raise unavailable() from None
        if response.status_code == 429:
            raise JobError(429, "rate_limited", "Too many requests. Try again shortly.")
        if auth and response.status_code in {400, 401, 403, 422}:
            raise JobError(401, "sign_in_required", "Please sign in again.")
        return response

    def auth(self, route: str, *, payload=None, token=None) -> dict:
        response = self._request(
            "GET" if payload is None else "POST",
            "/auth/v1/" + route,
            auth=True,
            token=token,
            json=payload,
        )
        if not response.is_success:
            raise unavailable()
        try:
            data = response.json() if response.content else {}
        except ValueError:
            raise unavailable() from None
        if not isinstance(data, dict):
            raise unavailable()
        return data

    def rpc(self, actor: str, action: str, **params: Any) -> dict:
        response = self._request(
            "POST",
            "/rest/v1/rpc/finpilot_"
            + (
                "maintenance"
                if action.startswith("maintenance_")
                else "dialog"
                if action.startswith("dialog_")
                else "search"
                if action.startswith("search_")
                else "index"
                if action.startswith("index_")
                else "private"
            ),
            json={"actor": str(UUID(actor)), "op": action, "payload": params},
        )
        if not response.is_success:
            raise unavailable()
        try:
            result = response.json()
        except ValueError:
            raise unavailable() from None
        if not isinstance(result, dict):
            raise unavailable()
        if code := result.get("error"):
            status, message = {
                "missing": (404, "This item is unavailable."),
                "denied": (403, "This account has no access."),
                "uncertain": (
                    409,
                    "An earlier model charge needs reconciliation. Local analysis remains available.",
                ),
                "budget": (409, "There is insufficient session credit for the model."),
                "question_busy": (
                    429,
                    "Wait for the current question to finish before submitting another.",
                ),
                "quota": (413, "Vault storage quota exceeded."),
                "busy": (429, "Wait for an existing upload to finish."),
                "conflict": (409, "The request conflicts with an earlier change."),
                "stale": (409, "The selected revision or job has changed. Refresh and retry."),
                "not_ready": (409, "Wait for all selected revisions to finish indexing."),
            }.get(code, (503, "The operation could not be completed."))
            raise JobError(status, code if status != 503 else "storage_error", message)
        return result

    def blob(self, actor: str, revision: str, method: str, content: bytes | None = None) -> bytes:
        key = f"{self.config.supabase_storage_bucket}/{UUID(actor)}/{UUID(revision)}"
        url = "/storage/v1/object/" + ("authenticated/" if method == "GET" else "") + key
        r = self._request(
            method, url, content=content, headers={"Content-Type": "application/octet-stream"}
        )
        if method in {"GET", "DELETE"} and r.status_code in {400, 404}:
            try:
                missing = (
                    r.json().get("error") in {"not_found", "NoSuchKey"}
                    or r.json().get("code") == "NoSuchKey"
                )
            except (ValueError, AttributeError):
                missing = False
            if missing:
                if method == "DELETE":
                    return b""
                raise JobError(404, "object_missing", "The original upload is missing.")
        if not r.is_success:
            raise unavailable()
        return r.content
