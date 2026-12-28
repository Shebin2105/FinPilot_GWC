"""Server-side Google PKCE sign-in. One process owns the short-lived sessions."""

from base64 import urlsafe_b64encode
from dataclasses import dataclass, field
from hashlib import sha256
from secrets import compare_digest, token_urlsafe
from threading import Lock
from time import monotonic
from urllib.parse import urlencode
from uuid import UUID, uuid4

from app.persistence.jobs import JobError
from app.vault.cloud import Cloud
from fastapi import APIRouter, Request, Response
from fastapi.responses import RedirectResponse


@dataclass
class Session:
    actor: str
    email: str
    owner: bool
    token: str = field(repr=False)
    refresh: str = field(repr=False)
    refresh_at: float
    expires: float
    budget_id: UUID = field(default_factory=uuid4, repr=False)
    nonce: str = field(default_factory=lambda: token_urlsafe(24))
    lock: Lock = field(default_factory=Lock, repr=False)


def denied():
    return JobError(401, "sign_in_required", "Please sign in to FinPilot.")


class Accounts:
    def __init__(self, cloud: Cloud):
        self.cloud = cloud
        self.settings = cloud.config
        self.pending: dict[str, tuple[str, float]] = {}
        self.sessions: dict[str, Session] = {}
        self.lock = Lock()
        self.origin = self.settings.frontend_url.rstrip("/")
        self.secure = self.origin.startswith("https://")
        self.cookie = "__Host-fp_session" if self.secure else "fp_session"

    def _expire(self):
        now = monotonic()
        self.pending = {k: v for k, v in self.pending.items() if v[1] > now}
        self.sessions = {k: v for k, v in self.sessions.items() if v.expires > now}

    def start(self):
        verifier = token_urlsafe(48)
        challenge = urlsafe_b64encode(sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        nonce = token_urlsafe(32)
        with self.lock:
            self._expire()
            if len(self.pending) >= 256:
                raise JobError(429, "busy", "Please try again later.")
            self.pending[nonce] = (verifier, monotonic() + 300)
        url = (
            self.cloud.origin
            + "/auth/v1/authorize?"
            + urlencode(
                {
                    "provider": "google",
                    "redirect_to": self.settings.auth_callback_url,
                    "code_challenge": challenge,
                    "code_challenge_method": "s256",
                }
            )
        )
        response = RedirectResponse(url, 303)
        response.set_cookie(
            "fp_login", nonce, max_age=300, secure=self.secure, httponly=True, samesite="lax"
        )
        return response

    def _identity(self, token: str):
        user = self.cloud.auth("user", token=token)
        try:
            actor = str(UUID(user["id"]))
            email = user["email"].strip().casefold()
            google = any(
                i.get("provider") == "google"
                and i.get("identity_data", {}).get("email", "").strip().casefold() == email
                and i.get("identity_data", {}).get("email_verified") is True
                for i in user.get("identities", [])
            )
        except (KeyError, ValueError, AttributeError, TypeError):
            raise denied() from None
        owner = email == self.settings.finpilot_owner_email.get_secret_value().strip().casefold()
        allowed = {
            x.strip().casefold() for x in self.settings.finpilot_allowed_emails.split(",") if x.strip()
        }
        if not (google and user.get("email_confirmed_at") and email and (owner or email in allowed)):
            raise JobError(403, "account_not_approved", "Use an approved Google account.")
        return actor, email, owner

    def _exchange(self, grant, payload):
        result = self.cloud.auth("token?grant_type=" + grant, payload=payload)
        try:
            token, refresh = result["access_token"], result["refresh_token"]
            if not token or not refresh:
                raise denied()
            return token, refresh, monotonic() + max(1, int(result["expires_in"]) - 60)
        except (ValueError, TypeError, KeyError):
            raise denied() from None

    def callback(self, request: Request):
        with self.lock:
            self._expire()
            pending = self.pending.pop(request.cookies.get("fp_login", ""), None)
        code = request.query_params.get("code", "")
        if not pending or not 1 <= len(code) <= 2048:
            raise denied()
        token, refresh, when = self._exchange("pkce", {"auth_code": code, "code_verifier": pending[0]})
        actor, email, owner = self._identity(token)
        self.cloud.rpc(actor, "register", owner=owner)
        sid = token_urlsafe(36)
        with self.lock:
            self.sessions.pop(request.cookies.get(self.cookie, ""), None)
            self.sessions[sid] = Session(actor, email, owner, token, refresh, when, monotonic() + 43200)
        response = RedirectResponse(self.origin + "/", 303)
        response.delete_cookie("fp_login")
        response.set_cookie(
            self.cookie, sid, max_age=43200, secure=self.secure, httponly=True, samesite="lax"
        )
        return response

    def resolve(self, request: Request) -> Session:
        sid = request.cookies.get(self.cookie, "")
        with self.lock:
            self._expire()
            session = self.sessions.get(sid)
        if not session:
            raise denied()
        with session.lock:
            if session.refresh_at <= monotonic():
                session.token, session.refresh, session.refresh_at = self._exchange(
                    "refresh_token", {"refresh_token": session.refresh}
                )
            if self._identity(session.token) != (session.actor, session.email, session.owner):
                raise denied()
            with self.lock:
                if self.sessions.get(sid) is not session:
                    raise denied()
        return session

    def protect(self, request: Request):
        session = self.resolve(request)
        if request.method not in ("GET", "HEAD") and request.headers.get("origin") != self.origin:
            raise JobError(403, "origin", "Invalid request origin.")
        if not compare_digest(session.nonce, request.headers.get("x-finpilot-session", "")):
            raise denied()
        request.state.actor = session.actor
        request.state.owner = session.owner
        request.state.vault_budget_id = str(session.budget_id)
        sid = request.cookies.get(self.cookie, "")

        def active():
            # A logout or identity switch can happen while the local analyst works.
            with self.lock:
                return self.sessions.get(sid) is session and session.expires > monotonic()

        request.state.vault_active = active

    def logout(self, request: Request):
        if request.headers.get("origin") != self.origin:
            raise denied()
        with self.lock:
            session = self.sessions.pop(request.cookies.get(self.cookie, ""), None)
        if session:
            try:
                self.cloud.auth("logout?scope=local", payload={}, token=session.token)
            except JobError:
                pass
        response = Response(status_code=204)
        response.delete_cookie(self.cookie, secure=self.secure, httponly=True, samesite="lax")
        return response


def auth_routes(accounts: Accounts | None) -> APIRouter:
    router = APIRouter(prefix="/api/v1/auth")

    @router.get("/session")
    def session(request: Request):
        if not accounts:
            return {"mode": "local"}
        try:
            current = accounts.resolve(request)
        except JobError as exc:
            if exc.status == 401:
                return {"mode": "login"}
            raise
        return {
            "mode": "account",
            "actor": current.actor,
            "owner": current.owner,
            "nonce": current.nonce,
            "vault": accounts.settings.vault_enabled,
        }

    if accounts:
        router.add_api_route("/google", accounts.start, methods=["GET"])
        router.add_api_route("/callback", accounts.callback, methods=["GET"])
        router.add_api_route("/logout", accounts.logout, methods=["POST"])
    return router
