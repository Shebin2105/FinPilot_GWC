"""Private Vault turns. Only the transaction that claims a new key may start work."""

import json
from collections.abc import Callable
from decimal import Decimal
from hashlib import sha256
from uuid import UUID

from app.core.config import Settings, get_settings
from app.persistence.jobs import JobError
from app.vault.analyst import AnalystUnavailable, plan_analyst
from app.vault.cloud import Cloud
from app.vault.packet import Question
from app.vault.research import Answer, answer_document
from app.vault.retrieval import reopen
from fastapi import APIRouter, BackgroundTasks, Header, Query, Request, Response
from pydantic import Field, ValidationError, model_validator


class Submission(Question):
    thread_id: UUID | None = None
    confirmed_model: str | None = Field(default=None, min_length=1, max_length=160)

    @model_validator(mode="after")
    def require_consent(self):
        if self.context_id is not None:
            raise ValueError("Follow-up context is resolved from the selected thread.")
        if (self.processing == "sarvam") != bool(self.confirmed_model):
            raise ValueError("Confirm the named recipient for this question.")
        return self


class DispatchBalance:
    """Reserve before dispatch. Only a measured result can release the difference."""

    def __init__(self, cloud: Cloud, actor: str, session: str):
        self.cloud = cloud
        self.actor = actor
        self.session = session
        self.run = None

    def _rpc(self, actor, action, **values):
        if actor != self.actor:
            raise AnalystUnavailable("session_unavailable")
        try:
            return self.cloud.rpc(
                actor,
                "dialog_" + action,
                session_id=self.session,
                limit=str(self.cloud.config.vault_session_budget_inr),
                **values,
            )
        except JobError as error:
            if error.code in {"uncertain", "budget"}:
                raise AnalystUnavailable(error.code) from None
            raise

    def available(self, actor: str) -> Decimal:
        return Decimal(self._rpc(actor, "balance")["remaining"])

    def reserve(self, actor: str, run_id: UUID, amount: Decimal):
        self._rpc(actor, "debit", run=str(run_id), amount=str(amount))
        self.run = str(run_id)

    def settle(self, reservation: Decimal, actual: Decimal | None):
        if self.run and actual is not None and 0 <= actual <= reservation:
            self._rpc(self.actor, "settle", run=self.run, actual=str(actual))


def writer(cloud: Cloud, request: Request):
    policy = cloud.config
    if not (
        request.state.owner and policy.vault_external_processing and policy.vault_session_budget_inr > 0
    ):
        return None, None, "disabled"
    actor = request.state.actor
    balance = DispatchBalance(cloud, actor, request.state.vault_budget_id)
    try:
        provider = get_settings()
        # This preflight checks the configured deployment and tariff. The actual question
        # is independently priced from its entire serialized prompt before reservation.
        plan_analyst(
            policy,
            provider,
            prompt_upper_bound=2,
            evidence_tokens=1,
            remaining_inr=balance.available(actor),
        )
        return provider, balance, None
    except AnalystUnavailable as error:
        return None, None, error.code
    except ValidationError:
        return None, None, "writer_unconfigured"


def _execute(
    cloud: Cloud,
    actor: str,
    run: str,
    pins: dict[str, str],
    body: Question,
    encoder,
    provider: Settings | None,
    balance: DispatchBalance | None,
    active: Callable[[], bool],
):
    def cancelled():
        return not active() or cloud.rpc(actor, "dialog_check", run=run)["stage"] != "running"

    try:
        result = answer_document(
            cloud,
            actor,
            body,
            encoder=encoder,
            expected_pins=pins,
            provider=provider,
            balance=balance,
            run_id=UUID(run),
            cancelled=cancelled,
        )
        cloud.rpc(actor, "dialog_finish", run=run, answer=result.model_dump(mode="json"))
        return
    except JobError as error:
        code = error.code
    except Exception:
        # Private provider responses and document fragments cannot go to ASGI logs.
        code = "analysis_failed"
    try:
        cloud.rpc(actor, "dialog_fail", run=run, error_code=code)
    except JobError:
        # The owner may have revoked the selection. Lost workers expire without redispatch.
        return


def _public(row: dict, pins: dict[str, str]):
    view = {
        k: row[k]
        for k in ("id", "thread", "question", "depth", "processing", "stage", "created_at", "error_code")
    }
    if row["stage"] == "complete":
        try:
            answer = Answer.model_validate(row["answer"])
        except ValidationError:
            raise JobError(409, "stale", "The saved answer cannot be verified.") from None
        if any(pins.get(c.revision) != c.generation for c in answer.citations):
            raise JobError(409, "stale", "The cited documents have changed.")
        # Return exact decimals, but keep internal telemetry and generation pins on the server.
        view["answer"] = answer.model_dump(mode="json", exclude={"audit", "context_id"})
        view["usage"] = {
            "writer_called": bool(answer.audit.calls),
            "reason": answer.audit.reason,
            "retrieval": answer.audit.retrieval,
            "elapsed_ms": answer.audit.timings_ms["total"],
        }
    return view


def question_routes(cloud: Cloud):
    router = APIRouter()

    @router.post("/questions")
    def ask(
        body: Submission,
        request: Request,
        response: Response,
        background: BackgroundTasks,
        idempotency_key: UUID = Header(),
    ):
        actor = request.state.actor
        ids = sorted(map(str, body.revision_ids))
        if len(ids) > cloud.config.vault_max_selected_docs:
            raise JobError(422, "selection_limit", "Select fewer revisions.")
        normalized = body.model_dump(mode="json", exclude={"context_id"})
        normalized.update(question=body.question.strip(), revision_ids=ids)
        fingerprint = sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
        key = str(idempotency_key)
        # Check an earlier submission before looking at current credit or dispatch status.
        prior = cloud.rpc(actor, "dialog_replay", key=key, fingerprint=fingerprint)
        if prior:
            return prior
        provider = balance = None
        if body.processing == "sarvam":
            provider, balance, reason = writer(cloud, request)
            if not provider or provider.sarvam_model != body.confirmed_model:
                raise JobError(
                    409,
                    reason or "provider_changed",
                    "Check model availability and confirm again or use local analysis.",
                )
        pins = {
            v["revision"]: v["generation"]
            for v in cloud.rpc(actor, "index_resolve", revisions=ids)["items"]
        }
        ticket = cloud.rpc(
            actor,
            "dialog_start",
            pins=pins,
            key=key,
            fingerprint=fingerprint,
            thread=str(body.thread_id) if body.thread_id else None,
            depth=body.depth,
            processing=body.processing,
            question=normalized["question"],
        )
        if ticket["created"]:
            response.status_code = 202
            question = Question(
                question=normalized["question"],
                revision_ids=ids,
                depth=body.depth,
                processing=body.processing,
                context_id=ticket.pop("context_id"),
            )
            background.add_task(
                _execute,
                cloud,
                actor,
                ticket["id"],
                pins,
                question,
                request.app.state.vault_encoder,
                provider,
                balance,
                request.state.vault_active,
            )
        return ticket

    @router.get("/questions/{run}")
    def question(run: UUID, request: Request):
        row = cloud.rpc(request.state.actor, "dialog_get", run=str(run))
        return _public(row, row["pins"])

    @router.post("/questions/{run}/cancel")
    def cancel(run: UUID, request: Request):
        row = cloud.rpc(request.state.actor, "dialog_cancel", run=str(run))
        return _public(row, row["pins"])

    @router.get("/questions/{run}/citations/{ref}")
    def citation(run: UUID, ref: str, request: Request):
        actor = request.state.actor
        row = cloud.rpc(actor, "dialog_get", run=str(run))
        answer = _public(row, row["pins"]).get("answer") or {}
        item = next((c for c in answer.get("citations", []) if c["ref"] == ref), None)
        if not item:
            raise JobError(404, "missing", "This source is unavailable.")
        hit = reopen(cloud, actor, item["revision"], item["generation"], item["evidence_id"])
        cloud.rpc(actor, "dialog_check", run=str(run))
        return {
            "ref": ref,
            "evidence_id": hit.id,
            "generation": hit.generation,
            "name": hit.name,
            "revision": hit.revision,
            "excerpt": hit.excerpt,
            "before": hit.source.raw[max(0, hit.start - 160) : hit.start],
            "after": hit.source.raw[hit.end : hit.end + 160],
            "required": [{"kind": b.kind, "text": b.raw} for b in hit.required],
        }

    @router.get("/threads")
    def conversations(request: Request, before: int | None = Query(None, gt=0)):
        items = cloud.rpc(request.state.actor, "dialog_list", before=before)["items"]
        for item in items:
            item["revision_ids"] = list(item.pop("pins"))
        return {"items": items[:30], "next": items[29]["position"] if len(items) > 30 else None}

    @router.get("/threads/{thread}")
    def history(thread: UUID, request: Request, before: int | None = Query(None, gt=0)):
        page = cloud.rpc(request.state.actor, "dialog_history", thread=str(thread), before=before)
        rows = page["items"]
        return {
            "thread": str(thread),
            "revision_ids": list(page["pins"]),
            "documents": page["documents"],
            "items": [_public(x, page["pins"]) for x in reversed(rows[:10])],
            "next": rows[9]["ordinal"] if len(rows) > 10 else None,
        }

    @router.delete("/threads/{thread}")
    def clear(thread: UUID, request: Request):
        return cloud.rpc(request.state.actor, "dialog_delete", thread=str(thread))

    return router
