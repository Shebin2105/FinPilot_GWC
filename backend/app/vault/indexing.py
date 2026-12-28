"""One bounded consumer per backend process. PostgreSQL serializes leases and publication."""

import logging
import re
from hashlib import sha256
from threading import Event, Thread
from time import monotonic
from uuid import UUID

from app.persistence.jobs import JobError
from app.vault.chunks import CHUNKER, build_chunks, offsets
from app.vault.cloud import Cloud
from app.vault.encoder import Encoder, load_encoder, unit_vector
from app.vault.extract import ExtractionError
from app.vault.ingestion import finish_purge, purge, validate_file
from app.vault.parser_process import isolated_extract

LOG = logging.getLogger(__name__)
WORKER = str(UUID(int=0))


def batches(values, size):
    for start in range(0, len(values), size):
        yield values[start : start + size]


class Indexer:
    def __init__(self, store: Cloud, encoder: Encoder | None):
        self.store = store
        self.encoder = encoder
        self.stopping = Event()

    def process_one(self) -> bool:
        ticket = self.store.rpc(WORKER, "index_claim")
        if not ticket:
            return False
        actor = ticket["actor"]

        def send(action, **params):
            return self.store.rpc(
                actor, "index_" + action, job=ticket["job"], lease=ticket["lease"], **params
            )

        try:
            self._build(ticket, send)
        except ExtractionError as error:
            code = str(error)
            state = (
                "needs_ocr"
                if code == "needs_ocr"
                else "failed"
                if code.startswith("parser_")
                else "rejected"
            )
            send("fail", code=code, stage=state)
        except JobError as error:
            if error.code not in {"stale", "missing", "denied"}:
                send("fail", code=error.code)
        except Exception:
            LOG.error("Vault indexing failed")
            send("fail", code="index_error")
        return True

    def _build(self, t, send):
        cfg = self.store.config
        raw = self.store.blob(t["actor"], t["revision"], "GET")
        if (
            len(raw) != t["size"]
            or len(raw) > cfg.vault_max_upload_bytes
            or sha256(raw).hexdigest() != t["digest"]
        ):
            raise ExtractionError("blob_changed")
        validate_file("document." + t["kind"], raw)
        send("progress", stage="extracting")
        parse_start = monotonic()
        parsed = isolated_extract(t["kind"], raw, cfg.vault_max_pages)
        stats = {
            "parse_ms": round((monotonic() - parse_start) * 1000),
            "pages": parsed.pages,
            "pages_with_text": parsed.pages_with_text,
            "blocks": len(parsed.blocks),
        }
        send("progress", stage="chunking", progress=stats)
        encoder = self.encoder
        warnings = list(parsed.warnings)
        if encoder and encoder.dimension != 384:
            raise ExtractionError("encoder_dimension")
        size = (
            cfg.chunk_content_limit(encoder_limit=encoder.window, prefix_tokens=0, special_tokens=2)
            if encoder
            else cfg.vault_chunk_tokens
        )
        chunks = build_chunks(
            t["revision"],
            parsed,
            size=size,
            overlap=cfg.vault_overlap_tokens,
            tokenize=encoder.offsets if encoder else offsets,
        )
        if not encoder:
            warnings.append("lexical_only")
        issuers = sorted(
            {f.issuer for c in chunks for f in c.facts if f.issuer and len(f.issuer) <= 120}
        )
        policy = {
            "issuers": issuers[:50],
            "parser": parsed.parser,
            "chunker": CHUNKER,
            "size": size,
            "overlap": cfg.vault_overlap_tokens,
            "encoder": encoder.revision if encoder else None,
            "dimension": 384 if encoder else None,
            "metric": "cosine" if encoder else None,
            "normalized": bool(encoder),
            "schema_version": 1,
        }
        generation = send("stage", blocks=len(parsed.blocks), count=len(chunks), policy=policy)[
            "generation"
        ]
        for batch in batches(parsed.blocks, 32):
            send("blocks", generation=generation, items=[b.model_dump(mode="json") for b in batch])
        count = 0
        embedding_seconds = 0.0
        for batch in batches(chunks, cfg.vault_encoder_batch if encoder else 32):
            if self.stopping.is_set():
                send("fail", code="interrupted")
                return
            if encoder:
                encode_start = monotonic()
                vectors = encoder.documents([c.search for c in batch])
                embedding_seconds += monotonic() - encode_start
            else:
                vectors = [None] * len(batch)
            payload = [
                c.model_dump(mode="json") | {"embedding": unit_vector(v) if v is not None else None}
                for c, v in zip(batch, vectors, strict=True)
            ]
            count += len(batch)
            send(
                "chunks",
                generation=generation,
                items=payload,
                progress={"indexed": count, "total": len(chunks)},
            )
        send(
            "progress",
            stage="verifying",
            progress={"embedding_ms": round(embedding_seconds * 1000) if encoder else None},
        )
        probe = next(
            (word for c in chunks for word in re.findall(r"\b[a-zA-Z0-9]{1,64}\b", c.search)), None
        )
        if not probe:
            raise ExtractionError("unsupported_language")
        send("publish", generation=generation, probe=probe, warnings=warnings)

    def reconcile(self):
        pending = self.store.rpc(WORKER, "maintenance_claim")
        if pending:
            finish_purge(self.store, pending["actor"], pending["document"], pending["revisions"])
            return True
        ticket = self.store.rpc(WORKER, "index_recover")
        if not ticket:
            return False
        actor = ticket["actor"]
        if ticket["stage"] == "deleting":
            purge(self.store, actor, ticket["document"])
            return True
        try:
            raw = self.store.blob(actor, ticket["revision"], "GET")
        except JobError as error:
            if error.code != "object_missing":
                raise
            self.store.rpc(actor, "abort", job=ticket["job"])
            return True
        if len(raw) == ticket["size"] and sha256(raw).hexdigest() == ticket["digest"]:
            self.store.rpc(actor, "uploaded", job=ticket["job"])
        else:
            self.store.blob(actor, ticket["revision"], "DELETE")
            self.store.rpc(actor, "abort", job=ticket["job"])
        return True

    def run(self):
        delay = 0
        next_check = 0
        while not self.stopping.wait(delay):
            try:
                if monotonic() >= next_check:
                    next_check = monotonic() + 30
                    try:
                        self.reconcile()
                    except JobError:
                        # A failed removal must not starve indexing for other accounts.
                        LOG.warning("Vault object recovery deferred")
                delay = 0 if self.process_one() else min(30, max(2, delay * 2))
            except Exception:
                LOG.warning("Vault worker could not obtain or finish a job")
                delay = 30


class Worker:
    def __init__(self, cloud: Cloud):
        self.indexer = Indexer(cloud, load_encoder(cloud.config))
        self.thread = Thread(target=self.indexer.run, name="vault-index", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.indexer.stopping.set()
        self.thread.join(timeout=65)
