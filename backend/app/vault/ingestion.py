"""Bound uploads before parsing or storage. Never use a filename as an object key."""

import re
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as DeflateError

from app.persistence.jobs import JobError
from app.vault.cloud import Cloud
from fastapi import Request
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser


def reject(code="invalid_document"):
    return JobError(422, code, "Use an unencrypted text PDF, DOCX, UTF-8 text or Markdown document.")


def check_docx(data: bytes):
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            names = {part.filename.casefold() for part in entries}
            if (
                len(entries) != len(names)
                or len(entries) > 2048
                or sum(part.file_size for part in entries) > 64 * 1024 * 1024
                or not {"word/document.xml", "[content_types].xml", "_rels/.rels"} <= names
            ):
                raise reject("unsafe_archive")
            for part in entries:
                name = part.filename.casefold()
                if (
                    part.flag_bits & 1
                    or part.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
                    or part.file_size > 200 * max(1, part.compress_size)
                    or "\\" in name
                    or ":" in name
                    or name.startswith("/")
                    or ".." in PurePosixPath(name).parts
                    or name.endswith((".bin", ".exe", ".dll", ".js", ".vbs", ".cmd", ".zip"))
                    or name.startswith(("word/embeddings/", "word/activex/"))
                ):
                    raise reject("unsafe_archive")
                if name.endswith((".xml", ".rels")):
                    raw = archive.read(part).lower()
                    if any(
                        marker in raw
                        for marker in (b"<!doctype", b"<!entity", b"macroenabled", b"vbaproject")
                    ):
                        raise reject("unsafe_archive")
            if archive.testzip():
                raise reject()
    except (
        BadZipFile,
        DeflateError,
        EOFError,
        KeyError,
        RuntimeError,
        ValueError,
        NotImplementedError,
        OSError,
    ):
        raise reject() from None


def validate_file(name: str, raw: bytes) -> str:
    if (
        not raw.strip()
        or len(name) > 180
        or not name.strip()
        or re.search(r"[\x00-\x1f\x7f/\\:\u202a-\u202e\u2066-\u2069]", name)
    ):
        raise reject()
    kind = PurePosixPath(name).suffix.lower().lstrip(".")
    if kind == "pdf":
        if not raw.startswith(b"%PDF-") or b"%%EOF" not in raw[-4096:]:
            raise reject()
        if re.search(rb"/(Encrypt|JavaScript|Launch|EmbeddedFile)\b", raw):
            raise reject("restricted_pdf")
    elif kind == "docx" and raw.startswith(b"PK\x03\x04"):
        check_docx(raw)
    elif kind in {"md", "txt"}:
        if raw.startswith((b"MZ", b"%PDF-", b"PK\x03\x04", b"\x7fELF")) or b"\x00" in raw:
            raise reject()
        try:
            if not raw.decode("utf-8-sig").strip():
                raise reject()
        except UnicodeDecodeError:
            raise reject("unsupported_encoding") from None
    else:
        raise reject("unsupported_format")
    return kind


async def read_upload(request: Request, limit: int) -> tuple[str, bytes]:
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise JobError(415, "multipart_required", "Choose one document to upload.")
    too_large = JobError(413, "upload_too_large", "The uploaded file exceeds the size limit.")
    maximum = limit + 16384
    length = request.headers.get("content-length")
    if length and (not length.isdecimal() or len(length) > 12 or int(length) > maximum):
        raise too_large

    async def bounded():
        received = 0
        async for piece in request.stream():
            received += len(piece)
            if received > maximum:
                raise MultiPartException("size")
            yield piece

    try:
        form = await MultiPartParser(request.headers, bounded(), max_files=1, max_fields=0).parse()
    except MultiPartException as e:
        if e.message == "size":
            raise too_large from None
        raise reject() from None
    except (ValueError, MultipartParseError):
        raise reject() from None
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile) or not file.filename:
            raise reject()
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise too_large
        return file.filename.strip(), data
    finally:
        await form.close()


def ingest(cloud: Cloud, actor: str, key: str, document: str | None, name: str, raw: bytes):
    if not re.fullmatch(r"[a-zA-Z0-9._:-]{1,128}", key):
        raise JobError(422, "invalid_key", "Provide a unique upload request key.")
    if len(raw) > cloud.config.vault_max_upload_bytes:
        raise JobError(413, "upload_too_large", "The uploaded file exceeds the size limit.")
    kind = validate_file(name, raw)
    digest = sha256(raw).hexdigest()
    fingerprint = sha256(f"{document}\n{name}\n{digest}".encode()).hexdigest()
    result = cloud.rpc(
        actor,
        "reserve",
        key=key,
        document=document,
        kind=kind,
        digest=digest,
        fingerprint=fingerprint,
        name=name,
        size=len(raw),
        quota=cloud.config.vault_quota_bytes,
    )
    if not result["duplicate"]:
        try:
            cloud.blob(actor, result["revision_id"], "POST", raw)
        except JobError:
            # A timeout can occur after storage accepted the bytes. Keep the
            # reservation for reconciliation if removing those bytes also fails.
            cloud.blob(actor, result["revision_id"], "DELETE")
            cloud.rpc(actor, "abort", job=result["id"])
            raise
        try:
            cloud.rpc(actor, "uploaded", job=result["id"])
        except JobError as exc:
            # Revocation can win while object storage is still accepting bytes.
            if exc.code == "missing":
                cloud.blob(actor, result["revision_id"], "DELETE")
            raise
        result["stage"] = "queued"
    return result


def finish_purge(cloud: Cloud, actor: str, document: str, revisions: list[str]):
    # The database tombstone stays in place until Storage confirms every removal.
    # A retry must also accept an already-missing object after partial cleanup.
    for revision in revisions:
        cloud.blob(actor, revision, "DELETE")
    return cloud.rpc(actor, "maintenance_finish", document=document)


def purge(cloud: Cloud, actor: str, document: str):
    data = cloud.rpc(actor, "delete", document=document)
    try:
        return finish_purge(cloud, actor, document, [r["id"] for r in data["revisions"]])
    except JobError as exc:
        if exc.status in {429, 503}:
            # Access has already been revoked, so the caller must clear local copies.
            return {"stage": "deleting"}
        raise
