"""Source-preserving extraction. No cloud credentials, web clients or model dependencies."""

import re
from collections import Counter
from io import BytesIO
from itertools import groupby
from typing import Literal

from pydantic import BaseModel, ConfigDict

PARSER = "blocks-1"
MAX_CHARS = 2_000_000
MAX_BLOCKS = 24000


class ExtractionError(Exception):
    pass


class Block(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: int
    kind: Literal["text", "heading", "row", "note", "furniture"]
    raw: str
    heading: tuple[str, ...] = ()
    page: int | None = None
    printed: str | None = None
    box: tuple[float, float, float, float] | None = None
    line: int | None = None
    byte_start: int | None = None
    paragraph: int | None = None
    table: int | None = None
    row: int | None = None
    cells: tuple[str, ...] = ()
    speaker: str | None = None


class Extraction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    blocks: tuple[Block, ...]
    warnings: tuple[str, ...]
    pages: int
    pages_with_text: int
    parser: str = PARSER


class Reader:
    def __init__(self):
        self.blocks: list[Block] = []
        self.headings: list[str] = []
        self.warnings: list[str] = []
        self.chars = self.pages = self.covered = 0

    def add(self, raw: str, *, depth=0, **coords):
        if not raw.strip():
            return
        self.chars += len(raw)
        if self.chars > MAX_CHARS or len(self.blocks) >= MAX_BLOCKS or len(raw) > 100000:
            raise ExtractionError("extraction_limit")
        if "\x00" in raw:
            raise ExtractionError("invalid_text")
        kind = "text"
        if depth:
            self.headings = self.headings[: depth - 1] + [raw.strip().lstrip("# ").strip()[:240]]
            kind = "heading"
        elif coords.get("cells"):
            kind = "row"
        elif re.match(r"^\s*(?:notes?\s*(?:\d+[:.)]?|:)|\[\d+\]|\*+|footnote\b)", raw, re.IGNORECASE):
            kind = "note"
        speaker = re.match(r"^\s*([A-Za-z][\w .&'-]{0,60}):\s+", raw)
        self.blocks.append(
            Block(
                id=len(self.blocks),
                kind=kind,
                raw=raw,
                heading=tuple(self.headings),
                speaker=speaker.group(1) if speaker else None,
                **coords,
            )
        )

    def text(self, data: bytes):
        offset = 3 if data.startswith(b"\xef\xbb\xbf") else 0
        table = row = 0
        for line, original in enumerate(data.decode("utf-8-sig").splitlines(keepends=True), 1):
            raw = original.rstrip("\r\n")
            where = dict(line=line, byte_start=offset)
            offset += len(original.encode())
            match = re.match(r"^(#{1,6})\s", raw)
            stripped = raw.strip()
            delim = "\t" if "\t" in stripped else "|"
            if delim in stripped and not match:
                if row == 0:
                    table += 1
                row += 1
                cells = tuple(x.strip() for x in stripped.strip("|").split(delim))
                self.add(raw, cells=cells, table=table, row=row, **where)
            else:
                row = 0
                self.add(raw, depth=len(match[1]) if match else 0, **where)

    def docx(self, data: bytes):
        from docx import Document
        from docx.table import Table

        document = Document(BytesIO(data))
        number = table = 0
        for item in document.iter_inner_content():
            if isinstance(item, Table):
                table += 1
                for i, r in enumerate(item.rows, 1):
                    if len(r.cells) > 256:
                        raise ExtractionError("table_limit")
                    cells = (
                        ("",) * r.grid_cols_before
                        + tuple(c.text for c in r.cells)
                        + ("",) * r.grid_cols_after
                    )
                    self.add(" | ".join(cells), table=table, row=i, cells=cells)
            else:
                number += 1
                style = re.fullmatch(r"Heading ([1-9])", item.style.name if item.style else "")
                self.add(item.text, paragraph=number, depth=int(style[1]) if style else 0)
        if document.element.xpath(
            ".//w:del|.//w:ins|.//w:footnoteReference|.//w:drawing|.//w:commentReference"
        ):
            self.warnings.append("outside_body_or_tracked_content_excluded")

    def pdf(self, data: bytes, max_pages: int):
        import pdfplumber
        from pypdf import PdfReader

        catalog = PdfReader(BytesIO(data))
        if catalog.is_encrypted:
            raise ExtractionError("encrypted_pdf")
        self.pages = len(catalog.pages)
        if self.pages > max_pages:
            raise ExtractionError("page_limit")
        labels = catalog.page_labels if "/PageLabels" in catalog.trailer["/Root"] else []
        edges = {}
        with pdfplumber.open(BytesIO(data)) as doc:
            for page in doc.pages:
                num = page.page_number
                before = len(self.blocks)
                try:
                    label = labels[num - 1] if num <= len(labels) else None
                    tables = page.find_tables()
                    rows = []
                    for ti, table in enumerate(tables, 1):
                        for ri, values in enumerate(table.extract(), 1):
                            cells = tuple(v or "" for v in values)
                            box = table.rows[ri - 1].bbox
                            rows.append(
                                (
                                    box[1],
                                    box[0],
                                    " | ".join(cells),
                                    dict(table=ti, row=ri, cells=cells, box=box),
                                )
                            )
                    words = [
                        w
                        for w in page.extract_words()
                        if not any(
                            t.bbox[0] <= (w["x0"] + w["x1"]) / 2 <= t.bbox[2]
                            and t.bbox[1] <= (w["top"] + w["bottom"]) / 2 <= t.bbox[3]
                            for t in tables
                        )
                    ]
                    mid = page.width / 2
                    two_columns = (
                        not tables
                        and len(words) > 30
                        and sum(w["x0"] < mid - 10 and w["x1"] > mid + 10 for w in words) == 0
                        and sum(abs(w["x0"] - mid) < 9 or abs(w["x1"] - mid) < 9 for w in words) < 2
                        and min(sum(w["x1"] < mid for w in words), sum(w["x0"] > mid for w in words))
                        >= 12
                    )

                    def key(w, two_columns=two_columns, mid=mid):
                        return (int(two_columns and w["x0"] > mid), round(w["top"] / 3))

                    for (column, _), group in groupby(sorted(words, key=key), key=key):
                        line = sorted(group, key=lambda w: w["x0"])
                        box = (
                            line[0]["x0"],
                            min(w["top"] for w in line),
                            max(w["x1"] for w in line),
                            max(w["bottom"] for w in line),
                        )
                        rows.append(
                            (
                                box[1] + column * page.height,
                                box[0],
                                " ".join(w["text"] for w in line),
                                dict(box=box),
                            )
                        )
                    inline_row = 0
                    for _, __, raw, where in sorted(rows, key=lambda row: row[:2]):
                        if "cells" not in where and raw.count("|") >= 2:
                            inline_row += 1
                            where.update(
                                cells=tuple(c.strip() for c in raw.strip("|").split("|")),
                                table=len(tables) + 1,
                                row=inline_row,
                            )
                        self.add(raw, page=num, printed=label, **where)
                    if len(self.blocks) > before:
                        self.covered += 1
                        for b in (self.blocks[before], self.blocks[-1]):
                            if (
                                b.kind == "text"
                                and len(b.raw) < 120
                                and b.box
                                and (b.box[1] < page.height * 0.09 or b.box[3] > page.height * 0.93)
                            ):
                                edges[b.id] = b.raw
                    else:
                        reason = "needs_ocr" if page.images else "blank_or_unreadable"
                        self.warnings.append(f"{reason}:{num}")
                except ExtractionError:
                    raise
                except Exception:
                    self.warnings.append(f"page_error:{num}")
                finally:
                    page.close()
        counts = Counter(edges.values())
        for i, text in edges.items():
            if counts[text] >= max(3, self.pages * 0.6) and not re.search(r"\d", text):
                self.blocks[i] = self.blocks[i].model_copy(update={"kind": "furniture"})


def extract(kind: str, data: bytes, max_pages: int) -> Extraction:
    reader = Reader()
    try:
        if kind == "pdf":
            reader.pdf(data, max_pages)
        elif kind == "docx":
            reader.docx(data)
        elif kind in ("txt", "md"):
            reader.text(data)
        else:
            raise ExtractionError("unsupported_format")
    except ExtractionError:
        raise
    except Exception:
        raise ExtractionError("invalid_document") from None
    if not any(b.kind not in {"heading", "furniture"} for b in reader.blocks):
        raise ExtractionError(
            "needs_ocr"
            if any(w.startswith("needs_ocr") for w in reader.warnings)
            else "no_extractable_text"
        )
    return Extraction(
        blocks=tuple(reader.blocks),
        warnings=tuple(reader.warnings),
        pages=reader.pages,
        pages_with_text=reader.covered,
    )
