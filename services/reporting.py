"""Session cover in the existing navy/teal theme; original evidence pages untouched."""

from pathlib import Path
from io import BytesIO
from urllib.parse import urlsplit, unquote, quote
import hashlib, os, tempfile, re

FORMAT_VERSION = 3


def local_target(uri, parent):
    parts = urlsplit(str(uri))
    if parts.scheme and parts.scheme != "file":
        return None
    if str(uri).startswith("#"):
        return None
    if parts.netloc not in ("", "localhost"):
        raise ValueError("Remote file URI is not portable evidence")
    path = Path(unquote(parts.path))
    return (path if path.is_absolute() else Path(parent) / path).resolve()


def annotations(page):
    for reference in page.get("/Annots", []):
        annotation = reference.get_object()
        action = annotation.get("/A")
        if action is not None:
            action = action.get_object()
            if action.get("/URI") is not None:
                yield annotation, action, str(action["/URI"])


def cover_pdf(session, manifests, title):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    def clock(value):
        return (
            datetime.fromisoformat(value)
            .astimezone(ZoneInfo("Asia/Kolkata"))
            .strftime("%d %b %Y %H:%M:%S IST")
            if value
            else "Not recorded"
        )

    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.colors import HexColor, white
    from reportlab.platypus import Paragraph
    from reportlab.lib.styles import ParagraphStyle
    from xml.sax.saxutils import escape

    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4, pageCompression=1)
    w, h = A4
    navy = HexColor("#0c1c2b")
    teal = HexColor("#008b8b")
    ink = HexColor("#25384b")
    c.setTitle(title + " | " + session["loan_id"])
    c.setAuthor("EMBSYS SOP")
    c.setFillColor(navy)
    c.rect(0, h - 105, w, 105, fill=1, stroke=0)
    c.setFillColor(teal)
    c.rect(0, h - 108, w, 3, fill=1, stroke=0)

    def text(value, x, y, size=10, color=ink, bold=False, width=535):
        p = Paragraph(
            escape(str(value)),
            ParagraphStyle(
                "summary",
                fontName="Helvetica-Bold" if bold else "Helvetica",
                fontSize=size,
                leading=size * 1.4,
                textColor=color,
            ),
        )
        _, ph = p.wrap(width, 1000)
        p.drawOn(c, x, y - ph)
        return ph

    text("EMBSYS / SOP SESSION AUDIT", 28, h - 20, 10, white, True)
    text(title.replace("_", " ").removesuffix(".pdf"), 28, h - 43, 22, white, True)
    text(
        "Original engine evidence | Execution and evidence verification are separate",
        28,
        h - 80,
        8,
        white,
    )
    y = h - 135
    identity_rows = [
        ("Loan ID", session["loan_id"]),
        ("Session ID", session["id"]),
        ("Created", clock(session["created"])),
    ]
    if session.get("kind") == "release":
        identity_rows.append(
            ("Historical pledge", session.get("pledge_id") or session.get("linkage"))
        )
    for label, value in identity_rows:
        y -= text(label + ": " + str(value), 28, y, 10, bold=label == "Loan ID") + 9
    y -= 12
    for m in manifests:
        c.setFillColor(HexColor("#f3f6f9"))
        c.setStrokeColor(HexColor("#d6e1eb"))
        c.roundRect(28, y - 100, w - 56, 100, 8, fill=1, stroke=1)
        names = {
            "purity": "Purity Testing",
            "packet": "Packet Sealing",
            "releasing": "Packet Releasing",
        }
        a = m["activity"]
        text(names[a["engine"]], 40, y - 12, 12, teal, True)
        text(
            "Execution: "
            + m["workflow_status"]
            + " | Evidence: "
            + m.get("summary_evidence_status", m["evidence_status"]),
            40,
            y - 35,
            9,
            width=w - 80,
        )
        text("Attempt: " + m["attempt_id"], 40, y - 55, 8, width=w - 80)
        if m.get("source_audit_warning"):
            text(m["source_audit_warning"], 40, y - 90, 7, width=w - 80)
        text(
            "Started: "
            + clock(m.get("started"))
            + " | Ended: "
            + clock(m.get("ended")),
            40,
            y - 74,
            7,
            width=w - 80,
        )
        y -= 116
    text(
        "Missing, uncertain and interrupted evidence remains unverified. This audit is not physical loan or release authorization.",
        28,
        y - 6,
        9,
    )
    text(
        "Original report pages follow in workflow order. Video buttons open retained evidence; export the complete evidence package when sharing.",
        28,
        y - 50,
        9,
    )
    text("Loan " + session["loan_id"] + " | EMBSYS SOP", 28, 40, 8)
    c.save()
    buffer.seek(0)
    return buffer


def validate_links(pdf, allowed_root=None):
    from pypdf import PdfReader

    pdf = Path(pdf)
    links = []
    for index, page in enumerate(PdfReader(pdf).pages):
        for _, _, uri in annotations(page):
            target = local_target(uri, pdf.parent)
            if target is None:
                continue
            if allowed_root and not target.is_relative_to(Path(allowed_root).resolve()):
                raise ValueError("Evidence link outside allowed root: " + str(target))
            links.append(
                dict(
                    page=index + 1, uri=uri, target=str(target), exists=target.is_file()
                )
            )
    return links


def archive_pdf(source, destination, source_parent=None):
    """Keep historical pages while relocating their relative evidence links."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject, TextStringObject
    import shutil

    source, destination = Path(source), Path(destination)
    source_parent = Path(source_parent) if source_parent is not None else source.parent
    reader = PdfReader(source)
    local = [
        uri
        for page in reader.pages
        for _, _, uri in annotations(page)
        if local_target(uri, source_parent) is not None and not urlsplit(uri).scheme
    ]
    if not local:
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
        return
    writer = PdfWriter()
    writer.append(reader)
    fd, temporary = tempfile.mkstemp(
        prefix=".history-", suffix=".pdf", dir=destination.parent
    )
    try:
        for page in writer.pages:
            for _, action, uri in annotations(page):
                target = local_target(uri, source_parent)
                if target is not None:
                    action[NameObject("/URI")] = TextStringObject(
                        quote(
                            Path(
                                os.path.relpath(target, destination.parent)
                            ).as_posix(),
                            safe="/.-_~",
                        )
                    )
        with os.fdopen(fd, "wb") as stream:
            writer.write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if any(not link["exists"] for link in validate_links(temporary)):
            raise ValueError("Historical report relocation broke an evidence link")
        os.replace(temporary, destination)
    finally:
        writer.close()
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_session_pdf(destination, session, manifests, sources):
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import (
        NameObject,
        TextStringObject,
        DictionaryObject,
        ArrayObject,
    )

    destination = Path(destination)
    display_manifests = [dict(m) for m in manifests]
    # Preserve stored engine verification verbatim. A review warning already in
    # the original report must not disappear behind a cleaner cover status.
    for manifest in display_manifests:
        if (
            manifest["activity"]["engine"] == "purity"
            and manifest["evidence_status"] == "VERIFIED"
        ):
            texts = [
                "\n".join(
                    page.extract_text() or "" for page in PdfReader(ref["path"]).pages
                )
                for ref in sources
                if ref.get("role") == "purity"
            ]
            if any(re.search(r"\bJ\d+\??\s+REVIEW REQUIRED\b", text) for text in texts):
                manifest["summary_evidence_status"] = "REVIEW_REQUIRED"
                manifest["source_audit_warning"] = (
                    "Source report requires review. Original engine status: VERIFIED; retained for audit."
                )
    writer = PdfWriter()
    cover = PdfReader(cover_pdf(session, display_manifests, destination.name))
    writer.append(cover)
    mappings = {}
    offsets = []
    expected = len(cover.pages)
    dedup = set()
    included = []
    for ref in sources:
        source = Path(ref["path"]).resolve()
        start = ref.get("start_page", 0)
        key = (str(source), start)
        if key in dedup:
            continue
        dedup.add(key)
        reader = PdfReader(source)
        if start < 0 or start >= len(reader.pages):
            raise ValueError("Invalid source page selection: " + str(source))
        count = len(reader.pages) - start
        mappings[source] = expected
        writer.append(reader, pages=(start, len(reader.pages)))
        offsets.append((source, expected, count))
        expected += count
        included.append(dict(ref, pages=count, first_page=expected - count + 1))
    links = []
    for source, offset, count in offsets:
        for page in writer.pages[offset : offset + count]:
            for _, action, uri in annotations(page):
                target = local_target(uri, source.parent)
                if target is None:
                    continue
                if target in mappings:
                    action.clear()
                    action[NameObject("/S")] = NameObject("/GoTo")
                    action[NameObject("/D")] = ArrayObject(
                        [
                            writer.pages[mappings[target]].indirect_reference,
                            NameObject("/Fit"),
                        ]
                    )
                else:
                    if not target.is_relative_to(destination.parent.parent.resolve()):
                        raise ValueError(
                            "Evidence link outside logical session: " + str(target)
                        )
                    if not target.is_file():
                        raise FileNotFoundError(
                            "Linked evidence missing: " + str(target)
                        )
                    relative = Path(
                        os.path.relpath(target, destination.parent)
                    ).as_posix()
                    action[NameObject("/URI")] = TextStringObject(
                        quote(relative, safe="/.-_~")
                    )
                    links.append(
                        dict(source=str(source), target=str(target), relative=relative)
                    )
    fd, temporary = tempfile.mkstemp(
        prefix=".session-report-", suffix=".pdf", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            writer.write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if len(PdfReader(temporary).pages) != expected:
            raise ValueError("PDF page count mismatch")
        checked = validate_links(temporary)
        if any(not item["exists"] for item in checked):
            raise ValueError("Merged PDF has missing local evidence links")
        os.replace(temporary, destination)
        directory = os.open(destination.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        writer.close()
        if os.path.exists(temporary):
            os.unlink(temporary)
    return dict(
        format_version=FORMAT_VERSION,
        path=str(destination),
        pages=expected,
        bytes=destination.stat().st_size,
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        sources=included,
        links=links,
        summary_evidence=[
            dict(
                attempt_id=m["attempt_id"],
                engine_status=m["evidence_status"],
                displayed_status=m.get("summary_evidence_status", m["evidence_status"]),
                warning=m.get("source_audit_warning"),
            )
            for m in display_manifests
        ],
    )
