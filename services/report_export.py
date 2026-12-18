"""Portable evidence export. Originals remain authoritative and are never moved."""

import hashlib, json, os, shutil, tempfile
from pathlib import Path
from urllib.parse import quote
from services.reporting import annotations, local_target, validate_links
from services.evidence import publish


def export_report(report, destination):
    from pypdf import PdfReader, PdfWriter

    report = Path(report).resolve()
    destination = Path(destination).resolve()
    root = report.parent.parent
    for parent in report.parents:
        if (parent / "session-report.json").is_file():
            root = parent.parent
            break
    if destination.exists():
        raise FileExistsError("Export destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".evidence-export-", dir=destination.parent))
    try:
        # Follow explicit local link targets only; never scan folders for reports.
        mapping = {report: Path(report.name)}
        todo = [report]
        processed = set()
        while todo:
            source = todo.pop()
            if source in processed:
                continue
            processed.add(source)
            if source.suffix.lower() != ".pdf":
                continue
            for page in PdfReader(source).pages:
                for _, _, uri in annotations(page):
                    target = local_target(uri, source.parent)
                    if target is None:
                        continue
                    if not target.is_relative_to(root):
                        raise ValueError("Export link outside logical session")
                    if not target.is_file():
                        raise FileNotFoundError(str(target))
                    if target not in mapping:
                        mapping[target] = Path("evidence") / target.relative_to(root)
                        todo.append(target)
        for source, relative in mapping.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix.lower() != ".pdf":
                shutil.copy2(source, target)
                continue
            reader = PdfReader(source)
            writer = PdfWriter()
            writer.append(reader)
            try:
                from pypdf.generic import NameObject, TextStringObject

                for page in writer.pages:
                    for _, action, uri in annotations(page):
                        linked = local_target(uri, source.parent)
                        if linked is not None:
                            rel = Path(
                                os.path.relpath(stage / mapping[linked], target.parent)
                            ).as_posix()
                            action[NameObject("/URI")] = TextStringObject(
                                quote(rel, safe="/.-_~")
                            )
                with target.open("wb") as stream:
                    writer.write(stream)
                    stream.flush()
                    os.fsync(stream.fileno())
            finally:
                writer.close()
        for relative in mapping.values():
            if relative.suffix.lower() == ".pdf":
                links = validate_links(stage / relative, stage)
                if any(not x["exists"] for x in links):
                    raise ValueError("Export contains broken links")
        files = [
            dict(
                path=p.as_posix(),
                bytes=(stage / p).stat().st_size,
                sha256=hashlib.sha256((stage / p).read_bytes()).hexdigest(),
            )
            for p in mapping.values()
        ]
        publish(
            stage / "package.json",
            dict(
                report=report.name,
                files=files,
                source_report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
            ),
        )
        (stage / "README.txt").write_text(
            "Open "
            + report.name
            + " in a PDF viewer that supports local video links. Keep the evidence folder beside this PDF. The media player must support the original codecs. Missing evidence is not verified.\n"
        )
        os.replace(stage, destination)
        return destination / report.name
    finally:
        if stage.exists():
            shutil.rmtree(stage)
