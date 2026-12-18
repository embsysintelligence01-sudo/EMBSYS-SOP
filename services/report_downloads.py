"""Downloads of registered final publications, never arbitrary runtime files."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import zipfile

from services.report_export import export_report

FINAL_NAMES = frozenset(
    (
        "Purity_Report.pdf",
        "Sealing_Report.pdf",
        "Pledge_Report.pdf",
        "Release_Report.pdf",
    )
)
TERMINAL = frozenset(("COMPLETED", "INTERRUPTED", "ERROR"))


class PackageBusy(RuntimeError):
    pass


class ReportDownloads:
    def __init__(self, store, runtime):
        self.store = store
        self.runtime = Path(runtime).resolve()
        self.package_lock = threading.Lock()

    def _publication(self, rows, record):
        if not any(row["status"] in TERMINAL for row in rows):
            return {"status": "NONE"}, None
        if record is None or record["status"] != "COMPLETED":
            return {
                "status": (
                    "UNAVAILABLE"
                    if record and record["status"] == "ERROR"
                    else "PREPARING"
                )
            }, None
        if any(row["status"] not in TERMINAL for row in rows):
            return {"status": "PREPARING"}, None
        try:
            detail = json.loads(record["detail"])
            attempts = detail["attempts"]
            if {item["id"] for item in attempts} != {row["attempt_id"] for row in rows}:
                return {"status": "PREPARING"}, None
            path = Path(record["path"]).resolve()
            loan_root = (self.runtime / "sessions" / rows[0]["loan_id"]).resolve()
            roots = {Path(item["manifest"]).resolve().parents[2] for item in attempts}
            if (
                len(roots) != 1
                or not loan_root.is_relative_to(self.runtime / "sessions")
                or not path.is_relative_to(loan_root)
                or path.parent != next(iter(roots)) / "reports"
                or path.name not in FINAL_NAMES
                or not path.is_file()
            ):
                return {"status": "UNAVAILABLE"}, None
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return {"status": "UNAVAILABLE"}, None
        sid = rows[0]["session_id"]
        return (
            dict(
                status="AVAILABLE",
                filename=rows[0]["loan_id"] + "_" + path.name,
                pdf_url="/api/reports/" + sid + "/pdf",
                package_url="/api/reports/" + sid + "/package",
            ),
            path,
        )

    def catalog(self, queue):
        groups = {}
        for row in queue:
            if row["status"] != "CANCELLED":
                groups.setdefault(row["session_id"], []).append(row)
        records = {
            row["session_id"]: row
            for row in self.store.rows(
                "SELECT session_id,status,path,detail FROM session_reports"
            )
        }
        return {
            sid: self._publication(rows, records.get(sid))[0]
            for sid, rows in groups.items()
        }

    def final(self, session_id):
        rows = [
            row
            for row in self.store.queue()
            if row["session_id"] == session_id and row["status"] != "CANCELLED"
        ]
        if not rows:
            raise FileNotFoundError("Report is not available")
        records = self.store.rows(
            "SELECT * FROM session_reports WHERE session_id=?", (session_id,)
        )
        metadata, path = self._publication(rows, records[0] if records else None)
        if path is None:
            if metadata["status"] == "PREPARING":
                raise PackageBusy("Report is still being finalized")
            raise FileNotFoundError("Report is not available")
        return metadata, path

    def package(self, session_id):
        metadata, report = self.final(session_id)
        digest = hashlib.sha256(report.read_bytes()).hexdigest()
        directory = (
            self.runtime / "downloads" / hashlib.sha256(session_id.encode()).hexdigest()
        )
        destination = directory / (digest + ".zip")
        filename = metadata["filename"].removesuffix(".pdf") + "_Evidence.zip"
        if destination.is_file():
            return destination, filename
        if not self.package_lock.acquire(blocking=False):
            raise PackageBusy(
                "An evidence package is being prepared. Please try again shortly."
            )
        try:
            if destination.is_file():
                return destination, filename
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".package-", dir=directory) as temp:
                stage = Path(temp)
                export_report(report, stage / "evidence-package")
                # The publication can change while a request is running. Never
                # cache a newer report under an older report's digest.
                if hashlib.sha256(report.read_bytes()).hexdigest() != digest:
                    raise PackageBusy("Report was updated. Please download again.")
                archive = stage / "download.zip"
                with zipfile.ZipFile(
                    archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True
                ) as output:
                    for source in sorted((stage / "evidence-package").rglob("*")):
                        if source.is_file():
                            output.write(
                                source,
                                source.relative_to(
                                    stage / "evidence-package"
                                ).as_posix(),
                            )
                with archive.open("rb") as stream:
                    os.fsync(stream.fileno())
                os.replace(archive, destination)
            # Only generated delivery caches are pruned; source evidence and
            # historical reports are never touched.
            for old in directory.glob("*.zip"):
                if old != destination:
                    old.unlink()
            return destination, filename
        finally:
            self.package_lock.release()
