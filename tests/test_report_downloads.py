"""Authenticated final-report delivery and portable video packages."""

import io
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

if any(importlib.util.find_spec(name) is None for name in ("fastapi", "pypdf")):
    raise unittest.SkipTest("Run download tests with the controller interpreter")

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas
from backend.api import create_app
from core.config import Settings
from core.controller import Controller
from core.store import Store, now, uid
from services.evidence import attempt_directory, publish
from services.jobs import DurablePublisher
from services.report_downloads import ReportDownloads, PackageBusy
from services.reporting import validate_links
from test_production_core import FakeHost


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = Store(self.root / "queue.sqlite")
        self.addCleanup(self.store.close)
        self.settings = Settings(
            runtime=self.root, enabled=("purity", "packet", "releasing")
        )
        self.controller = Controller(self.store, self.settings, FakeHost)
        self.client = TestClient(
            create_app(self.controller), base_url="http://localhost"
        )
        self.addCleanup(self.client.close)
        self.publisher = DurablePublisher(self.store, self.root)
        self.addCleanup(self.publisher.stop)
        self.downloads = ReportDownloads(self.store, self.root)

    def enqueue(self, engines):
        self.store.enqueue("TEST", engines)
        return self.store.queue()

    def complete(self, activity, ordinal=1):
        aid = uid("attempt")
        directory = attempt_directory(self.root, activity, aid)
        directory.mkdir(parents=True)
        source = directory / "original.pdf"
        (directory / "rubbing clip.avi").write_bytes(
            b"fixture video, not a playable recording"
        )
        pdf = canvas.Canvas(str(source))
        pdf.drawString(40, 740, "Original engine report")
        pdf.linkURL("rubbing%20clip.avi", (40, 700, 150, 720), relative=0)
        pdf.save()
        event = dict(
            source_reports=[
                dict(path=str(source), start_page=0, role=activity["engine"])
            ]
        )
        manifest = directory / "activity.json"
        publish(
            manifest,
            dict(
                activity=activity,
                attempt_id=aid,
                workflow_status="COMPLETED",
                evidence_status="INCOMPLETE",
                engine_result=event,
            ),
        )
        with self.store.transaction() as db:
            db.execute(
                "INSERT INTO attempts(id,activity_id,ordinal,status,started,manifest) VALUES(?,?,?,?,?,?)",
                (aid, activity["id"], ordinal, "COMPLETED", now(), str(manifest)),
            )
            db.execute(
                "UPDATE activities SET status='COMPLETED' WHERE id=?", (activity["id"],)
            )
        self.publisher.submit(aid, event)
        return directory

    def queue(self):
        return self.client.get("/api/state").json()["queue"]

    def test_final_names_and_pdf_bytes_all_standalone_engines(self):
        for engine, name in [
            ("purity", "Purity_Report.pdf"),
            ("packet", "Sealing_Report.pdf"),
            ("releasing", "Release_Report.pdf"),
        ]:
            with self.subTest(engine=engine):
                self.store.enqueue("TEST-" + engine, [engine])
                activity = self.store.queue()[-1]
                self.complete(activity)
                metadata = self.queue()[-1]["report"]
                self.assertEqual(metadata["status"], "AVAILABLE")
                self.assertTrue(metadata["filename"].endswith(name))
                response = self.client.get(metadata["pdf_url"])
                _, source = self.downloads.final(activity["session_id"])
                self.assertEqual(response.content, source.read_bytes())
                self.assertEqual(response.headers["content-type"], "application/pdf")
                self.assertIn("attachment;", response.headers["content-disposition"])
                self.assertNotIn(str(self.root), json.dumps(self.queue()))

    def test_combined_waits_then_both_rows_share_one_pledge(self):
        purity, sealing = self.enqueue(["purity", "packet"])
        self.complete(purity)
        self.assertEqual(self.queue()[0]["report"]["status"], "PREPARING")
        self.assertEqual(
            self.client.get(
                "/api/reports/" + purity["session_id"] + "/pdf"
            ).status_code,
            409,
        )
        self.complete(sealing)
        first, second = self.queue()
        self.assertEqual(first["report"], second["report"])
        self.assertEqual(first["report"]["filename"], "TEST_Pledge_Report.pdf")

    def test_pending_failure_and_missing_file_do_not_offer_download(self):
        activity = self.enqueue(["purity"])[0]
        self.assertEqual(self.queue()[0]["report"]["status"], "NONE")
        self.assertEqual(self.client.get("/api/reports/unknown/pdf").status_code, 404)
        self.complete(activity)
        _, report = self.downloads.final(activity["session_id"])
        report.unlink()
        self.assertEqual(self.queue()[0]["report"]["status"], "UNAVAILABLE")
        self.assertEqual(
            self.client.get(
                "/api/reports/" + activity["session_id"] + "/pdf"
            ).status_code,
            404,
        )
        with self.store.transaction() as db:
            db.execute("UPDATE session_reports SET status='ERROR'")
        self.assertEqual(self.queue()[0]["report"]["status"], "UNAVAILABLE")

    def test_reset_and_newer_attempt_cannot_download_old_report(self):
        activity = self.enqueue(["purity"])[0]
        self.complete(activity)
        url = self.queue()[0]["report"]["pdf_url"]
        with self.store.transaction() as db:
            db.execute("UPDATE activities SET status='PENDING'")
        self.assertNotEqual(self.client.get(url).status_code, 200)
        self.assertEqual(self.queue()[0]["report"]["status"], "NONE")
        self.complete(activity, ordinal=2)
        # Simulate retained prior publication metadata during replacement finalization.
        record = self.store.rows("SELECT * FROM session_reports")[0]
        detail = json.loads(record["detail"])
        detail["attempts"][0]["id"] = "old-attempt"
        with self.store.transaction() as db:
            db.execute("UPDATE session_reports SET detail=?", (json.dumps(detail),))
        self.assertEqual(self.client.get(url).status_code, 409)

    def test_downloads_require_auth_and_reject_cross_origin(self):
        self.settings.token = "secret"
        secure = TestClient(create_app(self.controller), base_url="http://localhost")
        self.addCleanup(secure.close)
        activity = self.enqueue(["purity"])[0]
        self.complete(activity)
        for suffix in ("pdf", "package"):
            url = "/api/reports/" + activity["session_id"] + "/" + suffix
            self.assertEqual(secure.get(url).status_code, 401)
            self.assertEqual(
                secure.get(
                    url,
                    headers={
                        "Authorization": "Bearer secret",
                        "Origin": "https://other.example",
                    },
                ).status_code,
                403,
            )
            self.assertEqual(
                secure.get(url, headers={"Authorization": "Bearer secret"}).status_code,
                200,
            )

    def test_registered_external_path_and_symlink_denied(self):
        activity = self.enqueue(["purity"])[0]
        self.complete(activity)
        _, report = self.downloads.final(activity["session_id"])
        outside = self.root / "private" / report.name
        outside.parent.mkdir()
        outside.write_bytes(report.read_bytes())
        report.unlink()
        report.symlink_to(outside)
        self.assertEqual(self.queue()[0]["report"]["status"], "UNAVAILABLE")
        self.assertEqual(
            self.client.get(
                "/api/reports/" + activity["session_id"] + "/pdf"
            ).status_code,
            404,
        )

    def test_zip_links_survive_extraction_elsewhere_and_cache_reuses_build(self):
        activity = self.enqueue(["purity"])[0]
        directory = self.complete(activity)
        metadata = self.queue()[0]["report"]
        response = self.client.get(metadata["package_url"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/zip")
        relocated = self.root / "another-computer"
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(relocated)
        links = validate_links(relocated / "Purity_Report.pdf", relocated)
        self.assertTrue(links and all(x["exists"] for x in links))
        self.assertTrue(all(Path(x["target"]).is_relative_to(relocated) for x in links))
        self.assertEqual(len(list(relocated.rglob("*.avi"))), 1)
        self.assertEqual(
            next(relocated.rglob("*.avi")).read_bytes(),
            (directory / "rubbing clip.avi").read_bytes(),
        )
        with patch(
            "services.report_downloads.export_report",
            side_effect=AssertionError("cache should be reused"),
        ):
            self.assertEqual(
                self.client.get(metadata["package_url"]).content, response.content
            )

    def test_bounded_build_and_failed_export_leave_no_partial_zip(self):
        activity = self.enqueue(["purity"])[0]
        self.complete(activity)
        with self.downloads.package_lock:
            with self.assertRaises(PackageBusy):
                self.downloads.package(activity["session_id"])
        with patch(
            "services.report_downloads.export_report",
            side_effect=OSError("disk failure"),
        ):
            response = self.client.get(self.queue()[0]["report"]["package_url"])
        self.assertEqual(response.status_code, 409)
        self.assertFalse(list((self.root / "downloads").rglob("*.zip")))
        self.assertFalse(list((self.root / "downloads").rglob(".package-*")))
        self.assertEqual(
            self.client.get(self.queue()[0]["report"]["pdf_url"]).status_code, 200
        )
