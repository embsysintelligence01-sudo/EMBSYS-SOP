"""Session publication invariants, original pages and portable evidence links."""

import hashlib, importlib.util, json, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch

if importlib.util.find_spec("pypdf") is None:
    raise unittest.SkipTest("Run with the controller interpreter")
from pypdf import PdfReader
from reportlab.pdfgen import canvas
from core.store import Store, now, uid
from services.evidence import publish, attempt_directory
from services.jobs import DurablePublisher
from services.reporting import validate_links


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = Store(self.root / "queue.sqlite")
        self.publisher = DurablePublisher(self.store, self.root)

    def tearDown(self):
        self.publisher.stop()
        self.store.close()
        self.temp.cleanup()

    def attempt(
        self, activity, status="COMPLETED", ordinal=1, missing=False, link=False
    ):
        aid = uid("attempt")
        directory = attempt_directory(self.root, activity, aid)
        directory.mkdir(parents=True)
        primary = directory / "original.pdf"
        if not missing:
            c = canvas.Canvas(str(primary))
            c.drawString(40, 740, "ORIGINAL " + activity["engine"])
            if link:
                (directory / "rubbing clip.avi").write_bytes(b"fixture video")
                c.linkURL("rubbing%20clip.avi", (40, 700, 150, 720), relative=0)
            c.showPage()
            c.drawString(40, 740, "EVIDENCE " + activity["engine"])
            c.save()
        manifest = directory / "activity.json"
        event = dict(
            source_reports=[
                dict(path=str(primary), start_page=0, role=activity["engine"])
            ]
        )
        publish(
            manifest,
            dict(
                activity=activity,
                attempt_id=aid,
                workflow_status=status,
                evidence_status="INCOMPLETE",
                engine_result=event,
            ),
        )
        with self.store.transaction() as db:
            db.execute(
                "INSERT INTO attempts(id,activity_id,ordinal,status,started,manifest) VALUES(?,?,?,?,?,?)",
                (aid, activity["id"], ordinal, status, now(), str(manifest)),
            )
            db.execute(
                "UPDATE activities SET status=? WHERE id=?", (status, activity["id"])
            )
        return aid, manifest, primary, event

    def activity(self, engines):
        self.store.enqueue("TEST", engines)
        return self.store.queue()

    def state(self):
        return self.store.rows("SELECT * FROM session_reports")[0]

    def test_standalone_names_pages_and_source_bytes_unchanged(self):
        for engine, name in [
            ("purity", "Purity_Report.pdf"),
            ("packet", "Sealing_Report.pdf"),
            ("releasing", "Release_Report.pdf"),
        ]:
            with self.subTest(engine=engine):
                self.store.enqueue("TEST-" + engine, [engine])
                a = self.store.queue()[-1]
                aid, manifest, source, event = self.attempt(a, link=True)
                original = source.read_bytes()
                self.publisher.submit(aid, event)
                m = json.loads(manifest.read_text())
                final = Path(m["session_report"]["path"])
                self.assertEqual(final.name, name)
                self.assertEqual(len(PdfReader(final).pages), 3)
                self.assertEqual(source.read_bytes(), original)
                for index, page in enumerate(PdfReader(source).pages):
                    output = PdfReader(final).pages[index + 1]
                    self.assertEqual(
                        page.get_contents().get_data(), output.get_contents().get_data()
                    )
                    self.assertEqual(page.mediabox, output.mediabox)
                links = validate_links(final, self.root)
                self.assertTrue(links and all(link["exists"] for link in links))
                self.assertTrue(
                    all(not link["uri"].startswith("file:") for link in links)
                )
                self.assertFalse((manifest.parent / "reports").exists())

    def test_combined_waits_in_either_completion_order_and_has_one_final(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                batch = self.store.enqueue("PAIR" + str(reverse), ["purity", "packet"])
                activities = [
                    a
                    for a in self.store.queue()
                    if a["session_id"] == batch["session_id"]
                ]
                attempts = [self.attempt(a) for a in activities]
                first, last = (1, 0) if reverse else (0, 1)
                self.publisher.submit(attempts[first][0], attempts[first][3])
                row = self.store.rows(
                    "SELECT * FROM session_reports WHERE session_id=?",
                    (batch["session_id"],),
                )[0]
                self.assertEqual(row["status"], "WAITING_SOURCES")
                self.assertIsNone(row["path"])
                # Duplicate source reference is deliberately supplied; it is attached once.
                event = attempts[last][3]
                event["source_reports"] *= 2
                self.publisher.submit(attempts[last][0], event)
                row = self.store.rows(
                    "SELECT * FROM session_reports WHERE session_id=?",
                    (batch["session_id"],),
                )[0]
                self.assertEqual(row["status"], "COMPLETED", row)
                report = Path(row["path"])
                pages = PdfReader(report).pages
                self.assertEqual(report.name, "Pledge_Report.pdf")
                self.assertEqual(len(pages), 5)
                self.assertIn("ORIGINAL purity", pages[1].extract_text())
                self.assertIn("ORIGINAL packet", pages[3].extract_text())
                self.assertEqual(len(list(report.parent.glob("*.pdf"))), 1)
                self.assertEqual(
                    len(
                        self.store.rows(
                            "SELECT * FROM jobs WHERE id=?",
                            ("session-report-" + batch["session_id"],),
                        )
                    ),
                    1,
                )
                self.assertEqual(
                    json.loads(attempts[0][1].read_text())["session_report"]["path"],
                    json.loads(attempts[1][1].read_text())["session_report"]["path"],
                )

    def test_duplicate_submission_does_not_rewrite_pdf(self):
        aid, manifest, source, event = self.attempt(self.activity(["purity"])[0])
        self.publisher.submit(aid, event)
        final = Path(self.state()["path"])
        stamp = final.stat().st_mtime_ns
        self.publisher.submit(aid, event)
        self.assertEqual(final.stat().st_mtime_ns, stamp)
        self.assertEqual(len(self.store.rows("SELECT * FROM jobs")), 1)

    def test_missing_source_bounded_retries_and_explicit_recovery(self):
        aid, manifest, source, event = self.attempt(
            self.activity(["packet"])[0], missing=True
        )
        job = self.publisher.submit(aid, event)
        for _ in range(5):
            self.publisher.execute(job)
        self.assertEqual(self.state()["status"], "ERROR")
        self.assertEqual(self.state()["retries"], 3)
        self.assertEqual(
            json.loads(manifest.read_text())["evidence_status"], "INCOMPLETE"
        )
        c = canvas.Canvas(str(source))
        c.drawString(40, 740, "Recovered original")
        c.save()
        self.publisher.retry(self.state()["session_id"])
        self.assertEqual(self.state()["status"], "COMPLETED")

    def test_atomic_failure_keeps_prior_report_then_retry(self):
        activity = self.activity(["purity"])[0]
        aid, manifest, source, event = self.attempt(activity)
        self.publisher.submit(aid, event)
        original = Path(self.state()["path"]).read_bytes()
        aid2, manifest2, source2, event2 = self.attempt(activity, ordinal=2)
        with patch(
            "services.reporting.build_session_pdf",
            side_effect=OSError("disk publication failure"),
        ):
            self.publisher.submit(aid2, event2)
        self.assertEqual(Path(self.state()["path"]).read_bytes(), original)
        self.publisher.retry(self.state()["session_id"])
        self.assertEqual(self.state()["status"], "COMPLETED")
        historic = json.loads(manifest.read_text())["session_report"]
        self.assertEqual(historic["status"], "ARCHIVED")
        self.assertEqual(Path(historic["path"]).read_bytes(), original)

    def test_restart_recovers_queued_publication_and_does_not_duplicate(self):
        aid, manifest, source, event = self.attempt(
            self.activity(["purity"])[0], status="INTERRUPTED"
        )
        from services.jobs import register_source

        register_source(self.store, aid, event)
        self.store.recover()
        self.publisher.start()
        until = time.monotonic() + 5
        while time.monotonic() < until and self.state()["status"] != "COMPLETED":
            time.sleep(0.02)
        self.assertEqual(self.state()["status"], "COMPLETED", self.state())
        self.assertEqual(
            json.loads(manifest.read_text())["evidence_status"], "INCOMPLETE"
        )
        self.assertEqual(len(self.store.rows("SELECT * FROM jobs")), 1)

    def test_pending_reset_attempt_never_publishes_old_attempt_as_final(self):
        activity = self.activity(["purity"])[0]
        aid, manifest, source, event = self.attempt(activity, status="INTERRUPTED")
        with self.store.transaction() as db:
            db.execute(
                "UPDATE activities SET status='PENDING' WHERE id=?", (activity["id"],)
            )
        self.publisher.submit(aid, event)
        self.assertEqual(self.state()["status"], "WAITING_SOURCES")
        aid2, manifest2, source2, event2 = self.attempt(activity, ordinal=2)
        self.publisher.submit(aid2, event2)
        self.assertEqual(self.state()["status"], "COMPLETED")
        self.assertEqual(json.loads(self.state()["detail"])["attempts"][0]["id"], aid2)

    def test_report_failure_does_not_block_next_loan_admission(self):
        aid, manifest, source, event = self.attempt(
            self.activity(["purity"])[0], missing=True
        )
        self.publisher.submit(aid, event)
        self.store.enqueue("NEXT", ["packet"])
        self.assertEqual(self.store.next_activity()["loan_id"], "NEXT")

    def test_publication_uses_explicit_refs_ignores_nested_pdf_fields(self):
        aid, manifest, source, event = self.attempt(self.activity(["packet"])[0])
        event["reports"] = {
            "jewels": [{"pdf": "missing-copy.pdf"}],
            "testing_session": {"report": "missing-purity-copy.pdf"},
        }
        self.publisher.submit(aid, event)
        self.assertEqual(self.state()["status"], "COMPLETED")

    def test_broken_video_link_fails_without_publishing_invalid_pdf(self):
        aid, manifest, source, event = self.attempt(
            self.activity(["purity"])[0], link=True
        )
        (source.parent / "rubbing clip.avi").unlink()
        self.publisher.submit(aid, event)
        self.assertEqual(self.state()["status"], "RETRY")
        self.assertIn("Linked evidence missing", self.state()["error"])
        self.assertFalse(list(source.parents[2].glob("reports/*.pdf")))

    def test_compact_evidence_pages_once_and_full_report_button_internal(self):
        aid, manifest, source, event = self.attempt(self.activity(["purity"])[0])
        detail = source.parent / "jewel-report.pdf"
        c = canvas.Canvas(str(detail))
        c.drawString(40, 740, "Repeated overview")
        c.showPage()
        c.drawString(40, 740, "Original detailed jewel evidence")
        c.save()
        c = canvas.Canvas(str(source))
        c.drawString(40, 740, "Session overview")
        c.linkURL("jewel-report.pdf", (40, 700, 150, 720), relative=0)
        c.save()
        ref = dict(path=str(detail), start_page=1, role="purity-evidence")
        event["source_reports"].extend([ref, ref])
        self.publisher.submit(aid, event)
        final = PdfReader(self.state()["path"])
        self.assertEqual(len(final.pages), 3)
        self.assertIn("Original detailed jewel evidence", final.pages[2].extract_text())
        action = final.pages[1]["/Annots"][0].get_object()["/A"]
        self.assertEqual(action["/S"], "/GoTo")
        self.assertNotIn("/URI", action)

    def test_export_keeps_working_links_after_moving_package(self):
        from services.report_export import export_report
        import shutil

        aid, manifest, source, event = self.attempt(
            self.activity(["purity"])[0], link=True
        )
        self.publisher.submit(aid, event)
        report = Path(self.state()["path"])
        original = report.read_bytes()
        package = self.root / "exports" / "package"
        export_report(report, package)
        moved = self.root / "different-computer" / "renamed-package"
        moved.parent.mkdir()
        shutil.move(str(package), moved)
        links = validate_links(moved / report.name, moved)
        self.assertTrue(links and all(x["exists"] for x in links))
        self.assertTrue(all(Path(x["target"]).is_relative_to(moved) for x in links))
        self.assertEqual(report.read_bytes(), original)
        self.assertEqual(len(list(moved.rglob("*.avi"))), 1)

    def test_second_source_arriving_during_wait_transition_is_not_lost(self):
        import threading

        activities = self.activity(["purity", "packet"])
        first = self.attempt(activities[0])
        second = self.attempt(activities[1])
        checked = threading.Event()
        release = threading.Event()
        original = self.publisher._attempts

        def paused(sid):
            selected = original(sid)
            if selected is None and not checked.is_set():
                checked.set()
                release.wait(3)
            return selected

        self.publisher.start()
        with patch.object(self.publisher, "_attempts", side_effect=paused):
            self.publisher.submit(first[0], first[3])
            self.assertTrue(checked.wait(2))
            self.publisher.submit(second[0], second[3])
            release.set()
            until = time.monotonic() + 5
            while time.monotonic() < until and self.state()["status"] != "COMPLETED":
                time.sleep(0.02)
        self.assertEqual(self.state()["status"], "COMPLETED", self.state())

    def test_summary_flags_original_report_review_without_rewriting_engine_status(self):
        aid, manifest, source, event = self.attempt(self.activity(["purity"])[0])
        data = json.loads(manifest.read_text())
        data["evidence_status"] = "VERIFIED"
        publish(manifest, data)
        c = canvas.Canvas(str(source))
        c.drawString(40, 740, "J1")
        c.drawString(40, 720, "REVIEW REQUIRED")
        c.save()
        self.publisher.submit(aid, event)
        text = PdfReader(self.state()["path"]).pages[0].extract_text()
        self.assertIn("Evidence: REVIEW_REQUIRED", text)
        self.assertIn("Original engine status: VERIFIED", text)
        self.assertEqual(
            json.loads(manifest.read_text())["evidence_status"], "VERIFIED"
        )

    def test_report_format_upgrade_republishes_from_retained_sources(self):
        from services.reporting import FORMAT_VERSION

        aid, manifest, source, event = self.attempt(self.activity(["purity"])[0])
        self.publisher.submit(aid, event)
        old = self.state()
        detail = json.loads(old["detail"])
        detail["format_version"] = 0
        with self.store.transaction() as db:
            db.execute(
                "UPDATE session_reports SET detail=?,digest='old-format' WHERE session_id=?",
                (json.dumps(detail), old["session_id"]),
            )
        self.publisher.start()
        until = time.monotonic() + 5
        while time.monotonic() < until:
            if (
                self.state()["status"] == "COMPLETED"
                and json.loads(self.state()["detail"]).get("format_version")
                == FORMAT_VERSION
            ):
                break
            time.sleep(0.02)
        self.assertEqual(
            json.loads(self.state()["detail"])["format_version"], FORMAT_VERSION
        )
        self.assertTrue(
            (
                Path(old["path"]).parent / "history/old-format" / Path(old["path"]).name
            ).is_file()
        )

    def test_historical_report_keeps_video_links_after_reset_publication(self):
        activity = self.activity(["purity"])[0]
        aid, manifest, source, event = self.attempt(activity, link=True)
        self.publisher.submit(aid, event)
        newer = self.attempt(activity, ordinal=2, link=True)
        self.publisher.submit(newer[0], newer[3])
        archived = Path(json.loads(manifest.read_text())["session_report"]["path"])
        self.assertTrue(all(x["exists"] for x in validate_links(archived, self.root)))
        from services.report_export import export_report

        exported = export_report(archived, self.root / "old-attempt-export")
        self.assertTrue(
            all(x["exists"] for x in validate_links(exported, exported.parent))
        )
