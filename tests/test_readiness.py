"""Operational readiness must follow real initialization, not acquisition or elapsed time."""

import json, tempfile, time, unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from core.config import Settings
from core.store import Store
from core.controller import Controller
from services.readiness import ReadinessGate, pledge_facts, QUEUED


class Host:
    def __init__(self, controller, activity):
        self.session_id = activity["session_id"]
        self.closed = False
        self.messages = []

    def send(self, message):
        self.messages.append(message)

    def close(self):
        self.closed = True


class ReadinessTests(unittest.TestCase):
    def test_elapsed_time_never_creates_full_readiness(self):
        clock = [0.0]
        gate = ReadinessGate(5.0, lambda: clock[0])
        self.assertEqual(
            gate.update(False, False, ["camera"])["status"], "INITIALIZING"
        )
        clock[0] = 500
        self.assertIsNone(gate.update(False, False, ["camera"]))
        self.assertFalse(gate.last["ready"])
        self.assertEqual(gate.update(False, True, ["identity"])["status"], "DEGRADED")
        self.assertFalse(gate.last["ready"])
        self.assertEqual(gate.update(True, True, [])["status"], "READY")
        clock[0] = 501
        loss = gate.update(False, True, ["processing"])
        self.assertEqual(loss["status"], "DEGRADED")
        self.assertIn("operational_readiness_lost", loss["reasons"])
        early = ReadinessGate(50.0, lambda: clock[0])
        early.update(True, True, [])
        clock[0] += 1
        self.assertEqual(
            early.update(False, True, ["processing"])["status"], "DEGRADED"
        )
        self.assertEqual(gate.update(False, False, ["camera"])["status"], "UNAVAILABLE")

    def test_camera_connection_does_not_prove_gallery_or_positions(self):
        w = Obj(
            grabber=Obj(connected=True, frame=object(), ts=100.0),
            model=object(),
            last_processed_at=100.0,
            mode="ARMING",
            tracks=[],
            id_model=Obj(ready=False, labels=[]),
            continuous_monitor=Obj(
                detector=object(),
                classifier=object(),
                model_error=None,
                box_trigger=Obj(hands=object(), hand_error=None),
            ),
            stone=Obj(model=object()),
        )
        ready, monitoring, reasons = pledge_facts(w, "purity", 2.5, now=100.0)
        self.assertFalse(ready)
        self.assertTrue(monitoring)
        w.mode = "LOCKED"
        w.tracks = [Obj(id=7, pos=[20.0, 30.0])]
        self.assertFalse(pledge_facts(w, "purity", 2.5, 100.0)[0])
        w.id_model = Obj(ready=True, labels=[7])
        self.assertTrue(pledge_facts(w, "purity", 2.5, 100.0)[0])
        w.continuous_monitor.box_trigger.hand_error = "Unavailable"
        self.assertFalse(pledge_facts(w, "purity", 2.5, 100.0)[0])
        w.continuous_monitor.box_trigger.hand_error = None
        w.tracks[0].pos = [float("nan"), 30.0]
        self.assertFalse(pledge_facts(w, "purity", 2.5, 100.0)[0])
        w.tracks[0].pos = [20.0, 30.0]
        self.assertFalse(pledge_facts(w, "purity", 2.5, now=110.0)[0])

    def test_historical_uncertainty_is_not_hidden_by_initialized_gallery(self):
        tracker = Obj(
            model=object(),
            mode="LOCKED",
            tracks=[Obj(id=7, pos=[20.0, 30.0])],
            id_model=Obj(ready=True, labels=[7]),
            uncertain_ids={7},
        )
        w = Obj(
            grabber=Obj(connected=True, frame=object(), ts=100.0),
            last_processed_at=100.0,
            tracker=tracker,
            flow=object(),
        )
        ready, monitoring, reasons = pledge_facts(w, "packet", 2.5, 100.0)
        self.assertFalse(ready)
        self.assertTrue(monitoring)
        self.assertIn("historical_identity_uncertain", reasons)
        tracker.model = None
        ready, monitoring, reasons = pledge_facts(w, "packet", 2.5, 100.0)
        self.assertFalse(ready)
        self.assertTrue(monitoring)
        self.assertIn("tracking_model_unavailable", reasons)

    def test_lcd_leds_and_uncertainty_audit_are_separate_from_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Store(Path(temporary) / "queue.sqlite")
            self.addCleanup(store.close)
            c = Controller(
                store, Settings(runtime=Path(temporary), enabled=("purity",)), Host
            )
            c.enqueue("DEMO", ["purity"])
            s = c.state()
            self.assertEqual(s["instruction"], QUEUED["purity"])
            self.assertFalse(s["leds"]["ready"])
            self.assertTrue(s["controls"]["start"])
            c.command("start", "START")
            host = next(iter(c.hosts.values()))
            aid = c.active["attempt_id"]
            c.engine_event(host, dict(event="running", attempt_id=aid))
            self.assertFalse(c.state()["leds"]["ready"])
            self.assertIn("DO NOT MOVE", c.state()["instruction"])
            self.assertTrue(c.state()["leds"]["blink"])
            for status in ("DEGRADED", "READY"):
                c.engine_event(
                    host,
                    dict(
                        event="readiness",
                        attempt_id=aid,
                        status=status,
                        ready=status == "READY",
                        degraded=status == "DEGRADED",
                        reasons=(
                            ["identity_initialization_timeout"]
                            if status == "DEGRADED"
                            else []
                        ),
                    ),
                )
                self.assertEqual(c.state()["leds"]["ready"], status == "READY")
            self.assertEqual(c.state()["instruction"], "READY - PROCEED")
            row = store.rows("SELECT * FROM attempts")[0]
            manifest = json.loads(Path(row["manifest"]).read_text())
            self.assertEqual(manifest["evidence_status"], "NOT_VERIFIED")
            self.assertEqual(
                [e["status"] for e in manifest["operational_readiness_events"]],
                ["DEGRADED", "READY"],
            )
            # Old attempt events cannot change operational status during STOP.
            c.command("stop", "STOP")
            c.engine_event(
                host,
                dict(
                    event="readiness",
                    attempt_id=aid,
                    status="DEGRADED",
                    ready=False,
                    degraded=True,
                ),
            )
            self.assertEqual(c.active["readiness"]["status"], "READY")

    def test_queued_preload_does_not_allocate_attempt_or_camera_ownership(self):
        class PreloadHost(Host):
            supports_prepare = True

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = Store(root / "queue.sqlite")
            self.addCleanup(store.close)
            c = Controller(
                store, Settings(runtime=root, enabled=("purity",)), PreloadHost
            )
            c.enqueue("DEMO", ["purity"])
            c._prepare_next()
            c._prepare_next()
            host = next(iter(c.hosts.values()))
            self.assertEqual(host.messages, [dict(command="PREPARE", engine="purity")])
            self.assertEqual(store.rows("SELECT * FROM attempts"), [])
            self.assertFalse((root / "sessions").exists())
            c.command("start", "START")
            self.assertIs(c.hosts[c.active["session_id"]], host)
            self.assertEqual(host.messages[-1]["command"], "START")

    def test_preload_failure_does_not_interrupt_an_unstarted_linked_pledge(self):
        class PreloadHost(Host):
            supports_prepare = True

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = Store(root / "queue.sqlite")
            self.addCleanup(store.close)
            c = Controller(
                store, Settings(runtime=root, enabled=("purity", "packet")), PreloadHost
            )
            c.enqueue("DEMO", ["purity", "packet"])
            c._prepare_next()
            host = next(iter(c.hosts.values()))
            c.engine_event(host, dict(event="host_exit", exit_code=1))
            self.assertEqual(
                [a["status"] for a in store.queue()], ["PENDING", "PENDING"]
            )
            c._prepare_next()
            self.assertEqual(c.hosts, {})

    def test_initialization_timeout_is_configurable_and_positive(self):
        with self.assertRaises(ValueError):
            Settings.load(initialization_timeout=0)

    def test_closing_preload_still_counts_until_native_process_exits(self):
        class PreloadHost(Host):
            supports_prepare = True

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = Store(root / "queue.sqlite")
            self.addCleanup(store.close)
            c = Controller(
                store,
                Settings(runtime=root, enabled=("purity",), max_hosts=1),
                PreloadHost,
            )
            c.enqueue("DEMO", ["purity"])
            closing = Obj(closed=True, process=Obj(poll=lambda: None))

            # A hashable stand-in for a still-draining model preparation host.
            class Closing:
                closed = True
                process = closing.process

            c.all_hosts.add(Closing())
            c._prepare_next()
            self.assertEqual(c.hosts, {})
            self.assertFalse(c.state()["controls"]["start"])


class SurveillanceReadinessTests(unittest.TestCase):
    def test_actual_recording_can_enter_degraded_without_identity_timer(self):
        from services.readiness import surveillance_operational

        worker = Obj(
            model=object(),
            grabber=Obj(connected=True, frame=object(), ts=100),
            last_processed_at=100,
            continuous_monitor=Obj(
                geometry_manager=object(),
                last_ts=100,
                journal=Obj(closed=False, last_persisted_at=100),
            ),
        )
        self.assertTrue(surveillance_operational(worker, 2.5, 100))
        gate = ReadinessGate(45, lambda: 0)
        result = gate.update(
            False, True, ["jewel_identity_pending"], degraded_operational=True
        )
        self.assertEqual("DEGRADED", result["status"])
        self.assertFalse(result["ready"])
        self.assertNotIn("initialization_timeout", result["reasons"])

    def test_camera_connection_without_written_or_processed_frames_is_not_ready(self):
        from services.readiness import surveillance_operational

        worker = Obj(
            model=object(),
            grabber=Obj(connected=True, frame=object(), ts=100),
            last_processed_at=100,
            continuous_monitor=Obj(
                geometry_manager=object(),
                last_ts=100,
                journal=Obj(closed=False, last_persisted_at=None),
            ),
        )
        self.assertFalse(surveillance_operational(worker, 2.5, 100))
        worker.continuous_monitor.journal.last_persisted_at = 90
        self.assertFalse(surveillance_operational(worker, 2.5, 100))
