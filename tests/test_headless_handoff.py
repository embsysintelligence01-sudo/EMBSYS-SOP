"""Two-START uses existing handoff snapshots and the original TrackingBridge."""

import sys, unittest, tempfile, threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "engines/Jeweltracker/tests"),
    str(ROOT / "engines/Jeweltracker"),
    str(ROOT / "engines/Packetsealing_001"),
    str(ROOT),
]
from services.handoff import SurveillanceHandoff, recovered_handoff
from services.adapters import PledgeAdapter
import test_packet_stage as fixtures


class HeadlessHandoffTests(unittest.TestCase):
    def track(self):
        return fixtures.PacketStageTests().track(7)

    def test_freeze_final_results_and_uncertainty_without_widget(self):
        from PyQt5.QtCore import QCoreApplication

        app = QCoreApplication.instance() or QCoreApplication([])
        with tempfile.TemporaryDirectory() as directory:
            worker = SimpleNamespace(
                tracks=[self.track()],
                mode="LOCKED",
                lock=threading.Lock(),
                packet_capture_stopped=threading.Event(),
                isRunning=lambda: True,
                frame_wh=(640, 480),
                continuous_monitor=SimpleNamespace(
                    directory=directory, tests=[], finalization_errors=[]
                ),
                id_model=SimpleNamespace(
                    ready=True,
                    labels=[7],
                    index=SimpleNamespace(vecs=np.array([[0.1, 0.2]])),
                ),
            )
            with self.assertRaisesRegex(RuntimeError, "barrier"):
                SurveillanceHandoff(worker, directory)
            worker.packet_capture_stopped.set()
            context = SurveillanceHandoff(worker, directory)
            self.assertIs(context.payload()["worker"], worker)
            self.assertFalse(context.ready.is_set())
            self.assertEqual(context.testing["jewels"][0]["id"], 7)
            context.finish()
            self.assertTrue(context.ready.is_set())
            recovered = recovered_handoff(Path(directory) / "identity.json", 0, {}, [])
            self.assertEqual(recovered["testing"]["jewels"][0]["id"], 7)
            self.assertEqual(
                recovered["testing"]["jewels"][0]["identity_status"], "UNCERTAIN"
            )
            self.assertEqual(recovered["worker"].tracks, [])

    def test_snapshot_reuses_binary_features_and_does_not_embed_evidence_pixels(self):
        import json
        import numpy as np

        from services.identity import identity_snapshot, publish_identity

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            track = SimpleNamespace(id=7, pos=np.array([9., 11.]), box=(5, 6, 12, 14),
                                    app={"colour": np.ones(512, np.float32)},
                                    rub_img=np.zeros((1080, 1920, 3), np.uint8))
            gallery = SimpleNamespace(ready=True, labels=[7], owner=np.array([7]),
                                      index=SimpleNamespace(vecs=np.ones((1, 512), np.float32)),
                                      sigs={7: [(np.ones((2, 4)), np.array([.5, .5]), 60)]})
            worker = SimpleNamespace(tracks=[track], id_model=gallery,
                                     continuous_monitor=SimpleNamespace(jewels={7: {"image": "J7.jpg"}}))
            snapshot = identity_snapshot(worker)
            first = publish_identity(root, "handoff", {"jewels": [{"id": 7}]}, snapshot)
            last = publish_identity(root, "final", {"jewels": [{"id": 7}]}, snapshot)
            data = json.loads((root / "identity.json").read_text())
            self.assertEqual(data["schema"], "embsys.identity.v2")
            self.assertEqual(data["identity"]["tracks"][0]["evidence_image"], "J7.jpg")
            self.assertNotIn("rub_img", data["identity"]["tracks"][0])
            self.assertLess(last["metadata_bytes"], 2000)
            self.assertEqual(first["feature_bytes"], last["feature_bytes"])
            self.assertEqual(len(list(root.glob("*.npz"))), 1)
            with np.load(root / data["feature_archive"], allow_pickle=False) as features:
                np.testing.assert_array_equal(features["gallery_embeddings"], gallery.index.vecs)
                np.testing.assert_array_equal(features["j7_slic_0_regions"], gallery.sigs[7][0][0])

    def test_sealing_starts_during_purity_background_drain(self):
        adapter = PledgeAdapter(lambda *a, **kw: None)
        old = SimpleNamespace(
            isRunning=lambda: True, packet_capture_stopped=threading.Event(), source=0
        )
        old.packet_capture_stopped.set()
        adapter.worker = adapter.purity = old
        expected = {"worker": old, "testing": {"jewels": []}}
        adapter.context = SimpleNamespace(payload=lambda: expected)
        fake = Mock()
        adapter.PacketWorker = Mock(return_value=fake)
        adapter.source_settings = lambda: (0, {}, [])
        with tempfile.TemporaryDirectory() as directory:
            adapter.start(
                {
                    "activity": {"engine": "packet", "linked": 1},
                    "attempt_id": "second",
                    "directory": directory,
                }
            )
        self.assertIs(adapter.PacketWorker.call_args.kwargs["handoff"], expected)
        fake.start.assert_called_once()

    def test_camera_release_does_not_wait_for_identity_publication(self):
        adapter = PledgeAdapter(Mock())
        started, unblock = threading.Event(), threading.Event()
        worker = SimpleNamespace(running=False, isRunning=lambda: True,
                                 packet_capture_stopped=threading.Event())
        worker.packet_capture_stopped.set()
        adapter.worker = adapter.purity = worker

        def persist():
            started.set()
            unblock.wait(2)
            return {"stage": "handoff"}

        with tempfile.TemporaryDirectory() as directory:
            adapter.current = dict(attempt_id="first", activity={"engine": "purity"}, directory=directory)
            adapter.purity_message = adapter.current
            with patch("services.adapters.SurveillanceHandoff", return_value=SimpleNamespace(persist=persist)):
                try:
                    adapter.tick()
                    self.assertTrue(started.wait(1))
                    self.assertFalse(adapter.identity_handoff.done())
                    adapter.emit.assert_called_once_with("released", "first")
                finally:
                    unblock.set()
                    adapter.identity_writer.shutdown(wait=True)

    def test_missing_history_uses_existing_unassigned_handoff_not_a_new_batch(self):
        payload = recovered_handoff(None, 0, {}, [])
        self.assertEqual(payload["worker"].mode, "LOCKED")
        self.assertEqual(payload["worker"].tracks, [])
        self.assertEqual(payload["testing"]["identity_status"], "UNASSIGNED")
        self.assertEqual(payload["testing"]["analysis_status"], "INTERRUPTED")

    def test_sealing_stop_during_startup_cannot_release_before_real_capture_barrier(
        self,
    ):
        events = []
        adapter = PledgeAdapter(lambda event, aid, **kwargs: events.append(event))
        worker = SimpleNamespace(
            running=False,
            grabber=None,
            capture_stopped=threading.Event(),
            isRunning=lambda: True,
        )
        adapter.worker = worker
        adapter.current = {"attempt_id": "early-stop", "activity": {"engine": "packet"}}
        adapter.tick()
        self.assertNotIn("released", events)
        alive = [True]
        worker.grabber = SimpleNamespace(is_alive=lambda: alive[0], connected=False)
        worker.capture_stopped.set()
        adapter.tick()
        self.assertNotIn("released", events)
        alive[0] = False
        adapter.tick()
        self.assertEqual(events, ["released"])
