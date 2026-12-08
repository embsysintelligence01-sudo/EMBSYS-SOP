"""Baseline hand geometry, asynchronous failure handling and real-frame recovery."""

from concurrent.futures import Future
from types import SimpleNamespace
import threading
import unittest
import cv2
import numpy as np
from engines.purity.baseline_hands import BaselineHandChecks
from acid_application import AcidApplicationVerifier, acid_roi_support
from acid_freshness import normalized, footprint
from test_acid_application import DETECTION
from test_continuous_testing import scene, QUAD
from test_sop_revision import monitor_case, snap


def completed(value):
    future = Future()
    future.set_result(value)
    return future


def hand():
    corners = np.float32([[110, 80], [170, 80], [170, 165], [110, 165]])
    return SimpleNamespace(points=np.vstack((np.tile(corners, (5, 1)), corners[:1])))


class FakeHands:
    def __init__(self, hands=(), error=False):
        self.hands, self.error, self.calls = hands, error, 0

    def detect(self, image):
        self.calls += 1
        if self.error:
            raise RuntimeError("hand model unavailable")
        return self.hands

    def close(self):
        pass


class LandmarkBaselineTests(unittest.TestCase):
    def test_identical_frame_requests_share_one_observation(self):
        model=FakeHands();checks=self.checks(model)
        first=checks.request(scene(),QUAD,10)
        second=checks.request(scene(),QUAD.copy(),10)
        self.assertIs(first,second)
        first.result(3)
        self.assertEqual(1,model.calls)

    def checks(self, model=None):
        value = BaselineHandChecks(lambda: model or FakeHands())
        self.addCleanup(value.close)
        return value

    def test_hand_overlap_uses_saved_frame_landmarks(self):
        checks = self.checks(FakeHands([hand()]))
        future = checks.request(scene(), QUAD, 10)
        value = future.result(3)
        self.assertEqual(value["timestamp"], 10)
        support = acid_roi_support(footprint(DETECTION["bbox"], QUAD))
        self.assertEqual("BASELINE_HAND_OVER_ACID_ROI", checks.reason(future, support))

    def test_gold_skin_colour_does_not_veto_a_landmark_checked_baseline(self):
        before = scene()
        colour = cv2.cvtColor(np.uint8([[[10, 80, 150]]]), cv2.COLOR_HSV2BGR)[0, 0]
        before[95:150, 120:155] = colour
        checks = self.checks()
        future = checks.request(before, QUAD, 8)
        future.result(3)
        verifier = AcidApplicationVerifier(
            normalized(before, QUAD),
            np.zeros((256, 256), np.uint8),
            baseline_timestamp=8,
            baseline_hand_check=lambda support, ts: checks.reason(future, support),
        )
        image = scene(acid=True)
        verifier.offer(image, QUAD, DETECTION, 10)
        self.assertIsNone(verifier.observe(image, QUAD, 10))
        self.assertIsNotNone(verifier.observe(image, QUAD, 10.04))
        self.assertEqual("NO_HAND_OBSERVED", future.result()["status"])

    def test_model_failure_and_pending_are_uncertain_not_empty(self):
        checks = self.checks(FakeHands(error=True))
        support = np.ones((256, 256), bool)
        future = checks.request(scene(), QUAD, 8)
        future.result(3)
        self.assertEqual(
            "BASELINE_HAND_LANDMARKS_UNAVAILABLE", checks.reason(future, support)
        )
        self.assertEqual(
            "BASELINE_HAND_LANDMARKS_PENDING", checks.reason(Future(), support)
        )
        self.assertEqual(
            "BASELINE_HAND_LANDMARKS_UNAVAILABLE", checks.reason(None, support)
        )

    def test_worker_submission_is_bounded(self):
        release = threading.Event()

        class SlowHands(FakeHands):
            def detect(self, image):
                release.wait(3)
                return []

        checks = self.checks(SlowHands())
        try:
            self.assertIsNotNone(checks.request(scene(), QUAD, 8))
            self.assertIsNotNone(checks.request(scene(), QUAD, 9))
            self.assertIsNone(checks.request(scene(), QUAD, 10))
        finally:
            release.set()

    def test_clear_buffered_frame_replaces_obstructed_frame_before_candidate(self):
        checks = self.checks()
        with monitor_case() as (monitor, _):
            monitor.enable_hand_baselines(checks)
            monitor.step(snap(100, held=1))
            active = monitor.active
            monitor._baseline(active, scene(), 100.2, QUAD)
            mask = np.ones((256, 256), bool)
            active["baseline_hand_samples"][100.2] = completed(
                dict(status="OBSERVED", timestamp=100.2, hands=1, mask=mask)
            )
            active["baseline_candidates"] = [
                dict(timestamp=100.6, image=normalized(scene(), QUAD))
            ]
            active["baseline_hand_samples"][100.6] = completed(
                dict(status="NO_HAND_OBSERVED", timestamp=100.6, hands=0, mask=~mask)
            )
            monitor._update_baseline_visibility(active)
            self.assertEqual(100.6, active["baseline_at"])
            self.assertIn("apply acid", active["baseline_instruction"])
            active["acid_candidate_events"] = [dict(candidate_at=100.7)]
            active["baseline_candidates"].append(
                dict(timestamp=100.8, image=normalized(scene(acid=True), QUAD))
            )
            monitor._update_baseline_visibility(active)
            self.assertEqual(100.6, active["baseline_at"])

    def test_recorded_recovery_uses_only_real_pre_candidate_frames(self):
        checks = self.checks()
        with monitor_case() as (monitor, _):
            monitor.enable_hand_baselines(checks)
            monitor.step(snap(100, held=1))
            active = monitor.active
            monitor._baseline(active, scene(), 100.2, QUAD)
            active["last_rub"] = 100.1
            active["acid_candidate_events"] = [dict(candidate_at=102)]
            active["poses"] = [(100 + i * 0.1, QUAD.copy()) for i in range(35)]
            for timestamp in (100.5, 101, 101.5, 102, 102.5):
                monitor.journal.offer(scene(acid=timestamp >= 102), timestamp)
                monitor.journal.queue.join()
            monitor._recover_baseline_frames(active)
            self.assertTrue(active["baseline_candidates"])
            self.assertTrue(
                all(
                    100.4 <= x["timestamp"] < 101.75
                    for x in active["baseline_candidates"]
                )
            )
            self.assertTrue(
                all(
                    active["baseline_hand_samples"][x["timestamp"]].done()
                    for x in active["baseline_candidates"]
                )
            )

    def test_unavailable_hands_do_not_confirm_acid_or_run_classifier(self):
        checks = self.checks(FakeHands(error=True))
        with monitor_case() as (monitor, _):
            monitor.enable_hand_baselines(checks)
            monitor.step(snap(100, held=1))
            active = monitor.active
            monitor._baseline(active, scene(), 100.2, QUAD)
            future = active["baseline_hand_samples"][100.2]
            if future is not None:
                future.result(3)
            image = scene(acid=True)
            monitor._acid_observation(
                101, active["id"], [DETECTION], (image, QUAD, True, True, False)
            )
            monitor._verify_application(active, image, QUAD, 101.05, True, True)
            self.assertIsNone(active["acid_onset"])
            self.assertEqual(
                "UNAVAILABLE_OR_OBSTRUCTED",
                monitor._record(active)["baseline_hand_check"]["status"],
            )


class IncompleteCaptureTests(unittest.TestCase):
    def test_incomplete_capture_survives_compaction_without_training_triplet(self):
        import json, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from acid_review_queue import preserve_incomplete_capture
        from simple_session import _publish_and_clean

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "test_1"
            raw.mkdir()
            clip = raw / "acid_search.avi"
            clip.write_bytes(b"fixture available evidence")
            manifest = raw / "manifest.json"
            manifest.write_text(
                json.dumps(
                    dict(
                        prediction=None,
                        baseline_hand_check=dict(mode="HAND_LANDMARKS"),
                        acid_clip=dict(path=str(clip)),
                        acid_candidate_clip=dict(path=str(clip)),
                    )
                )
            )
            retained = Path(preserve_incomplete_capture(manifest))
            data = json.loads(retained.read_text())
            self.assertFalse(data["training_eligible"])
            self.assertIsNone(data["prediction"])
            self.assertNotIn("temporal_training_capture", data)
            self.assertEqual(1, len(list(retained.parent.glob("*.avi"))))
            stage = root / ".simple-staging"
            stage.mkdir()
            with patch("simple_session._validate_files"):
                _publish_and_clean(
                    root, stage, dict(files={}, previous_bytes=0, jewel_sizes=[])
                )
            self.assertFalse(raw.exists())
            self.assertTrue(retained.exists())
            self.assertEqual(
                b"fixture available evidence",
                (retained.parent / "acid_search.avi").read_bytes(),
            )

    def test_copy_failure_does_not_publish_a_partial_review_package(self):
        import json, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from acid_review_queue import preserve_incomplete_capture

        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "test_1"
            raw.mkdir()
            (raw / "acid.avi").write_bytes(b"fixture")
            manifest = raw / "manifest.json"
            manifest.write_text(
                json.dumps(dict(acid_clip=dict(path=str(raw / "acid.avi"))))
            )
            original = manifest.read_bytes()
            with patch(
                "engines.purity.acid_review_queue.shutil.copyfile",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaises(OSError):
                    preserve_incomplete_capture(manifest)
            self.assertEqual(original, manifest.read_bytes())
            self.assertTrue((raw / "acid.avi").exists())
            self.assertFalse(list((raw.parent / "pending_review/incomplete").glob("*")))
