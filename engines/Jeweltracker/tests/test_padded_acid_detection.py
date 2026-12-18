import threading
import cv2
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from continuous_testing import ContinuousMonitor, surface_ready_at
from acid_test.onnx_detector import ACID_DETECTION_CONFIDENCE
from acid_application import AcidApplicationVerifier
from acid_freshness import normalized
from engines.purity.selective_recovery import ObservationCache
from shared.inference.resources import InferenceResources, RESOURCE_MODES
from test_continuous_testing import scene, QUAD, STONE
from test_sop_revision import monitor_case, snap, contact


class PaddedAcidDetectionTests(unittest.TestCase):
    def test_optimized_acid_reuses_only_the_same_source_and_crop(self):
        monitor = ContinuousMonitor.__new__(ContinuousMonitor)
        monitor.detector_lock = threading.Lock()
        monitor.detector = Mock()
        monitor.detector.predict.return_value = ([], 0.)
        monitor.acid_observations = ObservationCache()
        monitor.resources = InferenceResources(RESOURCE_MODES[3])
        frame = scene()
        monitor._detect(frame, 10, STONE, 'cycle')
        monitor._detect(frame, 10, STONE, 'cycle')
        monitor._detect(frame, 11, STONE, 'cycle')
        monitor._detect(frame, 10, tuple(axis+1 for axis in STONE), 'cycle')
        self.assertEqual(3, monitor.detector.predict.call_count)
        self.assertEqual(1, monitor.resources.snapshot()['counters']['acid_reused'])

    def test_crop_maps_boxes_back_and_filters_padding_only_detections(self):
        monitor = ContinuousMonitor.__new__(ContinuousMonitor)
        monitor.detector_lock = threading.Lock()
        monitor.evidence_mode = 'Current Logic'
        monitor.detector = Mock()
        monitor.detector.predict.return_value = ([
            SimpleNamespace(bbox=(27, 37, 47, 67), confidence=.84),
            SimpleNamespace(bbox=(0, 0, 4, 4), confidence=.91)], 0.)
        frame = scene()
        _, _, found = monitor._detect(frame, 10, STONE, 'cycle')
        # 16 px padding for the 140 px stone, with integer-bound rounding.
        cropped, threshold = monitor.detector.predict.call_args.args
        np.testing.assert_array_equal(frame[43:216, 63:236], cropped)
        self.assertEqual(ACID_DETECTION_CONFIDENCE, threshold)
        self.assertEqual([dict(bbox=(90, 80, 110, 110), confidence=.84)], found)

    def test_completed_live_inference_is_available_after_its_cycle_closes(self):
        with monitor_case() as (monitor, _):
            cancelled = threading.Event()
            monitor.acid_cancellations['cycle'] = cancelled
            monitor.detector = Mock()

            def predict(*args):
                cancelled.set()
                return [SimpleNamespace(bbox=(27, 37, 47, 67), confidence=.84)], 0.

            monitor.detector.predict.side_effect = predict
            timestamp, owner, found = monitor._detect(scene(), 10, STONE, 'cycle')
            self.assertEqual((10, 'cycle'), (timestamp, owner))
            self.assertEqual([dict(bbox=(90, 80, 110, 110), confidence=.84)], found)
            self.assertEqual([], monitor._detect(scene(), 11, STONE, 'cycle')[2])
            monitor.detector.predict.assert_called_once()

    def test_empty_crop_does_not_call_model(self):
        monitor = ContinuousMonitor.__new__(ContinuousMonitor)
        monitor.detector = Mock()
        self.assertEqual([], monitor._detect(scene(), 10, (600, 500, 650, 550), 'cycle')[2])
        monitor.detector.predict.assert_not_called()

    def test_clear_stone_can_arm_baseline_without_claiming_return(self):
        with monitor_case() as (monitor, events):
            monitor.step(snap(100, held=1, contact=contact(100, confirmed=True)))
            attempt = monitor.active
            for ts in (100.8, 101.0, 101.3, 102.2):
                monitor.step(snap(ts, held=1, frame=scene(mark=True)))
            self.assertIsNone(attempt['returned'])
            self.assertIsNotNone(attempt.get('surface_ready_at'))
            self.assertIsNotNone(attempt['baseline_at'])
            self.assertEqual('UNVERIFIED_CLEAR_STONE_AFTER_RUB', attempt['return_status'])
            record = monitor._record(attempt)
            self.assertEqual(attempt['surface_ready_at'], record['surface_ready_at'])
            self.assertIsNone(record['returned'])

    def test_readiness_keeps_original_baseline_time_after_late_return(self):
        self.assertEqual(10, surface_ready_at(dict(surface_ready_at=10, returned=12)))

    def test_unchanged_dark_mark_is_advisory_and_new_patch_still_progresses(self):
        before = scene()
        before[110:130, 130:140] = 25
        verifier = AcidApplicationVerifier(normalized(before, QUAD), np.zeros((256, 256), np.uint8))
        detection = dict(bbox=(125, 100, 148, 145), confidence=.88)
        verifier.offer(before, QUAD, detection, 10)
        self.assertIsNone(verifier.observe(before,QUAD,10))
        _,best=verifier.observe(before,QUAD,10.1)
        self.assertEqual('UNVERIFIED',best['fresh_application_status'])
        self.assertEqual(0,best['patch_changed_fraction'])
        verifier=AcidApplicationVerifier(normalized(before,QUAD),np.zeros((256,256),np.uint8))
        after = scene(acid=True)
        verifier.offer(after,QUAD,detection,10.3)
        self.assertIsNone(verifier.observe(after, QUAD, 10.3))
        self.assertIsNotNone(verifier.observe(after, QUAD, 10.4))

    def test_hand_at_stone_edge_does_not_block_confirmation_away_from_patch(self):
        before = scene()
        after = scene(acid=True)
        skin = cv2.cvtColor(np.uint8([[[10, 90, 180]]]), cv2.COLOR_HSV2BGR)[0, 0]
        covered = after.copy()
        covered[65:110, 185:215] = skin
        verifier = AcidApplicationVerifier(normalized(before, QUAD), np.zeros((256, 256), np.uint8))
        detection = dict(bbox=(125, 100, 148, 145), confidence=.88)
        verifier.offer(covered, QUAD, detection, 10)
        self.assertIsNone(verifier.observe(covered, QUAD, 10))
        onset, result = verifier.observe(covered, QUAD, 10.1)
        self.assertEqual(10, onset)
        self.assertEqual(2, result['clear_patch_frames'])

    def test_bright_patch_outside_candidate_box_does_not_block_confirmation(self):
        before = scene()
        after = scene(acid=True)
        covered = after.copy()
        covered[65:90, 170:215] = 190
        verifier = AcidApplicationVerifier(normalized(before, QUAD), np.zeros((256, 256), np.uint8))
        detection = dict(bbox=(125, 100, 148, 145), confidence=.88)
        verifier.offer(covered, QUAD, detection, 10)
        self.assertIsNone(verifier.observe(covered, QUAD, 10))
        self.assertIsNotNone(verifier.observe(covered, QUAD, 10.1))
