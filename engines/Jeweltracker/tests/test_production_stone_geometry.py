"""Rolling localization, persistent grip regions and independent verification."""

import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np
from engines.purity.stone_geometry import (
    StoneGeometryManager,
    configuration,
    rectangle,
    segmentation_geometry,
)
from engines.purity.box_trigger import BoxRecordingTrigger
import test_fixed_box_recording as box_fixtures
from test_sop_revision import monitor_case, snap, contact
from test_continuous_testing import scene, QUAD, STONE


def observation(ts, box=(80, 60, 220, 200), quad=True):
    return dict(
        timestamp=ts,
        bbox=box,
        confidence=0.9,
        quad=rectangle(box) if quad else None,
        polygon=rectangle(box),
        segmentation_available=True,
    )


class GeometryTests(unittest.TestCase):
    def manager(self):
        return StoneGeometryManager()

    def initialize(self, manager):
        for ts in (1.0, 1.2, 1.4):
            manager.observe(observation(ts), ts, (300, 400, 3))

    def test_three_of_five_survives_a_miss_and_large_processing_gaps(self):
        manager = self.manager()
        for ts, seen in ((1, True), (1.9, False), (2.8, True), (3.7, True)):
            manager.observe(
                observation(ts) if seen else dict(timestamp=ts, bbox=None),
                ts,
                (300, 400, 3),
            )
        self.assertIsNotNone(manager.geometry)
        self.assertTrue(manager.grip((300, 400, 3), 25)["points"])

    def test_repeated_and_stale_observations_cannot_initialize(self):
        manager = self.manager()
        for now in (1.0, 1.2, 1.4):
            manager.observe(observation(1), now, (300, 400, 3))
        self.assertIsNone(manager.geometry)
        manager.observe(observation(2), 10, (300, 400, 3))
        self.assertIsNone(manager.geometry)
        self.assertEqual("STALE_OBSERVATION_NOT_COUNTED", manager.reason)

    def test_initialization_is_independent_of_skin_colour_and_four_corners(self):
        manager = self.manager()
        for ts in (1.0, 1.2, 1.4):
            manager.observe(
                observation(ts, quad=False), ts, (300, 400, 3), obstruction="UNKNOWN"
            )
        self.assertIsNotNone(manager.geometry)
        self.assertIsNone(manager.geometry["quad"])
        grip = manager.grip((300, 400, 3), 25)
        self.assertTrue(grip["points"])
        self.assertTrue(grip["provisional"])

    def test_obstruction_and_detection_loss_keep_previous_grip_and_revision(self):
        manager = self.manager()
        self.initialize(manager)
        first = manager.grip((300, 400, 3), 25)
        revision = manager.revision
        for ts in (2, 3, 4):
            manager.observe(
                observation(ts, (110, 90, 190, 160)),
                ts,
                (300, 400, 3),
                obstruction="OBSTRUCTED",
            )
        manager.observe(None, 8, (300, 400, 3))
        last = manager.grip((300, 400, 3), 25)
        self.assertEqual(first["points"], last["points"])
        self.assertEqual(revision, manager.revision)
        self.assertEqual("RETAINED_GEOMETRY", last["source"])
        self.assertTrue(last["provisional"])

    def test_relative_jitter_does_not_create_movement_revision_at_different_resolutions(
        self,
    ):
        for scale in (1, 4):
            manager = self.manager()
            for i in range(10):
                jitter = (i % 3 - 1) * 3 * scale
                box = np.array([80, 60, 220, 200]) * scale + jitter
                manager.observe(
                    observation(1 + i * 0.2, box),
                    1 + i * 0.2,
                    (300 * scale, 400 * scale, 3),
                )
            self.assertEqual(1, manager.revision)

    def test_genuine_movement_requires_multiple_new_observations(self):
        manager = self.manager()
        self.initialize(manager)
        moved = (220, 100, 360, 240)
        self.assertFalse(manager.observe(observation(2, moved), 2, (300, 400, 3)))
        self.assertEqual(1, manager.revision)
        manager.observe(observation(2.2, moved), 2.2, (300, 400, 3))
        self.assertTrue(manager.observe(observation(2.4, moved), 2.4, (300, 400, 3)))
        self.assertEqual(2, manager.revision)

    def test_calibration_never_creates_verified_geometry(self):
        manager = self.manager()
        grip = manager.grip((300, 400, 3), 25, STONE)
        self.assertTrue(grip["points"])
        self.assertTrue(grip["provisional"])
        self.assertEqual("CALIBRATED_WORKING_ZONE", grip["source"])
        self.assertIsNone(manager.geometry)
        self.assertFalse(manager.grip((100, 100, 3), 25, STONE)["points"])

    def test_segmentation_corners_do_not_require_a_dark_rectangle(self):
        mask = np.zeros((300, 400), np.uint8)
        mask[60:200, 80:220] = 1
        quad, polygon = segmentation_geometry(mask, STONE)
        self.assertIsNotNone(quad)
        self.assertEqual(4, len(polygon))

    def test_alignment_change_invalidates_old_precise_geometry(self):
        manager = self.manager()
        self.initialize(manager)
        manager.observe(None, 2, (300, 400, 3), alignment_revision=1)
        self.assertIsNone(manager.geometry)
        self.assertTrue(manager.events)


class ProductionFlowTests(unittest.TestCase):
    def test_actual_debug_overlay_accepts_subpixel_stone_geometry(self):
        import jewel_tracker_5 as tracker

        worker = tracker.Worker(0, None, continuous=True)
        bounds = np.array([80.5, 60.25, 220.5, 200.75])
        worker.continuous_monitor = SimpleNamespace(
            geometry_manager=SimpleNamespace(geometry=dict(bbox=bounds))
        )
        image = np.zeros((300, 400, 3), np.uint8)
        self.assertIs(image, worker.draw(image, [], 100))
        self.assertTrue(np.any(image[60:203, 80:223]))
        np.testing.assert_array_equal(bounds, [80.5, 60.25, 220.5, 200.75])

    def test_placement_padding_never_mutates_persistent_geometry(self):
        with monitor_case() as (monitor, events):
            monitor.enable_geometry_manager()
            monitor._box_cue = Mock(return_value=None)
            for ts in (100, 100.3, 100.8, 100.9, 101.0):
                value = snap(ts)
                value["placement"] = None
                value["stone_observation"] = observation(min(ts, 100.8))
                monitor.step(value)
            np.testing.assert_array_equal(
                monitor.geometry_manager.geometry["bbox"], [80, 60, 220, 200]
            )
            np.testing.assert_array_equal(monitor.geometry_manager.anchor, [80, 60, 220, 200])

    def test_no_surface_clearance_is_needed_for_grip_availability(self):
        with monitor_case() as (monitor, events):
            monitor.enable_geometry_manager()
            monitor._box_cue = Mock(return_value=None)
            for ts in (100, 100.3, 100.8):
                value = snap(ts)
                value["box_settings"] = dict(
                    margin_percent=25, pinch_px=40, hand="Any", gold_fallback=False
                )
                value["stone_observation"] = observation(ts)
                monitor.step(value)
            self.assertTrue(monitor.recording_points)
            self.assertEqual("UNKNOWN", monitor.surface_visibility["state"])
            self.assertIsNotNone(monitor.pose.geometry_quad)

    def test_calibrated_fallback_cannot_arm_precise_baseline(self):
        with monitor_case() as (monitor, events):
            monitor.enable_geometry_manager()
            monitor._box_cue = Mock(return_value=None)
            value = snap(100)
            value.update(
                stone=None,
                stone_detected=False,
                stone_working_zone=STONE,
                box_settings=dict(
                    margin_percent=25, pinch_px=40, hand="Any", gold_fallback=False
                ),
            )
            monitor.step(value)
            self.assertTrue(monitor.recording_points)
            self.assertIsNone(monitor.pose.monitoring_quad())
            self.assertTrue(monitor.grip_status["provisional"])

    def test_anonymous_grip_with_real_gold_records_once_without_fabricating_id(self):
        frame = np.full((100, 160, 3), 235, np.uint8)
        points = np.full((21, 2), (110.0, 52.0), np.float32)
        points[4] = (100, 52)
        points[8] = (120, 52)
        model = Mock()
        model.detect.return_value = [
            SimpleNamespace(points=points, handedness="Right", scale=40.0)
        ]
        trigger = BoxRecordingTrigger(lambda: model)
        settings = dict(
            points=((0.5, 0.3), (0.9, 0.8)),
            pinch_px=40,
            gold_fallback=False,
            allow_provisional_without_identity=True,
        )
        gold = box_fixtures.BoxTriggerTests.detection(105)
        gold.c = np.array([110, 52])
        cues = []
        try:
            for ts in (1, 1.2, 1.4, 1.6, 1.8, 2, 2.2):
                cue = trigger.observe(
                    (0, "persistent"), frame, ts, [], [gold], settings
                )
                if cue:
                    cues.append(cue)
            self.assertEqual(1, len(cues))
            self.assertIsNone(cues[0]["jewel_id"])
            self.assertTrue(cues[0]["provisional"])
        finally:
            trigger.close()

    def test_hand_alone_does_not_start_an_anonymous_cycle(self):
        frame = np.full((100, 160, 3), 235, np.uint8)
        points = np.full((21, 2), (110.0, 52.0), np.float32)
        model = Mock()
        model.detect.return_value = [
            SimpleNamespace(points=points, handedness="Right", scale=40.0)
        ]
        trigger = BoxRecordingTrigger(lambda: model)
        settings = dict(
            points=((0.5, 0.3), (0.9, 0.8)),
            pinch_px=40,
            gold_fallback=False,
            allow_provisional_without_identity=True,
        )
        try:
            for ts in (1, 1.2, 1.4, 1.6, 1.8):
                self.assertIsNone(
                    trigger.observe((0, "persistent"), frame, ts, [], [], settings)
                )
        finally:
            trigger.close()


class IndependentStateTests(unittest.TestCase):
    def test_gold_colour_is_not_an_initialization_rejection(self):
        from rub_preparation import clear_surface

        image = np.full((50, 50, 3), (50, 100, 180), np.uint8)
        region = np.ones((50, 50), np.uint8)
        with self.assertRaises(RuntimeError):
            clear_surface(image, region)
        result = clear_surface(
            image,
            region,
            hand_observation=dict(
                status="OBSERVED", hands=1, mask=np.zeros((50, 50), bool)
            ),
            require_landmarks=True,
        )
        self.assertFalse(result["verified_clear"])
        self.assertEqual("NO_OVERLAP_OBSERVED", result["state"])
        with self.assertRaisesRegex(RuntimeError, "UNVERIFIED"):
            clear_surface(image, region, require_landmarks=True)

    def test_obstructed_detector_localization_can_supply_provisional_bounds(self):
        manager = StoneGeometryManager()
        for ts in (1, 1.2, 1.4):
            manager.observe(
                observation(ts), ts, (300, 400, 3), obstruction="OBSTRUCTED"
            )
        self.assertTrue(manager.grip((300, 400, 3), 25)["points"])
        self.assertIsNone(manager.geometry["quad"])

    def test_movement_invalidates_old_baseline_without_stopping_recording(self):
        with monitor_case() as (monitor, events):
            monitor.enable_geometry_manager()
            monitor._box_cue = Mock(return_value=None)
            for ts in (100, 100.2, 100.4):
                value = snap(ts)
                value["stone_observation"] = observation(ts)
                monitor.step(value)
            monitor._new_cycle(1, snap(100.5), 100.5)
            active = monitor.active
            monitor._baseline(active, scene(), 100.6, QUAD)
            for ts in (100.8, 101, 101.2):
                value = snap(ts)
                value["stone_observation"] = observation(ts, (220, 100, 360, 240))
                monitor.step(value)
            self.assertIs(active, monitor.active)
            self.assertIn("geometry_invalidated_at", active)
            self.assertIsNone(monitor._quad_at(active, 100.6))
            self.assertTrue(active["reference_alignment_uncertain"])
            self.assertEqual(
                "INVALIDATED_BY_MOVEMENT",
                monitor._record(active)["stone_initialization"]["alignment_status"],
            )

    def test_acid_candidate_without_baseline_remains_unverified_and_is_recorded(self):
        from test_acid_application import DETECTION

        with monitor_case() as (monitor, events):
            monitor.enable_geometry_manager()
            monitor._new_cycle(None, snap(100), 100)
            active = monitor.active
            monitor._acid_observation(
                100.2, active["id"], [DETECTION], (scene(), None, False, False, False)
            )
            self.assertIsNone(active["acid_onset"])
            self.assertIsNone(active["baseline_at"])
            self.assertEqual(
                "POSSIBLE_ONLY", active["possible_acid_events"][0]["verification"]
            )
            self.assertFalse(monitor._inactivity(active, snap(103), None, 102))


class SlowGripTests(unittest.TestCase):
    def trigger(self):
        points = np.full((21, 2), (110.0, 52.0), np.float32)
        points[4] = (100, 52)
        points[8] = (120, 52)
        model = Mock()
        model.detect.return_value = [
            SimpleNamespace(points=points, handedness="Right", scale=40.0)
        ]
        return BoxRecordingTrigger(lambda: model)

    def test_sparse_fresh_observations_preserve_possible_capture_only_with_recording_proof(
        self,
    ):
        frame = np.full((100, 160, 3), 235, np.uint8)
        gold = box_fixtures.BoxTriggerTests.detection(105)
        gold.c = np.array([110, 52])
        settings = dict(
            points=((0.5, 0.3), (0.9, 0.8)),
            pinch_px=40,
            gold_fallback=False,
            allow_provisional_without_identity=True,
            grip_gap_seconds=2.5,
        )
        for continuous, expected in ((False, 0), (True, 1)):
            trigger = self.trigger()
            cues = []
            try:
                for ts in (1.0, 1.9, 2.8):
                    cue = trigger.observe(
                        (0, "persistent"),
                        frame,
                        ts,
                        [],
                        [gold],
                        dict(settings, recording_continuous=continuous),
                    )
                    if cue:
                        cues.append(cue)
                self.assertEqual(expected, len(cues))
                if cues:
                    self.assertTrue(cues[0]["provisional"])
                    self.assertIsNone(cues[0]["jewel_id"])
                    self.assertEqual(
                        "SPARSE_OBSERVATIONS", cues[0]["temporal_verification"]
                    )
            finally:
                trigger.close()

    def test_duplicate_hand_source_cannot_accumulate_hold(self):
        frame = np.full((100, 160, 3), 235, np.uint8)
        gold = box_fixtures.BoxTriggerTests.detection(105)
        gold.c = np.array([110, 52])
        settings = dict(
            points=((0.5, 0.3), (0.9, 0.8)),
            pinch_px=40,
            gold_fallback=False,
            allow_provisional_without_identity=True,
            grip_gap_seconds=2.5,
            recording_continuous=True,
        )
        trigger = self.trigger()
        try:
            for _ in range(10):
                self.assertIsNone(
                    trigger.observe((0, "persistent"), frame, 1.0, [], [gold], settings)
                )
        finally:
            trigger.close()


class RefinementTests(unittest.TestCase):
    def test_uncovering_partial_localization_is_not_confirmed_movement(self):
        manager = StoneGeometryManager()
        for ts in (1, 1.2, 1.4):
            manager.observe(
                observation(ts, (110, 90, 190, 160), quad=False), ts, (300, 400, 3)
            )
        for ts in (2, 2.2, 2.4):
            self.assertFalse(manager.observe(observation(ts), ts, (300, 400, 3)))
        self.assertEqual("LOCALIZATION_REFINED", manager.reason)
        self.assertIsNotNone(manager.geometry["quad"])
        self.assertEqual(0, manager.metrics["confirmed_movements"])

    def test_first_precise_geometry_does_not_permanently_disable_provisional_cycle(
        self,
    ):
        with monitor_case() as (monitor, events):
            monitor.enable_geometry_manager()
            monitor._box_cue = Mock(return_value=None)
            value = snap(100)
            value.update(
                stone=None,
                stone_working_zone=STONE,
                stone_observation=None,
                box_settings=dict(
                    margin_percent=25, pinch_px=40, hand="Any", gold_fallback=False
                ),
            )
            monitor.step(value)
            monitor._new_cycle(None, value, 100)
            active = monitor.active
            for ts in (100.2, 100.4, 100.6):
                value = snap(ts)
                value.update(
                    stone_observation=observation(ts),
                    box_settings=dict(
                        margin_percent=25, pinch_px=40, hand="Any", gold_fallback=False
                    ),
                )
                monitor.step(value)
            self.assertNotIn("geometry_invalidated_at", active)
            self.assertIsNotNone(monitor.pose.geometry_quad)
            monitor._baseline(active, scene(), 100.8, QUAD)
            self.assertIsNone(active['baseline_at'])
            active['recording_trigger']=dict(provisional=True,candidate_ids=[1])
            monitor._contact(active,contact(100.8,confirmed=False))
            for ts in (100.9,101.1):
                value=snap(ts)
                value['box_settings']=dict(margin_percent=25,pinch_px=40,hand='Any',gold_fallback=False)
                value['tracks'][0]['box']=(285,85,315,115)
                monitor.step(value)
            # Unknown identity now starts a provisional reference immediately,
            # rather than waiting for a later confirmed departure.
            self.assertEqual(100.9,active['baseline_at'])
            self.assertTrue(active['reference_provisional'])
            self.assertEqual('PROVISIONAL_TRACKING_UNCERTAINTY',active['baseline_source'])
            self.assertIsNone(active['jewel_id'])
