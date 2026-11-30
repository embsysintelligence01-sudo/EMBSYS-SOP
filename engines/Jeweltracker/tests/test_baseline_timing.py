"""Keep actual pre-application evidence across slow detector/placement events."""

import unittest
import numpy as np
from continuous_testing import ContinuousMonitor
from acid_freshness import normalized
from test_continuous_testing import scene, QUAD
from test_sop_revision import monitor_case, snap


class BaselineTimingTests(unittest.TestCase):
    def test_late_placement_cannot_replace_existing_pre_candidate_baseline(self):
        with monitor_case() as (monitor, events):
            monitor.step(snap(100, held=1))
            active = monitor.active
            monitor._baseline(active, scene(), 100.2, QUAD)
            before = active["fresh_gate"].baseline.copy()
            active["acid_candidate_events"] = [dict(candidate_at=101)]
            verifier = monitor._application_verifier(active)
            monitor._baseline(
                active,
                scene(acid=True),
                101.5,
                QUAD,
                source="JEWEL_PLACED_IN_TEST_BED",
                replace=True,
            )
            self.assertEqual(100.2, active["baseline_at"])
            self.assertIs(verifier, active["application_verifier"])
            np.testing.assert_array_equal(before, active["fresh_gate"].baseline)
            self.assertEqual(
                "AT_OR_AFTER_ACID_CANDIDATE",
                active["baseline_rejections"][-1]["reason"],
            )

    def test_placement_does_not_forget_pending_verification_candidate(self):
        with monitor_case() as (monitor, events):
            monitor.step(snap(100, held=1))
            active = monitor.active
            active["last_rub"] = 100.1
            active["acid_candidate_events"] = [dict(candidate_at=100.5)]
            active["jewel_placement_baseline_at"] = 101
            self.assertEqual(100.5, monitor._first_acid_candidate(active))

    def test_bounded_buffer_keeps_early_post_rub_frames_during_delayed_detection(self):
        active = dict(started=100, last_rub=101)
        for index in range(45):
            timestamp = 101.4 + index * 0.25
            ContinuousMonitor._buffer_baseline(active, scene(), QUAD, timestamp)
        self.assertLessEqual(len(active["baseline_candidates"]), 12)
        self.assertEqual(101.4, active["baseline_candidates"][0]["timestamp"])
        self.assertEqual(timestamp, active["baseline_candidates"][-1]["timestamp"])
        active["prebaseline_acid_checks"] = [
            dict(timestamp=103, detections=[dict(bbox=(1, 2, 3, 4))])
        ]
        ContinuousMonitor._buffer_baseline(
            active, scene(acid=True), QUAD, timestamp + 0.3
        )
        self.assertTrue(
            all(item["timestamp"] < 103 for item in active["baseline_candidates"])
        )

    def test_resumed_rubbing_discards_earlier_comparison_candidates(self):
        active = dict(started=100, last_rub=101)
        ContinuousMonitor._buffer_baseline(active, scene(), QUAD, 101.4)
        active["last_rub"] = 102
        ContinuousMonitor._buffer_baseline(active, scene(acid=True), QUAD, 102.4)
        self.assertEqual(
            [102.4], [item["timestamp"] for item in active["baseline_candidates"]]
        )

    def test_buffer_rejects_frames_after_first_candidate_and_stops_after_onset(self):
        active = dict(started=100, last_rub=100.1)
        ContinuousMonitor._buffer_baseline(active, scene(), QUAD, 100.5)
        active["acid_candidate_events"] = [dict(candidate_at=101)]
        ContinuousMonitor._buffer_baseline(active, scene(acid=True), QUAD, 101.2)
        self.assertEqual(
            [100.5], [item["timestamp"] for item in active["baseline_candidates"]]
        )
        active["acid_onset"] = 101
        ContinuousMonitor._buffer_baseline(active, scene(acid=True), QUAD, 102)
        self.assertEqual(1, len(active["baseline_candidates"]))
