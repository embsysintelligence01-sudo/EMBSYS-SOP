"""Early acid and interrupted capture must preserve genuine dry evidence."""
import unittest
import numpy as np

from engines.purity.baseline_capture import lock_baseline
from engines.purity.acid.sequence import AcidSequence
from engines.purity.acid.onnx_detector import Detection


DRY = np.full((100, 160, 3), 80, np.uint8)
WET = np.full_like(DRY, 160)
DETECTION = Detection((42, 32, 68, 58), .95)


class AdaptiveBaselineTests(unittest.TestCase):
    def sequence(self):
        return AcidSequence((10,10,150,90), (40,30,70,60), clock=lambda: 10.)

    def test_early_acid_freezes_one_real_dry_frame(self):
        seq = self.sequence()
        for t in (0., .2, .4, .6, .8):
            seq.push(DRY, t)
        for t in (1., 1.2, 1.4):
            seq.push(WET, t)
            seq.accept_detections([DETECTION], t)
        self.assertEqual('OBSERVING', seq.state)
        self.assertEqual('FROZEN_FALLBACK', seq.baseline_capture['baseline_capture_status'])
        self.assertEqual(1, len(seq.baseline_frames))
        self.assertTrue(np.all(seq.baseline_frames[0] == 80))
        self.assertEqual([0.], seq.baseline_offsets)
        self.assertAlmostEqual(.8, seq.baseline_capture['baseline_capture_available_seconds'])
        self.assertTrue(all(t >= 1. for t in seq.transition_offsets))
        self.assertEqual([], seq.observation_frames)

    def test_delayed_result_prunes_wet_frames_by_source_time(self):
        seq = self.sequence()
        for t in (0., .2, .4): seq.push(DRY, t)
        for t in (.6, .8, 1., 1.2, 1.4): seq.push(WET, t)
        for source in (.6, .8, 1.): seq.accept_detections([DETECTION], source)
        self.assertTrue(np.all(seq.baseline_frames[0] == 80))
        self.assertEqual(3, seq.baseline_capture['baseline_capture_real_frame_count'])
        self.assertEqual('OBSERVING', seq.state)

    def test_acid_in_first_frame_cannot_create_a_baseline(self):
        seq = self.sequence()
        seq.push(WET, 0.)
        for t in (0., .2): seq.accept_detections([DETECTION], t)
        with self.assertRaisesRegex(RuntimeError, 'inconclusive'):
            seq.accept_detections([DETECTION], .4)
        self.assertEqual('UNAVAILABLE', seq.baseline_capture['baseline_capture_status'])
        self.assertEqual([], seq.baseline_frames)

    def test_obstructed_frames_are_not_frozen(self):
        seq = self.sequence()
        seq.baseline_validator = lambda image, source: False
        for t in (0., .2, .4): seq.push(DRY, t)
        for t in (.6, .8): seq.accept_detections([DETECTION], t)
        with self.assertRaisesRegex(RuntimeError, 'inconclusive'):
            seq.accept_detections([DETECTION], 1.)

    def test_duplicate_detector_result_cannot_confirm_application(self):
        seq = self.sequence()
        seq.push(DRY, 0.)
        for _ in range(3): seq.accept_detections([DETECTION], .2)
        self.assertEqual(1, seq.hits)
        self.assertNotEqual('OBSERVING', seq.state)

    def test_normal_capture_keeps_real_frames(self):
        seq = self.sequence()
        for i in range(11): seq.push(DRY, i*.2)
        for t in (2.2, 2.4, 2.6):
            seq.push(WET, t)
            seq.accept_detections([DETECTION], t)
        self.assertEqual('COMPLETE', seq.baseline_capture['baseline_capture_status'])
        self.assertEqual(11, len(seq.baseline_frames))
        self.assertEqual(0, seq.baseline_capture['baseline_capture_duplicated_frames'])

    def test_capture_gap_uses_saved_anchor_without_inventing_duration(self):
        frames, times, audit = lock_baseline([DRY, WET], [0., 2.])
        self.assertEqual([0.], times)
        self.assertIs(DRY, frames[0])
        self.assertEqual('INTERRUPTED_CAPTURE', audit['baseline_capture_fallback_reason'])
        self.assertEqual(2, audit['baseline_capture_real_frame_count'])

    def test_duplicate_timestamps_do_not_count_as_distinct_observations(self):
        frames, times, audit = lock_baseline([DRY]*10, [0.]*10)
        self.assertEqual(1, len(frames))
        self.assertEqual(1, audit['baseline_capture_real_frame_count'])
        self.assertEqual(0., audit['baseline_capture_available_seconds'])

    def test_normal_sampling_jitter_keeps_all_frames_in_a_full_window(self):
        times = [0., .25, .50, .75, 1., 1.25, 1.5, 1.757]
        frames, _, audit = lock_baseline([DRY]*len(times), times, cutoff=2., window_start=0.)
        self.assertEqual('COMPLETE', audit['baseline_capture_status'])
        self.assertEqual(len(times), len(frames))
        self.assertAlmostEqual(1.757, audit['baseline_capture_available_seconds'])
        _, _, early = lock_baseline([DRY]*len(times), times, cutoff=1.85, window_start=0.)
        self.assertEqual('FROZEN_FALLBACK', early['baseline_capture_status'])


if __name__ == '__main__':
    unittest.main()
