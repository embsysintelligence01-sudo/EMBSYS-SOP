import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from engines.purity.workflow import ContinuousMonitor
from engines.purity.recovery import recover_contact
from engines.purity.tracking_optimization import EVIDENCE_MODES, ExperimentalConfiguration
from shared.inference.resources import (InferenceResources, recovery_context, recorded_inference_disabled,
                                        identity_training_context)


class EvidenceModesTests(unittest.TestCase):
    def test_live_only_does_not_reconstruct_rubbing_from_recorded_frames(self):
        journal = Mock()
        activity = dict(started=1., finished=3., acid_onset=None, stone_observations=[])
        result = recover_contact(journal, activity, Mock(), Mock(), allow_replay=False)
        journal.between.assert_not_called()
        journal.read.assert_not_called()
        self.assertFalse(result['rubbing_verified'])

    def test_baseline_sources_remain_exact_and_bounded(self):
        activity = dict(started=0., baseline_contact_at=0., nonblocking_reference=True,
                        evidence_processing_mode=EVIDENCE_MODES[1])
        quad = np.array([[0,0],[15,0],[15,15],[0,15]], np.float32)
        for index in range(30):
            frame = np.full((16,16,3), index, np.uint8)
            ContinuousMonitor._buffer_baseline(activity, frame, quad, 1.+index*.25)
            self.assertIs(frame, activity['baseline_candidates'][-1]['source_frame'])
        self.assertLessEqual(len(activity['baseline_candidates']), 12)

    def test_current_is_default_and_modes_validate(self):
        self.assertEqual(EVIDENCE_MODES[0], ExperimentalConfiguration().evidence_mode)
        for mode in EVIDENCE_MODES:
            self.assertEqual(mode, ExperimentalConfiguration(evidence_mode=mode).manifest()['evidence_mode'])

    def test_recovery_waits_for_stop_and_live_only_stays_disabled(self):
        monitor = ContinuousMonitor.__new__(ContinuousMonitor)
        monitor.stop_event = threading.Event()
        monitor.evidence_mode = EVIDENCE_MODES[1]
        self.assertTrue(monitor._recorded_inference_disabled())
        self.assertEqual((None, None, 1, []), monitor._search_recording({}, 1, 2))
        monitor.stop_event.set()
        self.assertFalse(monitor._recorded_inference_disabled())
        monitor.evidence_mode = EVIDENCE_MODES[2]
        self.assertTrue(monitor._recorded_inference_disabled())

    def test_live_only_rejects_native_recovery_but_accepts_live_slots(self):
        resources = InferenceResources()
        resources.evidence_mode = EVIDENCE_MODES[2]
        with resources.slot('gold'):
            pass
        with identity_training_context(), resources.slot('identity_embedding'):
            pass  # Initial gallery preparation is necessary live work.
        with recovery_context():
            self.assertTrue(recorded_inference_disabled(SimpleNamespace(resources=resources)))
            for task in ('stone', 'identity', 'identity_embedding', 'rubbed_mark', 'recovery_acid'):
                with self.assertRaises(RuntimeError):
                    with resources.slot(task):
                        self.fail('Recorded inference was admitted: '+task)

    def test_unconfirmed_nozzle_contact_preserves_verified_clearance(self):
        monitor = ContinuousMonitor.__new__(ContinuousMonitor)
        monitor.evidence_mode = EVIDENCE_MODES[1]
        monitor.resources = Mock()
        active = dict(departure_required=True, acid_onset=None, rub_departure={'confirmed_at':1.},
                      validated_baseline={'timestamp':1.2}, return_status='UNVERIFIED')
        before = dict(active)
        monitor._contact(active, dict(timestamp=2., confirmed=False))
        self.assertEqual(before, active)
        monitor.resources.count.assert_called_once_with('unassociated_contact_after_return')

    def test_live_finalization_is_durable_and_waits_for_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = ContinuousMonitor.__new__(ContinuousMonitor)
            monitor.evidence_mode = EVIDENCE_MODES[1]
            monitor.stop_event = threading.Event()
            monitor.final_lock = threading.Lock()
            monitor.final_pending = 0
            monitor.deferred_dir = Path(directory)
            monitor.baseline_hands = None
            monitor.finish_pool = Mock()
            monitor._performance_log = Mock()
            monitor._queue_finalization(dict(id='test_a', pickup_evidence_only=True,
                                            stop_search=threading.Event()))
            self.assertTrue((Path(directory)/'test_a.pkl').is_file())
            monitor._schedule_deferred()
            monitor.finish_pool.submit.assert_not_called()
            monitor.stop_event.set()
            monitor._schedule_deferred()
            monitor.finish_pool.submit.assert_called_once()
            self.assertEqual('test_a', monitor.finish_pool.submit.call_args.args[1]['id'])
            self.assertNotIn('stop_search', monitor.finish_pool.submit.call_args.args[1])


if __name__ == '__main__':
    unittest.main()
