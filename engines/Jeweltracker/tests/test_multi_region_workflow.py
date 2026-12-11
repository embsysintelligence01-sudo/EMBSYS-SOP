"""Integration checks for mode isolation, shared inference and pickup handoff."""
from concurrent.futures import Future
import unittest
from unittest.mock import Mock
import numpy as np

from continuous_testing import RubReference
from acid_freshness import footprint
from engines.purity.baseline_hands import BaselineHandChecks
from test_sop_revision import monitor_case, snap
from test_continuous_testing import scene, QUAD, Detector

DETECTION=dict(bbox=(128,107,143,139),confidence=.95)


class Hands:
    reason=staticmethod(BaselineHandChecks.reason)
    def request(self, frame, quad, timestamp):
        future=Future()
        future.set_result(dict(status='NO_HAND_OBSERVED',mask=np.zeros((256,256),bool)))
        return future


class MultiRegionWorkflowTests(unittest.TestCase):
    def test_existing_fresh_video_landmarks_are_reused_without_inference(self):
        with monitor_case() as (monitor,events):
            active=self.prepare(monitor,'Multi-Region Logic')
            monitor.box_trigger.hands=object()
            monitor.box_trigger.preview=dict(timestamp=10,shape=scene().shape[:2],hands=[])
            monitor.baseline_hands.request=Mock(side_effect=AssertionError('Duplicate hand inference'))
            self.feed(monitor,active,10)
            self.assertIsNotNone(active['multi_region'].samples[-1]['hands'])
            monitor.baseline_hands.request.assert_not_called()
            monitor.box_trigger.hands=None
            monitor._queue_finalization=Mock();monitor._finish(10.1)

    def test_mode_change_is_frozen_until_next_recording(self):
        with monitor_case() as (monitor,events):
            active=self.prepare(monitor,'Current Logic')
            monitor.multi_region_mode='Multi-Region Logic'
            self.assertNotIn('multi_region',active)
            self.assertEqual('Current Logic',active['acid_testing_mode'])
            monitor._queue_finalization=Mock();monitor._finish(10.1)
            monitor._new_cycle(2,snap(11,held=2),11)
            self.assertEqual('Multi-Region Logic',monitor.active['acid_testing_mode'])
            self.assertEqual('Multi-Region Logic',monitor.active['multi_region'].mode)
            self.assertEqual('Multi-Region Logic',[p for k,p in events if k=='begin'][-1]['acid_testing_mode'])
            monitor._finish(11.1)

    def prepare(self, monitor, mode):
        monitor.multi_region_mode=mode
        monitor.baseline_hands=Hands()
        monitor.reference=RubReference(monitor.models,scene(),9,QUAD,0)
        monitor._new_cycle(1,snap(10,held=1),10)
        if mode!='Current Logic':
            monitor.active['multi_region'].add_marks(footprint(DETECTION['bbox'],QUAD),10)
        return monitor.active

    def feed(self, monitor, active, timestamp, wet=False):
        monitor._acid_observation(timestamp,active['id'],[DETECTION] if wet else [],
            (scene(acid=wet),QUAD,True,True,False))

    def test_current_logic_is_default_and_has_no_region_state(self):
        with monitor_case() as (monitor,events):
            self.assertEqual('Current Logic',monitor.multi_region_mode)
            active=self.prepare(monitor,'Current Logic')
            self.assertNotIn('multi_region',active)
            monitor._queue_finalization=Mock()
            monitor._finish(10.1)

    def test_multi_region_does_not_set_legacy_single_acid_clock(self):
        with monitor_case() as (monitor,events):
            active=self.prepare(monitor,'Multi-Region Logic')
            for ts in np.arange(10,13,.2): self.feed(monitor,active,round(float(ts),3))
            self.feed(monitor,active,13,True);self.feed(monitor,active,13.2,True)
            self.assertIsNone(active['acid_onset'])
            self.assertEqual(1,active['multi_region'].snapshot()['acid_application_count'])
            self.assertEqual(18,active['visual_reaction_until'])
            self.assertIs(active,monitor.active)
            self.assertTrue(any(k=='multi_region' for k,_ in events))
            monitor._queue_finalization=Mock();monitor._finish(14)

    def test_next_pickup_preserves_old_pending_window_and_identity(self):
        with monitor_case() as (monitor,events):
            active=self.prepare(monitor,'Multi-Region Logic')
            for ts in np.arange(10,13,.2): self.feed(monitor,active,round(float(ts),3))
            self.feed(monitor,active,13,True);self.feed(monitor,active,13.2,True)
            monitor._queue_finalization=Mock()
            monitor._finish(14,reason='NEXT_JEWEL_PICKUP')
            monitor._new_cycle(2,snap(14,held=2),14)
            self.assertEqual(1,active['jewel_id'])
            self.assertEqual(2,monitor.active['jewel_id'])
            self.assertEqual(18,active['multi_region'].tests[0]['reaction_end'])
            self.assertEqual(0,len(monitor.active['multi_region'].tests))
            self.assertIn(1,monitor.captured_ids)
            self.assertTrue(monitor.acid_cancellations[active['id']].is_set())
            monitor._commit=Mock()
            monitor._save(active)
            self.assertEqual('REACTION_INCOMPLETE',active['multi_region'].tests[0]['classification_status'])
            monitor._finish(14.1)

    def test_compare_only_preserves_production_baseline_and_residue(self):
        with monitor_case() as (monitor,events):
            active=self.prepare(monitor,'Compare Only')
            before=monitor.acid_history.mask.copy()
            # Shadow timing can run before the production baseline is available.
            for ts in np.arange(10,13,.2): self.feed(monitor,active,round(float(ts),3))
            self.feed(monitor,active,13,True);self.feed(monitor,active,13.2,True)
            self.assertEqual(1,len(active['multi_region'].tests))
            self.assertIsNone(active['acid_onset'])
            # This hold is part of existing visual-candidate retention too.
            self.assertEqual(18,active['visual_reaction_until'])
            monitor._queue_finalization=Mock();monitor._finish(14)
            np.testing.assert_array_equal(before,monitor.acid_history.mask)

    def test_scanning_continues_beyond_first_reaction_in_multi_mode(self):
        with monitor_case() as (monitor,events):
            active=self.prepare(monitor,'Multi-Region Logic')
            monitor.revision=0;monitor.pose.quad=QUAD.copy()
            monitor.detector=Detector()
            monitor._box_cue=Mock(return_value=None)
            monitor._select_box_cycle=Mock()
            active['last_activity']=20
            active['baseline_at']=10
            active['return_frame']=scene();active['return_frame_timestamp']=10
            monitor.step(snap(20,frame=scene(acid=True)))
            self.assertIs(active,monitor.active)
            self.assertIsNotNone(monitor.acid_job)
            self.assertFalse(monitor.acid_context[4])
            monitor.acid_job.result(timeout=5)
            monitor._queue_finalization=Mock();monitor._finish(20.1)

    def test_finalization_uses_real_shared_journal_and_one_activity_clip(self):
        with monitor_case() as (monitor,events):
            active=self.prepare(monitor,'Multi-Region Logic')
            monitor.classifier=Mock()
            monitor.classifier.predict.return_value=dict(prediction='gold_22k',confidence=.95)
            for ts in np.arange(10,18.3,.2):
                ts=round(float(ts),3)
                frame=scene(acid=ts>=13)
                monitor.journal.offer(frame,ts)
                monitor.journal.queue.join()
                self.feed(monitor,active,ts,ts>=13)
            monitor._queue_finalization=Mock();monitor._finish(18.2)
            monitor._commit=Mock()
            monitor._save(active)
            record=monitor._commit.call_args.args[0]
            self.assertEqual(1,monitor.classifier.predict.call_count)
            self.assertTrue(record['capture_complete'])
            self.assertEqual('COMPLETE',record['multi_region']['acid_tests'][0]['classification_status'])
            self.assertEqual(record['rubbing_clip'],record['acid_clip'])
            self.assertEqual(1,len(list(active['directory'].glob('*.avi'))))

    def test_pending_global_mask_does_not_stop_other_mark_observations(self):
        with monitor_case() as (monitor,events):
            active=self.prepare(monitor,'Multi-Region Logic')
            monitor.revision=0;monitor.pose.quad=QUAD.copy()
            monitor._box_cue=Mock(return_value=None);monitor._select_box_cycle=Mock()
            active['last_activity']=20;active['baseline_at']=10
            active['return_frame']=scene();active['return_frame_timestamp']=10
            active['mask_candidate']=dict(timestamp=11)
            monitor._confirm_candidate=Mock()
            monitor.step(snap(20,frame=scene(mark=True)))
            self.assertIsNotNone(monitor.mask_job)
            monitor.mask_job[0].result(timeout=5)
            monitor._queue_finalization=Mock();monitor._finish(20.1)


if __name__=='__main__': unittest.main()
