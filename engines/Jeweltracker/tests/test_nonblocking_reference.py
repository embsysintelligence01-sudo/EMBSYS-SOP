"""Production ordering: capture a reference before current-interval acid events."""
from pathlib import Path
import unittest
from unittest.mock import Mock,patch
import numpy as np

from test_sop_revision import monitor_case,snap,contact
from test_continuous_testing import scene,QUAD
from test_acid_application import DETECTION
from test_landmark_baseline import FakeHands
from engines.purity.baseline_hands import BaselineHandChecks
from engines.purity.acid_visual_evidence import save_visual_evidence
from engines.purity.workflow import draw_workflow


class NonblockingReferenceTests(unittest.TestCase):
    def start(self,m):
        m.enable_geometry_manager();m.step(snap(98.5))
        for ts in (99,99.2,99.4):
            m.geometry_manager.observe(dict(timestamp=ts,bbox=(80,60,220,200),confidence=.9,
                quad=QUAD,polygon=QUAD),ts,scene().shape,alignment_revision=m.geometry_alignment_revision)
        m.step(snap(100,held=1));a=m.active
        m._contact(a,contact(100.05,confirmed=False))
        return a

    def test_coin_candidate_before_departure_cannot_block_reference_or_later_acid(self):
        checks=BaselineHandChecks(lambda:FakeHands());self.addCleanup(checks.close)
        with monitor_case() as (m,events):
            m.enable_hand_baselines(checks);a=self.start(m)
            m._acid_observation(100.183,a['id'],[DETECTION],(scene(),QUAD,False,True))
            a['post_rub_at']=100.250
            m._baseline(a,scene(),100.33,QUAD,source='POST_RUB_JEWEL_DEPARTURE')
            self.assertEqual(100.33,a['baseline_at'])
            self.assertEqual(100.33,a['acid_monitoring_started_at'])
            self.assertIsNone(m._first_acid_candidate(a))
            self.assertEqual('USABLE_COMPARISON',m._baseline_quality(a,wait=True)['status'])
            # A late callback from before capture must not be applied to this interval.
            m._acid_observation(100.20,a['id'],[DETECTION],(scene(),QUAD,False,True))
            self.assertIsNone(m._first_acid_candidate(a))
            m._acid_observation(105,a['id'],[DETECTION],(scene(acid=True),QUAD,False,True))
            self.assertEqual(105,m._first_acid_candidate(a))
            self.assertTrue(a['application_verifier'].pending)

    def test_hidden_jewel_starts_provisional_reference_without_a_rubbed_mask(self):
        checks=BaselineHandChecks(lambda:FakeHands());self.addCleanup(checks.close)
        with monitor_case() as (m,events):
            m.enable_hand_baselines(checks);a=self.start(m)
            s=snap(100.2,held=1);s['tracks'][0]['spot']='hand'
            m.step(s)
            self.assertEqual(100.2,a['baseline_at'])
            self.assertTrue(a['reference_provisional'])
            self.assertIsNone(a.get('post_rub_at'));self.assertIsNone(a['mask'])
            self.assertEqual('BASELINE_RUBBING_END_UNCONFIRMED',m._baseline_quality(a,wait=True)['reason'])
            first=a['fresh_gate'].baseline.copy();path=a['baseline_start_image']
            m._baseline(a,scene(acid=True),101,QUAD,source='PROVISIONAL_TRACKING_UNCERTAINTY')
            self.assertEqual(path,a['baseline_start_image'])
            np.testing.assert_array_equal(first,a['fresh_gate'].baseline)
            self.assertTrue(Path(path).is_file())

    def test_missing_jewel_and_unknown_identity_still_start_capture(self):
        with monitor_case() as (m,events):
            a=self.start(m);a['jewel_id']=None
            s=snap(100.2);s['tracks']=[];m.step(s)
            self.assertTrue(a['reference_provisional']);self.assertIsNone(a['jewel_id'])
            self.assertIsNotNone(a['baseline_at'])

    def test_no_contact_does_not_invent_a_reference(self):
        with monitor_case() as (m,events):
            a=self.start(m);a['post_rub_contact_at']=None
            s=snap(100.2);s['tracks']=[];m.step(s)
            self.assertIsNone(a['baseline_at'])

    def test_simplified_uses_current_candidate_departure_and_baseline_obstructions(self):
        from test_baseline_activity_handoff import HandChecks
        from engines.purity.hand_entry import HandEntries
        from engines.purity.pickup_trigger import visibility
        for simplified in (False, True):
            with self.subTest(simplified=simplified), monitor_case() as (m, _):
                m.enable_hand_baselines(HandChecks())
                a = self.start(m)
                m.simplified_trigger = simplified
                m.hand_entries = HandEntries()
                a.update(jewel_id=None, recording_candidate_ids=[1], identity_status='MISSED_OR_AMBIGUOUS')
                with patch.object(m, '_select_hand_entry_cycle'), patch.object(m, '_select_box_cycle'):
                    for at in (100.2, 100.4, 100.6):
                        s = dict(snap(at, frame=scene(mark=True)), box_settings={'points': ()})
                        s['tracks'][0].update(box=(285, 85, 315, 115), fresh_gold=True)
                        s['tracks'][1].update(box=(125, 105, 145, 140), fresh_gold=True, in_hand=False)
                        self.assertEqual(visibility(s['tracks'][0], at, False),
                                         m._track_visibility(s['tracks'][0], at, False))
                        m.step(s)
                self.assertEqual('PROVISIONAL_PICKUP_CANDIDATE', a['rub_departure']['association'])
                self.assertEqual(100.2, a['post_rub_at'])
                self.assertTrue(a['baseline_candidates'])
                self.assertTrue(all(not item['held_jewels'] for item in a['baseline_candidates']))
                self.assertIsNotNone(a['validated_baseline'])
                m._acid_observation(101., a['id'], [DETECTION], (scene(acid=True), QUAD, True, True))
                m._verify_application(a, scene(acid=True), QUAD, 101.3, True, True)
                self.assertIsNotNone(a['acid_onset'])

    def test_candidate_then_resumed_contact_cannot_replace_frozen_reference(self):
        with monitor_case() as (m,events):
            a=self.start(m);a['post_rub_at']=100.25
            m._baseline(a,scene(),100.33,QUAD,source='POST_RUB_JEWEL_DEPARTURE')
            original=a['baseline_start_image']
            a['acid_candidate_events']=[dict(candidate_at=101,status='CANDIDATE_RECORDING')]
            m._contact(a,contact(101.2,confirmed=True))
            m._baseline(a,scene(acid=True),102,QUAD,source='POST_RUB_JEWEL_DEPARTURE')
            self.assertEqual(original,a['baseline_start_image'])
            self.assertEqual(100.33,a['baseline_at'])
            self.assertEqual('FROZEN_AFTER_CANDIDATE_CONTACT_RESUMED',a['reference_status'])

    def test_raw_reference_is_saved_without_precise_geometry(self):
        with monitor_case() as (m,events):
            a=self.start(m)
            m._baseline(a,scene(),100.2,None,source='PROVISIONAL_TRACKING_UNCERTAINTY')
            self.assertTrue(Path(a['baseline_start_image']).is_file())
            self.assertEqual('UNAVAILABLE',a['reference_geometry_status'])
            self.assertIsNone(a['fresh_gate'].baseline)
            m._acid_observation(101,a['id'],[DETECTION],(scene(acid=True),None,False,False))
            self.assertEqual(DETECTION['bbox'],events[-1][1]['bbox'])
            self.assertTrue(events[-1][1]['provisional'])

    def test_geometry_change_keeps_original_reference_and_marks_alignment_uncertain(self):
        with monitor_case() as (m,events):
            a=self.start(m);a['post_rub_at']=100.25
            m._baseline(a,scene(),100.33,QUAD,source='POST_RUB_JEWEL_DEPARTURE')
            image=a['baseline_start_image']
            with patch.object(m.geometry_manager,'observe',return_value=True):m._geometry_observe(snap(102))
            self.assertEqual(100.33,a['baseline_at'])
            self.assertEqual(image,a['baseline_start_image'])
            self.assertIn('geometry_invalidated_at',a)
            self.assertEqual('ALIGNMENT_UNVERIFIED_AFTER_GEOMETRY_CHANGE',a['reference_geometry_status'])
            m._baseline(a,scene(acid=True),103,QUAD,source='PROVISIONAL_TRACKING_UNCERTAINTY')
            self.assertEqual(image,a['baseline_start_image'])

    def test_exact_detector_input_survives_recorder_sampling_mismatch(self):
        with monitor_case() as (m,events):
            a=self.start(m);a['finished']=106
            m._acid_observation(100.183,a['id'],[DETECTION],(scene(acid=True),QUAD,False,True))
            for ts in (100.25,101,102,103,104,105.1):m.journal.offer(scene(acid=True),ts)
            m.journal.queue.join()
            record=dict(prediction=None,acid_onset=None)
            save_visual_evidence(m,a,record)
            self.assertNotIn('error',record['acid_visual_evidence'])
            self.assertEqual('PRESERVED_DETECTOR_INPUT',record['acid_visual_evidence']['source_frame_origin'])
            self.assertEqual(100.183,record['reaction_first_timestamp'])
            self.assertTrue(Path(record['acid_detection_image']).is_file())
            self.assertIsNone(record['prediction'])

    def test_candidate_overlay_is_drawn_without_baseline_verification(self):
        frame=scene();before=frame.copy()
        draw_workflow(frame,dict(phase='BASELINE'),acid=dict(bbox=(125,100,148,145),detected=False))
        self.assertFalse(np.array_equal(before[99:147,124:150],frame[99:147,124:150]))

    def test_worker_keeps_contact_observation_open_after_provisional_capture(self):
        import test_contact_gate as gates
        w=gates.ContactWorkerGateTests().worker()
        w.continuous_event('begin',jewel_id=None,token='hidden',timestamp=100)
        w.continuous_event('baseline',jewel_id=None,token='hidden',timestamp=100.2,
                           photo=scene(),nonblocking_reference=True,reference_provisional=True)
        self.assertEqual('hidden',w.continuous_contact_token)
        w.continuous_event('mask',jewel_id=None,token='hidden',timestamp=100.3,
                           mask=np.ones((10,10)),stone=(100,100,110,110),photo=scene(),nonblocking_reference=True)
        self.assertEqual('hidden',w.continuous_contact_token)

    def test_provisional_reference_never_becomes_a_verified_sop_pass(self):
        with monitor_case() as (m,events):
            record=dict(cycle_id='provisional',record_path=str(m.directory/'provisional.json'),
                issues=[],jewel_id=1,reference_provisional=True,
                prediction=dict(prediction='gold_22k',confidence=.9))
            with patch.object(m,'request_report'):m._commit(record)
            self.assertEqual('REVIEW_REQUIRED',record['sop_review_status'])


if __name__=='__main__':unittest.main()
