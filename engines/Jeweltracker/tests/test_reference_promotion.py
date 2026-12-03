"""Frozen provisional capture and separately validated classifier comparisons."""
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, patch
import unittest
import numpy as np
import test_nonblocking_reference as references
from test_sop_revision import monitor_case, contact
from test_continuous_testing import scene, QUAD
from test_acid_application import DETECTION
from test_landmark_baseline import FakeHands, completed
from engines.purity.baseline_hands import BaselineHandChecks


class ReferencePromotionTests(unittest.TestCase):
    def prepare(self,m):
        checks=BaselineHandChecks(lambda:FakeHands());self.addCleanup(checks.close)
        m.enable_hand_baselines(checks)
        a=references.NonblockingReferenceTests.start(self,m)
        m._baseline(a,scene(),100.2,QUAD,source='PROVISIONAL_TRACKING_UNCERTAINTY')
        original=Path(a['baseline_start_image']);contents=original.read_bytes()
        m._contact(a,contact(102,confirmed=True));a['post_rub_at']=102.1
        a['poses']=[(100+i*.1,QUAD.copy()) for i in range(160)]
        return a,original,contents

    def frames(self,m,a):
        for ts in (102.2,102.8,103.4,104,104.6,105.2,105.8,106.4,107,107.6,108.2,108.8):
            m.journal.offer(scene(),ts)
        m.journal.queue.join()

    def test_live_promotion_preserves_first_reference_and_validates_comparison(self):
        with monitor_case() as (m,events):
            a,original,contents=self.prepare(m);self.frames(m,a)
            m._buffer_baseline(a,scene(),QUAD,102.2)
            m._request_baseline_hands(a,scene(),QUAD,102.2)
            a['baseline_hand_samples'][102.2].result(3)
            m._promote_live_comparison(a)
            self.assertEqual(102.2,a['baseline_at'])
            self.assertEqual(str(original),a['initial_reference']['image'])
            self.assertEqual(contents,original.read_bytes())
            self.assertNotEqual(str(original),a['validated_baseline']['image'])
            self.assertEqual('USABLE_COMPARISON',m._baseline_quality(a,wait=True)['status'])
            self.assertTrue(any(k=='baseline' and e.get('comparison_validated') for k,e in events))

    def test_live_detector_callback_promotes_reference_and_confirms_later_patch(self):
        with monitor_case() as (m,events):
            a,_,_=self.prepare(m);self.frames(m,a)
            m._buffer_baseline(a,scene(),QUAD,102.2)
            m._request_baseline_hands(a,scene(),QUAD,102.2)
            a['baseline_hand_samples'][102.2].result(3)
            m.last_ts=109
            m._acid_observation(109,a['id'],[DETECTION],(scene(acid=True),QUAD,True,True))
            m._verify_application(a,scene(acid=True),QUAD,109.05,True,True)
            self.assertEqual(109,a['acid_onset'])
            self.assertEqual(102.2,a['validated_baseline']['timestamp'])
            self.assertEqual(100.2,a['initial_reference']['timestamp'])

    def test_pending_landmarks_never_block_live_monitoring(self):
        with monitor_case() as (m,events):
            a,_,_=self.prepare(m);self.frames(m,a)
            m._buffer_baseline(a,scene(),QUAD,102.2)
            a['baseline_hand_samples'][102.2]=Future()
            m._promote_live_comparison(a)
            self.assertEqual(100.2,a['baseline_at'])
            self.assertIsNone(a.get('validated_baseline'))

    def test_live_confirmed_acid_still_repairs_post_rub_baseline(self):
        with monitor_case() as (m,events):
            a,original,contents=self.prepare(m);self.frames(m,a)
            a.update(acid_onset=109,detector_bbox=DETECTION['bbox'],acid_source_quad=QUAD,finished=114)
            self.assertEqual('BASELINE_BEFORE_RUBBING_END',m._baseline_quality(a,wait=True)['reason'])
            m._repair_classification_baseline(a)
            self.assertEqual('VALIDATED',a['baseline_recovery_validation']['status'])
            self.assertGreater(a['baseline_at'],102.1);self.assertLess(a['baseline_at'],109)
            self.assertEqual('USABLE_COMPARISON',m._baseline_quality(a,wait=True)['status'])
            self.assertEqual(contents,original.read_bytes())
            record=m._record(a)
            self.assertEqual(str(original),record['initial_reference']['image'])
            self.assertEqual(a['baseline_at'],record['validated_baseline']['timestamp'])

    def test_pre_departure_model_hit_does_not_poison_new_comparison_interval(self):
        with monitor_case() as (m,events):
            a,_,_=self.prepare(m)
            a['possible_acid_events']=[dict(timestamp=102.05,baseline_cutoff_eligible=True)]
            a['acid_candidate_events']=[dict(candidate_at=102.05,status='CANDIDATE_RECORDING')]
            a['post_rub_acid_candidate_at']=102.05
            self.assertIsNone(m._first_acid_candidate(a))
            m._acid_observation(109,a['id'],[DETECTION],(scene(acid=True),QUAD,True,True))
            self.assertEqual(109,m._first_acid_candidate(a))
            self.assertEqual(109,a['post_rub_acid_candidate_at'])
            self.assertTrue(any(k=='acid_detection' and e.get('provisional') for k,e in events))

    def test_candidate_at_departure_timestamp_remains_a_hard_comparison_boundary(self):
        with monitor_case() as (m,events):
            a,_,_=self.prepare(m)
            a['possible_acid_events']=[dict(timestamp=102.1,baseline_cutoff_eligible=True)]
            self.assertEqual(102.1,m._first_acid_candidate(a))
            m._buffer_baseline(a,scene(acid=True),QUAD,102.1)
            self.assertFalse(a.get('baseline_candidates'))

    def test_validated_acid_before_departure_is_never_discarded(self):
        with monitor_case() as (m,events):
            a,_,_=self.prepare(m);self.frames(m,a)
            a.update(acid_onset=101.5,detector_bbox=DETECTION['bbox'],acid_source_quad=QUAD)
            self.assertEqual(101.5,m._first_acid_candidate(a))
            m._repair_classification_baseline(a)
            self.assertIsNone(a.get('validated_baseline'))
            self.assertEqual(100.2,a['baseline_at'])

    def test_geometry_change_or_only_post_acid_frames_cannot_be_promoted(self):
        for moved in (False,True):
            with self.subTest(moved=moved),monitor_case() as (m,events):
                a,_,_=self.prepare(m)
                for ts in (109,109.5,110):m.journal.offer(scene(acid=True),ts)
                m.journal.queue.join()
                a.update(acid_onset=109,detector_bbox=DETECTION['bbox'],acid_source_quad=QUAD)
                if moved:a['geometry_invalidated_at']=102
                m._repair_classification_baseline(a)
                self.assertIsNone(a.get('validated_baseline'))
                self.assertEqual(100.2,a['baseline_at'])

    def test_recovery_samples_late_clear_frames_in_long_pre_acid_window(self):
        with monitor_case() as (m,events):
            a,_,_=self.prepare(m)
            a['poses']=[(100+i*.1,QUAD.copy()) for i in range(230)]
            for ts in np.arange(102.2,117.8,.5):
                m.journal.offer(scene(),float(ts));m.journal.queue.join()
            a.update(acid_onset=118,detector_bbox=DETECTION['bbox'],acid_source_quad=QUAD,finished=123)
            original_check=m._baseline_hand_check
            def check(activity,wait=False):
                actual=original_check(activity,wait)
                return lambda support,ts:'BASELINE_HAND_OVER_ACID_ROI' if ts<116 else actual(support,ts)
            with patch.object(m,'_baseline_hand_check',side_effect=check):
                m._repair_classification_baseline(a)
            self.assertGreaterEqual(a['validated_baseline']['timestamp'],116)
            self.assertLess(a['validated_baseline']['timestamp'],118)
            self.assertLessEqual(len(a['baseline_recovery_validation']['rejections']),12)

    def test_full_finalizer_runs_existing_classifier_using_repaired_reference(self):
        with monitor_case() as (m,events):
            a,original,contents=self.prepare(m)
            m.backup_config['enabled']=False
            for i in range(142):
                ts=100+i*.1
                m.journal.offer(scene(acid=ts>=109),ts);m.journal.queue.join()
            best=dict(DETECTION,source_frame=scene(acid=True),quad=QUAD.copy(),
                      application_verification='DETECTOR_AND_VISIBLE_PERSISTENT_PATCH')
            m._set_acid(a,109,best)
            m.classifier=Mock();m.classifier.predict.return_value=dict(prediction='non_gold',confidence=.91)
            m._finish(114.1);m.drain_finalization()
            record=m.tests[0]
            self.assertEqual('VALIDATED',record['baseline_recovery_validation']['status'])
            self.assertEqual('USABLE_COMPARISON',record['baseline_hand_check']['status'])
            self.assertEqual('COMPLETE',record['reaction_coverage_status'])
            self.assertEqual('non_gold',record['prediction']['prediction'])
            self.assertGreaterEqual(record['classification_baseline_window'][0],102.1)
            self.assertLess(record['classification_baseline_window'][1],109)
            m.classifier.predict.assert_called_once()
            self.assertEqual(contents,original.read_bytes())
            from audit_report import render_report
            import subprocess
            report=m.directory/'reference_audit.pdf'
            render_report(report,m.directory,[dict(id=1)],[record],[],lambda p:str(p))
            text=subprocess.check_output(['pdftotext',str(report),'-'],text=True)
            self.assertIn('Original reference',text)
            self.assertIn('Post-rubbing comparison',text)
            self.assertIn('VALIDATED COMPARISON',text)


if __name__=='__main__':unittest.main()
