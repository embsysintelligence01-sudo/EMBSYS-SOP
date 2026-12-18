import unittest
import numpy as np
from unittest.mock import Mock
from acid_application import AcidApplicationVerifier
from acid_freshness import FreshAcidGate, normalized
from classification_crop import ClassificationCrop
from test_acid_application import DETECTION
from test_continuous_testing import scene, QUAD, Detector
from test_sop_revision import monitor_case,snap

class FreshnessAdvisoryFlowTests(unittest.TestCase):
    def test_freshness_uncertainty_retains_prediction_and_requires_review(self):
        with monitor_case() as (m,events):
            m.request_report=Mock()
            prediction=dict(prediction='gold_22k',confidence=.97)
            record=dict(record_path=str(m.directory/'advisory_manifest.json'),jewel_id=1,
                prediction=prediction,issues=[],fresh_application_status='UNVERIFIED',
                rubbing_verified=True,mask_evidence_status='VERIFIED',acid_onset=101,
                acid_area_bbox=[125,100,148,145],reaction_coverage_status='COMPLETE',
                acid_target_status='ACID_OVERLAPS_NEW_RUB')
            m._commit(record)
            self.assertIs(prediction,record['prediction'])
            self.assertEqual('REVIEW_REQUIRED',record['sop_review_status'])
    def test_before_photo_refreshes_without_acid_detector_or_clearance(self):
        with monitor_case() as (m,events):
            m.acid_history.mask[:]=255
            m.acid_history.status='PREVIOUS_ACID_UNCERTAIN'
            m.step(snap(100,frame=scene(acid=True)))
            self.assertIsNotNone(m.reference_job)
            m.reference_job.result(timeout=5)
            m._collect_jobs()
            first=m.reference
            self.assertEqual(100,first.timestamp)
            self.assertIsNone(m.detector)
            # Wiping changes the next idle photo without waiting for a negative
            # detector result or a historical dry-reference comparison.
            m.step(snap(102.1,frame=scene()))
            m.reference_job.result(timeout=5)
            m._collect_jobs()
            self.assertGreater(m.reference.timestamp,first.timestamp)
            np.testing.assert_array_equal(scene(),m.reference.frame)
            self.assertEqual(2,len([e for e in events if e[0]=='reference']))

    def test_existing_patch_can_record_reaction_with_freshness_unverified(self):
        with monitor_case() as (m,events):
            image=scene(acid=True)
            m.step(snap(100,held=1,frame=image));a=m.active
            a.update(returned=100.1,baseline_at=100.2,return_frame=image,
                     fresh_gate=FreshAcidGate(np.full((256,256),255,np.uint8),image,QUAD))
            m._acid_observation(100.3,a['id'],[DETECTION],(image,QUAD,True,True,False))
            m._verify_application(a,image,QUAD,100.34,True,True)
            self.assertIsNotNone(a['acid_onset'])
            self.assertEqual('UNVERIFIED',a['fresh_application_status'])
            self.assertTrue(a['fresh_acid_evidence']['freshness_warning'])

    def test_weak_baseline_change_confirms_clear_patch_without_freshness_retry(self):
        faint=scene();faint[107:110,128:133]=(0,255,0)
        gate=FreshAcidGate(np.zeros((256,256),np.uint8),scene(),QUAD)
        best,_=gate.check(faint,QUAD,[DETECTION],10)
        self.assertTrue(best['freshness_warning'])
        verifier=AcidApplicationVerifier(gate.baseline,gate.old_mask)
        verifier.offer(faint,QUAD,best,10)
        self.assertIsNone(verifier.observe(faint,QUAD,10))
        onset,result=verifier.observe(faint,QUAD,10.04)
        self.assertEqual(10,onset)
        self.assertEqual('PATCH_OBSERVATION_TIME_FRESH_APPLICATION_UNVERIFIED',result['application_timing_status'])

    def test_classifier_crop_is_not_blocked_by_unchanged_baseline_patch(self):
        image=scene(acid=True)
        crop=ClassificationCrop(normalized(image,QUAD))
        crop.observe(image,QUAD,[DETECTION],10)
        crop.observe(image,QUAD,[DETECTION],10.2)
        self.assertIsNotNone(crop.best)
        self.assertEqual(DETECTION['bbox'],crop.best['bbox'])

    def test_recorded_recovery_retains_uncertainty_for_unchanged_patch(self):
        with monitor_case() as (m,events):
            m.step(snap(100,held=1));a=m.active;m.detector=Detector()
            image=scene(acid=True)
            a.update(returned=100.1,baseline_at=100.2,return_frame=image,
                     fresh_gate=FreshAcidGate(np.zeros((256,256),np.uint8),image,QUAD),
                     poses=[(100+i*.1,QUAD.copy()) for i in range(25)])
            for i in range(25):m.journal.offer(image,100+i*.1)
            m.journal.queue.join()
            # Candidate sources must remain strictly later than the baseline.
            onset,best,_,_=m._search_recording(a,100.3,102.3)
            self.assertIsNotNone(onset)
            self.assertEqual('UNVERIFIED',best['fresh_application_status'])
            self.assertLess(best['patch_changed_fraction'],.5)  # Recorded JPEG pixels differ from the raw baseline.


if __name__=='__main__':unittest.main()
