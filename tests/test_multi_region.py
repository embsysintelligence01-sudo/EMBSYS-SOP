"""Synthetic camera evidence for opt-in multi-region state and crop isolation."""
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from engines.purity.multi_region import MultiRegionSession, aggregate

QUAD=np.float32([[0,0],[255,0],[255,255],[0,255]])
BOXES=((35,70,55,110),(175,70,195,110))


def scene(wet=()):
    frame=np.full((256,256,3),65,np.uint8)
    for index in wet:
        x1,y1,x2,y2=BOXES[index]
        frame[y1:y2,x1:x2]=(0,180,0)
    return frame


def hands(block=()):
    mask=np.zeros((256,256),bool)
    for index in block:
        x1,y1,x2,y2=BOXES[index]
        mask[y1-4:y2+4,x1-4:x2+4]=True
    return dict(status='OBSERVED' if block else 'NO_HAND_OBSERVED',mask=mask)


def mark(index):
    mask=np.zeros((256,256),np.uint8)
    x1,y1,x2,y2=BOXES[index]
    mask[y1:y2,x1:x2]=255
    return mask


def detections(wet):
    return [dict(bbox=BOXES[i],confidence=.95) for i in wet]


class Journal:
    def __init__(self): self.entries=[]
    def add(self,ts,frame): self.entries.append(dict(timestamp=ts,frame=frame))
    def between(self,start,end,fps=5):
        selected=[];previous=-1e9
        for entry in self.entries:
            ts=entry['timestamp']
            if start<=ts<=end and ts-previous>=1/fps-.001:
                selected.append(entry);previous=ts
        return selected
    def read(self,entry): return entry['frame']


class MultiRegionTests(unittest.TestCase):
    def setUp(self):
        self.session=MultiRegionSession('Multi-Region Logic')
        self.session.add_marks(mark(0)|mark(1),0)
        self.journal=Journal()

    def observe(self,ts,wet=(),block=(),found=None,quad=QUAD):
        frame=scene(wet)
        self.journal.add(ts,frame)
        self.session.observe(frame,quad,detections(wet) if found is None else found,ts,hands(block),quad is not None)

    def baseline(self):
        for ts in np.arange(0,3,.2): self.observe(round(float(ts),3))

    def finish(self,end=9):
        self.session.close(end)
        classifier=Mock()
        classifier.predict.return_value=dict(prediction='gold_22k',confidence=.95)
        result=self.session.classify(self.journal,classifier,lambda *args:'image.jpg',Path('.'))
        return result,classifier

    def test_repeated_rubbing_same_location_keeps_rub_id(self):
        for ts in range(1,10): self.session.add_marks(mark(0),ts)
        self.assertEqual(['R1','R2'],[r['rub_id'] for r in self.session.regions])
        self.assertEqual(10,self.session.regions[0]['observations'])

    def test_separate_marks_have_separate_ids(self):
        self.assertEqual(2,self.session.snapshot()['rubbed_region_count'])

    def test_sequential_acid_keeps_first_timer_and_dry_region_baseline(self):
        self.baseline()
        self.observe(3,(0,));self.observe(3.2,(0,))
        first_end=self.session.tests[0]['reaction_end']
        for ts in np.arange(3.4,5,.2): self.observe(round(float(ts),3),(0,))
        self.assertEqual('DRY_BASELINE_AVAILABLE',self.session.regions[1]['baseline_status'])
        self.assertGreater(self.session.regions[1]['baselines'][-1]['timestamp'],4)
        self.observe(5,(0,1));self.observe(5.2,(0,1))
        self.assertEqual(first_end,self.session.tests[0]['reaction_end'])
        self.assertEqual(10,self.session.tests[1]['reaction_end'])
        self.assertEqual(['R2'],self.session.tests[1]['rub_ids'])

    def test_simultaneous_applications_get_independent_results(self):
        self.baseline()
        for ts in np.arange(3,8.3,.2): self.observe(round(float(ts),3),(0,1))
        result,classifier=self.finish()
        self.assertEqual(2,result['acid_application_count'])
        self.assertEqual(2,classifier.predict.call_count)
        self.assertEqual('CONSISTENT_PREDICTIONS',result['result_status'])
        json.dumps(result)
        self.assertEqual(['R1'],result['acid_tests'][0]['rub_ids'])
        self.assertEqual(['R2'],result['acid_tests'][1]['rub_ids'])

    def test_persistent_patch_does_not_create_more_applications(self):
        self.baseline()
        for ts in np.arange(3,12,.2): self.observe(round(float(ts),3),(0,))
        self.assertEqual(1,len(self.session.tests))
        self.assertEqual('READY',self.session.tests[0]['state'])

    def test_acid_on_only_one_mark_leaves_other_dry(self):
        self.baseline();self.observe(3,(0,));self.observe(3.2,(0,))
        self.assertEqual(1,len(self.session.tests))
        self.assertEqual('DRY_BASELINE_AVAILABLE',self.session.regions[1]['baseline_status'])

    def test_acid_spreading_across_marks_is_uncertain_not_another_dose(self):
        self.baseline();self.observe(3,(0,));self.observe(3.2,(0,))
        spreading=dict(bbox=(35,70,195,110),confidence=.95)
        self.observe(3.4,(0,1),found=[spreading])
        self.assertEqual(1,len(self.session.tests))
        self.assertIn('SPREAD_OR_REAPPLICATION_UNDISTINGUISHABLE',self.session.tests[0]['uncertainties'])
        self.assertEqual(['R1','R2'],self.session.tests[0]['rub_ids'])

    def test_same_location_rearms_only_after_observed_dry_clearance(self):
        self.baseline()
        for ts in np.arange(3,8.3,.2): self.observe(round(float(ts),3),(0,))
        for ts in np.arange(8.4,11.1,.2): self.observe(round(float(ts),3))
        self.observe(11.2,(0,));self.observe(11.4,(0,))
        self.assertEqual(2,len(self.session.tests))
        self.assertEqual(['R1'],self.session.tests[1]['rub_ids'])
        self.assertEqual(8,self.session.tests[0]['reaction_end'])

    def test_detector_misses_do_not_rearm_wet_residue(self):
        self.baseline();self.observe(3,(0,));self.observe(3.2,(0,))
        for ts in np.arange(3.4,6,.2): self.observe(round(float(ts),3),(0,),found=[])
        self.observe(6.2,(0,))
        self.assertEqual(1,len(self.session.tests))

    def test_previous_residue_does_not_become_new_test(self):
        self.session=MultiRegionSession('Multi-Region Logic',mark(0))
        self.session.add_marks(mark(0)|mark(1),0)
        self.observe(0,(0,));self.observe(.2,(0,));self.observe(.4,(0,))
        self.assertEqual(0,len(self.session.tests))
        self.assertIn('PREVIOUS_RESIDUE',self.session.events[0]['status'])

    def test_missing_baseline_is_local_to_one_region(self):
        for ts in np.arange(0,3,.2): self.observe(round(float(ts),3),block=(1,))
        for ts in np.arange(3,8.3,.2): self.observe(round(float(ts),3),(0,1))
        result,classifier=self.finish()
        self.assertEqual(1,classifier.predict.call_count)
        self.assertIn('MISSING_LOCAL_BASELINE',result['acid_tests'][1]['uncertainties'])
        self.assertEqual('COMPLETE',result['acid_tests'][0]['classification_status'])

    def test_early_acid_classifies_with_one_frozen_real_baseline(self):
        for ts in (0.,.2,.4,.6,.8): self.observe(ts)
        for ts in np.arange(1.,6.3,.2): self.observe(round(float(ts),3),(0,))
        result,classifier=self.finish(6.3)
        test=result['acid_tests'][0]
        self.assertEqual('COMPLETE',test['classification_status'])
        self.assertEqual('FROZEN_FALLBACK',test['baseline_capture_status'])
        self.assertEqual(1,test['frame_counts']['baseline'])
        self.assertEqual(0,test['baseline_capture_duplicated_frames'])
        self.assertLess(test['baseline_capture_timestamps'][0],test['candidate_at'])
        self.assertEqual(1,classifier.predict.call_count)
        self.assertEqual(1,len(classifier.predict.call_args.args[0]))

    def test_hand_obstruction_is_independent_per_reaction(self):
        self.baseline()
        for ts in np.arange(3,8.3,.2):
            self.observe(round(float(ts),3),(0,1),block=(1,) if 4<ts<5 else ())
        result,classifier=self.finish()
        self.assertEqual(1,classifier.predict.call_count)
        self.assertEqual('COMPLETE',result['acid_tests'][0]['classification_status'])
        self.assertIn('REACTION_OBSTRUCTED',result['acid_tests'][1]['classification_blockers'])

    def test_contradictory_predictions_are_preserved(self):
        self.assertEqual('CONTRADICTORY_PREDICTIONS',aggregate([
            dict(prediction=dict(prediction='gold_22k'),classification_status='COMPLETE'),
            dict(prediction=dict(prediction='non_gold'),classification_status='COMPLETE')]))

    def test_conflicting_classifier_outputs_remain_separate_in_report(self):
        self.baseline()
        for ts in np.arange(3,8.3,.2): self.observe(round(float(ts),3),(0,1))
        self.session.close(9)
        classifier=Mock()
        classifier.predict.side_effect=[dict(prediction='gold_22k',confidence=.95),dict(prediction='non_gold',confidence=.96)]
        result=self.session.classify(self.journal,classifier,lambda *args:'image.jpg',Path('.'))
        self.assertEqual('CONTRADICTORY_PREDICTIONS',result['result_status'])
        self.assertEqual(['gold_22k','non_gold'],[t['prediction']['prediction'] for t in result['acid_tests']])

    def test_new_contact_invalidates_only_local_baseline(self):
        self.baseline()
        self.session.note_contact(mark(1),3)
        self.assertTrue(self.session.regions[0]['baselines'])
        self.assertFalse(self.session.regions[1]['baselines'])
        self.observe(3,(0,));self.observe(3.2,(0,))
        self.assertTrue(self.session.regions[0]['baselines'])
        self.assertFalse(self.session.regions[1]['baselines'])
        self.observe(3.4,(0,))
        self.assertGreater(self.session.regions[1]['baselines'][0]['timestamp'],3)

    def test_bridge_detection_does_not_merge_two_rub_ids(self):
        bridge=np.zeros((256,256),np.uint8);bridge[70:110,35:195]=255
        self.session.add_marks(bridge,1)
        self.assertEqual(2,len(self.session.regions))
        self.assertFalse(np.any(self.session.regions[0]['mask'] & self.session.regions[1]['mask']))

    def test_new_pickup_boundary_preserves_incomplete_test(self):
        self.baseline();self.observe(3,(0,));self.observe(3.2,(0,))
        result,classifier=self.finish(4)
        self.assertEqual(8,result['acid_tests'][0]['reaction_end'])
        self.assertEqual('REACTION_INCOMPLETE',result['acid_tests'][0]['classification_status'])
        classifier.predict.assert_not_called()
        restored=pickle.loads(pickle.dumps(self.session))
        self.assertEqual(result,restored.snapshot(4))

    def test_finished_analysis_cannot_absorb_next_jewel_frames(self):
        self.baseline()
        for ts in np.arange(3,8.3,.2): self.observe(round(float(ts),3),(0,))
        result,classifier=self.finish(8.2)
        self.observe(9,(0,1))
        self.assertEqual(1,len(self.session.tests))
        self.assertEqual(1,classifier.predict.call_count)
        self.assertEqual(result,self.session.snapshot(8.2))

    def test_application_crop_survives_journal_sampling_offset(self):
        self.baseline()
        for ts in np.arange(3,8.3,.2): self.observe(round(float(ts),3),(0,))
        for entry in self.journal.entries: entry['timestamp']+=.04
        result,classifier=self.finish(8.2)
        self.assertEqual(1,classifier.predict.call_count)
        self.assertEqual(1,result['acid_tests'][0]['frame_counts']['application'])

    def test_geometry_loss_prevents_material_prediction(self):
        self.baseline();self.observe(3,(0,));self.observe(3.2,(0,))
        self.session.invalidate_geometry(4)
        for ts in np.arange(3.4,8.3,.2): self.observe(round(float(ts),3),(0,),quad=None)
        result,classifier=self.finish()
        classifier.predict.assert_not_called()
        self.assertIn('GEOMETRY_ALIGNMENT_UNCERTAIN',result['acid_tests'][0]['uncertainties'])

    def test_split_detector_boxes_on_one_streak_keep_one_application(self):
        self.baseline()
        split=[dict(bbox=(35,70,55,90),confidence=.95),dict(bbox=(35,90,55,110),confidence=.95)]
        self.observe(3,(0,),found=split);self.observe(3.2,(0,),found=split)
        self.assertEqual(1,self.session.snapshot()['acid_application_count'])
        self.assertEqual(1,len(self.session.tests))

    def test_fragments_joining_after_applicator_leaves_confirm_only_once(self):
        self.baseline()
        partial=scene();partial[70:87,35:55]=15;partial[93:110,35:55]=15
        fragments=[dict(bbox=(35,70,55,87),confidence=.95),dict(bbox=(35,93,55,110),confidence=.95)]
        self.session.observe(partial,QUAD,fragments,3,hands())
        self.assertEqual(2,len(self.session.tests))
        full=scene();full[70:110,35:55]=15
        for ts in (3.2,3.4,3.6):self.session.observe(full,QUAD,detections((0,)),ts,hands())
        snapshot=self.session.snapshot()
        self.assertEqual(1,snapshot['acid_application_count'])
        self.assertEqual(1,snapshot['merged_candidate_count'])
        self.session.close(9)
        self.assertEqual('MERGED_DETECTOR_FRAGMENT',self.session.tests[1]['classification_status'])

    def test_gray_streaks_under_uneven_lighting_count_twice_not_fragments(self):
        rng=np.random.default_rng(7)
        light=np.tile(np.linspace(45,95,256),(256,1))+rng.normal(0,2,(256,256))
        dry=np.repeat(np.clip(light,0,255).astype(np.uint8)[:,:,None],3,axis=2)
        dry[70:110,35:55]=180;dry[70:110,175:195]=180
        for ts in np.arange(0,3,.2):self.session.observe(dry,QUAD,[],round(float(ts),3),hands())
        wet=dry.copy();wet[70:110,35:55]=18;wet[70:110,175:195]=23
        split=[dict(bbox=(35,70,55,90),confidence=.95),dict(bbox=(35,90,55,110),confidence=.95),
               dict(bbox=BOXES[1],confidence=.95)]
        for ts in (3,3.2,3.4):self.session.observe(wet,QUAD,split,ts,hands())
        self.assertEqual(2,self.session.snapshot()['acid_application_count'])
        self.assertEqual(2,len(self.session.tests))

    def test_dry_detector_false_positive_cannot_poison_later_application(self):
        self.baseline()
        dry=scene();dry[70:110,35:55]=180
        for ts in np.arange(3,9,.2):
            self.session.observe(dry,QUAD,detections((0,)),round(float(ts),3),hands())
        self.assertFalse(self.session.patches)
        self.observe(9,(0,));self.observe(9.2,(0,))
        self.assertEqual(1,self.session.snapshot()['acid_application_count'])

    def test_wiping_removes_mark_as_well_as_acid_and_rearms_location(self):
        dry=scene();dry[70:110,35:55]=180
        for ts in np.arange(0,3,.2):self.session.observe(dry,QUAD,[],round(float(ts),3),hands())
        wet=scene();wet[70:110,35:55]=15
        for ts in np.arange(3,8.3,.2):self.session.observe(wet,QUAD,detections((0,)),round(float(ts),3),hands())
        for ts in np.arange(8.4,11.1,.2):self.observe(round(float(ts),3))
        self.session.observe(wet,QUAD,detections((0,)),11.2,hands())
        self.session.observe(wet,QUAD,detections((0,)),11.4,hands())
        self.assertEqual(2,self.session.snapshot()['acid_application_count'])

    def test_rejected_candidate_does_not_become_residue(self):
        from unittest.mock import patch
        from engines.purity.multi_region import AcidApplicationVerifier
        self.baseline()
        with patch.object(AcidApplicationVerifier,'observe',return_value=None):
            self.observe(3,(0,))
            self.observe(8.2,(0,))
        self.assertEqual('REJECTED',self.session.tests[0]['state'])
        self.assertFalse(self.session.patches)
        self.observe(8.4,(0,));self.observe(8.6,(0,))
        self.assertEqual(1,self.session.snapshot()['acid_application_count'])
        self.session.close(9)
        self.assertEqual('REJECTED',self.session.tests[0]['state'])

    def test_historical_box_does_not_block_new_acid_after_clean_surface(self):
        self.session=MultiRegionSession('Multi-Region Logic',mark(0))
        self.session.add_marks(mark(0),0)
        self.baseline();self.observe(3,(0,));self.observe(3.2,(0,))
        self.assertEqual(1,self.session.snapshot()['acid_application_count'])

    def test_baseline_is_available_before_late_rub_validation(self):
        self.session=MultiRegionSession('Multi-Region Logic')
        self.baseline();self.observe(3,(0,));self.observe(3.2,(0,))
        test=self.session.tests[0];end=test['reaction_end'];baseline=test['baseline_at']
        self.assertIsNotNone(baseline)
        self.session.add_marks(mark(0),3.3)
        self.observe(3.4,(0,))
        self.assertEqual(['R1'],test['rub_ids'])
        self.assertNotIn('NO_ASSOCIATED_RUB',test['uncertainties'])
        self.assertEqual(baseline,test['baseline_at']);self.assertEqual(end,test['reaction_end'])

    def test_material_classifier_can_run_with_unverified_rub_association(self):
        self.session=MultiRegionSession('Multi-Region Logic')
        self.baseline()
        for ts in np.arange(3,8.3,.2):self.observe(round(float(ts),3),(0,))
        result,classifier=self.finish()
        self.assertEqual(1,classifier.predict.call_count)
        self.assertIn('NO_ASSOCIATED_RUB',result['acid_tests'][0]['uncertainties'])
        self.assertEqual('REVIEW_REQUIRED',result['result_status'])

    def test_missing_landmarks_keeps_explicit_verification_reason(self):
        self.baseline()
        self.session.observe(scene((0,)),QUAD,detections((0,)),3,None)
        self.assertEqual('HAND_LANDMARKS_UNAVAILABLE',self.session.tests[0]['verification_checks'][-1]['reason'])
        self.assertEqual(1,self.session.snapshot()['unverified_candidate_count'])

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError): MultiRegionSession('enabled')

    def test_pdf_contains_each_acid_test_under_one_jewel(self):
        from shared.evidence.purity_report import render_report
        from shared.evidence.recording import prediction_text
        self.baseline()
        for ts in np.arange(3,8.3,.2): self.observe(round(float(ts),3),(0,1))
        result,_=self.finish()
        record=dict(jewel_id=1,cycle_id='one-recording',started=0,finished=9,issues=[],multi_region=result)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'report.pdf'
            from reportlab.pdfgen.canvas import Canvas
            spy=Mock(wraps=Canvas(str(path)))
            record['capture_complete']=False
            with patch('shared.evidence.purity_report.canvas.Canvas',return_value=spy):
                render_report(path,Path(tmp),[dict(id=1)],[record],[],prediction_text)
            self.assertGreater(path.stat().st_size,1000)
            strings=[call.args[2] for call in spy.drawString.call_args_list]
            index=strings.index('VERIFIED ACID TESTS')
            self.assertEqual('2',strings[index+1])


if __name__=='__main__': unittest.main()
