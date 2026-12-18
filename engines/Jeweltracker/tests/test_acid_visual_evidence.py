"""Candidate pictures/video survive absent baselines and material predictions."""
from pathlib import Path
import unittest
from unittest.mock import Mock,patch

import cv2
from reportlab.pdfgen.canvas import Canvas
from engines.purity.acid_visual_evidence import retain_candidate,save_visual_evidence
from audit_report import render_report
from test_sop_revision import monitor_case,snap
from test_continuous_testing import scene
from test_acid_application import DETECTION


class AcidVisualEvidenceTests(unittest.TestCase):
    def prepare(self,m,end=108):
        m.step(snap(100,held=1));a=m.active
        a.update(finished=end,post_rub_contact_at=101,post_rub_at=101.5)
        retain_candidate(a,102,[DETECTION])
        for ts in (102,103,104,105,106,107,108):
            if ts<=end:m.journal.offer(scene(acid=True),ts)
        m.journal.queue.join()
        r=dict(jewel_id=1,cycle_id=a['id'],started=100,finished=end,prediction=None,
               acid_onset=None,possible_acid_first_at=102,
               classification_blockers=['BASELINE_IMAGE_UNAVAILABLE'])
        return a,r

    def test_location_and_five_second_images_without_any_baseline_or_classifier(self):
        with monitor_case() as (m,events):
            a,r=self.prepare(m);m.classifier=Mock()
            save_visual_evidence(m,a,r)
            self.assertIsNone(a['baseline_at']);self.assertIsNone(a['fresh_gate'])
            self.assertIsNone(r['prediction']);self.assertIsNone(r['acid_onset'])
            self.assertNotIn('rubbing_verified',r)
            m.classifier.predict.assert_not_called()
            for key in ('acid_detection_image','reaction_first_image','acid_image'):
                self.assertTrue(Path(r[key]).is_file())
                self.assertIsNotNone(cv2.imread(r[key]))
            evidence=r['acid_visual_evidence']
            self.assertEqual('UNVERIFIED',evidence['verification'])
            self.assertEqual(DETECTION['bbox'],tuple(evidence['detector_bbox']))
            self.assertEqual(DETECTION['confidence'],evidence['detector_confidence'])
            self.assertEqual(5,evidence['observed_seconds'])
            self.assertEqual('TARGET_TIME_REACHED',evidence['window_status'])
            self.assertTrue(Path(r['acid_clip']['path']).is_file())
            self.assertEqual(107,r['acid_clip']['requested_end'])

    def test_stop_early_preserves_real_images_and_reports_partial_duration(self):
        with monitor_case() as (m,events):
            a,r=self.prepare(m,end=104);save_visual_evidence(m,a,r)
            self.assertEqual(2,r['acid_visual_evidence']['observed_seconds'])
            self.assertEqual('PARTIAL_WINDOW',r['acid_visual_evidence']['window_status'])
            self.assertEqual(104,r['reaction_last_timestamp'])
            self.assertIsNone(r['prediction'])

    def test_candidate_rejection_does_not_suppress_the_actual_visual_record(self):
        with monitor_case() as (m,events):
            a,r=self.prepare(m)
            a['acid_candidate_resolutions']=[dict(candidate_at=102,status='RESOLVED_NO_VISIBLE_PATCH')]
            save_visual_evidence(m,a,r)
            self.assertTrue(Path(r['acid_detection_image']).is_file())
            self.assertEqual('RESOLVED_NO_VISIBLE_PATCH',r['acid_visual_evidence']['candidate_resolution'])
            self.assertIsNone(r['prediction'])

    def test_existing_verified_images_and_predictions_are_not_replaced(self):
        with monitor_case() as (m,events):
            a,r=self.prepare(m)
            r.update(acid_detection_image='existing-location',reaction_first_image='existing-first',
                     acid_image='existing-last',prediction=dict(prediction='gold_22k',confidence=.9))
            before=dict(r);save_visual_evidence(m,a,r)
            self.assertEqual(before,r)

    def test_verification_exception_still_saves_candidate_images_before_commit(self):
        with monitor_case() as (m,events):
            a,r=self.prepare(m)
            with patch.object(m,'_save',side_effect=ValueError('baseline unavailable')),patch.object(m,'_commit') as commit:
                m._recover_and_save(a)
            saved=commit.call_args.args[0]
            self.assertTrue(Path(saved['acid_detection_image']).is_file())
            self.assertTrue(Path(saved['acid_image']).is_file())
            self.assertIsNone(saved['prediction'])
            self.assertIsNone(saved['acid_onset'])

    def test_repeated_hits_do_not_refresh_the_recording_window_forever(self):
        a=dict(started=100)
        retain_candidate(a,102,[DETECTION])
        for ts in range(103,200):retain_candidate(a,ts,[DETECTION])
        self.assertEqual(107,a['visual_reaction_until'])
        self.assertEqual(1,len(a['acid_visual_candidates']))
        self.assertEqual(102,a['acid_visual_candidates'][0]['timestamp'])

    def test_missing_exact_source_does_not_draw_a_box_on_another_frame(self):
        with monitor_case() as (m,events):
            a,r=self.prepare(m)
            with patch.object(m.journal,'between',return_value=[]):save_visual_evidence(m,a,r)
            self.assertEqual('EXACT_DETECTOR_SOURCE_FRAME_UNAVAILABLE',r['acid_visual_evidence']['error'])
            self.assertNotIn('acid_detection_image',r)

    def test_pdf_uses_existing_panels_and_clickable_clip_without_verification(self):
        with monitor_case() as (m,events):
            a,r=self.prepare(m);save_visual_evidence(m,a,r)
            path=m.directory/'visual-report.pdf';spy=Mock(wraps=Canvas(str(path)))
            with patch('audit_report.canvas.Canvas',return_value=spy):
                render_report(path,m.directory,[dict(id=1)],[r],[],lambda p:'No prediction')
            strings=' '.join(str(c.args[2]) for c in spy.drawString.call_args_list)
            self.assertIn('DETECTED - UNVERIFIED',strings)
            self.assertIn('5.0 s observed of 5.0 s requested',strings)
            self.assertIn('gold/non-gold classification unavailable',strings)
            self.assertIn('Baseline not validated',strings)
            self.assertTrue(any('acid_candidate_observation.avi' in str(call) for call in spy.linkURL.call_args_list))
            self.assertNotIn('usable_reaction_seconds',r)


if __name__=='__main__':unittest.main()
