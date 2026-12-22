import tempfile
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from reportlab.pdfgen.canvas import Canvas

from audit_report import GREEN, render_report, session_period, when
import cv2
import numpy as np


class ReportLayoutTests(unittest.TestCase):
    def test_unverified_contact_displays_exact_grip_photo_and_clear_stone_is_labeled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('pickup.jpg', 'contact_not_visible.jpg', 'clear.jpg', 'candidate.jpg'):
                cv2.imwrite(str(root/name),np.full((40,40,3),40,np.uint8))
            output = root/'report.pdf'
            spy = Mock(wraps=Canvas(str(output)))
            record = dict(jewel_id=3, pickup_image='pickup.jpg', pickup_image_timestamp=101.25,
                          rub_image='contact_not_visible.jpg', rub_timestamp=100., rubbing_verified=False,
                          mask_image='candidate.jpg', mask_evidence_status='UNVERIFIED',
                          clear_stone_image='clear.jpg', clear_stone_timestamp=102.)
            with patch('audit_report.canvas.Canvas',return_value=spy), patch('audit_report.cv2.imread',wraps=cv2.imread) as images:
                render_report(output,root,[dict(id=3)],[record],[],lambda p:'Unavailable')
            used = {Path(call.args[0]).name for call in images.call_args_list}
            self.assertEqual({'pickup.jpg','clear.jpg'}, used)
            strings = ' '.join(call.args[2] for call in spy.drawString.call_args_list)
            self.assertIn(when(101.25)+' | Grip trigger captured — Rubbing unverified',strings)
            self.assertIn('Hand-clear stone fallback — Rubbed mark not confirmed',strings)

    def test_empty_or_corrupt_images_leave_explicit_gaps_without_pillow_open(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);photo=root/'damaged.jpg';photo.write_bytes(b'')
            output=root/'report.pdf';spy=Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas',return_value=spy), \
                 patch('PIL.Image.open',side_effect=AssertionError('must not invoke HEIF fallback')):
                render_report(output,root,[dict(id=1,image=str(photo))],
                    [dict(jewel_id=1,acid_detection_image=str(photo))],[],lambda p:'Unavailable')
            strings=' '.join(call.args[2] for call in spy.drawString.call_args_list)
            self.assertIn('Evidence image unreadable',strings)
            self.assertEqual(b'',photo.read_bytes())
            self.assertTrue(output.read_bytes().startswith(b'%PDF'))

    @unittest.skipUnless(shutil.which('pdftotext'),'pdftotext required')
    def test_oversized_audit_row_spans_pages_without_losing_tail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'report.pdf'
            text=' '.join('evidence-token-'+str(i) for i in range(2000))+' END-OF-LONG-ROW'
            spy=Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas',return_value=spy):
                render_report(output,root,[dict(id=1)],
                    [dict(jewel_id=1,classification_roi_source=text)],[],lambda p:'Unavailable')
            self.assertGreater(spy.showPage.call_count,3)
            self.assertIn('END-OF-LONG-ROW',subprocess.check_output(['pdftotext',str(output),'-'],text=True))

    def test_provisional_recording_embeds_candidate_photo_without_assigning_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);photo=root/'J2.jpg'
            cv2.imwrite(str(photo),np.full((40,40,3),(30,150,220),np.uint8))
            record=dict(jewel_id=None,recording_candidate_id=2,recording_assignment='PROVISIONAL')
            with patch('audit_report.cv2.imread',wraps=cv2.imread) as images:
                render_report(root/'report.pdf',root,[dict(id=2,image=str(photo))],[record],[],lambda p:'Unavailable')
            self.assertEqual(2,sum(call.args[0]==str(photo) for call in images.call_args_list))
            self.assertIsNone(record['jewel_id'])

    @unittest.skipUnless(shutil.which('pdftotext'),'pdftotext required')
    def test_first_page_includes_provisional_jewels_and_keeps_each_attempt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'report.pdf'
            records = [dict(jewel_id=1, started=100), dict(jewel_id=3, started=110)]
            for candidate, cycle, started, acid_onset in (
                (2, 'j2-acid', 120, 124), (4, 'j4-acid', 130, 134), (4, 'j4-retry', 140, None)
            ):
                records.append(dict(cycle_id=cycle, recording_assignment='PROVISIONAL',
                                    recording_candidate_id=candidate, jewel_id=None, started=started,
                                    finished=started+10, acid_onset=acid_onset))
            render_report(output, root, [dict(id=j) for j in (1, 2, 3, 4)], records, [], str)
            first_page = subprocess.check_output(
                ['pdftotext', '-f', '1', '-l', '1', str(output), '-'], text=True)
            for jewel in ('J1', 'J2', 'J3', 'J4'):
                self.assertIn(jewel, first_page.split())
            self.assertEqual(2, first_page.count('PROVISIONAL RECORDING'))
            self.assertIn('Acid confirmed', first_page)
            self.assertIn('Provisional attempts: 2 (1 with confirmed acid)', first_page)
            full_report = subprocess.check_output(['pdftotext', str(output), '-'], text=True)
            for cycle in ('j2-acid', 'j4-acid', 'j4-retry'):
                self.assertIn(cycle, full_report)
            self.assertEqual(2, full_report.count('J4 (provisional recording) | Rubbing and Acid Evidence'))

    def test_provisional_report_distinguishes_acid_detection_from_unverified_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'report.pdf'
            record = dict(jewel_id=None, recording_candidate_id=3, recording_assignment='PROVISIONAL',
                          started=100, finished=120, baseline_at=106,
                          possible_acid_first_at=107, acid_status='NOT_DETECTED',
                          baseline_validation_status='BASELINE_UNVERIFIED',
                          baseline_rejection_reason='BASELINE_CLEARANCE_NOT_SUSTAINED')
            render_report(output, root, [dict(id=3)], [record], [], str)
            pdf_text = subprocess.check_output(['pdftotext', str(output), '-'], text=True)
            self.assertIn('J3 (provisional recording)', pdf_text)
            self.assertIn('DETECTED - UNVERIFIED', pdf_text)
            self.assertIn('baseline clearance not sustained', ' '.join(pdf_text.split()))

    def test_unassigned_acid_candidate_includes_detector_photo_and_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'report.pdf'
            photo = root / 'acid-candidate.jpg'
            cv2.imwrite(str(photo), np.full((40, 40, 3), 100, np.uint8))
            record = dict(cycle_id='candidate-only', jewel_id=None, recording_assignment='UNASSIGNED',
                          started=100, finished=120, acid_detection_image=str(photo),
                          acid_visual_evidence=dict(detector_timestamp=107, detector_confidence=.91),
                          baseline_validation_status='BASELINE_UNVERIFIED')
            with patch('audit_report.cv2.imread', wraps=cv2.imread) as images:
                render_report(output, root, [], [record], [], str)
            self.assertIn(str(photo), [call.args[0] for call in images.call_args_list])
            pdf_text = subprocess.check_output(['pdftotext', str(output), '-'], text=True)
            self.assertIn('Unassigned | Rubbing and Acid Evidence', pdf_text)
            self.assertIn('DETECTED - UNVERIFIED', pdf_text)
            self.assertIn('Detector: '+when(107), pdf_text)

    @unittest.skipUnless(shutil.which('pdftotext'), 'pdftotext required')
    def test_summary_uses_strongest_attempt_and_keeps_unverified_acid_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'report.pdf'
            clip = root / 'candidate.avi'
            clip.touch()
            records = [
                dict(jewel_id=1, cycle_id='completed-test-2', started=100, finished=110,
                     acid_onset=104, reaction_observation_end=109, mask_evidence_status='UNCONFIRMED'),
                dict(jewel_id=1, cycle_id='partial-retest', started=120, finished=125,
                     acid_onset=124, reaction_observation_end=125, mask_evidence_status='VERIFIED'),
                dict(jewel_id=1, cycle_id='later-candidate-test-7', started=130, finished=140,
                     acid_status='DETECTED_UNVERIFIED'),
                dict(jewel_id=2, cycle_id='unverified-baseline', started=150, finished=160,
                     acid_status='DETECTED_UNVERIFIED', baseline_validation_status='BASELINE_UNVERIFIED',
                     acid_candidate_clip={'path': str(clip)}, reaction_first_timestamp=153,
                     reaction_last_timestamp=157, acid_visual_evidence={'detector_timestamp': 153,
                                                                        'fallback_fields': ['acid_image']}),
                dict(jewel_id=2, started=170, finished=175, mask_evidence_status='VERIFIED'),
                dict(jewel_id=3, started=180, finished=185, mask_evidence_status='VERIFIED'),
                dict(jewel_id=None, recording_assignment='PROVISIONAL', recording_candidate_id=3,
                     cycle_id='provisional-with-acid', started=190, finished=200, acid_onset=194),
                dict(jewel_id=4, cycle_id='hand-entry-with-no-test', started=200, finished=203,
                     recording_trigger={'source': 'HAND_ENTRY'}),
                dict(jewel_id=None, recording_assignment='PROVISIONAL', recording_candidate_id=5,
                     cycle_id='provisional-with-mask', recording_trigger={'source': 'HAND_ENTRY'},
                     started=210, finished=215, mask_evidence_status='VERIFIED'),
            ]
            spy = Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas', return_value=spy):
                render_report(output, root, [dict(id=j) for j in range(1, 6)], records, [], str)
            first_page = subprocess.check_output(['pdftotext', '-f', '1', '-l', '1', str(output), '-'], text=True)
            for jewel in ('J1', 'J2', 'J3', 'J4', 'J5'):
                self.assertIn(jewel, first_page.split())
            for selected_at in (100, 150, 180, 210):
                self.assertIn('Start: '+when(selected_at), first_page)
            for other_at in (120, 130, 170, 190):
                self.assertNotIn('Start: '+when(other_at), first_page)
            self.assertIn('Baseline unverified', first_page)
            self.assertIn('Gold/non-gold classification pending', first_page)
            self.assertIn(clip.as_uri(), [call.args[0] for call in spy.linkURL.call_args_list])
            full_report = subprocess.check_output(['pdftotext', str(output), '-'], text=True)
            self.assertIn('4.0 s observed', full_report)
            for cycle in ('partial-retest', 'later-candidate-test-7', 'provisional-with-acid', 'provisional-with-mask'):
                self.assertIn(cycle, full_report)
            self.assertNotIn('hand-entry-with-no-test', full_report)

    def test_report_distinguishes_completed_acid_check_from_early_pickup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'report.pdf'
            records = [
                dict(jewel_id=1, started=100, finished=115, acid_status='NOT_DETECTED',
                     close_reason='INACTIVITY_TIMEOUT', last_live_acid_scan_at=114.8),
                dict(jewel_id=2, started=116, finished=120, acid_status='CHECK_INCOMPLETE',
                     close_reason='NEXT_JEWEL_PICKUP'),
            ]
            spy = Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas', return_value=spy):
                render_report(output, root, [dict(id=1), dict(id=2)], records, [], str)
            strings = ' '.join(call.args[2] for call in spy.drawString.call_args_list)
            self.assertIn('NO ACID DETECTED', strings)
            self.assertIn('ACID CHECK INCOMPLETE', strings)

    def test_report_hides_unassigned_cycles_and_review_clips(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'report.pdf'
            spy = Mock(wraps=Canvas(str(output)))
            record = dict(cycle_id='test_unknown', jewel_id=None, recording_assignment='UNASSIGNED',
                          recording_trigger={'pickup_id': '0:1'})
            problems = [
                dict(reason='camera_gap', start=100, end=101, count=1),
                dict(reason='PICKUP_OWNERSHIP_UNVERIFIED', start=101, end=102, count=1,
                     recording_assignment='UNASSIGNED', provisional_clip={'path': 'review.avi'}),
            ]
            with patch('audit_report.canvas.Canvas', return_value=spy):
                render_report(output, root, [dict(id=1)], [dict(jewel_id=1), record],
                              problems, lambda p: 'Unavailable')
            strings = [call.args[2] for call in spy.drawString.call_args_list]
            self.assertIn('J1', strings)
            self.assertIn('camera_gap: 1.00 s, 1 observations.', strings)
            for hidden in ('Unassigned', 'test_unknown', 'PICKUP_OWNERSHIP_UNVERIFIED', 'review.avi'):
                self.assertFalse(any(hidden in line for line in strings))

    def test_verification_is_inside_evidence_panels_and_overlap_is_green(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'report.pdf'
            spy=Mock(wraps=Canvas(str(output)))
            record=dict(jewel_id=1,rubbing_verified=True,mask_evidence_status='VERIFIED',
                        acid_target_status='ACID_OVERLAPS_NEW_RUB')
            with patch('audit_report.canvas.Canvas',return_value=spy):
                render_report(output,root,[dict(id=1)],[record],[],lambda p:'Unavailable')
            strings=[call.args[2] for call in spy.drawString.call_args_list]
            self.assertNotIn('RUBBING CONTACT',strings)
            self.assertNotIn('NEW RUBBED-MARK DETECTION',strings)
            self.assertNotIn('ACID PLACEMENT',strings)
            self.assertIn('VERIFIED - OVERLAPPING',strings)
            color=None;green_statuses=[]
            for call in spy.method_calls:
                if call[0]=='setFillColor':color=call.args[0]
                if call[0]=='drawString' and call.args[2] in ('VERIFIED','VERIFIED - OVERLAPPING'):
                    green_statuses.append(color)
            self.assertEqual([GREEN,GREEN,GREEN],green_statuses)

    def test_summary_has_per_jewel_clip_links_times_and_three_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            rub=root/'rub clip.avi';rub.touch()
            acid=root/'acid clip.avi';acid.touch()
            records=[dict(jewel_id=1,started=200,finished=220,rubbing_clip={'path':str(rub)},
                          acid_clip={'path':str(acid)}),dict(jewel_id=2,started=100,finished=150)]
            output=root/'report.pdf'
            spy=Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas',return_value=spy):
                render_report(output,root,[dict(id=1),dict(id=2)],records,[],lambda p:'Unavailable')
            strings=[call.args[2] for call in spy.drawString.call_args_list]
            self.assertNotIn('VERIFIED SOP',strings)
            self.assertIn('JEWELS',strings)
            self.assertIn('CONFIRMED TEST CYCLES',strings)
            self.assertIn('ACID CAPTURES',strings)
            self.assertIn(session_period(records),strings)
            self.assertIn('Start: '+when(200)+' | End: '+when(220)+' IST',strings)
            self.assertIn('Open rubbing clip',strings)
            self.assertIn('Open acid clip',strings)
            self.assertIn('rubbing unavailable',strings)
            self.assertIn('acid unavailable',strings)
            urls=[call.args[0] for call in spy.linkURL.call_args_list]
            self.assertIn(rub.as_uri(),urls)
            self.assertIn(acid.as_uri(),urls)
            self.assertTrue(output.read_bytes().startswith(b'%PDF'))

    def test_period_uses_first_start_last_finish_and_handles_no_tests(self):
        records=[dict(started=200,finished=220),dict(started=100,finished=300)]
        self.assertEqual(session_period(records),session_period([dict(started=100,finished=300)]))
        self.assertEqual('All jewels | Start: Not captured | End: Not captured | IST',session_period([]))

    def test_archive_links_target_final_assets_and_not_staging_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            staged=root/'stage.avi';staged.touch()
            final=root/'archives'/'rubbing.avi'
            output=root/'report.pdf'
            spy=Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas',return_value=spy):
                render_report(output,root,[dict(id=1)],
                    [dict(jewel_id=1,rubbing_clip={'path':str(final)})],[],lambda p:'Unavailable',
                    asset_resolver=lambda p:staged if Path(p)==final else Path(p))
            urls=[call.args[0] for call in spy.linkURL.call_args_list]
            self.assertIn(final.as_uri(),urls)
            self.assertNotIn(staged.as_uri(),urls)
