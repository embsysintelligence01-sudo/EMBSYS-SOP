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
            self.assertGreaterEqual(sum(call.args[0]==str(photo) for call in images.call_args_list),2)
            self.assertIsNone(record['jewel_id'])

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
            self.assertIn('TEST CYCLES',strings)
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
