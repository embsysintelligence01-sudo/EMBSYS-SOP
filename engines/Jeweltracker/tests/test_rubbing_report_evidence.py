"""Rubbing photographs survive multi-region finalization without acid tests."""
import json
from concurrent.futures import Future
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np
from audit_report import render_report,event_rows
from evidence_archive import RetentionPolicy
from live_retention import enqueue_test,job_path,LiveRetention
from engines.purity.multi_region import MultiRegionSession
from test_sop_revision import monitor_case,snap
from test_continuous_testing import scene,QUAD
from continuous_testing import RubReference
from acid_freshness import footprint

MASK=footprint((130,110,140,135),QUAD)

class RubbingReportEvidenceTests(unittest.TestCase):
    def test_live_model_results_retain_region_photos_before_export(self):
        with monitor_case() as (m,events):
            m.multi_region_mode='Multi-Region Logic'
            m.reference=RubReference(m.models,scene(),9,QUAD,0)
            m._new_cycle(3,snap(10,held=1),10);a=m.active
            for ts in (12.,12.2):
                a['multi_region'].observe(scene(mark=True),QUAD,[],ts,
                    dict(status='NO_HAND_OBSERVED',mask=np.zeros((256,256),bool)))
                result=dict(status='UNCONFIRMED',message='Model mark observation',timestamp=ts,
                    observed_mark_mask=MASK,frame=scene(mark=True),quad=QUAD)
                future=Future();future.set_result(result);m.mask_job=(future,a['id'])
                m._collect_jobs()
            self.assertEqual(1,len(a['multi_region'].regions))
            evidence=a['multi_region'].regions[0]['_evidence']
            self.assertEqual(12.2,evidence['after_at']);self.assertEqual(9,evidence['before_at'])
            self.assertEqual('MODEL_OBSERVED',evidence['verification'])

    def source(self,session,ts=12,reference_ts=9):
        reference=SimpleNamespace(frame=scene(),quad=QUAD,timestamp=reference_ts)
        session.retain_rub_evidence(MASK,scene(mark=True),QUAD,ts,reference,'VERIFIED')

    def test_every_location_has_images_without_any_acid_application(self):
        with monitor_case() as (m,events):
            m.multi_region_mode='Multi-Region Logic'
            m.reference=RubReference(m.models,scene(),9,QUAD,0)
            m._new_cycle(3,snap(10,held=1),10);a=m.active
            a['multi_region'].add_marks(MASK,11)
            self.source(a['multi_region'])
            m.journal.offer(scene(),10);m.journal.offer(scene(mark=True),12);m.journal.queue.join()
            m._queue_finalization=Mock();m._finish(13)
            m._commit=Mock();m._save(a)
            record=m._commit.call_args.args[0]
            self.assertEqual(0,record['multi_region']['acid_application_count'])
            evidence=record['multi_region']['rubbed_regions'][0]['evidence']
            for key in ('before_image','after_image','location_image','mask_image'):
                self.assertIsNotNone(cv2.imread(evidence[key]))
            mask=cv2.imread(evidence['mask_image'],cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(mask,MASK.astype(bool).astype(np.uint8)*255)
            from reportlab.pdfgen.canvas import Canvas
            output=m.directory/'rubbing.pdf';spy=Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas',return_value=spy):
                render_report(output,m.directory,[dict(id=3)],[record],[],lambda p:'Unavailable')
            texts=[call.args[2] for call in spy.drawString.call_args_list]
            self.assertIn('J3 | R1 | Rubbing Evidence',texts)
            self.assertIn('J3 | Rubbing Overview',texts)
            self.assertGreaterEqual(spy.drawImage.call_count,4)
            self.assertFalse(any(row[0]=='Acid application' and row[3]=='Not confirmed' for row in event_rows(record)))

    def test_late_reference_is_not_relabelled_as_before_rubbing(self):
        session=MultiRegionSession('Multi-Region Logic');session.add_marks(MASK,11)
        session.note_contact(MASK,10)
        self.source(session,ts=12,reference_ts=10.5)
        self.assertIsNone(session.regions[0]['_evidence']['before'])

    def test_valid_before_frame_survives_later_reference_replacement(self):
        session=MultiRegionSession('Multi-Region Logic');session.add_marks(MASK,11)
        reference=SimpleNamespace(frame=scene(),quad=QUAD,timestamp=9)
        session.retain_rub_evidence(MASK,scene(mark=True),QUAD,12,reference,'MODEL_OBSERVED')
        self.source(session,ts=13,reference_ts=12)
        self.assertEqual(9,session.regions[0]['_evidence']['before_at'])

    def test_repeated_observations_keep_one_region_and_first_verified_photos(self):
        session=MultiRegionSession('Multi-Region Logic');session.add_marks(MASK,11)
        self.source(session)
        first=session.regions[0]['_evidence']
        for ts in (13,14,15,16):
            session.add_marks(MASK,ts);self.source(session,ts)
        self.assertEqual(1,session.snapshot()['rubbed_region_count'])
        self.assertIs(first,session.regions[0]['_evidence'])
        json.dumps(session.snapshot()) # private numpy buffers never enter JSON

    def test_missing_photos_still_generate_explicit_rubbing_pages(self):
        session=MultiRegionSession('Multi-Region Logic');session.add_marks(MASK,11)
        with tempfile.TemporaryDirectory() as tmp:
            from reportlab.pdfgen.canvas import Canvas
            root=Path(tmp);output=root/'report.pdf';spy=Mock(wraps=Canvas(str(output)))
            session.export_rub_evidence(Mock(),root)
            record=dict(jewel_id=3,multi_region=session.snapshot(),started=10,finished=13)
            with patch('audit_report.canvas.Canvas',return_value=spy):
                render_report(output,root,[dict(id=3)],[record],[],str)
            strings=[c.args[2] for c in spy.drawString.call_args_list]
            self.assertIn('J3 | R1 | Rubbing Evidence',strings)
            self.assertIn('Evidence not captured',strings)

    def test_export_failure_requires_review_without_deleting_source_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'activity.avi';video.write_bytes(b'original source')
            record=dict(cycle_id='test_1',jewel_id=3,rub_evidence_export_failed=True,issues=[])
            enqueue_test(root,record,dict(id=3))
            state=json.loads(job_path(root,'test_1').read_text())
            self.assertEqual('REVIEW_REQUIRED',state['status'])
            worker=LiveRetention(root,RetentionPolicy(),Mock(),Mock())
            with patch('live_retention.compact_test') as compact:
                worker.process_pending(force=True);compact.assert_not_called()
            self.assertEqual(b'original source',video.read_bytes())

if __name__=='__main__':unittest.main()
