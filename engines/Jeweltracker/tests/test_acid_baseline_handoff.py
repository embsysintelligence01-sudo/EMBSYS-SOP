"""Live/recovery baseline boundaries and honest acid/material result wording."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

import numpy as np
from reportlab.pdfgen.canvas import Canvas
from engines.purity.baseline_policy import timing_rejection
from engines.purity.baseline_hands import BaselineHandChecks
from engines.purity.result_status import material_result_text
from continuous_testing import ContinuousMonitor
from acid_freshness import normalized
from audit_report import render_report
from test_sop_revision import monitor_case,snap
from test_continuous_testing import scene,QUAD
from test_acid_application import DETECTION
from test_landmark_baseline import FakeHands
from test_landmark_baseline import completed


class BaselineHandoffTests(unittest.TestCase):
    def test_unverified_reference_is_replaced_using_later_acid_region(self):
        with monitor_case() as (monitor,events):
            monitor.enable_geometry_manager()
            monitor.baseline_hands=Mock()
            monitor._new_cycle(3,snap(100),100)
            attempt=monitor.active
            attempt['post_rub_contact_at']=100.1
            monitor._baseline(attempt,scene(),100.2,QUAD,source='PROVISIONAL_TRACKING_UNCERTAINTY')
            self.assertFalse(any(kind=='baseline' for kind,_ in events))
            self.assertIsNone(monitor._application_verifier(attempt))
            attempt['post_rub_at']=100.5
            detector={**DETECTION,'bbox':(125,105,145,136)}
            attempt['possible_acid_events']=[dict(timestamp=101.,baseline_cutoff_eligible=True)]
            corner=np.zeros((256,256),bool)
            corner[:50,:50]=True
            for timestamp in (100.55,100.8,101.):
                frame=scene(acid=timestamp>=101.)
                attempt['poses'].append((timestamp,QUAD.copy()))
                monitor.journal.offer(frame,timestamp)
                attempt.setdefault('baseline_candidates',[]).append(
                    dict(timestamp=timestamp,image=normalized(frame,QUAD)))
                obstruction=np.ones_like(corner) if timestamp==100.55 else corner
                attempt['baseline_hand_samples'][timestamp]=completed(dict(status='OBSERVED',mask=obstruction))
            monitor.journal.queue.join()
            # With no known region, the hand at the corner still prevents a
            # whole-stone baseline. The later detector box can localize it.
            monitor._promote_live_comparison(attempt)
            self.assertEqual(100.2,attempt['baseline_at'])
            monitor._promote_live_comparison(attempt,detector['bbox'],QUAD)
            self.assertEqual(100.8,attempt['baseline_at'])
            self.assertFalse(attempt['reference_provisional'])
            self.assertEqual(100.2,attempt['initial_reference']['timestamp'])
            self.assertEqual([100.8],[data['timestamp'] for kind,data in events if kind=='baseline'])

    def prepare(self,m):
        checks=BaselineHandChecks(lambda:FakeHands());self.addCleanup(checks.close)
        m.enable_hand_baselines(checks);m.step(snap(100,held=1));a=m.active
        a.update(departure_required=True,post_rub_contact_at=100.1,post_rub_at=100.5,
                 finished=106,acid_onset=104,acid_source_quad=QUAD,
                 detector_bbox=DETECTION['bbox'],poses=[(t,QUAD.copy()) for t in (100,101,102,103,104,105,106)])
        m._pose_known=Mock(return_value=True)
        for ts in (100.2,100.6,101.2,102,104,105):m.journal.offer(scene(acid=ts>=104),ts)
        m.journal.queue.join()
        proposal=dict(baseline_timestamp=100.2,timestamp=104,bbox=DETECTION['bbox'],quad=QUAD.tolist())
        return a,proposal

    def test_recovery_uses_actual_post_rub_source_and_validates_landmarks(self):
        with monitor_case() as (m,events):
            a,proposal=self.prepare(m)
            m._handoff_recorded_baseline(a,proposal)
            self.assertEqual(100.6,a['baseline_at'])
            self.assertEqual('BASELINE_BEFORE_RUBBING_END',a['baseline_recovery_validation']['requested_rejection'])
            self.assertEqual('USABLE_COMPARISON',m._baseline_quality(a,wait=True)['status'])
            entry=m.journal.between(100.6,100.6)[0]
            np.testing.assert_array_equal(normalized(m.journal.read(entry),QUAD),a['fresh_gate'].baseline)
            self.assertIsNone(a['mask'])  # A verified rubbed mark was not required.

    def test_unresolved_early_candidate_and_cleaning_cannot_supply_a_baseline(self):
        with monitor_case() as (m,events):
            a,proposal=self.prepare(m)
            a['acid_candidate_events']=[dict(candidate_at=100.3)]
            m._handoff_recorded_baseline(a,proposal)
            self.assertIsNone(a['baseline_at']);self.assertIsNone(a['fresh_gate'])
            self.assertEqual('UNAVAILABLE',a['baseline_recovery_validation']['status'])
            self.assertEqual('BASELINE_AT_OR_AFTER_APPLICATION',timing_rejection(a,105,None))

    def test_resolved_detector_noise_unlocks_validation_without_changing_rub_boundary(self):
        with monitor_case() as (m,events):
            a,proposal=self.prepare(m)
            a['prebaseline_acid_checks']=[dict(timestamp=100.2,detections=[DETECTION])]
            a['post_rub_acid_candidate_at']=100.2
            self.assertEqual(100.2,m._first_acid_candidate(a))
            m._resolve_transient_acid_candidates(a)
            self.assertEqual(104,m._first_acid_candidate(a))
            m._handoff_recorded_baseline(a,proposal)
            self.assertGreaterEqual(a['baseline_at'],a['post_rub_at'])
            self.assertEqual('VALIDATED',a['baseline_recovery_validation']['status'])

    def test_visible_acid_then_removal_cannot_be_resolved_as_noise(self):
        with monitor_case() as (m,events):
            a,proposal=self.prepare(m)
            # Source candidate contains a visible patch. Later disappearance
            # must not turn cleaning into a new baseline opportunity.
            a['prebaseline_acid_checks']=[dict(timestamp=104,detections=[DETECTION])]
            a['acid_onset']=None
            m.journal.offer(scene(),105.5);m.journal.queue.join()
            m._resolve_transient_acid_candidates(a)
            self.assertFalse(a.get('acid_candidate_resolutions'))

    def test_pending_frames_are_bounded_and_never_adopted_automatically(self):
        a=dict(started=100,last_rub=100,departure_required=True,post_rub_at=101,
               acid_candidate_events=[dict(candidate_at=100.5)])
        for ts in np.arange(101,110,.21):ContinuousMonitor._buffer_baseline(a,scene(),QUAD,float(ts))
        self.assertLessEqual(len(a['pending_baseline_candidates']),12)
        self.assertFalse(a.get('baseline_candidates'))
        self.assertNotIn('baseline_at',a)
        a['acid_onset']=110;previous=len(a['pending_baseline_candidates'])
        ContinuousMonitor._buffer_baseline(a,scene(),QUAD,111)
        self.assertEqual(previous,len(a['pending_baseline_candidates']))

    def test_missing_recorder_frame_stays_unverified_without_aborting_other_evidence(self):
        with monitor_case() as (m,events):
            a,proposal=self.prepare(m)
            a['prebaseline_acid_checks']=[dict(timestamp=100.2,detections=[DETECTION])]
            with patch.object(m.journal,'read',side_effect=OSError('missing frame')):
                m._resolve_transient_acid_candidates(a)
                m._handoff_recorded_baseline(a,proposal)
            self.assertFalse(a.get('acid_candidate_resolutions'))
            self.assertIsNone(a['baseline_at'])
            self.assertEqual(104,a['acid_onset'])


class AcidResultWordingTests(unittest.TestCase):
    def record(self):
        return dict(jewel_id=3,acid_onset=104,capture_complete=True,prediction=None,
                    classification_blockers=['BASELINE_IMAGE_UNAVAILABLE'])

    def test_acid_detection_and_missing_material_prediction_are_explicit(self):
        text=material_result_text(self.record())
        self.assertIn('Acid detected',text)
        self.assertIn('gold/non-gold classification unavailable',text)
        self.assertIn('Baseline not validated',text)
        self.assertNotIn('NON-GOLD',text)

    def test_real_prediction_is_preserved_with_uncertain_sop_evidence(self):
        record=self.record();record['prediction']=dict(prediction='gold_22k',confidence=.93)
        self.assertEqual('22K GOLD (93.0%)',material_result_text(record))

    def test_existing_pdf_layout_contains_explicit_missing_baseline_wording(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'report.pdf';spy=Mock(wraps=Canvas(str(path)))
            with patch('audit_report.canvas.Canvas',return_value=spy):
                render_report(path,tmp,[dict(id=3)],[self.record()],[],lambda p:'Unavailable')
            text=' '.join(str(c.args[2]) for c in spy.drawString.call_args_list)
            self.assertIn('Acid detected',text);self.assertIn('Baseline not validated',text)
            self.assertIn('gold/non-gold classification unavailable',text)


if __name__=='__main__':unittest.main()
