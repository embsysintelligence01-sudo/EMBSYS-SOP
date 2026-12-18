"""Candidate recordings remain useful without asserting a confirmed jewel identity."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import jewel_tracker_5 as app
from continuous_testing import recording_assignment
from audit_report import recording_label, audit_outcome, event_rows, render_report, jewel_summary_groups
from reportlab.pdfgen.canvas import Canvas
from packet_stage import testing_snapshot
from test_sop_revision import monitor_case, snap


def trigger(ids):
    return dict(candidate_ids=ids, provisional=True, jewel_id=None,
                source='STONE_AREA_PINCH', trigger_hands=['Left'])


class RecordingAssignmentTests(unittest.TestCase):
    def test_manifest_and_begin_preserve_grip_photo_when_crop_is_missing(self):
        with monitor_case() as (m,events):
            value=snap(100)
            m._new_cycle(None,value,100,recording_trigger=trigger([]))
            begin=next(data for kind,data in events if kind=='begin')
            np.testing.assert_array_equal(value['frame'],begin['pickup_photo'])
            record=m._record(m.active)
            self.assertEqual(record['pickup_image'],record['recording_jewel_image'])
            self.assertEqual('GRIP_TRIGGER_FALLBACK',record['recording_jewel_image_source'])
            self.assertTrue(Path(record['recording_jewel_image']).is_file())
            self.assertEqual('UNASSIGNED',record['recording_assignment'])

    def test_multi_candidate_recovery_updates_existing_cycle_even_during_reaction(self):
        with monitor_case() as (m, events):
            start = dict(trigger([1, 2]), pickup_id='0:1', event='pickup')
            m._new_cycle(None, snap(100), 100, recording_trigger=start)
            active = m.active
            baseline = np.ones((12, 12, 3), np.uint8)
            active.update(baseline=baseline, acid_onset=100.5, reaction_end=105.5)
            cue = dict(start, event='identity_confirmation', jewel_id=2,
                       provisional=False, confirmed_at=101., ownership_reason='unique_home_departure',
                       ownership_at=100.2)
            with patch.object(m, '_box_cue', return_value=cue), patch.object(m, '_finish') as finish:
                m._select_box_cycle(snap(101))
                m._select_box_cycle(snap(101.2))
            finish.assert_not_called()
            self.assertIs(active, m.active)
            self.assertIs(baseline, active['baseline'])
            self.assertEqual(2, active['jewel_id'])
            self.assertEqual((100, 100.5, 105.5),
                             (active['started'], active['acid_onset'], active['reaction_end']))
            self.assertEqual(1, sum(kind == 'begin' for kind, _ in events))
            self.assertEqual(1, sum(kind == 'identity_confirmed' for kind, _ in events))

    def test_foreign_or_finished_pickup_confirmation_never_starts_another_cycle(self):
        for case in ('foreign', 'no_active', 'wrong_owner'):
            with self.subTest(case=case), monitor_case() as (m, events):
                start = dict(trigger([1]), pickup_id='0:1', event='pickup')
                if case != 'no_active':
                    m._new_cycle(None, snap(100), 100, recording_trigger=start)
                active = m.active
                cue = dict(start, event='identity_confirmation', jewel_id=2 if case == 'wrong_owner' else 1,
                           provisional=False, confirmed_at=101.,
                           pickup_id='0:2' if case == 'foreign' else '0:1')
                with patch.object(m, '_box_cue', return_value=cue), \
                        patch.object(m, '_finish') as finish, patch.object(m, '_new_cycle') as new:
                    m._select_box_cycle(snap(101))
                finish.assert_not_called()
                new.assert_not_called()
                self.assertIs(active, m.active)
                if active:
                    self.assertIsNone(active['jewel_id'])

    def test_recognized_arrival_can_correct_initial_provisional_candidate(self):
        with monitor_case() as (m, events):
            start = dict(trigger([1]), pickup_id='0:1', ownership_candidates=[1, 2])
            m._new_cycle(None, snap(100), 100, recording_trigger=start)
            active = m.active
            cue = dict(start, event='identity_confirmation', jewel_id=2, provisional=False,
                       confirmed_at=101., ownership_reason='recognized_gold_arrival')
            with patch.object(m, '_box_cue', return_value=cue), patch.object(m, '_finish') as finish:
                m._select_box_cycle(snap(101))
            finish.assert_not_called()
            self.assertIs(active, m.active)
            self.assertEqual(2, active['jewel_id'])
            self.assertEqual([1], active['recording_trigger']['candidate_ids'])
            self.assertEqual('recognized_gold_arrival', m._record(active)['identity_confirmation']['ownership_reason'])

    def test_arrival_after_acid_onset_cannot_inherit_the_earlier_reaction(self):
        with monitor_case() as (m, events):
            start = dict(trigger([1, 2]), pickup_id='0:1')
            m._new_cycle(None, snap(100), 100, recording_trigger=start)
            active = m.active
            active['acid_onset'] = 100.5
            cue = dict(start, event='identity_confirmation', jewel_id=2, provisional=False,
                       confirmed_at=101., ownership_reason='recognized_gold_arrival', ownership_at=100.8)
            with patch.object(m, '_box_cue', return_value=cue), patch.object(m, '_finish') as finish:
                m._select_box_cycle(snap(101))
            finish.assert_not_called()
            self.assertIs(active, m.active)
            self.assertIsNone(active['jewel_id'])
            self.assertFalse(any(kind == 'identity_confirmed' for kind, _ in events))

    def test_confirmed_candidate_continues_same_cycle_and_preserves_evidence(self):
        with monitor_case() as (m,events):
            m._new_cycle(None,snap(100),100,recording_trigger=trigger([2]))
            active=m.active
            baseline=np.ones((12,12,3),np.uint8)
            active.update(baseline=baseline,baseline_at=100.5,live_rub=True,
                          rubbing_status='CONFIRMED_LIVE')
            cue=dict(trigger([2]),jewel_id=2,provisional=False,confirmed_at=101.)
            with patch.object(m,'_box_cue',return_value=cue), patch.object(m,'_finish') as finish:
                m._select_box_cycle(snap(101))
            finish.assert_not_called()
            self.assertIs(active,m.active)
            self.assertEqual(2,active['jewel_id'])
            self.assertEqual(100,active['started'])
            self.assertIs(baseline,active['baseline'])
            self.assertTrue(active['live_rub'])
            self.assertEqual([2],active['recording_trigger']['candidate_ids'])
            self.assertEqual(cue,m._record(active)['identity_confirmation'])
            self.assertEqual('CONFIRMED',m.cycle_assignments[active['id']]['recording_assignment'])
            self.assertEqual(1,sum(kind=='begin' for kind,_ in events))
            self.assertEqual(1,sum(kind=='identity_confirmed' for kind,_ in events))

    def test_different_or_ambiguous_candidate_still_requires_a_new_cycle(self):
        for ids in ([1],[1,2],[]):
            with self.subTest(ids=ids),monitor_case() as (m,events):
                m._new_cycle(None,snap(100),100,recording_trigger=trigger(ids))
                cue=dict(trigger([2]),jewel_id=2,provisional=False,confirmed_at=101.)
                with patch.object(m,'_box_cue',return_value=cue),patch.object(m,'_finish') as finish,patch.object(m,'_new_cycle'),patch.object(m,'_queue_finalization'):
                    m._select_box_cycle(dict(snap(101),box_settings={}))
                finish.assert_called_once()

    def test_pdf_keeps_independent_pickup_episodes_with_same_candidate_visible(self):
        old = dict(jewel_id=None, recording_candidate_id=2, recording_assignment='PROVISIONAL',
                   recording_trigger=dict(pickup_id='first'), started=100)
        later = dict(old, recording_trigger=dict(pickup_id='second'), started=101)
        self.assertEqual([(old,[]),(later,[])],jewel_summary_groups([old,later]))
        resolved = dict(later, jewel_id=3, started=102)
        self.assertEqual([(old,[]),(resolved,[later])],jewel_summary_groups([old,later,resolved]))

    def test_pdf_groups_candidate_history_without_discarding_attempts(self):
        candidate=dict(jewel_id=None,recording_candidate_id=2,recording_assignment='PROVISIONAL',
                       started=100,finished=101)
        confirmed=dict(jewel_id=2,started=101,finished=120)
        unrelated=dict(jewel_id=None,started=99)
        records=[candidate,confirmed,unrelated]
        groups=jewel_summary_groups(records)
        self.assertEqual([(confirmed,[candidate]),(unrelated,[])],groups)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'report.pdf';canvas=Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas',return_value=canvas):
                render_report(output,root,[dict(id=2)],records,[],lambda p:'Unavailable')
            strings=[call.args[2] for call in canvas.drawString.call_args_list]
            self.assertEqual(1,strings.count('J2'))
            self.assertNotIn('J2?',strings)
            self.assertIn('Evidence history',strings)
            self.assertTrue(any('J2 (provisional recording) | Rubbing' in s for s in strings))
            self.assertEqual(3,len(records))
            self.assertFalse(any('Unassigned |' in s for s in strings))

    def test_report_labels_candidate_and_links_original_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);clip=root/'pickup.avi';clip.touch()
            record=dict(jewel_id=None,recording_candidate_id=1,recording_assignment='PROVISIONAL',
                        rubbing_clip=dict(path=str(clip)),issues=[])
            output=root/'report.pdf';canvas=Mock(wraps=Canvas(str(output)))
            with patch('audit_report.canvas.Canvas',return_value=canvas):
                render_report(output,root,[dict(id=1)],[record],[],lambda p:'Unavailable')
            strings=[call.args[2] for call in canvas.drawString.call_args_list]
            self.assertIn('Evidence history',strings)
            self.assertTrue(any('J1 (provisional recording)' in text for text in strings))
            self.assertIn(clip.as_uri(),[call.args[0] for call in canvas.linkURL.call_args_list])
            self.assertIsNone(record['jewel_id'])

    def test_only_one_provisional_candidate_gets_a_display_link(self):
        for ids, expected in (([1],1),([2],2),([],None),([1,2],None)):
            with self.subTest(ids=ids):
                assignment=recording_assignment(dict(jewel_id=None,recording_trigger=trigger(ids)))
                self.assertEqual(expected,assignment['recording_candidate_id'])
                self.assertEqual('PROVISIONAL' if expected else 'UNASSIGNED',assignment['recording_assignment'])
        self.assertEqual('CONFIRMED',recording_assignment(dict(jewel_id=2,recording_trigger=trigger([1])))['recording_assignment'])

    def test_begin_and_manifest_keep_the_candidate_separate_from_identity(self):
        with monitor_case() as (m,events):
            m._new_cycle(None,snap(100),100,recording_trigger=trigger([1]))
            begin=next(data for kind,data in events if kind=='begin')
            self.assertIsNone(begin['jewel_id'])
            self.assertEqual(1,begin['recording_candidate_id'])
            self.assertEqual('PROVISIONAL',begin['recording_assignment'])
            record=m._record(m.active)
            record['visibility']=[]
            self.assertIsNone(record['jewel_id'])
            self.assertEqual(1,record['recording_candidate_id'])
            self.assertTrue(record['recording_trigger']['provisional'])
            self.assertEqual('J1 (provisional recording)',recording_label(record))
            self.assertEqual('REVIEW REQUIRED',audit_outcome(record))
            self.assertTrue(any(row[0]=='Recording association' for row in event_rows(record)))


class ProvisionalRecordingUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        with patch.object(QtCore.QTimer,'singleShot'):
            self.window=app.MainWindow()
        self.worker=app.Worker(0,[(0,0),(399,0),(399,299),(0,299)],continuous=True)
        self.window.worker=self.worker
        for jid in (1,2):
            box=np.array([30.,30.,60.,60.])+jid*70
            self.worker.tracks.append(app.Track(jid,app.Det(box,(box[:2]+box[2:])/2,900,.9),0))
        self.worker.jewel_table.connect(self.window.show_table)
        self.worker.workflow.connect(self.window.continuous_update)
        self.assignment=recording_assignment(dict(jewel_id=None,recording_trigger=trigger([1])))

    def tearDown(self):
        self.window.worker=None
        self.window.close()

    def begin(self,token='candidate'):
        self.worker.continuous_event('begin',jewel_id=None,token=token,**self.assignment)

    def result(self,token='candidate'):
        return dict(jewel_id=None,cycle_id=token,revision=self.worker.flow_revision,
                    recording_trigger=trigger([1]),capture_complete=True,
                    rubbing_status='CONFIRMED_LIVE',close_reason='REACTION_COMPLETE',
                    prediction=dict(prediction='gold_22k',confidence=.95),record_path='/tmp/candidate/manifest.json')

    def test_candidate_row_shows_recording_but_has_no_confirmed_test_owner(self):
        self.begin()
        tr=self.worker.tracks[0]
        self.assertIn('PROVISIONAL',self.window.table.item(0,0).text())
        self.assertIn('Recording',self.window.table.item(0,4).text())
        self.assertIsNone(tr.acid_result)
        self.assertIsNone(self.worker.continuous_pending_id)
        self.assertFalse(tr.done)

    def test_missing_jewel_crop_shows_grip_photo_without_claiming_identity(self):
        tr=self.worker.tracks[0];tr.thumb=None
        photo=np.full((20,20,3),90,np.uint8)
        self.worker.continuous_event('begin',jewel_id=None,token='photo',pickup_photo=photo,**self.assignment)
        self.assertFalse(self.window.table.cellWidget(0,1).pixmap().isNull())
        self.assertIn('segmentation unavailable',self.window.table.cellWidget(0,1).toolTip())
        self.assertIsNone(tr.acid_result)
        self.assertFalse(tr.rubbed)

    def test_clear_stone_photo_is_replaced_by_confirmed_mask(self):
        self.begin()
        fallback=np.full((20,20,3),70,np.uint8)
        self.worker.continuous_event('rub_photo',jewel_id=None,token='candidate',photo=fallback,
            source='CLEAR_STONE_FALLBACK',**self.assignment)
        self.assertIn('not confirmed',self.window.table.item(0,2).text())
        self.assertIs(fallback,self.worker.tracks[0].rub_fallback_img)
        mask_photo=np.full((20,20,3),150,np.uint8)
        self.worker.continuous_event('mask',jewel_id=None,token='candidate',photo=mask_photo,mask=None,**self.assignment)
        rows=[];self.worker.jewel_table.connect(rows.append);self.worker.emit_jewel_table()
        self.assertIs(mask_photo,rows[-1][0][3])
        self.assertFalse(self.worker.tracks[0].rubbed)

    def test_grip_without_any_candidate_has_an_unassigned_photo_row(self):
        photo=np.full((20,20,3),90,np.uint8)
        self.worker.continuous_event('begin',jewel_id=None,token='unknown',pickup_photo=photo,
            recording_assignment='UNASSIGNED',recording_candidate_id=None)
        self.assertEqual(3,self.window.table.rowCount())
        self.assertEqual('Unassigned',self.window.table.item(2,0).text())
        self.assertFalse(self.window.table.cellWidget(2,1).pixmap().isNull())
        self.assertTrue(all(tr.acid_result is None for tr in self.worker.tracks))

    def test_unassigned_photo_moves_to_recovered_identity_without_extra_row(self):
        photo=np.full((20,20,3),90,np.uint8)
        self.worker.continuous_event('begin',jewel_id=None,token='unknown',pickup_photo=photo,
            recording_assignment='UNASSIGNED',recording_candidate_id=None)
        self.worker.continuous_event('identity_confirmed',jewel_id=2,token='unknown',
            recording_assignment='CONFIRMED',recording_candidate_id=None)
        self.assertEqual(2,self.window.table.rowCount())
        self.assertIs(photo,self.worker.tracks[1].pickup_fallback_img)
        self.assertEqual(2,self.worker.tracks[1].acid_result['jewel_id'])

    def test_simplified_candidate_row_moves_and_remains_provisional(self):
        self.worker.simplified_trigger = True
        photo = np.full((20, 20, 3), 90, np.uint8)
        self.worker.continuous_event('begin', jewel_id=None, token='entry', pickup_photo=photo,
                                     recording_assignment='UNASSIGNED', recording_candidate_id=None)
        self.assertEqual(3, self.window.table.rowCount())
        for jid in (1, 2):
            self.worker.continuous_event('identity_candidates', token='entry',
                                         recording_assignment='PROVISIONAL',
                                         recording_candidate_id=jid, recording_candidate_ids=[jid])
            self.assertEqual(2, self.window.table.rowCount())
            self.assertIn('PROVISIONAL', self.window.table.item(jid-1, 0).text())
            self.assertNotIn('PROVISIONAL', self.window.table.item(2-jid, 0).text())
            self.assertTrue(all(tr.acid_result is None for tr in self.worker.tracks))
        self.worker.continuous_event('identity_candidates', token='entry',
                                     recording_assignment='UNASSIGNED',
                                     recording_candidate_id=None, recording_candidate_ids=[1, 2])
        self.assertEqual(3, self.window.table.rowCount())
        self.assertTrue(all('PROVISIONAL' not in self.window.table.item(i, 0).text() for i in (0, 1)))

    def test_identity_confirmation_keeps_cycle_and_accepts_its_final_result(self):
        self.begin()
        token=self.worker.continuous_cycle_id
        photo=np.zeros((10,10,3),np.uint8)
        self.worker.continuous_event('contact',jewel_id=None,token=token,photo=photo,
                                     timestamp=1.,confirmed=True,**self.assignment)
        self.worker.continuous_event('identity_confirmed',jewel_id=1,token=token,
                                     recording_assignment='CONFIRMED',recording_candidate_id=None)
        tr=self.worker.tracks[0]
        self.assertEqual(token,self.worker.continuous_cycle_id)
        self.assertEqual(1,self.worker.continuous_pending_id)
        self.assertIs(photo,tr.rub_img)
        self.assertIsNone(tr.provisional_recording)
        self.assertNotIn('PROVISIONAL',self.window.table.item(0,0).text())
        record=dict(self.result(token),jewel_id=1)
        self.worker.continuous_event('result',record=record)
        self.assertIs(record,tr.acid_result)
        self.assertTrue(tr.done)

    def test_recovered_different_owner_clears_old_provisional_row(self):
        self.begin()
        token = self.worker.continuous_cycle_id
        photo = np.zeros((10, 10, 3), np.uint8)
        self.worker.continuous_event('contact', jewel_id=None, token=token, photo=photo,
                                     timestamp=1., confirmed=True, **self.assignment)
        self.worker.continuous_event('identity_confirmed', jewel_id=2, token=token,
                                     recording_assignment='CONFIRMED', recording_candidate_id=None)
        previous, owner = self.worker.tracks
        self.assertIsNone(previous.provisional_recording)
        self.assertIsNone(previous.acid_result)
        self.assertIsNone(previous.provisional_rub_img)
        self.assertIs(photo, owner.rub_img)
        self.assertEqual(2, self.worker.continuous_pending_id)
        self.assertEqual(token, self.worker.continuous_cycle_id)

    def test_candidate_result_and_clip_link_do_not_confirm_identity_or_handoff_prediction(self):
        self.begin()
        self.worker.continuous_event('captured',jewel_id=None,token='candidate',capture_complete=True,**self.assignment)
        self.worker.continuous_event('result',record=self.result())
        tr=self.worker.tracks[0]
        self.assertIsNone(tr.acid_result)
        self.assertFalse(tr.acid_done)
        self.assertFalse(tr.done)
        self.assertFalse(getattr(tr,'test_captured',False))
        self.assertIn('Candidate recording',self.window.table.item(0,5).text())
        self.assertIn('PROVISIONAL',self.window.table.item(0,0).text())
        self.assertIsNone(testing_snapshot(self.worker,'/tmp/session')['jewels'][0]['prediction'])
        with patch.object(QtGui.QDesktopServices,'openUrl') as opened:
            self.window.open_table_recording(0,5)
            self.assertEqual('/tmp/candidate',opened.call_args.args[0].toLocalFile())

    def test_old_candidate_result_cannot_replace_a_newer_cycle(self):
        self.begin('old')
        self.worker.continuous_event('captured',jewel_id=None,token='old',**self.assignment)
        self.begin('new')
        self.worker.continuous_event('result',record=self.result('old'))
        self.assertEqual('new',self.worker.tracks[0].provisional_recording['cycle_id'])
        self.assertIsNone(self.worker.tracks[0].provisional_recording['prediction'])

    def test_multiple_candidates_leave_all_jewel_rows_unassigned(self):
        assignment=recording_assignment(dict(jewel_id=None,recording_trigger=trigger([1,2])))
        self.worker.continuous_event('begin',jewel_id=None,token='ambiguous',**assignment)
        self.assertTrue(all(getattr(tr,'provisional_recording',None) is None for tr in self.worker.tracks))

    def test_confirmed_result_takes_precedence_over_candidate_display(self):
        self.begin()
        self.worker.continuous_event('captured',jewel_id=None,token='candidate',**self.assignment)
        self.worker.continuous_event('begin',jewel_id=1,token='confirmed')
        record=dict(self.result('confirmed'),jewel_id=1)
        record.pop('recording_trigger')
        self.worker.continuous_event('result',record=record)
        self.assertIs(record,self.worker.tracks[0].acid_result)
        self.assertNotIn('PROVISIONAL',self.window.table.item(0,0).text())


if __name__=='__main__':unittest.main()
