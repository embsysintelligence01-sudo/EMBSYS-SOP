"""Real journal/region integration without camera or duplicated model pipelines."""
from concurrent.futures import Future
from contextlib import contextmanager
import json
import copy
import threading
import unittest
from unittest.mock import Mock,patch
import numpy as np
from continuous_testing import RubReference
from acid_freshness import footprint
from engines.purity.reaction_jobs import classification_phase
from engines.purity.tracking_optimization import ExperimentalConfiguration
from test_sop_revision import monitor_case,snap
from test_continuous_testing import scene,QUAD

DETECTION=dict(bbox=(128,107,143,139),confidence=.95)

class Hands:
    def request(self,frame,quad,timestamp):
        f=Future();f.set_result(dict(status='NO_HAND_OBSERVED',mask=np.zeros((256,256),bool)))
        return f

@contextmanager
def case():
    with monitor_case() as (m,events):
        m.set_experimental_configuration(ExperimentalConfiguration(acid_mode='Multi-Region Logic',
            classification_mode='Independent Background Classification').manifest())
        m.multi_region_mode='Multi-Region Logic';m.baseline_hands=Hands()
        m.reference=RubReference(m.models,scene(),9,QUAD,0)
        m._new_cycle(1,snap(10,held=1),10)
        m.active['multi_region'].add_marks(footprint(DETECTION['bbox'],QUAD),10)
        m.classifier=Mock();m.classifier.predict.return_value=dict(prediction='gold_22k',confidence=.95)
        try:yield m,events
        finally:
            if m.reaction_jobs is not None:m.reaction_jobs.close()

def feed(m,a,start,end,wet_at=13):
    for raw in np.arange(start,end+.01,.2):
        ts=round(float(raw),3);frame=scene(acid=ts>=wet_at)
        m.journal.offer(frame,ts);m.journal.queue.join();m.last_ts=ts
        m._multi_observe(a,frame,QUAD,[DETECTION] if ts>=wet_at else [],ts,True)

class IndependentReactionTests(unittest.TestCase):
    def test_single_worker_keeps_reused_acid_ids_separate_between_jewels(self):
        with case() as (m,events):
            first=m.active;feed(m,first,10,17.8)
            test=first['multi_region'].tests[0]
            m._queue_finalization=Mock();m._finish(18,reason='NEXT_JEWEL_PICKUP')
            m._new_cycle(2,snap(18.1,held=2),18.1);second=m.active
            second['multi_region'].tests=[copy.deepcopy(test)]
            worker=m._reaction_worker();owners=[];calls=[]
            def classify(a,session,token):
                owners.append(threading.get_ident());calls.append((a['id'],a['jewel_id']))
                result=copy.deepcopy(session.tests[0]);result.update(state='DONE',classification_status='COMPLETE',
                    prediction=dict(prediction='gold_22k' if a['jewel_id']==1 else 'non_gold',confidence=.95))
                return result
            with patch.object(worker,'_run',side_effect=classify):
                worker.submit(first,18);worker.submit(second,18);worker.poll(wait=True)
            self.assertEqual(2,len(calls));self.assertEqual(1,len(set(owners)))
            self.assertEqual('gold_22k',first['multi_region'].tests[0]['prediction']['prediction'])
            self.assertEqual('non_gold',second['multi_region'].tests[0]['prediction']['prediction'])

    def test_default_mode_is_preserved_and_independent_setting_persists(self):
        self.assertEqual('Current Logic',ExperimentalConfiguration().classification_mode)
        with case() as (m,events):
            saved=json.loads((m.directory/'experimental_configuration.json').read_text())
            self.assertEqual('Independent Background Classification',saved['classification_mode'])

    def test_classifies_at_five_seconds_while_recording_is_still_active(self):
        with case() as (m,events):
            a=m.active;feed(m,a,10,18.2)
            m.reaction_jobs.poll(wait=True)
            self.assertIs(a,m.active);self.assertIsNone(a['finished'])
            self.assertEqual(1,m.classifier.predict.call_count)
            t=a['multi_region'].tests[0]
            self.assertEqual('COMPLETE',t['classification_status'])
            self.assertEqual('REACTION_RESULTS',classification_phase(a['multi_region'].tests,18.2))
            stored=json.loads((a['directory']/'A1_classification.json').read_text())
            self.assertEqual((a['id'],1,'A1'),(stored['cycle_id'],stored['jewel_id'],stored['acid_test_id']))
            m._commit=Mock();m._queue_finalization=Mock();m._finish(19);m._save(a)
            self.assertEqual(1,m.classifier.predict.call_count) # export reuses result

    def test_next_pickup_before_end_preserves_only_the_old_recording_interval(self):
        with case() as (m,events):
            old=m.active;feed(m,old,10,14)
            m._queue_finalization=Mock()
            m._finish(14,reason='NEXT_JEWEL_PICKUP')
            m._new_cycle(2,snap(14,held=2),14);new=m.active
            for raw in np.arange(14.2,18.3,.2):
                ts=round(float(raw),3);s=snap(ts,frame=scene(acid=True))
                m.journal.offer(s['frame'],ts);m.journal.queue.join();m.last_ts=ts
                m._independent_tick(s)
            m._save(old)
            self.assertIs(new,m.active);self.assertEqual(2,new['jewel_id'])
            test=old['multi_region'].tests[0]
            self.assertEqual(18,test['reaction_end'])
            self.assertEqual(14,old['finished'])
            self.assertEqual('REACTION_INCOMPLETE',test['classification_status'])
            self.assertIn('REACTION_INCOMPLETE',test['classification_blockers'])
            self.assertLessEqual(test['reaction_image_timestamp'],14)
            self.assertFalse(m.journal.closed)
            m.classifier.predict.assert_not_called()

    def test_pending_or_invalid_classifier_does_not_gate_the_next_pickup(self):
        with case() as (m,events):
            entered,release=threading.Event(),threading.Event()
            def predict(*args):
                entered.set();release.wait(5)
                return dict(prediction='invalid',confidence=.53)
            m.classifier.predict.side_effect=predict
            old=m.active
            try:
                feed(m,old,10,18.2);self.assertTrue(entered.wait(2))
                m._queue_finalization=Mock();m._finish(18.2,reason='NEXT_JEWEL_PICKUP')
                m._new_cycle(2,snap(18.3,held=2),18.3)
                self.assertEqual(2,m.active['jewel_id'])
            finally:release.set()
            m.reaction_jobs.poll(wait=True)
            self.assertEqual('invalid',old['multi_region'].tests[0]['prediction']['prediction'])
            self.assertEqual(2,m.active['jewel_id'])

    def test_late_pickup_boundary_invalidates_an_already_started_result(self):
        with case() as (m, _):
            entered, release = threading.Event(), threading.Event()

            def predict(*args):
                entered.set()
                release.wait(5)
                return dict(prediction='gold_22k', confidence=.97)

            m.classifier.predict.side_effect = predict
            old = m.active
            try:
                feed(m, old, 10, 18.2)
                self.assertTrue(entered.wait(2))
                m._queue_finalization = Mock()
                m._handoff(2, snap(18.2, held=2), 17.5, 'Confirmed next pickup')
                self.assertEqual(2, m.active['jewel_id'])
            finally:
                release.set()
            m._save(old)
            test = old['multi_region'].tests[0]
            self.assertEqual('REACTION_INCOMPLETE', test['classification_status'])
            self.assertIsNone(test.get('prediction'))
            self.assertLessEqual(test['reaction_image_timestamp'], 17.5)
            self.assertEqual(2, m.active['jewel_id'])

    def test_missing_hands_recovered_from_recorded_frames_without_changing_window(self):
        with case() as (m,events):
            a=m.active;feed(m,a,10,17.8)
            for s in a['multi_region'].samples:
                if s['timestamp']>=14:s['hands']=None
            feed(m,a,18,18.2)
            m.reaction_jobs.poll(wait=True)
            t=a['multi_region'].tests[0]
            self.assertEqual('COMPLETE',t['classification_status'])
            self.assertTrue(t['recovered_observations'])
            self.assertEqual([13,18],t['classification_reaction_window'])

    def test_unrecoverable_geometry_keeps_validation_blocked(self):
        with case() as (m,events):
            a=m.active;feed(m,a,10,17.8)
            for sample in a['multi_region'].samples:
                if sample['timestamp']>=14:sample.update(quad=None,hands=None,geometry_known=False)
            m.models.stone_model=None
            feed(m,a,18,18.2);m.reaction_jobs.poll(wait=True)
            test=a['multi_region'].tests[0]
            self.assertEqual('UNAVAILABLE',test['classification_status'])
            self.assertIn('REACTION_COVERAGE_INCOMPLETE',test['classification_blockers'])
            m.classifier.predict.assert_not_called()

    def test_missing_geometry_is_recovered_using_the_existing_stone_model(self):
        with case() as (m,events):
            a=m.active;feed(m,a,10,17.8)
            for sample in a['multi_region'].samples:
                if sample['timestamp']>=14:sample.update(quad=None,hands=None,geometry_known=False)
            m.models.stone_model=object()
            m.models.surface=Mock(return_value=(None,QUAD.copy()))
            feed(m,a,18,18.2);m.reaction_jobs.poll(wait=True)
            self.assertEqual('COMPLETE',a['multi_region'].tests[0]['classification_status'])
            self.assertTrue(m.models.surface.called)

    def test_classifier_failure_is_terminal_and_does_not_reassign_result(self):
        with case() as (m,events):
            m.classifier.predict.side_effect=RuntimeError('model failed')
            a=m.active;feed(m,a,10,18.2);m.reaction_jobs.poll(wait=True)
            self.assertEqual('ERROR',a['multi_region'].tests[0]['classification_status'])
            m.reaction_jobs.submit(a,19)
            self.assertEqual(1,m.classifier.predict.call_count)

    def test_deferred_export_copy_receives_the_original_queued_result(self):
        with case() as (m,events):
            entered,release=threading.Event(),threading.Event()
            def predict(*args):
                entered.set();release.wait(5)
                return dict(prediction='gold_22k',confidence=.95)
            m.classifier.predict.side_effect=predict
            a=m.active
            try:
                feed(m,a,10,18.2);self.assertTrue(entered.wait(2))
                m._queue_finalization=Mock();m._finish(18.2)
                # The overload spool restores a separate session object.
                restored=dict(a);restored['multi_region']=copy.deepcopy(a['multi_region'])
            finally:release.set()
            result=m.reaction_jobs.finish(restored)
            self.assertEqual('COMPLETE',result['acid_tests'][0]['classification_status'])
            self.assertEqual(1,m.classifier.predict.call_count)

if __name__=='__main__':unittest.main()
