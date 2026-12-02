"""Recording lifecycle without inventing identities or pre-acid evidence."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from engines.purity.activity_observation import observe_activity, status_text
from engines.purity.box_trigger import BoxRecordingTrigger
from engines.purity.rub_completion import observe_departure
from test_sop_revision import monitor_case, snap


STONE=(100,100,200,200)


def detection(box):
    return SimpleNamespace(box=box, mask=np.ones((10,10),np.uint8),
                           c=((box[0]+box[2])/2,(box[1]+box[3])/2))


def observation(ts, boxes):
    return dict(timestamp=ts,tracks=[],box_sample=(None,ts,[],[detection(b) for b in boxes]))


class ActivityObservationTests(unittest.TestCase):
    def attempt(self):
        return dict(id='anonymous-recording',started=100,jewel_id=None,
                    post_rub_contact_at=100,contact=dict(box=(140,140,150,150)))

    def test_positive_object_departure_without_confirming_identity(self):
        a=self.attempt();result=None
        for ts,box in ((100.1,(140,140,150,150)),(100.3,(175,140,185,150)),
                       (100.5,(210,140,220,150)),(100.7,(215,140,225,150))):
            s=observation(ts,[box]);local=observe_activity(a,s,STONE)
            self.assertIsNotNone(local)
            result=observe_departure(a,s,STONE,activity_object=local)
        self.assertEqual('UNASSIGNED_ACTIVITY_OBJECT',result['association'])
        self.assertEqual(100.5,result['first_observed_at'])
        self.assertIsNone(a['jewel_id'])
        self.assertNotIn('baseline_at',a)

    def test_hand_alone_absence_ambiguity_and_repeated_sources_do_not_prove_exit(self):
        a=self.attempt()
        self.assertIsNone(observe_activity(a,observation(100.1,[]),STONE))
        self.assertIsNone(observe_activity(a,observation(100.2,[(140,140,150,150)]*2),STONE))
        s=observation(100.3,[(140,140,150,150)])
        first=observe_activity(a,s,STONE)
        self.assertEqual(first,observe_activity(a,s,STONE))
        self.assertIsNone(observe_departure(a,s,STONE,activity_object=first))
        s['timestamp']=104
        self.assertIsNone(observe_activity(a,s,STONE))
        self.assertIsNone(observe_activity(a,observation(104.1,[(215,140,225,150)]),STONE))

    def test_existing_hand_grip_disambiguates_object_without_assigning_jewel_id(self):
        a=self.attempt();points=np.full((21,2),(145,145),float)
        preview=dict(timestamp=100.1,hands=[dict(points=points,selected=True,pinched=True)])
        s=observation(100.1,[(140,140,150,150),(170,140,180,150)])
        self.assertEqual([140.,140.,150.,150.],observe_activity(a,s,STONE,preview)['box'])
        self.assertIsNone(a['jewel_id'])

    def test_new_positive_contact_can_reacquire_after_a_long_inference_gap(self):
        a=self.attempt()
        observe_activity(a,observation(100.1,[(140,140,150,150)]),STONE)
        s=observation(105,[(140,140,150,150)])
        self.assertIsNone(observe_activity(a,s,STONE))
        s['contact']=dict(timestamp=104.9,box=(140,140,150,150))
        self.assertEqual(1,observe_activity(a,s,STONE)['observations'])

    def test_stale_global_candidate_does_not_block_provisional_object_departure(self):
        a=self.attempt()
        for ts in (100.3,100.5):
            s=dict(timestamp=ts,tracks=[dict(id=2,box=(140,140,150,150),det_seen=90)])
            local=dict(box=(215,140,225,150),source=ts,observations=3)
            result=observe_departure(a,s,STONE,candidate_id=2,activity_object=local)
        self.assertEqual('UNASSIGNED_ACTIVITY_OBJECT',result['association'])
        self.assertIsNone(a['jewel_id'])

    def test_actual_writer_watermark_controls_recording_caption(self):
        with monitor_case() as (m,events):
            m.step(snap(time.time(),held=1))
            m.journal.last_persisted_at=time.time()
            m.last_activity_status_emit=-float('inf');m._publish_activity_status()
            self.assertEqual('RECORDING',events[-1][1]['state'])
            m.journal.last_persisted_at=time.time()-10
            m.last_activity_status_emit=-float('inf');m._publish_activity_status()
            self.assertEqual('RECORDER PENDING / STALLED',events[-1][1]['state'])
        self.assertIn('JEWEL ID UNRESOLVED',status_text(dict(state='RECORDING',activity_id='raw-1')))

    def test_archive_failure_is_not_displayed_as_saved(self):
        with monitor_case() as (m,events):
            m.backup_config['enabled']=False;m.last_cycle_id='failed'
            record=dict(cycle_id='failed',record_path=str(m.directory/'failed.json'),issues=[])
            with patch('engines.purity.workflow.atomic_json',side_effect=OSError('disk full')),patch.object(m,'request_report'):
                m._commit(record)
            self.assertEqual('ARCHIVE FAILED',[data for kind,data in events if kind=='activity_status'][-1]['state'])
            m.last_activity_status_emit=-float('inf');m._publish_activity_status()
            self.assertEqual('ARCHIVE FAILED',events[-1][1]['state'])


class PlacementRearmTests(unittest.TestCase):
    def setUp(self):
        self.trigger=BoxRecordingTrigger(Mock())
        self.trigger.activity_lifecycle=True
        self.trigger.pickup=dict(pickup_id='pickup-1')
        self.trigger.latched=('held',1)
        self.settings=dict(activity_release=dict(pickup_id='pickup-1',activity_id='record-1',
                            box=(250,140,260,150),source_timestamp=100))
        self.gold=detection((250,140,260,150))

    def observe(self,ts,held=False,dets=None,source=None):
        return self.trigger._rearm_activity(ts,ts if source is None else source,
                         [self.gold] if dets is None else dets,held,self.settings)

    def test_return_at_new_position_rearms_without_requiring_original_home(self):
        self.assertIsNone(self.observe(100.1))
        result=self.observe(101)
        self.assertEqual('activity_released',result['event'])
        self.assertEqual('pickup-1',self.trigger.last_release['pickup_id'])
        self.assertIsNone(self.trigger.pickup)
        self.assertIsNone(result['jewel_id'])

    def test_continuous_grip_or_no_visible_jewel_never_rearms(self):
        for ts in (100.1,101,102):self.assertIsNone(self.observe(ts,held=True))
        for ts in (103,104):self.assertIsNone(self.observe(ts,dets=[]))
        self.assertIsNotNone(self.trigger.pickup)

    def test_repeated_stale_sources_and_failed_hand_runtime_do_not_rearm(self):
        self.assertIsNone(self.observe(100.1))
        self.assertIsNone(self.observe(101,source=100.1))
        self.assertIsNone(self.observe(104,source=100.1))
        self.trigger.hand_error='runtime failed'
        self.assertIsNone(self.observe(105))
        self.assertIsNotNone(self.trigger.pickup)

    def test_ambiguous_placement_clears_stability_progress(self):
        self.assertIsNone(self.observe(100.1))
        self.assertIsNone(self.observe(100.6,dets=[self.gold,self.gold]))
        self.assertIsNone(self.observe(101))
        self.assertIsNotNone(self.observe(101.9))


class CoordinatorLifecycleTests(unittest.TestCase):
    settings=dict(points=((.5,.3),(.9,.8)),pinch_px=40,gold_fallback=False)

    def cue(self,pickup,ts,previous=None):
        return dict(event='pickup',source='FIXED_BOX_PINCH',pickup_id=pickup,
                    jewel_id=None,provisional=True,candidate_ids=[1,2],
                    timestamp=ts-.5,confirmed_at=ts,previous_release=previous)

    def test_new_ambiguous_trip_requires_observed_previous_release(self):
        with monitor_case() as (m,events):
            with patch.object(m,'_box_cue',return_value=self.cue('first',100)):
                m._select_box_cycle(dict(snap(100),box_settings=self.settings))
            first=m.active
            with patch.object(m,'_finish') as finish:
                with patch.object(m,'_box_cue',return_value=self.cue('second',101)):
                    m._select_box_cycle(dict(snap(101),box_settings=self.settings))
                self.assertIs(first,m.active);finish.assert_not_called()
                release=dict(pickup_id='first',source_timestamp=102)
                with patch.object(m,'_box_cue',return_value=self.cue('second',103,release)):
                    m._select_box_cycle(dict(snap(103),box_settings=self.settings))
                finish.assert_called_once()
                self.assertIsNot(first,m.active)
                self.assertIsNone(m.active['jewel_id'])

    def test_multihand_gallery_recovery_needs_three_unique_fresh_observations(self):
        trigger=BoxRecordingTrigger(Mock());trigger.activity_lifecycle=True
        trigger.pickup=dict(pickup_id='first',source='FIXED_BOX_PINCH',timestamp=100,
             jewel_id=None,candidate_ids=[1,2],ownership_candidates=[1,2],departed=set(),
             departure_times={},single_hand=False,trigger_hands=['Left','Right'],last_grip_at=100)
        gold=detection((140,140,150,150));gold.idres=(1,.9)
        def recover(ts):return trigger._recover_owner(ts,{1:'empty',2:'gold'},[gold],lambda p:True,ts)
        self.assertIsNone(recover(100.1));self.assertIsNone(recover(100.1))
        self.assertIsNone(recover(100.3));answer=recover(100.5)
        self.assertEqual('identity_confirmation',answer['event'])
        self.assertEqual('first',answer['pickup_id'])
        self.assertEqual(1,answer['jewel_id'])

    def test_worker_continues_contact_until_actual_acid_or_finalization(self):
        import test_contact_gate as gates
        w=gates.ContactWorkerGateTests().worker()
        w.continuous_event('begin',jewel_id=None,token='unassigned',timestamp=time.time())
        for phase in ('MASK_CHECK','BASELINE','WAIT_FOR_ACID','ACID_CANDIDATE'):
            w.continuous_event('phase',jewel_id=None,token='unassigned',phase=phase,departure_required=True)
            self.assertEqual('unassigned',w.continuous_contact_token)
        w.continuous_event('phase',jewel_id=None,token='unassigned',phase='REACTION',departure_required=True)
        self.assertIsNone(w.continuous_contact_token)


if __name__=='__main__':unittest.main()
