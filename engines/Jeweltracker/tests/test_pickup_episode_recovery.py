"""Regression for an unassigned timed-out grip retaining stale home positions."""
import unittest
import numpy as np

import test_fixed_box_recording as fixtures
from test_activity_lifecycle import detection
from engines.purity.box_trigger import BoxRecordingTrigger
from unittest.mock import Mock


class PickupEpisodeRecoveryTests(unittest.TestCase):
    def test_unassigned_trip_without_departure_can_rearm_and_trigger_next_jewel(self):
        f=fixtures.BoxTriggerTests();f.setUp()
        try:
            first=f.provisional_pickup()
            self.assertIsNone(first['jewel_id'])
            settings=dict(fixtures.SETTINGS,activity_lifecycle=True,
                          grip_gap_seconds=2.5,recording_continuous=True)
            # Like the failed session, the original home is not restored and
            # there is no SOP departure/activity_release context at all.
            gold=detection((50,20,60,30));gold.origin=(50,20);gold.idres=(1,.9)
            f.model.detect.return_value=[]
            f.track.update(state='OK',pos=gold.c,mask=gold.mask,origin=gold.origin)
            releases=[]
            for ts in (1.,1.2,1.4,1.6,1.8,2.,2.2,2.4,2.6,2.8,3.,3.2,3.4):
                f.track['det_seen']=ts
                event=f.observe(ts,[gold],settings)
                if event:releases.append(event)
            self.assertEqual(1,len(releases))
            release=releases[0]['release']
            self.assertEqual('GRIP_EPISODE_ENDED_WITH_VISIBLE_BED_JEWELLERY',release['evidence'])
            self.assertFalse(release['jewel_return_verified'])
            self.assertIsNone(releases[0]['jewel_id'])
            self.assertEqual((50,20,60,30),f.trigger.homes[1].box)
            self.assertIsNone(f.trigger.pickup)
            # A genuinely new pickup now gets its own trigger, rather than
            # being suppressed by the old unassigned pickup token.
            f.pinch(35);f.frame[:]=235
            moved=detection((100,45,110,55));moved.origin=(100,45);moved.idres=(1,.9)
            f.track.update(pos=moved.c,mask=moved.mask,origin=moved.origin)
            cues=[]
            for ts in (3.6,3.8,4.,4.2,4.4,4.6):
                f.track['det_seen']=ts
                event=f.observe(ts,[moved],settings)
                if event and event.get('event')=='pickup':cues.append(event)
            self.assertEqual(1,len(cues))
            self.assertNotEqual(first['pickup_id'],cues[0]['pickup_id'])
            self.assertEqual(first['pickup_id'],cues[0]['previous_release']['pickup_id'])
            self.assertEqual(1,cues[0]['jewel_id'])
        finally:f.trigger.close()

    def trigger(self):
        trigger=BoxRecordingTrigger(Mock());trigger.hands=Mock()
        trigger.activity_lifecycle=True;trigger.pickup=dict(pickup_id='unassigned')
        return trigger

    def test_no_rearm_from_obscured_grip_failed_hands_or_no_fresh_bed_gold(self):
        for scenario in ('held','nearby','failed','stale','no_gold','inside_only','no_runtime'):
            with self.subTest(scenario=scenario):
                t=self.trigger();gold=detection((50,20,60,30))
                if scenario=='failed':t.hand_error='failed'
                if scenario=='no_runtime':t.hands=None
                for ts in (100,100.4,100.8,101.2):
                    event=t._rearm_grip_episode(ts,ts-2 if scenario=='stale' else ts,
                        [] if scenario=='no_gold' else [gold],scenario=='held',scenario=='nearby',
                        lambda p:scenario=='inside_only')
                    self.assertIsNone(event)
                self.assertIsNotNone(t.pickup)

    def test_repeated_hand_timestamps_do_not_supply_a_release_window(self):
        t=self.trigger();gold=detection((50,20,60,30))
        for _ in range(10):
            self.assertIsNone(t._rearm_grip_episode(100,100,[gold],False,False,lambda p:False,observed_hand_exit=True))
        self.assertIsNotNone(t.pickup)

    def test_hand_miss_with_other_resting_jewels_does_not_end_the_active_grip(self):
        t=self.trigger();t.pickup['ownership_candidates']=[1,2]
        gold=detection((50,20,60,30))
        for ts in (100,100.4,100.8,101.2):
            other=dict(id=2,state='OK',in_hand=False,det_seen=ts,mask=gold.mask,pos=gold.c)
            self.assertIsNone(t._rearm_grip_episode(ts,ts,[gold],False,False,lambda p:False,[other]))
        self.assertIsNotNone(t.pickup)

    def test_observed_hand_exit_can_rearm_an_anonymous_episode(self):
        t=self.trigger();gold=detection((50,20,60,30));event=None
        for ts in (100,100.4,100.9):
            event=t._rearm_grip_episode(ts,ts,[gold],False,False,lambda p:False,observed_hand_exit=True)
        self.assertEqual('WORKING_HAND_OBSERVED_OUTSIDE',event['release']['release_support'])
        self.assertIsNone(event['jewel_id'])
        self.assertFalse(event['release']['identity_verified'])

    def test_gallery_refresh_rejects_position_only_or_conflicting_identity(self):
        for answer in (None,(2,.99),(1,.2)):
            t=self.trigger();t.pickup=None
            gold=detection((50,20,60,30));gold.idres=answer
            tr=dict(id=1,state='OK',in_hand=False,mask=gold.mask,origin=(50,20),pos=gold.c)
            for ts in (100,100.4,100.8,101.2):
                tr['det_seen']=ts
                t._refresh_resting_homes(ts,ts,[tr],[gold],False,False,lambda p:False)
            self.assertNotIn(1,t.homes)

    def test_gallery_refresh_requires_distinct_fresh_stable_observations(self):
        t=self.trigger();t.pickup=None
        gold=detection((50,20,60,30));gold.idres=(1,.9)
        tr=dict(id=1,state='OK',in_hand=False,det_seen=100,mask=gold.mask,origin=(50,20),pos=gold.c)
        for _ in range(10):t._refresh_resting_homes(100,100,[tr],[gold],False,False,lambda p:False)
        self.assertNotIn(1,t.homes)
        for ts in (100.4,100.8,101.):
            tr['det_seen']=ts
            t._refresh_resting_homes(ts,ts,[tr],[gold],False,False,lambda p:False)
        self.assertEqual((50,20,60,30),t.homes[1].box)


if __name__=='__main__':unittest.main()
