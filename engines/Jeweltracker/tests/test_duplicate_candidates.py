"""Recorded J4 regression: applicator grip cannot split the current jewel."""
import copy
import unittest
from unittest.mock import Mock,patch
from test_sop_revision import monitor_case,snap

SETTINGS=dict(points=((.5,.3),(.9,.8)),pinch_px=40,gold_fallback=False)

def cue(jid=None,candidates=(4,),pickup='second',previous='first',event='pickup'):
    return dict(event=event,source='STONE_AREA_PINCH',jewel_id=jid,provisional=jid is None,
        pickup_id=pickup,previous_release=dict(pickup_id=previous),candidate_ids=list(candidates),
        ownership_candidates=list(range(1,8)),timestamp=111.4,confirmed_at=112.)

def select(m,c):
    with patch.object(m,'_box_cue',return_value=c):
        m._select_box_cycle(dict(snap(c['confirmed_at']),box_settings=SETTINGS))

class DuplicateCandidateTests(unittest.TestCase):
    def test_provisional_regrip_requires_the_same_observed_departure_and_release(self):
        for departure, continues in ((100., True), (111., False), (None, False)):
            with self.subTest(departure=departure), monitor_case(require_pickup_ownership=True) as (m, events):
                old = self.active(m, jid=None)
                earlier_mask = {'timestamp': 103.}
                old.update(mask=earlier_mask, baseline_at=104.)
                release = dict(pickup_id='first', activity_id=old['id'], source_timestamp=110.,
                               evidence='VISIBLE_PLACEMENT_AFTER_GRIP_RELEASE', ownership_departures={'4': 100.})
                select(m, dict(event='activity_released', jewel_id=None, confirmed_at=110., release=release))
                m._queue_finalization = Mock()
                select(m, dict(cue(jid=4), previous_release=release, ownership_departures={'4': departure}))
                self.assertEqual(continues, m.active is old)
                self.assertEqual(4, m.active['jewel_id'])
                if continues:
                    self.assertIs(earlier_mask, m.active['mask'])
                    self.assertEqual(104., m.active['baseline_at'])
                    self.assertEqual('second', m.active['current_pickup_id'])
                    self.assertEqual('same_verified_departure', m.active['identity_confirmation']['ownership_reason'])
                    m._queue_finalization.assert_not_called()
                else:
                    self.assertIsNone(m.active['mask'])
                    self.assertIsNone(m.active['baseline_at'])
                    m._queue_finalization.assert_called_once()

    def active(self,m,jid=4,candidates=(4,)):
        original=cue(jid,candidates,pickup='first',previous=None)
        m._new_cycle(jid,snap(100),100,recording_trigger=original)
        return m.active

    def test_actual_j4_applicator_cue_keeps_original_recording_baseline_and_timer(self):
        with monitor_case() as (m,events):
            a=self.active(m);a.update(baseline_at=105.,acid_onset=109.,reaction_end=114.)
            original=copy.deepcopy(a['recording_trigger'])
            with patch.object(m,'_finish') as finish,patch.object(m,'_new_cycle') as start:
                select(m,cue())
                finish.assert_not_called();start.assert_not_called()
            self.assertIs(a,m.active);self.assertEqual(original,a['recording_trigger'])
            self.assertEqual((105.,109.,114.),(a['baseline_at'],a['acid_onset'],a['reaction_end']))
            self.assertEqual('second',m._recording_pickup_id(a))

    def test_confirmed_same_jewel_does_not_reopen_after_reaction_started(self):
        with monitor_case() as (m,events):
            a=self.active(m);a['acid_onset']=109.
            with patch.object(m,'_finish') as finish:
                select(m,cue(jid=4));finish.assert_not_called()
            self.assertIs(a,m.active)

    def test_confirmed_already_recorded_owner_is_rejected_but_hint_is_admitted(self):
        with monitor_case() as (m,events):
            m.captured_ids.update((4,5))
            select(m,cue(jid=4,pickup='confirmed'))
            self.assertIsNone(m.active)
            select(m,cue(candidates=(4,5),pickup='uncertain'))
            self.assertIsNone(m.active['jewel_id'])

    def test_mixed_current_and_recorded_candidates_do_not_split_active_cycle(self):
        with monitor_case() as (m,events):
            a=self.active(m);m.captured_ids.add(5)
            select(m,cue(candidates=(4,5)))
            self.assertIs(a,m.active)

    def test_same_hint_after_observed_return_does_not_merge_new_episode(self):
        with monitor_case() as (m, events):
            old = self.active(m)
            m._queue_finalization = Mock()
            event = cue()
            event['previous_release']['evidence'] = 'ORIGINAL_HOMES_RESTORED_AFTER_GRIP_RELEASE'
            select(m,event)
            self.assertIsNot(old,m.active)
            self.assertIsNone(m.active['jewel_id'])
            self.assertEqual('NEXT_JEWEL_PICKUP',old['close_reason'])

    def test_distinct_anonymous_episode_is_preserved_even_when_gallery_is_complete(self):
        with monitor_case() as (m,events):
            m.jewels={j:dict(id=j) for j in range(1,8)}
            m.captured_ids.update(range(1,8))
            select(m,cue(candidates=()))
            self.assertIsNone(m.active['jewel_id'])

    def test_closed_provisional_candidate_does_not_reserve_jewel_for_later_episodes(self):
        with monitor_case() as (m,events):
            a=self.active(m,jid=None)
            m._queue_finalization=Mock();m._finish(110)
            self.assertNotIn(4,m.captured_ids)
            select(m,cue(pickup='first'))
            self.assertIsNone(m.active)
            self.assertEqual('PICKUP_EPISODE_ALREADY_RECORDED',m.duplicate_pickups[-1]['reason'])
            select(m,cue(jid=4))
            self.assertEqual(4,m.active['jewel_id'])
            self.assertIsNone(a['jewel_id'])

    def test_repeated_provisional_candidate_stays_in_one_unassigned_recording(self):
        with monitor_case() as (m,events):
            a=self.active(m,jid=None);select(m,cue(pickup='first'))
            self.assertIs(a,m.active);self.assertIsNone(a['jewel_id'])

    def test_genuinely_different_candidate_can_start_after_continued_grip_release(self):
        with monitor_case() as (m,events):
            old=self.active(m);select(m,cue())
            m._queue_finalization=Mock()
            select(m,cue(candidates=(7,),pickup='third',previous='second'))
            self.assertIsNot(old,m.active);self.assertIsNone(m.active['jewel_id'])
            self.assertEqual([7],m.active['recording_trigger']['candidate_ids'])
            self.assertEqual(4,old['jewel_id'])

    def test_mixed_candidates_are_not_silently_promoted_to_the_unused_jewel(self):
        with monitor_case() as (m,events):
            m.captured_ids.add(4);select(m,cue(candidates=(4,7)))
            self.assertIsNone(m.active['jewel_id'])
            self.assertEqual([4,7],m.active['recording_trigger']['candidate_ids'])

    def test_full_gallery_is_not_mistaken_for_actual_pickup_candidates(self):
        with monitor_case() as (m,events):
            m.captured_ids.add(4);select(m,cue(candidates=()))
            self.assertIsNotNone(m.active);self.assertIsNone(m.active['jewel_id'])

    def test_recovery_after_reused_hint_confirms_new_episode_only(self):
        with monitor_case() as (m,events):
            a=self.active(m,jid=None)
            m._queue_finalization=Mock()
            select(m,cue())
            newer=m.active
            recovery=cue(jid=4,pickup='second',event='identity_confirmation')
            recovery.update(ownership_reason='unique_home_departure',provisional=False,ownership_at=111.)
            select(m,recovery)
            self.assertIs(newer,m.active)
            self.assertIsNone(a['jewel_id'])
            self.assertEqual(4,newer['jewel_id'])

    def test_expanding_cue_continues_only_with_verified_earlier_departure(self):
        for departure, expected_same in ((110.8, True), (111.7, False)):
            with self.subTest(departure=departure), monitor_case() as (m, events):
                a=self.active(m,jid=None)
                a['recording_trigger'].update(trigger_hands=['Left'], timestamp=110.9)
                m._queue_finalization=Mock()
                new=cue(candidates=(4,5),previous=None)
                new.update(previous_release=None,trigger_hands=['Right'])
                select(m,new)
                self.assertIs(a,m.active)
                confirmation=dict(new,event='identity_confirmation',jewel_id=4,
                                  confirmed_at=112.6,provisional=False,
                                  ownership_reason='unique_home_departure',ownership_at=departure)
                select(m,confirmation)
                self.assertEqual(expected_same,a is m.active)
                self.assertEqual(4,m.active['jewel_id'])
                self.assertEqual('second',m._recording_pickup_id(m.active))
                if expected_same:
                    self.assertEqual('SAME_VERIFIED_DEPARTURE',m.duplicate_pickups[-1]['reason'])
                    m._queue_finalization.assert_not_called()
                else:
                    m._queue_finalization.assert_called_once()

    def test_unresolved_expansion_records_independent_cycle_after_bounded_wait(self):
        with monitor_case() as (m, events):
            a=self.active(m,jid=None)
            a['recording_trigger']['trigger_hands']=['Right']
            m._queue_finalization=Mock()
            new=cue(candidates=(4,5),previous=None)
            new.update(previous_release=None,trigger_hands=['Right'])
            select(m,new)
            self.assertIs(a,m.active)
            with patch.object(m,'_box_cue',return_value=None):
                m._select_box_cycle(dict(snap(114),box_settings=SETTINGS))
            self.assertIsNot(a,m.active)
            self.assertEqual(112,m.active['started'])
            self.assertIsNone(m.active['jewel_id'])

if __name__=='__main__':unittest.main()
