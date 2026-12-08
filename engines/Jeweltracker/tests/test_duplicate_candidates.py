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

    def test_only_already_recorded_candidates_cannot_open_another_cycle(self):
        with monitor_case() as (m,events):
            m.captured_ids.update((4,5))
            for c in (cue(),cue(candidates=(4,5)),cue(jid=4)):
                select(m,c);self.assertIsNone(m.active)

    def test_mixed_current_and_recorded_candidates_do_not_split_active_cycle(self):
        with monitor_case() as (m,events):
            a=self.active(m);m.captured_ids.add(5)
            select(m,cue(candidates=(4,5)))
            self.assertIs(a,m.active)

    def test_no_anonymous_restart_after_all_known_jewels_have_recordings(self):
        with monitor_case() as (m,events):
            m.jewels={j:dict(id=j) for j in range(1,8)}
            m.captured_ids.update(range(1,8))
            select(m,cue(candidates=()))
            self.assertIsNone(m.active)

    def test_closed_provisional_candidate_is_reserved_without_confirming_identity(self):
        with monitor_case() as (m,events):
            a=self.active(m,jid=None)
            m._queue_finalization=Mock();m._finish(110)
            self.assertIn(4,m.recorded_candidate_ids);self.assertNotIn(4,m.captured_ids)
            for c in (cue(),cue(jid=4)):
                select(m,c);self.assertIsNone(m.active)
            self.assertIsNone(a['jewel_id'])

    def test_repeated_provisional_candidate_stays_in_one_unassigned_recording(self):
        with monitor_case() as (m,events):
            a=self.active(m,jid=None);select(m,cue())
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

    def test_recovery_of_continued_episode_confirms_original_cycle_only(self):
        with monitor_case() as (m,events):
            a=self.active(m,jid=None);select(m,cue())
            recovery=cue(jid=4,pickup='second',event='identity_confirmation')
            recovery.update(ownership_reason='unique_home_departure',provisional=False,ownership_at=111.)
            select(m,recovery)
            self.assertIs(a,m.active);self.assertEqual(4,a['jewel_id'])

if __name__=='__main__':unittest.main()
