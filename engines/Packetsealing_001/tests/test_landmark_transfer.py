"""Controlled geometry regressions; no new models or synthetic accuracy claims."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from engines.sealing.landmark_transfer import LandmarkTransfer, JewelSample, grip, HandAssociator
from engines.sealing.strip_verification import PackingFlow, INSIDE
from engines.sealing.evidence import Recorder, image_save


def hand(x, y=180, closed=True, wide=False, handedness='Right'):
    p = np.zeros((21, 2), float)
    p[0], p[5], p[9], p[13], p[17] = (0, 65), (-25, 25), (0, 15), (20, 25), (35, 35)
    p[4] = (-5, 0) if closed else (-50, 0)
    tips = [(5, 0), (10, -10), (22, -5), (35, 0)] if closed else [(-25, -45), (0, -55), (20, -45), (45, -30)]
    for (a, b, c, d), tip in zip(((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)), tips):
        p[d] = tip
        p[b], p[c] = (p[a]+p[d])*.5, p[a]*.25+p[d]*.75
    if wide:
        p[4], p[8], p[6], p[12], p[10] = (-40, 0), (40, 0), (20, 30), (10, -15), (30, 35)
    h = SimpleNamespace(points=p, handedness=handedness)
    p += np.array([x, y])-grip(h)['point']
    return h


def gold(x, y=180, jid=1, width=20):
    mask = np.full((20, width), 255, np.uint8)
    box = (x-width/2, y-10, x+width/2, y+10)
    return SimpleNamespace(c=np.array([x, y], float), box=box, mask=mask,
                           origin=(int(box[0]), int(box[1])), idres=(jid, .99) if jid else None)


def sample(det, jid=1, visible=True, known=True):
    return JewelSample(jid, tuple(det.c), tuple(det.box), det.mask, det.origin, visible, known)


def packet(x=320):
    mask = np.zeros((400, 600), np.uint8)
    mask[70:280, x:x+150] = 255
    return SimpleNamespace(mask=mask, box=(x, 70, x+150, 280))


class LandmarkTransferTests(unittest.TestCase):
    def setUp(self):
        self.engine = LandmarkTransfer()
        self.t = 100.
        self.roi = np.array([[0, 0], [599, 0], [599, 399], [0, 399]], np.float32)
        self.home = gold(60)
        self.bag = packet()

    def step(self, hands=(), detections=(), jewels=None, bag=True, cover=False, dt=.2, recover=None, gold_fresh=True):
        self.t += dt
        frame = np.full((400, 600, 3), 240, np.uint8)
        if cover:
            frame[168:192, 48:72] = 40
        for d in detections:
            x, y = d.origin
            h, w = d.mask.shape
            frame[max(0, y):y+h, max(0, x):x+w] = (0, 180, 220)
        return self.engine.update(self.t, frame, hands,
            [sample(self.home, visible=False)] if jewels is None else jewels,
            detections, self.bag if bag is True else None if bag is False else bag,
            self.roi, recover, gold_observation_valid=gold_fresh)

    def begin(self, jid=1, x=60, known=True, wide=False):
        d = gold(x, jid=jid)
        self.step(detections=[d], jewels=[sample(d, jid, known=known)])
        return self.step([hand(x, wide=wide)], [d], [sample(d, jid, known=known)])

    def pickup(self):
        self.begin()
        for x in (85, 110):
            d = gold(x)
            self.step([hand(x)], [d], [sample(d)])
        self.assertEqual(self.engine.episodes[0].pickup, 'VERIFIED')
        return self.engine.episodes[0]

    def enter(self):
        e = self.pickup()
        for x in (150, 200, 250, 290, 323, 345):
            d = gold(x)
            self.step([hand(x)], [d], [sample(d)])
        self.assertEqual(e.entry, 'BOUNDARY_SUPPORTED')
        return e

    def release(self):
        e = self.enter()
        self.step([hand(350, closed=False)])
        self.step([hand(350, closed=False)])
        self.assertEqual(e.release, 'SUPPORTED')
        return e

    def test_hand_over_covered_jewel_never_confirms_pickup(self):
        self.begin()
        for x in (65, 70, 80, 100, 125):
            self.step([hand(x)], cover=True)
        self.assertNotEqual(self.engine.episodes[0].pickup, 'VERIFIED')
        self.assertIsNone(self.engine.episodes[0].pickup_observed_at)

    def test_grip_on_recently_visible_but_now_covered_jewel_starts_only_provisional_recording(self):
        self.step(detections=[self.home], jewels=[sample(self.home)])
        self.step([hand(60)], jewels=[sample(self.home, visible=False, known=False)], cover=True)
        self.assertEqual(len(self.engine.episodes), 1)
        e = self.engine.episodes[0]
        self.assertEqual(e.pickup, 'PENDING')
        for x in (80, 100, 130):
            self.step([hand(x)], cover=True)
        self.assertNotEqual(e.pickup, 'VERIFIED')
        self.assertEqual(e.pickup_evidence['status'], 'not_observed')

    def test_two_hands_touching_one_jewel_cannot_choose_owner_by_loop_order(self):
        self.step(detections=[self.home], jewels=[sample(self.home)])
        self.step([hand(55), hand(65)], [self.home], [sample(self.home)])
        self.assertTrue(self.engine.episodes)
        self.assertTrue(all(e.identity == 'PENDING' for e in self.engine.episodes))
        self.assertTrue(all(e.pickup != 'VERIFIED' for e in self.engine.episodes))

    def test_passing_hand_with_stationary_gold_has_no_departure(self):
        self.begin()
        for x in (70, 80, 95):
            self.step([hand(x)], [self.home], [sample(self.home)])
        self.step([hand(80, closed=False)], [self.home], [sample(self.home)])
        self.assertEqual(self.engine.episodes[0].pickup, 'CANCELLED')

    def test_failed_gold_pass_is_unknown_not_empty_hand_or_empty_home(self):
        self.begin()
        for x in (90, 120, 150, 180):
            self.step([hand(x)], gold_fresh=False)
        self.assertNotEqual(self.engine.episodes[0].pickup, 'VERIFIED')

    def test_failed_gold_pass_cannot_confirm_empty_hand_withdrawal(self):
        e = self.release()
        for x in (260, 230, 200):
            self.step([hand(x, closed=False)], gold_fresh=False)
        self.assertNotEqual(e.placement, 'INFERRED')

    def test_tiny_partial_gold_masks_cannot_supply_positive_departure(self):
        self.begin()
        for x in (90, 120, 150):
            d = gold(x)
            d.mask[:] = 0
            d.mask[:2, :2] = 255
            self.step([hand(x)], [d], [sample(d)], cover=True)
        self.assertNotEqual(self.engine.episodes[0].pickup, 'VERIFIED')

    def test_positive_grip_departure_and_gold_movement_confirm_pickup_once(self):
        e = self.pickup()
        self.assertLess(e.started_at, e.pickup_observed_at)
        self.assertLess(e.pickup_observed_at, e.pickup_confirmed_at)
        for x in (125, 135, 145):
            d = gold(x)
            self.step([hand(x)], [d], [sample(d)])
        self.assertEqual(len(self.engine.episodes), 1)
        self.assertEqual(e.identity, 'CONFIRMED')

    def test_wide_bangle_grip_uses_curved_fingers_not_pinch_only(self):
        self.assertEqual(grip(hand(60, wide=True))['kind'], 'wide_grip')
        self.begin(wide=True)
        for x in (90, 120):
            d = gold(x)
            self.step([hand(x, wide=True)], [d], [sample(d)])
        self.assertEqual(self.engine.episodes[0].pickup, 'VERIFIED')

    def test_pickup_anywhere_on_testbed(self):
        self.home = gold(100, y=330)
        self.step(detections=[self.home], jewels=[sample(self.home)])
        self.step([hand(100, 330)], [self.home], [sample(self.home)])
        for x in (130, 160):
            d = gold(x, y=330)
            self.step([hand(x, 330)], [d], [sample(d)])
        self.assertEqual(self.engine.episodes[0].pickup, 'VERIFIED')

    def test_packet_supporting_hand_cannot_own_existing_packet_gold(self):
        d = gold(380)
        for _ in range(5):
            self.step([hand(380)], [d], [sample(d)])
        self.assertEqual(self.engine.episodes, [])
        self.assertIn('packet_support', self.engine.roles.values())

    def test_support_hand_and_transfer_hand_have_independent_dynamic_roles(self):
        self.begin()
        for x in (85, 110, 140):
            d = gold(x)
            self.step([hand(400, 100, handedness='Left'), hand(x)], [d], [sample(d)])
        self.assertEqual(self.engine.episodes[0].pickup, 'VERIFIED')
        self.assertIn('jewel_transfer', self.engine.roles.values())
        self.assertIn('packet_support', self.engine.roles.values())

    def test_multiple_jewels_in_one_grip_stay_identity_pending(self):
        a, b = gold(55), gold(70, jid=2)
        self.step(detections=[a, b], jewels=[sample(a), sample(b, 2)])
        self.step([hand(62)], [a, b], [sample(a), sample(b, 2)])
        e = self.engine.episodes[0]
        self.assertEqual(e.candidate_ids, [1, 2])
        self.assertIsNone(e.jewel_id)
        self.assertEqual(e.pickup, 'PENDING')

    def test_identity_recovers_from_two_current_gallery_matches(self):
        self.begin(known=False)
        recover = Mock(return_value=1)
        for x in (85, 110):
            d = gold(x, jid=None)
            self.step([hand(x)], [d], [sample(d, known=False)], recover=recover)
        e = self.engine.episodes[0]
        self.assertEqual(e.jewel_id, 1)
        self.assertEqual(e.identity, 'CONFIRMED')
        self.assertEqual(e.pickup, 'VERIFIED')
        self.assertEqual(recover.call_count, 2)

    def test_brief_occlusion_pauses_without_switching_owner(self):
        e = self.pickup()
        owner = e.hand_id
        self.step()
        d = gold(135)
        self.step([hand(135)], [d], [sample(d)])
        self.assertEqual(e.hand_id, owner)
        self.assertFalse(e.continuity_broken)
        self.assertNotEqual(e.placement, 'INFERRED')

    def test_long_occlusion_cannot_reconstruct_entry_or_release(self):
        e = self.enter()
        self.step(dt=1.5)
        for _ in range(4):
            self.step([hand(350, closed=False)])
        self.assertTrue(e.continuity_broken)
        self.assertNotEqual(e.placement, 'INFERRED')

    def test_empty_hand_packet_entry_has_no_trip(self):
        for x in (240, 290, 330, 350):
            self.step([hand(x)])
        self.assertEqual(self.engine.episodes, [])

    def test_entry_release_withdrawal_are_independent_and_inferred(self):
        e = self.enter()
        self.assertEqual(e.pickup, 'VERIFIED')
        self.assertEqual(e.interaction, 'OBSERVED')
        self.assertEqual(e.release, 'PENDING')
        self.assertEqual(e.placement, 'PENDING')
        self.step([hand(350, closed=False)])
        self.step([hand(350, closed=False)])
        self.assertEqual(e.release, 'SUPPORTED')
        self.assertEqual(e.placement, 'PENDING')
        for x in (260, 230):
            self.step([hand(x, closed=False)])
        self.assertEqual(e.placement, 'INFERRED')
        self.assertFalse(e.packet_mouth_verified)

    def test_packet_moving_away_from_open_stationary_hand_is_not_withdrawal(self):
        e = self.release()
        h = hand(350, closed=False)
        for x in (370, 400, 420, 430):
            self.step([h], bag=packet(x))
        self.assertNotEqual(e.placement, 'INFERRED')

    def test_blind_gap_before_entry_cannot_reconstruct_boundary_crossing(self):
        e = self.pickup()
        self.step(dt=.9)
        for x in (335, 345, 355):
            d = gold(x)
            self.step([hand(x)], [d], [sample(d)])
        self.assertNotEqual(e.entry, 'BOUNDARY_SUPPORTED')

    def test_simultaneous_different_jewels_keep_separate_hand_owners(self):
        other = gold(200, y=330, jid=2)
        self.step(detections=[self.home, other], jewels=[sample(self.home), sample(other, 2)])
        self.step([hand(60), hand(200, 330)], [self.home, other], [sample(self.home), sample(other, 2)])
        for x1, x2 in ((90, 230), (120, 260)):
            a, b = gold(x1), gold(x2, y=330, jid=2)
            self.step([hand(x1), hand(x2, 330)], [a, b], [sample(a), sample(b, 2)])
        confirmed = [e for e in self.engine.episodes if e.pickup == 'VERIFIED']
        self.assertEqual({e.jewel_id for e in confirmed}, {1, 2})
        self.assertEqual(len({e.hand_id for e in confirmed}), 2)

    def test_withdrawing_gold_makes_placement_irreversibly_unverified(self):
        e = self.release()
        d = gold(280)
        self.step([hand(280, closed=False)], [d], [sample(d)])
        for x in (240, 200, 160):
            self.step([hand(x, closed=False)])
        self.assertEqual(e.placement, 'UNVERIFIED')
        self.assertTrue(e.detached)

    def test_release_on_bed_then_empty_hand_entry_never_verifies_insertion(self):
        e = self.pickup()
        for _ in range(2):
            self.step([hand(130, closed=False)])
        self.assertEqual(e.release, 'OUTSIDE_PACKET')
        for x in (200, 280, 330, 350):
            d = gold(350)
            self.step([hand(x, closed=False)], [d], [sample(d)])
        self.assertEqual(e.placement, 'UNVERIFIED')
        self.assertIsNone(e.entry_at)

    def test_moving_packet_over_stationary_hand_is_not_entry(self):
        e = self.pickup()
        d = gold(110)
        for x in (280, 220, 160, 100, 90):
            self.step([hand(110)], [d], [sample(d)], bag=packet(x))
        self.assertEqual(e.entry, 'PENDING')
        self.assertNotEqual(e.placement, 'INFERRED')

    def test_next_jewel_rearms_before_previous_placement_verifies(self):
        first = self.pickup()
        d2 = gold(160, jid=2)
        self.step([hand(160)], [d2], [sample(self.home, visible=False), sample(d2, 2)])
        self.assertEqual(len(self.engine.episodes), 2)
        self.assertTrue(first.detached)
        self.assertEqual(first.placement, 'UNVERIFIED')
        for x in (185, 210):
            d2 = gold(x, jid=2)
            self.step([hand(x)], [d2], [sample(d2, 2)])
        self.assertEqual(self.engine.episodes[1].pickup, 'VERIFIED')
        self.assertEqual(self.engine.episodes[1].jewel_id, 2)

    def test_crossed_or_merged_hands_do_not_inherit_transfer_ownership(self):
        matcher = HandAssociator()
        first = matcher.update([hand(100), hand(250)], 100.)
        self.assertEqual(len(first), 2)
        crossed = matcher.update([hand(170), hand(180)], 100.2)
        self.assertTrue(any(h['ambiguous'] for h in crossed.values()))

    def test_purity_style_mode_does_not_claim_enhanced_insertion(self):
        self.engine = LandmarkTransfer('Purity-style Trigger')
        e = self.release()
        for x in (290, 260):
            self.step([hand(x, closed=False)])
        self.assertNotEqual(e.placement, 'INFERRED')
        self.assertEqual(e.pickup, 'VERIFIED')

    def test_compare_mode_does_not_mutate_current_flow(self):
        self.engine = LandmarkTransfer('Compare Only')
        self.pickup()
        flow = PackingFlow([1])
        before = (flow.jewels[1].status, flow.jewels[1].started, flow.active_jewel_id, flow.sealed)
        self.engine.apply(flow)
        self.assertEqual(before, (flow.jewels[1].status, flow.jewels[1].started, flow.active_jewel_id, flow.sealed))

    def test_repeated_timestamp_cannot_add_movement_or_confirmation(self):
        self.begin()
        e = self.engine.episodes[0]
        self.engine.update(self.t, np.zeros((400, 600, 3), np.uint8), [hand(120)], [], [gold(120)])
        self.assertEqual(e.movement_hits, 0)
        self.assertEqual(e.pickup, 'PENDING')

    def test_pre_roll_recovers_observed_departure_not_interaction_frame(self):
        e = self.pickup()
        earlier = e.pickup_observed_at
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            recorder = Recorder(work, recover_frames=True)
            recorder.enabled.set()
            recorder.offer(np.full((100, 100, 3), 70, np.uint8), earlier)
            recorder.offer(np.full((100, 100, 3), 220, np.uint8), earlier+.2)
            recorder.close()
            self.engine.recover_pickup_frames(recorder, work, image_save)
            self.assertEqual(e.pickup_evidence['status'], 'observed')
            self.assertEqual(e.pickup_evidence['timestamp'], earlier)
            image = cv2.imread(str(work/e.pickup_evidence['frame']))
            self.assertAlmostEqual(float(image.mean()), 70., delta=2.)
            self.assertLess(e.pickup_evidence['timestamp'], e.pickup_confirmed_at)

    def test_missing_pickup_onset_never_substitutes_later_contact(self):
        e = self.pickup()
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Mock()
            recorder.frame_at.return_value = None
            self.engine.recover_pickup_frames(recorder, Path(tmp), image_save)
            self.assertEqual(e.pickup_evidence['status'], 'not_observed')
            self.assertEqual(list(Path(tmp).glob('*pickup*')), [])

    def test_contact_frame_cannot_be_recovered_as_pickup_evidence(self):
        e = self.enter()
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Mock()
            recorder.frame_at.return_value = (e.interaction_at, np.zeros((100, 100, 3), np.uint8))
            self.engine.recover_pickup_frames(recorder, Path(tmp), image_save)
            self.assertEqual(e.pickup_evidence['status'], 'not_observed')
            self.assertEqual(list(Path(tmp).glob('*pickup*')), [])


if __name__ == '__main__':
    unittest.main()
