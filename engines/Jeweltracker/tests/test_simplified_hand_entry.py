import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from engines.purity.hand_entry import MASK_PREVIEW_SECONDS, HandEntries, LiveJewelEvidence, RegisteredHome, fresh_track, sample_hands
from engines.purity.stone_geometry import rectangle
from engines.purity.tracking_optimization import ExperimentalConfiguration
from engines.purity.tracker import Det, Worker
from engines.purity.workflow import recording_assignment, set_record_review_status
from shared.inference.scheduler import LatestPreview
from test_sop_revision import contact, monitor_case, snap


STONE = (100, 100, 200, 200)
HOME = (40, 135, 60, 155)
MOVED = (72, 135, 92, 155)
ON_STONE = (140, 135, 160, 155)


def hand(side, inside=True):
    return dict(handedness=side, in_area=inside)


def hand_at(side, box):
    return dict(handedness=side, points=rectangle(box))


def gold(timestamp, *items):
    frame = np.full((260, 300, 3), 235, np.uint8)
    visible, detections = set(), []
    for jid, box, appearance in items:
        x1, y1, x2, y2 = box
        mask = np.ones((y2-y1, x2-x1), np.uint8)
        frame[y1:y2, x1:x2] = (10, 160, 230)
        visible.add(jid)
        detections.append(SimpleNamespace(box=box, mask=mask, origin=(x1, y1), idres=appearance))
    appearances = tuple((box, match) for _, box, match in items if match is not None)
    return frame, timestamp, visible, detections, appearances


def entry(timestamp, side, frame):
    return dict(timestamp=timestamp, confirmed_at=timestamp, pickup_id=str(timestamp),
                trigger_hands=[side], source='HAND_ENTRY', provisional=True), frame


def transfer_sample(timestamp, *items):
    sample = gold(timestamp, *items)
    return (*sample, (sample[3], tuple((id(det.mask), item[0])
                                     for det, item in zip(sample[3], items))))


def pickup_sample(timestamp, homes, *items):
    sample = transfer_sample(timestamp, *items)
    observed = {item[0]: det for item, det in zip(items, sample[3])}
    tracks = []
    for jid, home in homes:
        det = observed.get(jid)
        box = home if det is None else det.box
        x1, y1, x2, y2 = box
        tracks.append(dict(id=jid, state='MISSING' if det is None else 'OK',
                           in_hand=det is None, det_seen=timestamp if det is not None else timestamp-1,
                           pos=np.array([(x1+x2)/2, (y1+y2)/2]),
                           mask=det.mask if det is not None else None, origin=(x1, y1)))
    return (*sample, tuple(tracks))


def moved_gold(timestamp, jid=1, box=MOVED, *other):
    sample = transfer_sample(timestamp, (jid, box, (jid, .95)), *other)
    sample[0][135:155, 40:60] = (50, 90, 100)
    return sample


class HandEntryTests(unittest.TestCase):
    def test_preview_hold_does_not_extend_verification_freshness(self):
        frame = np.zeros((2, 2, 3), np.uint8)
        overlay = np.full_like(frame, 255)
        old = LatestPreview(max_age=.25)
        current = LatestPreview(max_age=MASK_PREVIEW_SECONDS)
        old.publish(overlay, 1.)
        current.publish(overlay, 1.)
        self.assertFalse(old.render(frame.copy(), 1.55).any())
        self.assertTrue(current.render(frame.copy(), 1.55).any())
        self.assertFalse(current.render(frame.copy(), 1.61).any())
        self.assertFalse(fresh_track(dict(fresh_gold=True, det_seen=1.), 1.55))

    def test_independent_edges_with_brief_dropout(self):
        tracker = HandEntries()
        self.assertEqual(('Left',), tracker.observe(1., [hand('Left')]))
        self.assertEqual((), tracker.observe(1.2, []))
        self.assertEqual((), tracker.observe(1.4, [hand('Left')]))
        self.assertEqual(('Right',), tracker.observe(1.6, [hand('Left'), hand('Right')]))
        self.assertEqual((), tracker.observe(2., [hand('Left'), hand('Right', False)]))
        self.assertEqual((), tracker.observe(2.4, [hand('Left'), hand('Right', False)]))
        self.assertEqual((), tracker.observe(2.8, [hand('Left'), hand('Right', False)]))
        self.assertEqual(('Right',), tracker.observe(3., [hand('Left'), hand('Right')]))
        self.assertEqual((), tracker.observe(3., [hand('Left'), hand('Right')]))

    def test_outage_cannot_rearm_a_continuously_present_hand(self):
        tracker = HandEntries()
        tracker.observe(1., [hand('Right')])
        tracker.observe(1.2, [])
        tracker.observe(2.5, None)
        tracker.observe(3., [])
        self.assertEqual((), tracker.observe(3.1, [hand('Unknown')]))
        self.assertEqual((), tracker.observe(3.2, [hand('Right')]))

    def test_an_open_hand_crossing_roi_is_sufficient(self):
        region = rectangle(STONE)
        frame = np.zeros((260, 300, 3), np.uint8)
        points = np.float32([(85, 90), (205, 90), (205, 110), (85, 110)] * 5 + [(85, 105)])
        runtime = SimpleNamespace(hands=Mock())
        runtime.hands.detect.return_value = [SimpleNamespace(points=points, handedness='Right')]
        self.assertTrue(sample_hands(runtime, frame, 1.25, region)[0]['in_area'])
        self.assertEqual(1250, runtime.hands.detect.call_args.kwargs['timestamp_ms'])

    def test_return_refresh_scores_current_pixels_twice_without_reusing_tracking_answer(self):
        returned = (220, 50, 240, 70)
        match = Mock(return_value=(1, .9))
        worker = SimpleNamespace(continuous_cycle_id='a', continuous_tokens={'a': (None, 1)},
                                 continuous_mask={'return_mark_at': 1.8}, flow_revision=1,
                                 continuous_contact_since=1., id_model=SimpleNamespace(ready=True, predict=match),
                                 stone_box=lambda: STONE, is_stable=Worker.is_stable,
                                 resources=SimpleNamespace(slot=lambda _: nullcontext()))
        det = Det(returned, np.array([230, 60]), 400, .9)
        det.stable_since, det.idres = 1.1, (2, .9)
        for at in (2., 2.2, 2.45):
            frame = np.full((260, 300, 3), round(at*10), np.uint8)
            Worker._sample_return_appearance(worker, frame, at, [det], 1.)
        self.assertEqual([20, 24], [int(call.args[0][0, 0, 0]) for call in match.call_args_list])
        self.assertEqual((2, .9), det.idres)

    def test_transfer_refresh_checks_multiple_candidates_at_a_bounded_rate(self):
        other_box = (166, 135, 186, 155)
        first = Det(ON_STONE, np.array([150, 145]), 400, .9)
        second = Det(other_box, np.array([176, 145]), 400, .9)
        match = Mock(return_value=(1, .9))
        worker = SimpleNamespace(continuous_cycle_id='a', continuous_tokens={'a': (None, 1)},
                                 flow_revision=1, stone_box=lambda: STONE,
                                 id_model=SimpleNamespace(ready=True, predict=match),
                                 resources=SimpleNamespace(slot=lambda _: nullcontext()))
        frame = gold(1.)[0]
        self.assertEqual((ON_STONE, (1, .9)), Worker._sample_transfer_appearance(
            worker, frame, 1., [first, second], ()))
        self.assertIsNone(Worker._sample_transfer_appearance(worker, frame, 1.1, [first, second], ()))
        self.assertEqual((other_box, (1, .9)), Worker._sample_transfer_appearance(
            worker, frame, 1.5, [first, second], ()))
        self.assertEqual(2, match.call_count)


def follow(sample, evidence):
    evidence.observe(sample, sample[1], STONE)


def register(evidence, timestamp, *homes):
    evidence.register((jid, RegisteredHome(box, np.ones((box[3]-box[1], box[2]-box[0]), bool)))
                      for jid, box in homes)
    follow(transfer_sample(timestamp, *((jid, box, None) for jid, box in homes)), evidence)


class LiveEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.evidence = LiveJewelEvidence()
        register(self.evidence, 1., (1, HOME))

    def depart(self):
        follow(moved_gold(1.2), self.evidence)
        follow(moved_gold(1.4), self.evidence)

    def test_return_waits_when_multiple_jewels_were_missing_during_rub(self):
        other = (64, 135, 84, 155)
        register(self.evidence, 1.05, (1, HOME), (2, other))
        episode = self.evidence.entry_episode(1.2, ['Left'])
        for timestamp in (1.2, 1.4, 1.6):
            frame = gold(timestamp)[0]
            frame[135:155, 40:84] = (50, 90, 170)
            follow((frame, timestamp, set(), [], ()), self.evidence)
        for timestamp in (1.8, 2.):
            follow(gold(timestamp, (1, (212, 50, 232, 70), (1, .9))), self.evidence)
        self.assertIsNone(self.evidence.resolve_return(episode, 1.6, 1.7))

    def test_continuously_visible_jewel_cannot_use_return_fallback(self):
        episode = self.evidence.entry_episode(1.2, ['Left'])
        for timestamp in (1.2, 1.4, 1.6, 1.8, 2.):
            follow(gold(timestamp, (1, HOME, (1, .9))), self.evidence)
        self.assertIsNone(self.evidence.resolve_return(episode, 1.6, 1.7))

    def test_same_spot_reappearance_after_occlusion_does_not_claim_rub(self):
        episode = self.evidence.entry_episode(1.2, ['Left'])
        for timestamp in (1.2, 1.4, 1.6):
            frame = gold(timestamp)[0]
            frame[135:155, 40:60] = (50, 90, 170)
            follow((frame, timestamp, set(), [], ()), self.evidence)
        for timestamp in (1.8, 2.):
            follow(gold(timestamp, (1, HOME, (1, .9))), self.evidence)
        self.assertIsNone(self.evidence.resolve_return(episode, 1.6, 1.7))

    def test_bridge_confirms_partial_transfer_with_the_home_occupied(self):
        follow(transfer_sample(1.1, (1, HOME, None)), self.evidence)
        for timestamp, tip in ((1.3, 124), (1.45, 130)):
            follow(transfer_sample(timestamp, (1, (40, 135, tip, 155), None)), self.evidence)
        self.assertEqual({}, self.evidence.departures_at(1.2))
        proof = self.evidence.transfers.resolve(1.2, ())
        self.assertEqual((1, 'PARTIAL_TRANSFER'), (proof['jewel_id'], proof['transfer_kind']))

    def test_verified_mark_links_one_of_two_continuous_contacts(self):
        follow(transfer_sample(1.1, (1, HOME, None)), self.evidence)
        for timestamp, tip in ((1.3, 124), (1.45, 145)):
            follow(transfer_sample(timestamp, (1, (40, 135, tip, 155), None)), self.evidence)
        mask = np.zeros((260, 300), np.uint8)
        mask[136:154, 135:143] = 255
        mark = dict(roi_mask=mask, photo_timestamp=1.6, return_contact_at=1.45)
        proof = self.evidence.transfers.resolve(1.35, (), mark=mark)
        self.assertEqual((1, 'PARTIAL_TRANSFER'), (proof['jewel_id'], proof['transfer_kind']))
        self.assertEqual(1.6, proof['transfer_evidence']['mark_verified_at'])
        mask[:, :] = 0
        mask[136:154, 170:183] = 255
        self.assertIsNone(self.evidence.transfers.resolve(1.35, (), mark=mark))

    def test_full_transfer_uses_fresh_appearance_after_covered_pickup(self):
        follow(transfer_sample(1.1, (1, HOME, None)), self.evidence)
        for timestamp, left in ((1.3, 135), (1.45, 143)):
            frame, source, visible, detections, matches, masks = transfer_sample(
                timestamp, (1, (left, 135, left+20, 155), (1, .95)))
            frame[135:155, 40:60] = (50, 90, 170)
            follow((frame, source, visible, detections, matches, masks), self.evidence)
        self.assertIn(1, self.evidence.departures_at(1.2))
        proof = self.evidence.transfers.resolve(1.2, ())
        self.assertEqual((1, 'FULL_TRANSFER'), (proof['jewel_id'], proof['transfer_kind']))

    def test_fresh_gallery_recovers_identity_despite_a_swapped_position_track(self):
        other_home = (216, 65, 236, 85)
        register(self.evidence, 1.1, (1, HOME), (2, other_home))
        for timestamp, left in ((1.3, 135), (1.45, 143)):
            follow(transfer_sample(timestamp, (2, (left, 135, left+20, 155), (1, .95)),
                                   (2, other_home, None)), self.evidence)
        proof = self.evidence.transfers.resolve(1.2, ())
        self.assertEqual((1, 'FULL_TRANSFER'), (proof['jewel_id'], proof['transfer_kind']))

    def test_separate_contact_cannot_take_a_stationary_jewels_id(self):
        follow(transfer_sample(1.1, (1, HOME, None)), self.evidence)
        for timestamp, left in ((1.3, 135), (1.45, 143)):
            follow(transfer_sample(timestamp, (1, HOME, None),
                                   (1, (left, 135, left+20, 155), (1, .95))), self.evidence)
        self.assertIsNone(self.evidence.transfers.resolve(1.2, ()))

    def test_moved_permanent_track_needs_appearance_after_a_covered_pickup(self):
        follow(transfer_sample(1.1, (1, HOME, None)), self.evidence)
        follow(transfer_sample(1.3), self.evidence)
        follow(transfer_sample(1.75, (1, ON_STONE, None)), self.evidence)
        self.assertIsNone(self.evidence.transfers.resolve(1.2, ()))
        follow(transfer_sample(1.9, (1, (148, 135, 168, 155), None)), self.evidence)
        contact = dict(timestamp=1.9, box=(146, 136, 160, 150))
        self.assertIsNone(self.evidence.transfers.resolve(1.2, (), contact=contact))
        for timestamp, left in ((2., 137), (2.15, 148)):
            follow(transfer_sample(timestamp, (1, (left, 135, left+20, 155), (1, .95))), self.evidence)
        contact['timestamp'] = 2.15
        self.assertEqual(1, self.evidence.transfers.resolve(1.2, (), contact=contact)['jewel_id'])
        contact['box'] = (105, 170, 130, 190)
        self.assertIsNone(self.evidence.transfers.resolve(1.2, (), contact=contact))

    def test_stationary_coin_cannot_lend_its_track_id_to_a_necklace(self):
        coin = (210, 138, 225, 153)
        evidence = LiveJewelEvidence()
        register(evidence, 1., (4, coin))
        follow(transfer_sample(1.2), evidence)
        follow(transfer_sample(1.4, (4, (145, 125, 190, 170), None)), evidence)
        follow(transfer_sample(1.55, (4, (137, 125, 182, 170), None)), evidence)
        self.assertIsNone(evidence.transfers.resolve(1.1, (), contact=dict(
            timestamp=1.55, box=(140, 130, 177, 166))))
        self.assertEqual({}, evidence.departures_at(1.2))

    def test_same_hand_keeps_candidate_through_missing_gold_without_confirming_it(self):
        self.evidence.observe_hands(1.1, [hand_at('Left', HOME)])
        self.evidence.observe_hands(1.2, [])
        self.evidence.observe_hands(1.3, [hand_at('Left', ON_STONE)])
        other = self.evidence.entry_episode(1.3, ['Right'])
        self.assertEqual(set(), self.evidence.candidates(other))
        episode = self.evidence.entry_episode(1.3, ['Left'])
        self.assertEqual({1}, self.evidence.candidates(episode))
        self.assertIsNone(self.evidence.resolve(episode, dict(timestamp=1.4), activity_confirmed=True))
        self.assertEqual('WAITING_FOR_VERIFIED_HOME_DEPARTURE', episode['rejection']['reason'])
        follow(gold(1.4), self.evidence)
        follow(gold(1.6), self.evidence)
        self.assertIsNone(self.evidence.resolve(episode, dict(timestamp=1.7), activity_confirmed=True))

    def test_occupied_home_after_hand_leaves_cancels_candidate(self):
        for gold_first in (False, True):
            with self.subTest(gold_first=gold_first):
                evidence = LiveJewelEvidence()
                register(evidence, 1., (1, HOME))
                evidence.observe_hands(1.1, [hand_at('Left', HOME)])
                pending = evidence.entry_episode(1.15, ['Left'])
                occupied = gold(1.3, (1, HOME, None))
                if gold_first:
                    follow(occupied, evidence)
                evidence.observe_hands(1.2, [hand_at('Left', ON_STONE)])
                if not gold_first:
                    follow(occupied, evidence)
                self.assertEqual(set(), evidence.candidates(pending))
                self.assertEqual(set(), evidence.candidates(evidence.entry_episode(1.4, ['Left'])))

    def test_multiple_home_candidates_wait_even_with_one_verified_departure(self):
        other = (64, 135, 84, 155)
        register(self.evidence, 1.05, (1, HOME), (2, other))
        self.evidence.observe_hands(1.1, [hand_at('Left', (40, 135, 84, 155))])
        self.evidence.observe_hands(1.2, [hand_at('Left', ON_STONE)])
        for timestamp in (1.3, 1.5):
            follow(moved_gold(timestamp, 1, (76, 110, 96, 130)), self.evidence)
        episode = self.evidence.entry_episode(1.3, ['Left'])
        self.assertIsNone(self.evidence.resolve(episode, dict(timestamp=1.6), activity_confirmed=True))
        self.assertEqual([1, 2], episode['rejection']['candidate_ids'])
        self.assertEqual('AMBIGUOUS_HOME_CANDIDATES', episode['rejection']['reason'])
        follow(gold(1.7, (2, other, None)), self.evidence)
        self.assertEqual(1, self.evidence.resolve(episode, dict(timestamp=1.6), activity_confirmed=True)['jewel_id'])

    def test_missing_segmentation_keeps_occupied_home(self):
        frame = gold(1., (1, HOME, None))[0]
        for timestamp in (1.2, 1.4, 1.6):
            follow((frame, timestamp, [], [], ()), self.evidence)
        self.assertEqual({}, self.evidence.departures_at(1.6))

    def test_two_fresh_moved_views_prove_departure_even_on_dark_home(self):
        follow(moved_gold(1.2), self.evidence)
        self.evidence.observe(moved_gold(1.2), 1.4, STONE)
        self.evidence.observe(moved_gold(1.4), 2., STONE)
        self.assertEqual({}, self.evidence.departures_at(1.4))
        follow(moved_gold(1.4), self.evidence)
        self.assertEqual({1}, set(self.evidence.departures_at(1.4)))
        self.assertFalse(fresh_track(dict(fresh_gold=True, det_seen=1.3), 2.))

    def test_empty_spot_requires_recent_occupancy(self):
        other = (220, 130, 250, 160)
        self.evidence.register([(2, RegisteredHome(other, np.ones((30, 30), bool)))])
        follow(gold(5.), self.evidence)
        follow(gold(5.2), self.evidence)
        self.assertEqual({}, self.evidence.departures_at(5.2))

    def test_pending_departure_survives_occlusion_without_stone_gold(self):
        self.depart()
        episode = dict(timestamp=1.5, trigger_hands=['Left'])
        self.assertIsNone(self.evidence.resolve(episode, None))
        self.assertEqual({1}, set(episode['departures']))
        self.assertIsNone(self.evidence.resolve(episode, dict(timestamp=8.5), activity_confirmed=True))
        self.assertEqual(1, self.evidence.resolve(episode, dict(timestamp=2.5), activity_confirmed=True)['jewel_id'])

    def test_two_eligible_departures_remain_unassigned(self):
        other = (220, 130, 250, 160)
        register(self.evidence, 1.1, (2, other))
        for timestamp in (1.2, 1.4):
            follow(moved_gold(timestamp, 1, MOVED, (2, (190, 130, 219, 160), (2, .95))), self.evidence)
        episode = dict(timestamp=1.5, trigger_hands=['Left'])
        self.assertIsNone(self.evidence.resolve(episode, dict(timestamp=2.), activity_confirmed=True))
        self.assertEqual('AMBIGUOUS_DEPARTURE', episode['rejection']['reason'])

    def test_delayed_verification_uses_rubbing_source_time_before_return(self):
        self.depart()
        episode = dict(timestamp=1.5, trigger_hands=['Left'])
        self.assertIsNone(self.evidence.resolve(episode, None))
        follow(gold(2.4, (1, HOME, None)), self.evidence)
        self.assertIsNone(self.evidence.resolve(episode, dict(timestamp=2.5), activity_confirmed=True))
        proof = self.evidence.resolve(episode, dict(timestamp=2.), activity_confirmed=True)
        self.assertEqual(1, proof['jewel_id'])
        self.assertEqual(2.4, proof['home_departure']['returned_at'])

    def test_a_later_chain_departure_and_return_cannot_claim_coin_recording(self):
        chain = (220, 135, 250, 155)
        register(self.evidence, 1.1, (1, HOME), (2, chain))
        episode = dict(timestamp=1.5, trigger_hands=['Left'])
        follow(transfer_sample(9.0, (2, chain, None)), self.evidence)
        for timestamp in (9.2, 9.4):
            follow(moved_gold(timestamp, 2, (190, 135, 219, 155)), self.evidence)
        self.assertEqual({2}, set(self.evidence.departures_at(9.5)))
        follow(gold(9.6, (2, chain, None)), self.evidence)
        self.assertIsNone(self.evidence.resolve(episode, dict(timestamp=9.7), activity_confirmed=True))
        self.assertEqual('NO_VERIFIED_HOME_DEPARTURE', episode['rejection']['reason'])

    def test_tracker_swap_and_bbox_change_cannot_replace_reference_or_assign_owner(self):
        moved = (54, 133, 72, 157)
        frame = gold(1.2, (1, HOME, None))[0]
        track_only = gold(1.2, (1, moved, None))[2]
        for timestamp in (1.2, 1.4):
            follow((frame, timestamp, track_only, [], ()), self.evidence)
        self.assertEqual(HOME, self.evidence.homes[1].box)
        self.assertEqual({}, self.evidence.departures_at(1.5))

    def test_stone_appearance_without_departure_cannot_assign(self):
        episode = dict(timestamp=1.1, trigger_hands=['Left'])
        for timestamp in (1.2, 1.4):
            follow(gold(timestamp, (1, HOME, None), (1, ON_STONE, (1, .9))), self.evidence)
        self.assertIsNone(self.evidence.resolve(episode, None))

    def test_stone_appearance_must_corroborate_the_departed_id(self):
        other = (220, 130, 250, 160)
        register(self.evidence, 1.1, (2, other))
        follow(moved_gold(1.2, 1, MOVED, (2, other, None)), self.evidence)
        follow(moved_gold(1.4, 1, MOVED, (2, other, None)), self.evidence)
        episode = dict(timestamp=1.5, trigger_hands=['Left'])
        follow(gold(1.6, (2, ON_STONE, (2, .9))), self.evidence)
        self.assertIsNone(self.evidence.resolve(episode, dict(timestamp=1.7), activity_confirmed=True))
        self.assertEqual('DEPARTURE_CONFLICTS_WITH_STONE_ID', episode['rejection']['reason'])

    def test_stone_appearance_and_verified_departure_confirm_same_id(self):
        self.depart()
        episode = dict(timestamp=1.5, trigger_hands=['Left'])
        follow(gold(1.6, (1, ON_STONE, (1, .9))), self.evidence)
        self.assertIsNone(self.evidence.resolve(episode, None))
        follow(gold(1.8, (1, ON_STONE, (1, .9))), self.evidence)
        self.assertEqual(1, self.evidence.resolve(episode, None)['jewel_id'])


class HandEntryWorkflowTests(unittest.TestCase):
    def test_registration_rejects_a_transient_small_detection(self):
        main = SimpleNamespace(c=np.array([100, 100]), box=(90, 90, 110, 110), conf=.9)
        small = SimpleNamespace(c=np.array([200, 100]), box=(195, 95, 205, 105), conf=.8)
        frames = [(index/10, [main, small] if index in (0, 2) else [main]) for index in range(12)]
        worker = SimpleNamespace(arm_frames=frames, simplified_trigger=False)
        self.assertEqual([main], Worker.persistent_jewels(worker)[0])
        worker.simplified_trigger = True
        self.assertEqual([main], Worker.persistent_jewels(worker)[0])

    def test_registration_does_not_add_an_id_for_an_occluded_fragment(self):
        whole = SimpleNamespace(c=np.array([460, 565]), box=(420, 526, 500, 604), conf=.9)
        fragment = SimpleNamespace(c=np.array([490, 575]), box=(486, 542, 505, 586), conf=.8)
        worker = SimpleNamespace(simplified_trigger=True, camera_scale=.5,
                                 arm_frames=[(index/10, [whole] if index < 7 else [fragment])
                                             for index in range(9)])
        self.assertEqual([whole], Worker.persistent_jewels(worker)[0])

    def prepare(self, monitor):
        monitor.simplified_trigger = True
        monitor.hand_entries = HandEntries()
        monitor.live_jewel_evidence = LiveJewelEvidence()
        monitor._hand_entry_cue = Mock(return_value=None)
        monitor._queue_finalization = Mock()
        monitor._picture = Mock(return_value=None)

    def test_gallery_uses_latest_verified_contact_without_replacing_contact_photo(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            evidence = monitor.live_jewel_evidence
            register(evidence, 99.8, (1, HOME))
            monitor._begin_hand_entry(*entry(100., 'Left', snap(100.)['frame']), snap(100.))
            activity = monitor.active
            first = dict(contact(100.1, confirmed=True), box=ON_STONE, area=400)
            monitor._contact(activity, first)
            moved = (167, 135, 187, 155)
            for at in (101.4, 101.6, 101.8):
                follow(gold(at, (1, moved, (1, .9))), evidence)
            latest = dict(contact(101.8, confirmed=True), box=moved, area=400)
            monitor._contact(activity, latest)
            monitor._select_hand_entry_cycle(snap(101.9), STONE)
            self.assertEqual(100.1, activity['contact']['timestamp'])
            self.assertEqual(1, activity['jewel_id'])
            self.assertEqual('RECOGNIZED_GOLD_ARRIVAL_AND_RUB_CONTACT',
                             activity['identity_confirmation']['source'])

    def test_first_stone_appearance_assigns_candidate_second_confirms_without_rubbing(self):
        with monitor_case() as (monitor, events):
            self.prepare(monitor)
            register(monitor.live_jewel_evidence, 99.8, (1, HOME))
            monitor._begin_hand_entry(*entry(100., 'Left', snap(100.)['frame']), snap(100.))
            activity = monitor.active
            # The old home stays occupied. Admission is based on the fresh,
            # independently scored segmentation on the stone.
            sample = gold(100.2, (1, HOME, None), (1, ON_STONE, (1, .9)))
            monitor._select_hand_entry_cycle(dict(snap(100.2), gold_sample=sample), STONE)
            self.assertIsNone(activity['jewel_id'])
            self.assertEqual(1, recording_assignment(activity)['recording_candidate_id'])
            self.assertEqual('PROVISIONAL', monitor._record(activity)['recording_assignment'])
            monitor._select_hand_entry_cycle(dict(snap(100.3), gold_sample=sample), STONE)
            self.assertIsNone(activity['jewel_id'])  # duplicate source is not another match
            sample = gold(100.6, (1, HOME, None), (1, ON_STONE, (1, .91)))
            monitor._select_hand_entry_cycle(dict(snap(100.6), gold_sample=sample), STONE)
            self.assertEqual(1, activity['jewel_id'])
            self.assertEqual('TWO_ON_STONE_APPEARANCE_MATCHES', activity['identity_confirmation']['source'])
            self.assertFalse(activity['live_rub'])
            self.assertIsNone(activity['contact'])
            self.assertEqual([100.2, 100.6], activity['identity_confirmation']['source_timestamps'])
            self.assertEqual([1], [e['jewel_id'] for kind, e in events if kind == 'identity_confirmed'])

    def test_current_pickup_logic_confirms_unique_departure_without_stone_appearance(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            other = (225, 40, 245, 60)
            homes = [(1, HOME), (2, other)]
            register(monitor.live_jewel_evidence, 99.8, *homes)
            monitor._hand_entry_cue.return_value = entry(100., 'Left', snap(100.)['frame'])
            for at in (100., 100.2, 100.4, 100.6):
                sample = pickup_sample(at, homes, (2, other, None))
                monitor._select_hand_entry_cycle(dict(snap(at), gold_sample=sample), STONE)
                monitor._hand_entry_cue.return_value = None
                if at < 100.5:
                    self.assertEqual(1, recording_assignment(monitor.active)['recording_candidate_id'])
                    self.assertIsNone(monitor.active['jewel_id'])
            self.assertEqual(1, monitor.active['jewel_id'])
            self.assertEqual('CURRENT_LOGIC_UNIQUE_PICKUP', monitor.active['identity_confirmation']['source'])
            self.assertFalse(monitor.active['live_rub'])

    def test_current_pickup_does_not_assign_when_two_homes_are_empty(self):
        evidence = LiveJewelEvidence()
        homes = [(1, HOME), (2, (225, 40, 245, 60))]
        register(evidence, 99.8, *homes)
        for at in (100., 100.4):
            sample = pickup_sample(at, homes)
            evidence.observe_current_pickup(sample, at, STONE, True)
        candidates, proof = evidence.current_pickup(evidence.entry_episode(100., ['Left']), 100.4)
        self.assertEqual({1, 2}, candidates)
        self.assertIsNone(proof)

    def test_current_pickup_remembers_departure_after_jewel_returns(self):
        evidence = LiveJewelEvidence()
        other = (225, 40, 245, 60)
        homes = [(1, HOME), (2, other)]
        register(evidence, 99.8, *homes)
        episode = evidence.entry_episode(100., ['Left'])
        for at in (100., 100.2, 100.4):
            evidence.observe_current_pickup(pickup_sample(at, homes, (2, other, None)), at, STONE, True)
            _, proof = evidence.current_pickup(episode, at)
            self.assertIsNone(proof)
        # Ownership must have been stable while the item was actually away.
        evidence.observe_current_pickup(pickup_sample(100.6, homes, (2, other, None)), 100.6, STONE, True)
        sample = pickup_sample(100.8, homes, (1, HOME, None), (2, other, None))
        evidence.observe_current_pickup(sample, 100.8, STONE, True)
        candidates, proof = evidence.current_pickup(episode, 100.8)
        self.assertEqual({1}, candidates)
        self.assertEqual(1, proof['jewel_id'])
        self.assertEqual(100., proof['ownership_at'])
        # A fresh hand entry after return cannot inherit the old departure.
        new = evidence.entry_episode(101.4, ['Right'])
        evidence.observe_current_pickup(pickup_sample(101.4, homes, (1, HOME, None), (2, other, None)), 101.4, STONE, True)
        self.assertEqual((set(), None), evidence.current_pickup(new, 101.4))

    def test_current_pickup_gap_preserves_candidate_but_restarts_stability(self):
        evidence = LiveJewelEvidence()
        other = (225, 40, 245, 60)
        homes = [(1, HOME), (2, other)]
        register(evidence, 99.8, *homes)
        episode = evidence.entry_episode(100., ['Left'])
        for at in (100., 100.4):
            evidence.observe_current_pickup(pickup_sample(at, homes, (2, other, None)), at, STONE, True)
            evidence.current_pickup(episode, at)
        self.assertEqual(({1}, None), evidence.current_pickup(episode, 101.5))
        evidence.observe_current_pickup(pickup_sample(101.5, homes, (2, other, None)), 101.5, STONE, True)
        self.assertEqual(({1}, None), evidence.current_pickup(episode, 101.5))
        evidence.observe_current_pickup(pickup_sample(102., homes, (2, other, None)), 102., STONE, True)
        self.assertEqual(1, evidence.current_pickup(episode, 102.)[1]['jewel_id'])

    def test_raw_resting_bangle_detection_rejects_false_departure(self):
        evidence = LiveJewelEvidence()
        bangle = (25, 30, 85, 90)
        homes = [(3, bangle), (4, HOME)]
        register(evidence, 99.8, *homes)
        episode = evidence.entry_episode(100., ['Left'])
        for at in (100., 100.2, 100.4, 100.6):
            sample = pickup_sample(at, homes, (3, bangle, None))
            det = sample[3][0]
            det.conf = .8
            # The raw detector saw the ring, but bench colour filtering
            # rejected it. The accepted jewellery list has no ring.
            sample = (sample[0], sample[1], frozenset(), sample[3], (),
                      ((), ()), tuple(dict(track, state='MISSING', in_hand=False, mask=None)
                                     for track in sample[6]))
            sample[0][30:90, 25:85] = 235
            evidence.observe_current_pickup(sample, at, STONE, True)
            candidates, proof = evidence.current_pickup(episode, at)
            self.assertNotIn(3, candidates)
        self.assertEqual(4, proof['jewel_id'])

    def test_departure_that_only_becomes_unique_after_return_stays_provisional(self):
        evidence = LiveJewelEvidence()
        other = (225, 40, 245, 60)
        homes = [(1, HOME), (2, other)]
        register(evidence, 99.8, *homes)
        episode = evidence.entry_episode(100., ['Left'])
        for at in (100., 100.4):
            evidence.observe_current_pickup(pickup_sample(at, homes, (2, other, None)), at, STONE, True)
            self.assertIsNone(evidence.current_pickup(episode, at)[1])
        for at in (100.6, 100.8, 101.):
            evidence.observe_current_pickup(pickup_sample(at, homes, (1, HOME, None), (2, other, None)), at, STONE, True)
            self.assertEqual(({1}, None), evidence.current_pickup(episode, at))

    def test_covered_pickup_with_hand_visit_and_moving_gold_arrival(self):
        evidence = LiveJewelEvidence()
        other = (225, 40, 245, 60)
        homes = [(1, HOME), (2, other)]
        register(evidence, 99.5, *homes)
        evidence.observe_hands(99.8, [hand_at('Right', HOME)])
        episode = evidence.entry_episode(100., ['Right'])
        for at, box in ((100., ON_STONE), (100.2, (145, 135, 165, 155))):
            sample = pickup_sample(at, homes, (1, box, None), (2, other, None))
            sample[0][135:155, 40:60] = (50, 90, 120)
            evidence.observe_current_pickup(sample, at, STONE, True)
            candidates, proof = evidence.current_pickup(episode, at)
            self.assertEqual({1}, candidates)
            if at == 100.:
                self.assertIsNone(proof)
        self.assertEqual(1, proof['jewel_id'])
        self.assertEqual('CURRENT_LOGIC_PICKUP_AND_MOVING_GOLD_ARRIVAL', proof['source'])

    def test_raw_mask_transfer_recovers_chain_without_tracker_or_gallery_identity(self):
        evidence = LiveJewelEvidence()
        chain_home = (40, 135, 90, 155)
        other = (225, 40, 245, 60)
        homes = [(4, chain_home), (3, other)]
        register(evidence, 99.5, *homes)
        episode = evidence.entry_episode(100., ['Right'])
        for at, box in ((99.8, chain_home), (100.2, (60, 135, 110, 155)),
                        (100.4, (75, 135, 125, 155))):
            sample = pickup_sample(at, homes, (4, box, None), (3, other, None))
            for det in sample[3]:
                det.conf = .9
            # Raw segmentations retain the chain even when its visible
            # pixels do not survive the bench detector's colour filter.
            other_det = sample[3][1]
            sample = (*sample[:5], ((other_det,), ((id(other_det.mask), 3),)), sample[6])
            evidence.observe_current_pickup(sample, at, STONE, True)
            if at >= 100.:
                candidates, proof = evidence.current_pickup(episode, at)
        self.assertEqual({4}, candidates)
        self.assertEqual(4, proof['jewel_id'])
        self.assertEqual('CURRENT_LOGIC_RAW_MASK_TRANSFER', proof['source'])
        self.assertEqual('PARTIAL_TRANSFER', proof['transfer_kind'])

    def test_unverified_baseline_does_not_split_an_active_rub_on_support_entry(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            frame = snap(100.)['frame']
            monitor._begin_hand_entry(*entry(100., 'Left', frame), snap(100.))
            activity = monitor.active
            activity.update(baseline_validation_status='BASELINE_UNVERIFIED',
                            baseline_validation_started_at=100.5, last_contact_ts=101.9)
            monitor.hand_entries.present.add('Right')
            monitor._hand_entry_cue.return_value = entry(102., 'Right', frame)
            monitor._select_hand_entry_cycle(snap(102.), STONE)
            self.assertIs(activity, monitor.active)
            monitor._hand_entry_cue.return_value = None
            monitor._select_hand_entry_cycle(snap(103.), STONE)
            self.assertIs(activity, monitor.active)
            monitor._queue_finalization.assert_not_called()

    def test_current_pickup_uses_gallery_arrival_near_stone_before_contact(self):
        evidence = LiveJewelEvidence()
        homes = [(1, HOME), (2, (225, 40, 245, 60))]
        register(evidence, 99.8, *homes)
        episode = evidence.entry_episode(100., ['Left'])
        near_stone = (82, 135, 98, 155)
        for index, at in enumerate((100., 100.2)):
            sample = pickup_sample(at, homes, (1, near_stone, (1, .9)), (2, homes[1][1], None))
            evidence.observe_current_pickup(sample, at, STONE, True)
            candidates, proof = evidence.current_pickup(episode, at)
            self.assertEqual({1}, candidates)
            if index == 0:
                self.assertIsNone(proof)
        self.assertEqual(1, proof['jewel_id'])
        self.assertEqual('CURRENT_LOGIC_RECOGNIZED_ARRIVAL', proof['source'])

    def test_current_pickup_refreshes_home_from_stable_gallery_matches(self):
        evidence = LiveJewelEvidence()
        homes = [(1, HOME)]
        register(evidence, 99.8, *homes)
        relocated = (225, 40, 245, 60)
        for at in (100., 100.4, 100.8, 101.):
            sample = pickup_sample(at, homes, (1, relocated, (1, .9)))
            evidence.observe_current_pickup(sample, at, STONE, False)
        self.assertEqual(relocated, evidence.pickup_homes[1].box)
        self.assertEqual(HOME, evidence.homes[1].box)
        for at in (101.2, 101.6, 101.8):
            evidence.observe_current_pickup(pickup_sample(at, homes), at, STONE, True)
        _, proof = evidence.current_pickup(evidence.entry_episode(101.2, ['Right']), 101.8)
        self.assertEqual(1, proof['jewel_id'])
        self.assertAlmostEqual(101.2, proof['ownership_at'])

    def test_conflicting_stone_appearance_restarts_confirmation(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            register(monitor.live_jewel_evidence, 99.8, (1, HOME), (2, (220, 40, 240, 60)))
            monitor._begin_hand_entry(*entry(100., 'Left', snap(100.)['frame']), snap(100.))
            activity = monitor.active
            for at, jid in ((100.2, 1), (100.6, 2)):
                sample = gold(at, (jid, ON_STONE, (jid, .9)))
                monitor._select_hand_entry_cycle(dict(snap(at), gold_sample=sample), STONE)
                self.assertIsNone(activity['jewel_id'])
                self.assertEqual(jid, recording_assignment(activity)['recording_candidate_id'])
            sample = gold(101., (2, ON_STONE, (2, .9)))
            monitor._select_hand_entry_cycle(dict(snap(101.), gold_sample=sample), STONE)
            self.assertEqual(2, activity['jewel_id'])

    def test_starts_unassigned_before_registration_and_merges_non_jewel_entries(self):
        self.assertEqual('Current Logic', ExperimentalConfiguration().trigger_mode)
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            first = dict(snap(100), mode='ARMING')
            monitor._hand_entry_cue.return_value = entry(100., 'Left', first['frame'])
            monitor._select_hand_entry_cycle(first, STONE)
            activity = monitor.active
            self.assertEqual('UNASSIGNED', recording_assignment(activity)['recording_assignment'])
            self.assertTrue(monitor.journal.pins[activity['id']])
            monitor._hand_entry_cue.return_value = entry(101., 'Right', first['frame'])
            monitor._select_hand_entry_cycle(snap(101), STONE)
            monitor._hand_entry_cue.return_value = None
            monitor._select_hand_entry_cycle(snap(105), STONE)
            self.assertIs(activity, monitor.active)
            monitor._queue_finalization.assert_not_called()
            record = dict(recording_assignment='UNASSIGNED', rubbing_verified=True,
                          mask_evidence_status='VERIFIED', acid_onset=102., acid_area_bbox=STONE,
                          prediction={'prediction': 'gold_22k'}, reaction_coverage_status='COMPLETE',
                          acid_target_status='ACID_OVERLAPS_NEW_RUB')
            set_record_review_status(record)
            self.assertEqual('REVIEW_REQUIRED', record['sop_review_status'])

    def test_provisional_candidate_survives_support_entry_and_is_not_sop_owner(self):
        with monitor_case() as (monitor, events):
            self.prepare(monitor)
            frame = snap(100)['frame']
            register(monitor.live_jewel_evidence, 99.4, (1, HOME))
            for sample in (moved_gold(99.6), moved_gold(99.8)):
                monitor._select_hand_entry_cycle(dict(snap(sample[1]), gold_sample=sample), STONE)
            trigger, image = entry(100., 'Left', frame)
            monitor._hand_entry_cue.return_value = trigger, image
            monitor._select_hand_entry_cycle(snap(100.), STONE)
            activity = monitor.active
            self.assertIsNone(activity['jewel_id'])
            self.assertEqual('PROVISIONAL', recording_assignment(activity)['recording_assignment'])
            self.assertIn('Possible J1', ' '.join(e['message'] for k, e in events if k == 'activity_status'))
            support, image = entry(100.2, 'Right', frame)
            support['hand_candidate_ids'] = [2]
            monitor._hand_entry_cue.return_value = support, image
            monitor._select_hand_entry_cycle(snap(100.2), STONE)
            self.assertIs(activity, monitor.active)
            self.assertEqual([1], activity['recording_candidate_ids'])
            self.assertNotIn('candidate_ids', activity['recording_trigger'])
            monitor._hand_entry_cue.return_value = None
            for ts in (100.4, 100.6):
                monitor._select_hand_entry_cycle(dict(snap(ts), gold_sample=gold(ts)), STONE)
            self.assertIsNone(activity['jewel_id'])
            self.assertEqual([1], activity['recording_candidate_ids'])
            record = monitor._record(activity)
            self.assertEqual('UNASSIGNED', recording_assignment(record)['recording_assignment'])
            self.assertEqual([1], record['recording_candidate_ids'])

    def test_confirmed_jewel_keeps_acid_evidence_after_hand_reentry(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            frame = snap(100.)['frame']
            monitor._begin_hand_entry(*entry(100., 'Left', frame), snap(100.))
            previous = monitor.active
            monitor._confirm_hand_entry_identity(previous, dict(jewel_id=4, confirmed_at=101.))
            previous.update(baseline_validation_status='BASELINE_UNVERIFIED',
                            baseline_rejection_reason='NO_VALIDATED_DRY_COMPARISON')
            monitor.hand_entries.present.update(('Left', 'Right'))
            monitor._hand_entry_cue.return_value = entry(104., 'Left', frame)
            monitor._select_hand_entry_cycle(snap(104.), STONE)
            self.assertIs(previous, monitor.active)
            monitor._retain_acid_scan(monitor.active, 104.2, [dict(bbox=(140, 130, 150, 145), confidence=.9)], frame)
            record = monitor._record(monitor.active)
            self.assertEqual(4, record['jewel_id'])
            self.assertEqual('BASELINE_UNVERIFIED', record['baseline_validation_status'])
            self.assertEqual('DETECTED_UNVERIFIED', record['acid_status'])
            self.assertEqual(104.2, record['possible_acid_first_at'])
            self.assertIsNone(record['prediction'])
            self.assertFalse(monitor.acid_cancellations[previous['id']].is_set())
            monitor._queue_finalization.assert_not_called()

    def test_pending_hand_entry_keeps_recording_when_baseline_validation_fails(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            frame = snap(100.)['frame']
            monitor._begin_hand_entry(*entry(100., 'Left', frame), snap(100.))
            previous = monitor.active
            previous['baseline_validation_started_at'] = 102.
            monitor.hand_entries.present.add('Right')
            monitor._hand_entry_cue.return_value = entry(103., 'Right', frame)
            monitor._select_hand_entry_cycle(snap(103.), STONE)
            self.assertIs(previous, monitor.active)
            previous['baseline_validation_status'] = 'BASELINE_UNVERIFIED'
            monitor._hand_entry_cue.return_value = None
            monitor._select_hand_entry_cycle(snap(103.3), STONE)
            self.assertIs(previous, monitor.active)
            self.assertIsNone(previous['finished'])
            self.assertIn('Right', monitor.entry_candidates)
            monitor._queue_finalization.assert_not_called()

    def test_new_jewel_can_take_over_while_a_hand_stays_on_stone(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            frame = snap(100.)['frame']
            monitor._begin_hand_entry(*entry(100., 'Right', frame), snap(100.))
            previous = monitor.active
            monitor._confirm_hand_entry_identity(previous, dict(jewel_id=4, confirmed_at=101.))
            previous['baseline_validation_status'] = 'BASELINE_UNVERIFIED'
            monitor.hand_entries.present.add('Right')
            evidence = monitor.live_jewel_evidence
            register(evidence, 102.6, (2, HOME))
            follow(transfer_sample(102.7, (2, HOME, (2, .95))), evidence)
            for at, box in ((103., ON_STONE), (103.2, (149, 135, 169, 155))):
                sample = transfer_sample(at, (2, box, (2, .95)))
                monitor._select_hand_entry_cycle(dict(snap(at), gold_sample=sample), STONE)
                if at == 103.:
                    self.assertIs(previous, monitor.active)
            self.assertEqual(103., previous['finished'])
            self.assertEqual(4, previous['jewel_id'])
            self.assertEqual(2, monitor.active['jewel_id'])
            self.assertEqual('JEWEL_TRANSFER', monitor.active['recording_trigger']['source'])
            monitor._queue_finalization.assert_called_once_with(previous)

    def test_confirms_hidden_jewel_from_home_departure_and_rubbing(self):
        with monitor_case() as (monitor, events):
            self.prepare(monitor)
            register(monitor.live_jewel_evidence, 99.4, (1, HOME))
            initial = dict(snap(100.), gold_sample=moved_gold(100.))
            monitor._hand_entry_cue.return_value = entry(100., 'Left', initial['frame'])
            monitor._select_hand_entry_cycle(initial, STONE)
            self.assertIsNone(monitor.active['jewel_id'])
            monitor._hand_entry_cue.return_value = None
            monitor._select_hand_entry_cycle(dict(snap(100.2), gold_sample=moved_gold(100.2)), STONE)
            self.assertEqual([1], monitor.active['recording_candidate_ids'])
            self.assertIsNone(monitor.active['jewel_id'])
            monitor.active['contact'] = dict(timestamp=100.3, confirmed=True)
            monitor._select_hand_entry_cycle(snap(100.4), STONE)
            self.assertEqual(1, monitor.active['jewel_id'])
            self.assertTrue(any(event == 'identity_confirmed' and data['jewel_id'] == 1
                                for event, data in events))

    def test_partial_transfer_confirms_same_clip_and_survives_no_gold(self):
        with monitor_case() as (monitor, events):
            self.prepare(monitor)
            register(monitor.live_jewel_evidence, 99.7, (1, HOME))
            follow(transfer_sample(99.9, (1, HOME, None)), monitor.live_jewel_evidence)
            monitor._hand_entry_cue.return_value = entry(100., 'Left', snap(100.)['frame'])
            monitor._select_hand_entry_cycle(snap(100.), STONE)
            activity = monitor.active
            monitor._hand_entry_cue.return_value = None
            for timestamp, tip in ((100.2, 124), (100.4, 129)):
                sample = transfer_sample(timestamp, (1, (40, 135, tip, 155), None))
                monitor._select_hand_entry_cycle(dict(snap(timestamp), gold_sample=sample), STONE)
            self.assertIsNone(activity['jewel_id'])
            roi_mask = np.zeros((260, 300), np.uint8)
            roi_mask[136:153, 104:119] = 255
            activity.update(mask_status='CONFIRMED_LIVE', mask=dict(
                roi_mask=roi_mask, timestamp=100.55, photo_timestamp=100.55, return_contact_at=100.4))
            monitor._select_hand_entry_cycle(dict(snap(100.6), gold_sample=transfer_sample(100.6)), STONE)
            self.assertIs(activity, monitor.active)
            self.assertEqual(1, activity['jewel_id'])
            self.assertEqual('PARTIAL_TRANSFER', activity['identity_confirmation']['transfer_kind'])
            self.assertEqual([activity['id']], [data['token'] for event, data in events if event == 'identity_confirmed'])

    def test_late_bangle_pickup_can_claim_clip_started_by_wiping(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            evidence = monitor.live_jewel_evidence
            monitor._begin_hand_entry(*entry(100., 'Right', snap(100.)['frame']), snap(100.))
            activity = monitor.active
            register(evidence, 103.9, (2, HOME))
            monitor._hand_entry_cue.return_value = None
            for timestamp, left in ((104.1, 135), (104.3, 143)):
                sample = moved_gold(timestamp, 2, (left, 135, left+20, 155))
                monitor._select_hand_entry_cycle(dict(snap(timestamp), gold_sample=sample), STONE)
            roi_mask = np.zeros((260, 300), np.uint8)
            roi_mask[138:150, 148:158] = 255
            activity.update(mask_status='CONFIRMED_LIVE', mask=dict(
                roi_mask=roi_mask, timestamp=104.5, photo_timestamp=104.6, return_contact_at=104.3))
            monitor._select_hand_entry_cycle(snap(104.7), STONE)
            self.assertIs(activity, monitor.active)
            self.assertEqual(2, activity['jewel_id'])
            self.assertEqual('FULL_TRANSFER', activity['identity_confirmation']['transfer_kind'])

    def test_recorded_mark_recovers_partial_transfer_only_once(self):
        with monitor_case() as (monitor, events):
            self.prepare(monitor)
            evidence = monitor.live_jewel_evidence
            register(evidence, 99.7, (1, HOME))
            follow(transfer_sample(99.9, (1, HOME, None)), evidence)
            for timestamp, tip in ((100.2, 124), (100.4, 140)):
                follow(transfer_sample(timestamp, (1, (40, 135, tip, 155), None)), evidence)
            roi_mask = np.zeros((260, 300), np.uint8)
            roi_mask[136:153, 133:139] = 255
            clip = dict(id='first', started=100., finished=102., jewel_id=None, issues=[],
                        mask_evidence_status='VERIFIED', mask_completed_at=101.,
                        mask=dict(roi_mask=roi_mask, timestamp=100.8),
                        contact=dict(timestamp=100.4), _transfer_contacts=tuple(evidence.transfers.contacts))
            duplicate = dict(clip, id='duplicate')
            monitor._confirm_recorded_transfer(clip)
            monitor._confirm_recorded_transfer(duplicate)
            self.assertEqual(1, clip['jewel_id'])
            self.assertEqual('PARTIAL_TRANSFER', clip['identity_confirmation']['transfer_kind'])
            self.assertIsNone(duplicate['jewel_id'])
            self.assertEqual(['first'], [data['token'] for event, data in events if event == 'identity_recovered'])

    def test_jewel_hand_starts_provisional_recording_after_cloth_entry(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            frame = snap(100)['frame']
            register(monitor.live_jewel_evidence, 99.9, (1, HOME))
            monitor._hand_entry_cue.return_value = entry(100., 'Right', frame)
            monitor._select_hand_entry_cycle(snap(100.), STONE)
            cloth = monitor.active
            self.assertEqual([], cloth['recording_candidate_ids'])
            monitor.live_jewel_evidence.observe_hands(100.5, [hand_at('Right', HOME)])
            monitor.live_jewel_evidence.observe_hands(100.8, [hand_at('Right', ON_STONE)])
            monitor._hand_entry_cue.return_value = entry(100.8, 'Right', frame)
            monitor._select_hand_entry_cycle(snap(100.8), STONE)
            self.assertIsNot(cloth, monitor.active)
            self.assertIsNone(cloth['jewel_id'])
            self.assertIsNone(monitor.active['jewel_id'])
            self.assertEqual([1], monitor.active['recording_candidate_ids'])
            monitor._hand_entry_cue.return_value = None
            monitor._select_hand_entry_cycle(dict(snap(101.), gold_sample=moved_gold(101.)), STONE)
            monitor._select_hand_entry_cycle(dict(snap(101.2), gold_sample=moved_gold(101.2)), STONE)
            monitor.active['contact'] = dict(timestamp=101.3, confirmed=True)
            monitor._select_hand_entry_cycle(snap(101.4), STONE)
            self.assertEqual(1, monitor.active['jewel_id'])

    def test_unassigned_rub_confirms_same_recording_after_fresh_match_away_from_home(self):
        with monitor_case() as (monitor, events):
            self.prepare(monitor)
            register(monitor.live_jewel_evidence, 99.8, (1, HOME))
            monitor._hand_entry_cue.return_value = entry(100., 'Left', snap(100.)['frame'])
            monitor._select_hand_entry_cycle(snap(100.), STONE)
            activity = monitor.active
            episode = activity['_entry_identity']
            self.assertEqual('UNASSIGNED', recording_assignment(activity)['recording_assignment'])
            monitor._hand_entry_cue.return_value = None
            for at in (100., 100.2, 100.4, 100.6):
                frame = gold(at)[0]
                frame[135:155, 40:60] = (50, 90, 170)
                monitor._select_hand_entry_cycle(dict(snap(at), gold_sample=(frame, at, set(), [], ())), STONE)
            for at in (100.8, 101.):
                sample = gold(at, (1, (212, 50, 232, 70), (1, .9)))
                sample[0][135:155, 40:60] = (50, 90, 170)
                monitor._select_hand_entry_cycle(dict(snap(at), gold_sample=sample), STONE)
            self.assertIsNone(activity['jewel_id'])
            self.assertEqual({}, episode['departures'])
            activity.update(mask_status='CONFIRMED_LIVE', mask=dict(timestamp=100.9, photo_timestamp=101.1,
                                                                    return_contact_at=100.6))
            self.assertIsNone(monitor.live_jewel_evidence.resolve_return(episode, 100.6, 100.9, before=101.))
            monitor._select_hand_entry_cycle(snap(101.1), STONE)
            self.assertIs(activity, monitor.active)
            self.assertEqual(1, activity['jewel_id'])
            self.assertEqual('VERIFIED_RUB_AND_RETURN_APPEARANCE', activity['identity_confirmation']['source'])
            self.assertEqual([activity['id']], [data['token'] for event, data in events if event == 'identity_confirmed'])

    def test_successive_jewel_keeps_the_earlier_reaction_window(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            frame = snap(100)['frame']
            monitor._begin_hand_entry(*entry(100., 'Left', frame), snap(100))
            previous = monitor.active
            previous.update(jewel_id=1, acid_onset=102., application_verified_at=102.5)
            register(monitor.live_jewel_evidence, 102.4, (2, HOME))
            follow(moved_gold(102.6, 2), monitor.live_jewel_evidence)
            follow(moved_gold(102.8, 2), monitor.live_jewel_evidence)
            monitor._hand_entry_cue.return_value = entry(102.9, 'Right', frame)
            monitor._select_hand_entry_cycle(snap(102.9), STONE)
            self.assertIs(previous, monitor.active)
            monitor._hand_entry_cue.return_value = None
            sample = gold(103., (2, ON_STONE, (2, .9)))
            monitor._select_hand_entry_cycle(dict(snap(103), gold_sample=sample), STONE)
            self.assertIs(previous, monitor.active)
            self.assertEqual(1, previous['jewel_id'])
            sample = gold(103.2, (2, ON_STONE, (2, .9)))
            monitor._select_hand_entry_cycle(dict(snap(103.2), gold_sample=sample), STONE)
            self.assertEqual(2, monitor.active['jewel_id'])
            self.assertEqual(102.9, monitor.active['recording_trigger']['hand_entry_timestamp'])
            self.assertEqual(103., monitor.active['started'])
            self.assertEqual([previous], monitor.detached_reactions)
            self.assertEqual(107., previous['reaction_monitor_until'])
            monitor._queue_finalization.assert_not_called()
            monitor._finish_detached_reactions(107.2)
            self.assertEqual(107., previous['finished'])
            self.assertEqual([], monitor.detached_reactions)
            monitor._queue_finalization.assert_called_once_with(previous)


if __name__ == '__main__':
    unittest.main()
