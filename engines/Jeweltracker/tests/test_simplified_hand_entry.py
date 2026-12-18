import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from engines.purity.hand_entry import MASK_PREVIEW_SECONDS, HandEntries, LiveJewelEvidence, RegisteredHome, fresh_track, sample_hands
from engines.purity.stone_geometry import rectangle
from engines.purity.tracking_optimization import ExperimentalConfiguration
from engines.purity.tracker import Worker
from engines.purity.workflow import recording_assignment, set_record_review_status
from shared.inference.scheduler import LatestPreview
from test_sop_revision import monitor_case, snap


STONE = (100, 100, 200, 200)
HOME = (40, 135, 60, 155)
ON_STONE = (140, 135, 160, 155)


def hand(side, inside=True):
    return dict(handedness=side, in_area=inside)


def hand_at(side, box):
    return dict(handedness=side, points=rectangle(box))


def gold(timestamp, *items):
    frame = np.full((260, 300, 3), 235, np.uint8)
    tracks, detections = [], []
    for jid, box, appearance in items:
        x1, y1, x2, y2 = box
        mask = np.ones((y2-y1, x2-x1), np.uint8)
        frame[y1:y2, x1:x2] = (10, 160, 230)
        tracks.append(dict(id=jid, box=box, mask=mask, appearance=appearance))
        detections.append(SimpleNamespace(box=box, mask=mask, origin=(x1, y1), idres=appearance))
    appearances = tuple((box, match) for _, box, match in items if match is not None)
    return frame, timestamp, tracks, detections, appearances


def entry(timestamp, side, frame):
    return dict(timestamp=timestamp, confirmed_at=timestamp, pickup_id=str(timestamp),
                trigger_hands=[side], source='HAND_ENTRY', provisional=True), frame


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


def follow(sample, evidence):
    evidence.observe(sample, sample[1], STONE)


def register(evidence, timestamp, *homes):
    evidence.register((jid, RegisteredHome(box, np.ones((box[3]-box[1], box[2]-box[0]), bool)))
                      for jid, box in homes)
    follow(gold(timestamp, *((jid, box, None) for jid, box in homes)), evidence)


class LiveEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.evidence = LiveJewelEvidence()
        register(self.evidence, 1., (1, HOME))

    def depart(self):
        follow(gold(1.2), self.evidence)
        follow(gold(1.4), self.evidence)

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
        self.assertEqual(1, self.evidence.resolve(episode, dict(timestamp=1.7), activity_confirmed=True)['jewel_id'])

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
        # Cover the second spot so its state stays unknown while the first is visibly empty.
        for timestamp in (1.3, 1.5):
            frame = gold(timestamp)[0]
            frame[135:155, 64:84] = (50, 90, 170)
            follow((frame, timestamp, [], [], ()), self.evidence)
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

    def test_two_distinct_fresh_empty_views_prove_departure_without_hand_landmarks(self):
        follow(gold(1.2), self.evidence)
        self.evidence.observe(gold(1.2), 1.4, STONE)
        self.evidence.observe(gold(1.4), 2., STONE)
        self.assertEqual({}, self.evidence.departures_at(1.4))
        follow(gold(1.4), self.evidence)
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
        self.assertEqual(1, self.evidence.resolve(episode, dict(timestamp=8.5), activity_confirmed=True)['jewel_id'])

    def test_two_eligible_departures_remain_unassigned(self):
        other = (220, 130, 250, 160)
        register(self.evidence, 1.1, (2, other))
        self.depart()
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
        follow(gold(9.0, (2, chain, None)), self.evidence)
        for timestamp in (9.2, 9.4):
            follow(gold(timestamp), self.evidence)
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
        follow(gold(1.2, (2, other, None)), self.evidence)
        follow(gold(1.4, (2, other, None)), self.evidence)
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
            for sample in (gold(99.6), gold(99.8)):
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

    def test_confirms_hidden_jewel_from_home_departure_and_rubbing(self):
        with monitor_case() as (monitor, events):
            self.prepare(monitor)
            register(monitor.live_jewel_evidence, 99.4, (1, HOME))
            initial = dict(snap(100.), gold_sample=gold(100.))
            monitor._hand_entry_cue.return_value = entry(100., 'Left', initial['frame'])
            monitor._select_hand_entry_cycle(initial, STONE)
            self.assertIsNone(monitor.active['jewel_id'])
            monitor._hand_entry_cue.return_value = None
            monitor._select_hand_entry_cycle(dict(snap(100.2), gold_sample=gold(100.2)), STONE)
            self.assertEqual([1], monitor.active['recording_candidate_ids'])
            self.assertIsNone(monitor.active['jewel_id'])
            monitor.active['contact'] = dict(timestamp=100.3, confirmed=True)
            monitor._select_hand_entry_cycle(snap(100.4), STONE)
            self.assertEqual(1, monitor.active['jewel_id'])
            self.assertTrue(any(event == 'identity_confirmed' and data['jewel_id'] == 1
                                for event, data in events))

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
            monitor._select_hand_entry_cycle(dict(snap(101.), gold_sample=gold(101.)), STONE)
            monitor._select_hand_entry_cycle(dict(snap(101.2), gold_sample=gold(101.2)), STONE)
            monitor.active['contact'] = dict(timestamp=101.3, confirmed=True)
            monitor._select_hand_entry_cycle(snap(101.4), STONE)
            self.assertEqual(1, monitor.active['jewel_id'])

    def test_successive_jewel_keeps_the_earlier_reaction_window(self):
        with monitor_case() as (monitor, _):
            self.prepare(monitor)
            frame = snap(100)['frame']
            monitor._begin_hand_entry(*entry(100., 'Left', frame), snap(100))
            previous = monitor.active
            previous.update(jewel_id=1, acid_onset=102., application_verified_at=102.5)
            register(monitor.live_jewel_evidence, 102.4, (2, HOME))
            follow(gold(102.6), monitor.live_jewel_evidence)
            follow(gold(102.8), monitor.live_jewel_evidence)
            monitor._hand_entry_cue.return_value = entry(103., 'Right', frame)
            sample = gold(103., (2, ON_STONE, (2, .9)))
            monitor._select_hand_entry_cycle(dict(snap(103), gold_sample=sample), STONE)
            self.assertIsNot(previous, monitor.active)
            self.assertIsNone(monitor.active['jewel_id'])
            self.assertEqual([2], monitor.active['recording_candidate_ids'])
            self.assertEqual(1, previous['jewel_id'])
            monitor._hand_entry_cue.return_value = None
            sample = gold(103.2, (2, ON_STONE, (2, .9)))
            monitor._select_hand_entry_cycle(dict(snap(103.2), gold_sample=sample), STONE)
            self.assertEqual(2, monitor.active['jewel_id'])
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
