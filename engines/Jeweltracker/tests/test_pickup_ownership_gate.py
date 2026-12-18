"""Production preserves ambiguous grips without treating the tool as a jewel."""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_duplicate_candidates import cue, select, SETTINGS
from test_sop_revision import monitor_case, snap


def possible(pickup, timestamp, candidates):
    return dict(cue(candidates=candidates, pickup=pickup), previous_release=None,
                timestamp=timestamp-.5, confirmed_at=timestamp)


def owner(event, jid, timestamp, ownership_at):
    return dict(event, event='identity_confirmation', jewel_id=jid, provisional=False,
                confirmed_at=timestamp, ownership_at=ownership_at,
                ownership_reason='unique_home_departure')


class PickupOwnershipGateTests(unittest.TestCase):
    def test_live_first_preserves_ambiguous_grip_as_unassigned_attempt(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, events):
            monitor.evidence_mode = 'Live First — Recovery After STOP'
            monitor._queue_finalization = Mock()
            select(monitor, possible('ambiguous', 100., (1,2,3)))
            first = monitor.active
            self.assertIsNotNone(first)
            self.assertIsNone(first['jewel_id'])
            self.assertIsNone(monitor.unverified_pickup)
            self.assertEqual('UNASSIGNED', monitor.cycle_assignments[first['id']]['recording_assignment'])
            first['baseline_validation_status'] = 'BASELINE_UNVERIFIED'
            select(monitor, dict(cue(jid=4, pickup='next'), confirmed_at=103.))
            self.assertEqual(4, monitor.active['jewel_id'])
            self.assertIs(first, monitor._queue_finalization.call_args.args[0])

    def test_registered_single_candidate_opens_provisional_cycle_and_can_be_confirmed(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, events):
            monitor.jewels[3] = {'id': 3}
            event = possible('j3', 100., (3,))
            select(monitor, event)
            active = monitor.active
            self.assertIsNone(active['jewel_id'])
            self.assertIsNone(monitor.unverified_pickup)
            self.assertEqual({'recording_assignment': 'PROVISIONAL', 'recording_candidate_id': 3},
                             monitor.cycle_assignments[active['id']])
            select(monitor, owner(event, 3, 100.5, 100.2))
            self.assertIs(active, monitor.active)
            self.assertEqual(3, active['jewel_id'])
            self.assertEqual(1, sum(kind == 'begin' for kind, _ in events))

    def test_grip_photo_and_timestamp_are_from_the_saved_trigger_frame(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, _):
            monitor.jewels[3] = {'id': 3}
            observation = dict(snap(101.), box_settings=SETTINGS)
            monitor.box_grip_source = (100.25, snap(100.25)['frame'])
            with patch.object(monitor, '_box_cue', return_value=possible('j3', 100.25, (3,))):
                monitor._select_box_cycle(observation)
            self.assertEqual(100.25, monitor.active['pickup_image_timestamp'])

    def test_candidate_of_an_already_recorded_jewel_does_not_open_another_test(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, _):
            monitor.jewels[3] = {'id': 3}
            monitor.captured_ids.add(3)
            select(monitor, possible('regrip', 100., (3,)))
            self.assertIsNone(monitor.active)
            self.assertIsNotNone(monitor.unverified_pickup)

    def test_applicator_with_a_single_candidate_does_not_split_the_active_test(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, _):
            monitor.jewels[3] = {'id': 3}
            select(monitor, dict(cue(jid=1, pickup='first'), confirmed_at=100.))
            old = monitor.active
            select(monitor, possible('tool', 102., (3,)))
            self.assertIs(old, monitor.active)
            self.assertIsNotNone(monitor.unverified_pickup)

    def test_six_confirmed_activities_advance_while_previous_reaction_is_pending(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, _):
            monitor._queue_finalization = Mock()
            for jid in range(1, 7):
                select(monitor, dict(cue(jid=jid, pickup=str(jid)), confirmed_at=100.+jid))
                self.assertEqual(jid, monitor.active['jewel_id'])
                monitor.active.update(acid_onset=100.+jid, reaction_end=105.+jid)
            self.assertEqual([1, 2, 3, 4, 5],
                             [call.args[0]['jewel_id'] for call in monitor._queue_finalization.call_args_list])

    def test_strip_grip_saves_unassigned_clip_without_opening_test(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, events):
            for timestamp in (100., 100.25, 100.5, 100.75, 101.):
                monitor.journal.offer(snap(timestamp)['frame'], timestamp)
            monitor.journal.queue.join()
            select(monitor, possible('strip', 100.5, ()))
            self.assertIsNone(monitor.active)
            select(monitor, dict(event='activity_released', jewel_id=None, confirmed_at=101.,
                                 release={'pickup_id': 'strip', 'source_timestamp': 101.}))
            monitor.drain_finalization()
            self.assertFalse(monitor.tests)
            self.assertFalse(any(kind == 'begin' for kind, _ in events))
            record = next(monitor.directory.rglob('pending_review/**/manifest.json'))
            evidence = json.loads(record.read_text())
            self.assertEqual('UNASSIGNED', evidence['recording_assignment'])
            self.assertEqual('GRIP_RELEASED', evidence['close_reason'])
            self.assertTrue(Path(evidence['pickup_image']).is_file())
            self.assertTrue(Path(evidence['provisional_clip']['path']).is_file())
            self.assertIn('PICKUP_OWNERSHIP_UNVERIFIED', monitor.journal.problems[-1]['reason'])

    def test_strip_does_not_interrupt_reaction_and_proven_next_jewel_is_admitted(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, events):
            monitor._queue_finalization = Mock()
            select(monitor, dict(cue(jid=1, pickup='first'), confirmed_at=100.))
            current = monitor.active
            current.update(acid_onset=101., reaction_end=106., baseline_at=100.5)
            strip = possible('strip', 102., (2, 4))
            select(monitor, strip)
            select(monitor, owner(strip, 6, 103., 102.1))  # Outside the original candidates.
            self.assertIs(current, monitor.active)
            self.assertEqual((100.5, 101., 106.), tuple(current[k] for k in
                                                       ('baseline_at', 'acid_onset', 'reaction_end')))
            self.assertFalse(monitor._queue_finalization.called)
            next_jewel = possible('next', 104., (2, 4))
            select(monitor, next_jewel)
            select(monitor, owner(next_jewel, 2, 104.5, 104.1))
            self.assertEqual(2, monitor.active['jewel_id'])
            self.assertEqual(104., monitor.active['started'])
            self.assertIsNone(monitor.active['acid_onset'])
            self.assertEqual('next', monitor.active['identity_confirmation']['pickup_id'])
            self.assertEqual('NEXT_JEWEL_PICKUP', current['close_reason'])
            self.assertEqual(2, sum(kind == 'begin' for kind, _ in events))
            self.assertTrue(monitor._queue_finalization.call_args_list[0].args[0]['pickup_evidence_only'])

    def test_unconfirmed_hint_expires_and_late_evidence_cannot_open_cycle(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, _):
            monitor._queue_finalization = Mock()
            event = possible('strip', 100., (4,))
            select(monitor, event)
            with patch.object(monitor, '_box_cue', return_value=None):
                monitor._select_box_cycle(dict(snap(113.), box_settings=SETTINGS))
            select(monitor, owner(event, 4, 114., 100.3))
            self.assertIsNone(monitor.active)
            queued = monitor._queue_finalization.call_args.args[0]
            self.assertEqual('OWNERSHIP_TIMEOUT', queued['close_reason'])
            self.assertEqual(112., queued['finished'])

    def test_departure_before_the_grip_window_uses_the_observed_release_boundary(self):
        with monitor_case(require_pickup_ownership=True) as (monitor, _):
            event = possible('jewel', 105., (4, 6))
            event['previous_release'] = {'pickup_id': 'earlier', 'source_timestamp': 100.}
            select(monitor, event)
            select(monitor, owner(event, 4, 105.25, 99.))
            self.assertIsNone(monitor.active)
            select(monitor, owner(event, 4, 105.5, 101.))
            self.assertEqual(4, monitor.active['jewel_id'])


if __name__ == '__main__':
    unittest.main()
