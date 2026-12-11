"""Baseline and pickup integration over timestamped camera evidence."""
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_acid_application import DETECTION
from test_continuous_testing import QUAD, Photos, scene
from test_sop_revision import contact, monitor_case, snap
from engines.purity.baseline_hands import BaselineHandChecks
from engines.purity.workflow import RubReference


class HandChecks:
    reason = staticmethod(BaselineHandChecks.reason)

    def __init__(self, mask=None):
        self.mask = np.zeros((256, 256), bool) if mask is None else mask

    def request(self, frame, quad, timestamp):
        future = Future()
        future.set_result(dict(status='OBSERVED', timestamp=timestamp, mask=self.mask))
        return future


def cue(jewel, timestamp):
    return dict(jewel_id=jewel, candidate_ids=[jewel], confirmed_at=timestamp,
                pickup_id=f'pickup-{jewel}', source='FIXED_BOX', provisional=False)


def pickup(monitor, jewel, timestamp):
    current = dict(snap(timestamp, held=jewel), box_settings={})
    monitor.last_ts = timestamp
    with patch.object(monitor, '_box_cue', return_value=cue(jewel, timestamp)):
        monitor._select_box_cycle(current)
    return monitor.active


class BaselineActivityHandoffTests(unittest.TestCase):
    def start(self, monitor, checks=None):
        active = pickup(monitor, 1, 100)
        monitor.enable_hand_baselines(checks or HandChecks())
        active.update(departure_required=True, nonblocking_reference=True,
                      post_rub_contact_at=100.1, acid_monitoring_started_at=100.15)
        return active

    def offer_comparisons(self, monitor, active):
        for ts in (100.2, 100.4, 100.6):
            frame = scene(mark=True)
            active['poses'].append((ts, QUAD))
            monitor.journal.offer(frame, ts)
            monitor.journal.queue.join()
            monitor._buffer_baseline(active, frame, QUAD, ts)
            monitor._request_baseline_hands(active, frame, QUAD, ts)

    def test_early_acid_hit_uses_pre_candidate_sources_with_hand_at_stone_edge(self):
        edge_hand = np.zeros((256, 256), bool)
        edge_hand[:, :30] = True
        with monitor_case() as (monitor, events):
            active = self.start(monitor, HandChecks(edge_hand))
            reference = RubReference(Photos(), scene(), 99.9, QUAD)
            active['mask'] = reference.after(Photos(), scene(mark=True), 100.2, QUAD)
            self.offer_comparisons(monitor, active)
            monitor.geometry_manager = SimpleNamespace(revision=1)
            monitor._acid_observation(100.8, active['id'], [DETECTION], (scene(mark=True), QUAD, True, True))
            monitor._buffer_baseline(active, scene(acid=True), QUAD, 100.8)
            monitor._promote_live_comparison(active, DETECTION['bbox'], QUAD)
            self.assertEqual([100.2, 100.4, 100.6], [x['timestamp'] for x in active['baseline_candidates']])
            self.assertEqual(100.6, active['validated_baseline']['timestamp'])
            self.assertEqual('RUBBED_REGION', active['hand_clear_evidence']['scope'])
            self.assertIsNone(active.get('post_rub_at'))
            self.assertIsNone(active['returned'])
            self.assertIsNone(active['acid_onset'])

    def test_five_jewels_start_while_the_first_finalizer_is_still_pending(self):
        entered, release = Event(), Event()
        with monitor_case() as (monitor, _):
            save = monitor._save

            def stall_first(activity):
                if activity['jewel_id'] == 1:
                    entered.set()
                    release.wait(10)
                save(activity)

            with patch.object(monitor, '_save', side_effect=stall_first):
                try:
                    for jid in range(1, 6):
                        ts = 100+jid
                        monitor.journal.offer(scene(), ts)
                        active = pickup(monitor, jid, ts)
                        self.assertEqual(jid, active['jewel_id'])
                        if jid == 2:
                            self.assertTrue(entered.wait(3))
                    self.assertEqual([], monitor.tests)
                    self.assertTrue(list(monitor.deferred_dir.glob('*.pkl')))
                    monitor.journal.offer(scene(), 106)
                    monitor._finish(106)
                finally:
                    release.set()
                monitor.drain_finalization()
            self.assertEqual({1, 2, 3, 4, 5}, {row['jewel_id'] for row in monitor.tests})
            self.assertTrue(all(Path(row['record_path']).is_file() and row['prediction'] is None
                                for row in monitor.tests))

    def test_covered_rubbed_region_terminates_wait_with_a_rejection_reason(self):
        with monitor_case() as (monitor, events):
            active = self.start(monitor, HandChecks(np.ones((256, 256), bool)))
            self.offer_comparisons(monitor, active)
            active['baseline_candidate_cutoff'] = 100.8
            monitor._promote_live_comparison(active)
            monitor._baseline_wait_phase(active, 101.5)
            self.assertEqual('BASELINE_UNVERIFIED', active['phase'])
            self.assertEqual('HAND_OVER_STONE', active['baseline_rejection_reason'])
            self.assertIsNone(active.get('validated_baseline'))

    def test_late_departure_does_not_disqualify_earlier_regional_clearance(self):
        with monitor_case() as (monitor, _):
            active = self.start(monitor)
            self.offer_comparisons(monitor, active)
            active.update(post_rub_at=101.5, baseline_candidate_cutoff=100.8)
            monitor._promote_live_comparison(active, DETECTION['bbox'], QUAD)
            self.assertEqual(100.6, active['baseline_at'])
            self.assertEqual(101.5, active['post_rub_at'])

    def test_five_pickups_advance_through_unverified_baseline_waiting_acid_and_reaction(self):
        with monitor_case() as (monitor, events):
            monitor._queue_finalization = Mock()
            active = self.start(monitor)
            cycle_ids = [active['id']]
            for jid, phase in enumerate(('WAIT_FOR_BASELINE', 'WAIT_FOR_ACID', 'REACTION', 'PROCESSING'), 2):
                active.update(nonblocking_reference=True, baseline_candidates=[{'timestamp': 100.3}])
                monitor._phase(phase, 'Previous activity', active)
                if phase == 'REACTION':
                    active['acid_onset'] = 102.5
                old = active
                pending = Future()
                old['_clear_stone_job'] = (pending, None, None, None)
                active = pickup(monitor, jid, 100+jid)
                cycle_ids.append(active['id'])
                self.assertEqual(jid, active['jewel_id'])
                self.assertEqual('CONTACT_POSSIBLE', active['phase'])
                self.assertEqual('NEXT_JEWEL_PICKUP', old['close_reason'])
                self.assertEqual(100+jid, old['finished'])
                self.assertTrue(monitor._acid_cancelled(old['id']))
                self.assertFalse(pending.done())
                self.assertFalse(active.get('baseline_candidates'))
                self.assertIsNone(active['mask'])
                self.assertIsNone(active['acid_onset'])
                monitor._acid_observation(100+jid, old['id'], [DETECTION], (scene(acid=True), QUAD, True, True))
                self.assertFalse(active['acid_candidate_events'])
            self.assertEqual(5, len(set(cycle_ids)))
            saved = [call.args[0] for call in monitor._queue_finalization.call_args_list]
            self.assertEqual([1, 2, 3, 4], [a['jewel_id'] for a in saved])
            self.assertEqual('BASELINE_UNVERIFIED', saved[0]['baseline_validation_status'])
            self.assertEqual(102.5, saved[2]['acid_onset'])
            self.assertEqual(cycle_ids[-1], [d['token'] for kind, d in events if kind == 'phase'][-1])

    def test_pending_regional_hands_do_not_block_pickup(self):
        from engines.purity.multi_region import MultiRegionSession
        with monitor_case() as (monitor, _):
            monitor._queue_finalization = Mock()
            old = pickup(monitor, 1, 100)
            old['multi_region'] = MultiRegionSession('Multi-Region Logic', monitor.acid_history.mask)
            waiting = Future()
            old['multi_observations'] = deque([(scene(), QUAD, [], 100.5, True, waiting)])
            active = pickup(monitor, 2, 101)
            self.assertEqual(2, active['jewel_id'])
            self.assertFalse(waiting.done())
            self.assertEqual(1, len(old['multi_observations']))

    def test_mark_removal_and_owned_new_contact_start_fresh_attempt(self):
        with monitor_case() as (monitor, _):
            monitor._queue_finalization = Mock()
            old = self.start(monitor)
            old['reference'] = RubReference(Photos(), scene(), 99.9, QUAD)
            old['mask'] = old['reference'].after(Photos(), scene(mark=True), 100.5, QUAD)
            old['baseline_candidate_cutoff'] = 101.0
            for ts in (101.1, 101.4, 101.7):
                monitor._observe_wipe(old, scene(), QUAD, ts)
            self.assertTrue(old['_wipe_probe']['confirmed'])
            current = snap(102, held=1)
            evidence = contact(102, scene(mark=True), confirmed=True)
            evidence['cycle_token'] = old['id']
            outside = dict(box=(230, 230, 245, 245), det_seen=102)
            self.assertIs(old, monitor._restart_after_wipe(old, current, evidence, outside, False))
            association = dict(box=evidence['box'], det_seen=102)
            new = monitor._restart_after_wipe(old, current, evidence, association, False)
            self.assertNotEqual(old['id'], new['id'])
            self.assertEqual(old['jewel_id'], new['jewel_id'])
            self.assertEqual('WIPE_AND_RERUB', old['close_reason'])
            self.assertEqual(old['id'], new['preceding_attempt'])
            self.assertEqual(102, new['baseline_window_start'])
            self.assertIsNone(new['mask'])
            self.assertIsNone(monitor._first_acid_candidate(new))
            self.assertTrue(Path(old['pickup_image']).exists())
            self.assertNotIn(1, monitor.captured_ids)


if __name__ == '__main__':
    unittest.main()
