"""Keep actual pre-application evidence across slow detector/placement events."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
from continuous_testing import ContinuousMonitor
from acid_freshness import normalized
from test_continuous_testing import scene, QUAD
from test_sop_revision import monitor_case, snap
from test_sop_revision import contact
from engines.purity.baseline_hands import BaselineHandChecks
from engines.purity.image_fallbacks import capture_clear_stone
from test_landmark_baseline import FakeHands, completed


class BaselineTimingTests(unittest.TestCase):
    def test_sustained_clearance_bootstraps_baseline_without_contact_or_departure(self):
        with monitor_case() as (monitor, events):
            monitor.enable_geometry_manager()
            monitor.baseline_hands = Mock()
            monitor.baseline_hands.reason.return_value = None
            monitor.baseline_hands.request.side_effect = lambda frame, quad, ts: completed(
                dict(status='NO_HAND_OBSERVED', mask=np.zeros((256,256),bool), timestamp=ts))
            monitor._new_cycle(None,snap(100),100)
            attempt=monitor.active
            for timestamp in (100.2,100.4,100.6,100.8):
                capture_clear_stone(monitor,attempt,scene(),QUAD,timestamp,())
            self.assertAlmostEqual(100.6,attempt['baseline_at'])
            self.assertEqual('SUSTAINED_HAND_CLEARANCE',attempt['baseline_source'])
            self.assertEqual(attempt['baseline_at'],attempt['recovery_cursor'])
            self.assertIsNone(attempt.get('post_rub_at'))
            self.assertIsNone(attempt.get('post_rub_contact_at'))
            self.assertEqual('UNCONFIRMED',attempt['rubbing_status'])
            self.assertEqual('USABLE_COMPARISON',monitor._baseline_quality(attempt)['status'])
            with patch.object(monitor.journal,'between',return_value=[]) as between:
                monitor._search_recording(attempt,None,103.)
                between.assert_any_call(attempt['baseline_at'],103.,fps=5)
            monitor._contact(attempt,contact(101.))
            self.assertIsNone(attempt['baseline_at'])
            self.assertIsNone(attempt['recovery_cursor'])
            self.assertNotIn('hand_clear_at',attempt)

    def test_unconfirmed_contact_captures_without_waiting_for_rub_verification(self):
        with monitor_case() as (monitor,events):
            monitor.enable_geometry_manager()
            monitor.step(snap(98.5))
            for ts in (99,99.2,99.4):
                monitor.geometry_manager.observe(dict(timestamp=ts,bbox=(80,60,220,200),
                    confidence=.9,quad=QUAD,polygon=QUAD),ts,scene().shape,
                    alignment_revision=monitor.geometry_alignment_revision)
            monitor.step(snap(100,held=1))
            a=monitor.active
            monitor._contact(a,contact(100.1,confirmed=False))
            monitor.step(snap(100.45,held=1))
            self.assertIsNone(a['baseline_at'])
            for ts in (100.6,100.8):
                value=snap(ts,held=1);value['tracks'][0]['box']=(285,85,315,115)
                value['contact']=contact(ts,confirmed=False)  # The rubbed mark still looks like gold.
                monitor.step(value)
            self.assertEqual(100.8,a['baseline_at'])
            self.assertEqual('POST_RUB_JEWEL_DEPARTURE',a['baseline_source'])
            self.assertTrue(a['post_rub_baseline_locked'])
            self.assertFalse(a['live_rub'])
            self.assertEqual('UNCONFIRMED',a['rubbing_status'])
            self.assertIsNone(a['mask'])
            self.assertIsNone(a['acid_onset'])

    def test_production_fallback_cannot_oscillate_between_mask_and_clear_frames(self):
        with monitor_case() as (monitor,events):
            monitor.step(snap(100,held=1))
            monitor.enable_geometry_manager()
            a=monitor.active
            a['post_rub_contact_at']=100.054
            monitor._baseline(a,scene(),100.790,QUAD,source='POST_RUB_COMPARISON')
            before=a['fresh_gate'].baseline.copy()
            for i in range(313):
                monitor._baseline(a,scene(mark=True),100.213,QUAD,source='VERIFIED_RUBBED_MASK_FRAME',replace=True)
                monitor._adopt_recovered_baseline(a,dict(recovered_baseline=normalized(scene(acid=True),QUAD),
                    recovered_baseline_timestamp=100.862+i*.05))
            self.assertEqual(100.790,a['baseline_at'])
            self.assertEqual(1,len(a['baseline_history']))
            np.testing.assert_array_equal(before,a['fresh_gate'].baseline)
            self.assertFalse(a['live_rub'])

    def test_verified_patch_recovery_remains_allowed_and_idempotent(self):
        with monitor_case() as (monitor,events):
            monitor.step(snap(100,held=1))
            monitor.enable_geometry_manager()
            a=monitor.active
            a['post_rub_contact_at']=100.1
            monitor._baseline(a,scene(),100.45,QUAD,source='POST_RUB_COMPARISON')
            a['acid_candidate_events']=[dict(candidate_at=102)]
            best=dict(recovered_baseline=normalized(scene(mark=True),QUAD),
                recovered_baseline_timestamp=100.6,application_verification='DETECTOR_AND_VISIBLE_PERSISTENT_PATCH')
            monitor._adopt_recovered_baseline(a,best)
            refreshed=completed(dict(status='NO_HAND_OBSERVED',mask=np.zeros((256,256),bool)))
            best['baseline_hand_samples']={100.6:refreshed}
            monitor._adopt_recovered_baseline(a,best)
            self.assertEqual(100.6,a['baseline_at'])
            self.assertEqual(2,len(a['baseline_history']))
            self.assertIs(refreshed,a['baseline_hand_samples'][100.6])
            best['recovered_baseline_timestamp']=102.5
            monitor._adopt_recovered_baseline(a,best)
            self.assertEqual(100.6,a['baseline_at'])

    def test_missing_baseline_recovers_actual_post_rub_recording(self):
        checks=BaselineHandChecks(lambda:FakeHands())
        self.addCleanup(checks.close)
        with monitor_case() as (monitor,events):
            monitor.enable_hand_baselines(checks)
            monitor.step(snap(100,held=1))
            a=monitor.active
            a.update(post_rub_contact_at=100.1,live_rub=True,last_rub=100.1,
                acid_candidate_events=[dict(candidate_at=102)],
                poses=[(100+i*.1,QUAD.copy()) for i in range(30)])
            for ts in (100.5,101,102,102.5):
                monitor.journal.offer(scene(acid=ts>=102),ts)
            monitor.journal.queue.join()
            a['finished']=103
            phase=monitor.phase
            monitor._restore_missing_baseline(a)
            self.assertEqual(phase,monitor.phase)
            self.assertEqual(100.5,a['baseline_at'])
            self.assertEqual('RECORDED_POST_RUB_FRAME',a['baseline_source'])
            saved=monitor.journal.between(100.5,100.5)[0]
            np.testing.assert_array_equal(normalized(monitor.journal.read(saved),QUAD),a['fresh_gate'].baseline)

    def test_missing_pre_acid_frames_cannot_be_replaced_by_post_acid_video(self):
        checks=BaselineHandChecks(lambda:FakeHands())
        self.addCleanup(checks.close)
        with monitor_case() as (monitor,events):
            monitor.enable_hand_baselines(checks)
            monitor.step(snap(100,held=1))
            a=monitor.active
            a.update(post_rub_contact_at=100.1,live_rub=True,last_rub=100.1,
                acid_candidate_events=[dict(candidate_at=102)],poses=[(102,QUAD.copy())])
            monitor.journal.offer(scene(acid=True),102.5)
            monitor.journal.queue.join()
            monitor._restore_missing_baseline(a)
            self.assertIsNone(a['baseline_at'])
            self.assertIsNone(a['fresh_gate'])

    def test_missing_baseline_cannot_be_captured_after_candidate(self):
        with monitor_case() as (monitor, events):
            monitor.step(snap(100, held=1))
            active = monitor.active
            active['acid_candidate_events'] = [dict(candidate_at=101)]
            monitor._baseline(active, scene(acid=True), 102, QUAD)
            self.assertIsNone(active['baseline_at'])
            self.assertIsNone(active['fresh_gate'])
            self.assertEqual('AT_OR_AFTER_ACID_CANDIDATE',active['baseline_rejections'][-1]['reason'])

    def test_late_placement_before_detector_callback_preserves_early_anchor(self):
        with monitor_case() as (monitor,events):
            monitor.step(snap(100,held=1))
            a=monitor.active
            a['post_rub_contact_at']=100.1
            monitor._baseline(a,scene(),100.45,QUAD,source='POST_RUB_CONTACT_END')
            monitor._baseline(a,scene(acid=True),101,QUAD,source='JEWEL_PLACED_IN_TEST_BED',replace=True)
            self.assertEqual(100.45,a['baseline_at'])
            self.assertEqual('POST_RUB_CONTACT_END',a['baseline_source'])
            # The delayed model result belongs between those two source frames.
            a['possible_acid_events']=[dict(timestamp=100.6)]
            self.assertLess(a['baseline_at'],monitor._first_acid_candidate(a))

    def test_corner_hand_does_not_replace_anchor_with_later_whole_clear_frame(self):
        checks=BaselineHandChecks(lambda:FakeHands())
        self.addCleanup(checks.close)
        with monitor_case() as (monitor,events):
            monitor.enable_hand_baselines(checks)
            monitor.step(snap(100,held=1))
            a=monitor.active
            a['post_rub_contact_at']=100.1
            monitor._baseline(a,scene(),100.45,QUAD,source='POST_RUB_CONTACT_END')
            corner=np.zeros((256,256),bool);corner[:25,:25]=True
            a['baseline_hand_samples'][100.45]=completed(dict(status='OBSERVED',mask=corner))
            a['baseline_candidates']=[dict(timestamp=100.8,image=normalized(scene(acid=True),QUAD))]
            a['baseline_hand_samples'][100.8]=completed(dict(status='NO_HAND_OBSERVED',mask=~np.ones_like(corner)))
            monitor._update_baseline_visibility(a)
            self.assertEqual(100.45,a['baseline_at'])
            support=np.zeros_like(corner);support[90:150,90:150]=True
            self.assertIsNone(checks.reason(a['baseline_hand_samples'][100.45],support))

    def test_observed_rubbing_hits_do_not_poison_post_rub_comparison(self):
        active = dict(started=100, post_rub_contact_at=101,
            prebaseline_acid_checks=[dict(timestamp=100.8,detections=[dict(confidence=.52)])],
            possible_acid_events=[dict(timestamp=100.8)],post_rub_acid_candidate_at=100.8)
        self.assertIsNone(ContinuousMonitor._first_acid_candidate(active))
        active['possible_acid_events'].append(dict(timestamp=102))
        self.assertEqual(102,ContinuousMonitor._first_acid_candidate(active))
        active['jewel_placement_baseline_at']=103
        self.assertEqual(102,ContinuousMonitor._first_acid_candidate(active))

    def test_post_rub_capture_does_not_wait_for_whole_stone_clearance(self):
        with monitor_case() as (monitor, events):
            monitor.enable_geometry_manager()
            monitor.step(snap(98.5))
            for ts in (99,99.2,99.4):
                monitor.geometry_manager.observe(dict(timestamp=ts,bbox=(80,60,220,200),
                    confidence=.9,quad=QUAD,polygon=QUAD),ts,scene().shape,
                    alignment_revision=monitor.geometry_alignment_revision)
            monitor.step(snap(100,held=1))
            a=monitor.active
            monitor._contact(a,contact(100.1,confirmed=True))
            a['prebaseline_acid_checks']=[dict(timestamp=100.05,detections=[dict(confidence=.52)])]
            monitor.step(snap(100.45,held=1))
            self.assertIsNone(a['baseline_at'])
            for ts in (100.6,100.8):
                value=snap(ts,held=1);value['tracks'][0]['box']=(285,85,315,115)
                monitor.step(value)
            self.assertEqual('POST_RUB_JEWEL_DEPARTURE',a['baseline_source'])
            self.assertEqual(100.8,a['baseline_at'])
            self.assertEqual('UNKNOWN',monitor.surface_visibility['state'])
            self.assertTrue(monitor.journal.closed is False)

    def test_late_placement_cannot_replace_existing_pre_candidate_baseline(self):
        with monitor_case() as (monitor, events):
            monitor.step(snap(100, held=1))
            active = monitor.active
            monitor._baseline(active, scene(), 100.2, QUAD)
            before = active["fresh_gate"].baseline.copy()
            active["acid_candidate_events"] = [dict(candidate_at=101)]
            verifier = monitor._application_verifier(active)
            monitor._baseline(
                active,
                scene(acid=True),
                101.5,
                QUAD,
                source="JEWEL_PLACED_IN_TEST_BED",
                replace=True,
            )
            self.assertEqual(100.2, active["baseline_at"])
            self.assertIs(verifier, active["application_verifier"])
            np.testing.assert_array_equal(before, active["fresh_gate"].baseline)
            self.assertEqual(
                "AT_OR_AFTER_ACID_CANDIDATE",
                active["baseline_rejections"][-1]["reason"],
            )

    def test_placement_does_not_forget_pending_verification_candidate(self):
        with monitor_case() as (monitor, events):
            monitor.step(snap(100, held=1))
            active = monitor.active
            active["last_rub"] = 100.1
            active["acid_candidate_events"] = [dict(candidate_at=100.5)]
            active["jewel_placement_baseline_at"] = 101
            self.assertEqual(100.5, monitor._first_acid_candidate(active))

    def test_bounded_buffer_keeps_early_post_rub_frames_during_delayed_detection(self):
        active = dict(started=100, last_rub=101)
        for index in range(45):
            timestamp = 101.4 + index * 0.25
            ContinuousMonitor._buffer_baseline(active, scene(), QUAD, timestamp)
        self.assertLessEqual(len(active["baseline_candidates"]), 12)
        self.assertEqual(101.4, active["baseline_candidates"][0]["timestamp"])
        self.assertEqual(timestamp, active["baseline_candidates"][-1]["timestamp"])
        active["prebaseline_acid_checks"] = [
            dict(timestamp=103, detections=[dict(bbox=(1, 2, 3, 4))])
        ]
        ContinuousMonitor._buffer_baseline(
            active, scene(acid=True), QUAD, timestamp + 0.3
        )
        self.assertTrue(
            all(item["timestamp"] < 103 for item in active["baseline_candidates"])
        )

    def test_resumed_rubbing_discards_earlier_comparison_candidates(self):
        active = dict(started=100, last_rub=101)
        ContinuousMonitor._buffer_baseline(active, scene(), QUAD, 101.4)
        active["last_rub"] = 102
        ContinuousMonitor._buffer_baseline(active, scene(acid=True), QUAD, 102.4)
        self.assertEqual(
            [102.4], [item["timestamp"] for item in active["baseline_candidates"]]
        )

    def test_buffer_rejects_frames_after_first_candidate_and_stops_after_onset(self):
        active = dict(started=100, last_rub=100.1)
        ContinuousMonitor._buffer_baseline(active, scene(), QUAD, 100.5)
        active["acid_candidate_events"] = [dict(candidate_at=101)]
        ContinuousMonitor._buffer_baseline(active, scene(acid=True), QUAD, 101.2)
        self.assertEqual(
            [100.5], [item["timestamp"] for item in active["baseline_candidates"]]
        )
        active["acid_onset"] = 101
        ContinuousMonitor._buffer_baseline(active, scene(acid=True), QUAD, 102)
        self.assertEqual(1, len(active["baseline_candidates"]))
