"""Observed departure, camera delays and resumed rubbing are separate events."""
import unittest
import numpy as np
from engines.purity.rub_completion import observe_departure
from engines.purity.stone_geometry import StoneGeometryManager, rectangle
from test_sop_revision import monitor_case, snap, contact
from test_continuous_testing import scene, QUAD, STONE


def observation(ts, box=(285, 85, 315, 115), identity=1):
    return dict(timestamp=ts, tracks=[dict(id=identity, det_seen=ts, box=box, in_hand=True)])


class DepartureTests(unittest.TestCase):
    def attempt(self):
        return dict(jewel_id=1, post_rub_contact_at=100, departure_required=True)

    def test_gaps_hidden_hands_and_missing_jewel_do_not_prove_completion(self):
        a=self.attempt()
        for ts in (100.3,101,103):
            self.assertIsNone(observe_departure(a,dict(timestamp=ts,tracks=[]),STONE))
        inside=(120,100,150,140)
        for ts in (104,104.2):
            self.assertIsNone(observe_departure(a,observation(ts,inside),STONE))

    def test_two_fresh_outside_observations_allow_a_held_jewel_departure(self):
        a=self.attempt()
        self.assertIsNone(observe_departure(a,observation(100.2),STONE))
        event=observe_departure(a,observation(100.4),STONE)
        self.assertEqual('FRESH_JEWEL_DETECTIONS_OUTSIDE_STONE',event['evidence'])
        self.assertTrue(event['in_hand'])
        self.assertEqual(100.2,event['first_observed_at'])

    def test_repeated_stale_and_partially_overlapping_boxes_are_not_departures(self):
        a=self.attempt()
        sample=observation(100.2)
        self.assertIsNone(observe_departure(a,sample,STONE))
        self.assertIsNone(observe_departure(a,sample,STONE))
        sample['timestamp']=104
        self.assertIsNone(observe_departure(a,sample,STONE))
        for ts in (105,105.2):
            self.assertIsNone(observe_departure(a,observation(ts,(200,100,240,130)),STONE))

    def test_slow_fresh_inference_can_supply_two_positive_observations(self):
        a=self.attempt()
        first=observation(100.2);first['timestamp']=101.2
        second=observation(101.2);second['timestamp']=102.2
        self.assertIsNone(observe_departure(a,first,STONE))
        self.assertIsNotNone(observe_departure(a,second,STONE))

    def test_unrelated_or_anonymous_jewels_do_not_supply_an_identity(self):
        a=self.attempt()
        for ts in (100.2,100.4):
            self.assertIsNone(observe_departure(a,observation(ts,identity=2),STONE))
        a['jewel_id']=None
        for ts in (100.6,100.8):
            self.assertIsNone(observe_departure(a,observation(ts,identity=2),STONE))
        self.assertIsNone(observe_departure(a,observation(101,identity=2),STONE,candidate_id=2))
        result=observe_departure(a,observation(101.2,identity=2),STONE,candidate_id=2)
        self.assertEqual('PROVISIONAL_PICKUP_CANDIDATE',result['association'])
        self.assertIsNone(a['jewel_id'])


class ProductionContactTests(unittest.TestCase):
    def test_mask_baseline_and_clearance_do_not_close_contact_tracking(self):
        with monitor_case() as (m,events):
            m.step(snap(100,held=1));a=m.active
            a['departure_required']=True
            m._close_contact(a,100.2,'NEW_MASK_CONFIRMED')
            self.assertIsNone(a['contact_closed_at'])
            a['mask']={'unverified_test_placeholder':True}
            m._contact(a,contact(100.4,confirmed=False))
            self.assertEqual(100.4,a['last_contact_ts'])
            m._baseline(a,scene(),101,QUAD,source='VERIFIED_RUBBED_MASK_FRAME')
            self.assertIsNone(a['baseline_at'])
            self.assertFalse(m.journal.closed)

    def test_resumed_contact_invalidates_comparison_without_stopping_recording(self):
        with monitor_case() as (m,events):
            m.step(snap(100,held=1));a=m.active
            a.update(departure_required=True,post_rub_at=100.3,
                     rub_departure=dict(first_observed_at=100.3,confirmed_at=100.4))
            m._baseline(a,scene(),100.5,QUAD,source='POST_RUB_JEWEL_DEPARTURE')
            image=a['baseline_start_image']
            m._contact(a,contact(101,confirmed=False))
            self.assertIsNone(a['baseline_at'])
            self.assertIsNone(a['post_rub_at'])
            self.assertEqual(image,a['baseline_invalidations'][0]['image'])
            self.assertFalse(m.journal.closed)
            m._contact(a,contact(101.5,confirmed=False))
            self.assertEqual(101.5,a['last_contact_ts'])
            a['post_rub_at']=101.6
            m._baseline(a,scene(),101.7,QUAD,source='POST_RUB_JEWEL_DEPARTURE')
            a['acid_onset']=102
            m._contact(a,contact(101.9,confirmed=False))  # Delayed result after application was locked.
            self.assertEqual(101.7,a['baseline_at'])

    def test_precandidate_recording_buffer_waits_for_departure_not_a_gap(self):
        from continuous_testing import ContinuousMonitor
        a=dict(started=100,last_rub=100,departure_required=True)
        ContinuousMonitor._buffer_baseline(a,scene(),QUAD,103)
        self.assertFalse(a.get('baseline_candidates'))
        a['post_rub_at']=104
        ContinuousMonitor._buffer_baseline(a,scene(),QUAD,104)
        self.assertEqual(104,a['baseline_candidates'][0]['timestamp'])


class RelocationTests(unittest.TestCase):
    def test_hand_deformed_boxes_or_segmentation_cannot_confirm_relocation(self):
        for deformation in ('box_only','extended_quad','missing_quad'):
            m=StoneGeometryManager()
            for ts in (1,1.2,1.4):
                m.observe(dict(timestamp=ts,bbox=STONE,quad=rectangle(STONE),confidence=.9),ts,scene().shape)
            old=m.geometry['bbox'].copy();revision=m.revision
            box=(80,60,220,270)
            quad=rectangle(STONE) if deformation=='box_only' else rectangle(box) if deformation=='extended_quad' else None
            for ts in (2,2.2,2.4,2.6,2.8):
                self.assertFalse(m.observe(dict(timestamp=ts,bbox=box,quad=quad,confidence=.9),ts,scene().shape))
            np.testing.assert_array_equal(old,m.geometry['bbox'])
            self.assertEqual(revision,m.revision)
            for ts in (3,3.2,3.4,3.6,3.8):
                moved=(180,60,320,200)
                m.observe(dict(timestamp=ts,bbox=moved,quad=rectangle(moved),confidence=.9),ts,scene().shape)
            self.assertGreater(m.revision,revision)
