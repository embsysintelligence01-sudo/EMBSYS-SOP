"""Fallback pictures illustrate a cycle without confirming rubbing or identity."""
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import numpy as np
from engines.purity.image_fallbacks import capture_clear_stone


class ClearStonePhotoTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.full((40,40,3),80,np.uint8)
        self.quad=np.float32([[0,0],[39,0],[39,39],[0,39]])
        self.attempt=dict(id='cycle',jewel_id=None,started=100.,directory='test',
                          rubbing_status='UNCONFIRMED',mask=None,acid_onset=None)
        self.future=Future()
        self.monitor=SimpleNamespace(baseline_hands=SimpleNamespace(request=Mock(side_effect=lambda *args:self.future)),
            _baseline=Mock(),_install_validated_comparison=Mock(),
            _first_acid_candidate=Mock(return_value=None),_picture=Mock(return_value='clear.jpg'),
            _stone_picture=lambda image,quad:image.copy(),emit=Mock())

    def observe(self, timestamp=100.2, tracks=()):
        capture_clear_stone(self.monitor,self.attempt,self.frame,self.quad,timestamp,tracks)

    def finish(self, hand=False, status='NO_HAND_OBSERVED', timestamp=100.2):
        self.future.set_result(dict(status=status,mask=np.full((256,256),hand,bool)))
        self.future=Future()
        self.observe(timestamp+.2)

    def clear_sequence(self):
        self.observe()
        for ts in (100.2,100.4,100.6):
            self.finish(timestamp=ts)

    def test_clear_photo_is_saved_without_confirming_rub_or_identity(self):
        self.clear_sequence()
        self.assertEqual('clear.jpg',self.attempt['clear_stone_image'])
        self.assertAlmostEqual(100.6,self.attempt['clear_stone_timestamp'])
        self.monitor._baseline.assert_called_once()
        self.assertEqual('UNCONFIRMED',self.attempt['rubbing_status'])
        self.assertIsNone(self.attempt['jewel_id'])
        self.assertFalse(self.monitor.emit.call_args.kwargs['confirmed'])
        self.assertEqual('Rub mark not confirmed',self.monitor.emit.call_args.kwargs['label'])

    def test_obstructed_and_failed_hand_checks_do_not_create_clear_photos(self):
        for hand,status in ((True,'OBSERVED'),(False,'UNAVAILABLE')):
            with self.subTest(status=status):
                self.setUp();self.observe();self.finish(hand,status)
                self.assertNotIn('clear_stone_image',self.attempt)

    def test_delayed_acid_candidate_discards_later_photo(self):
        self.clear_sequence()
        self.monitor._first_acid_candidate.return_value=100.1
        self.observe(100.6)
        self.assertNotIn('clear_stone_image',self.attempt)
        self.assertIsNone(self.monitor.emit.call_args.kwargs['photo'])

    def test_contact_after_source_frame_prevents_stale_photo(self):
        self.observe()
        self.attempt['last_contact_ts']=100.3
        self.finish()
        self.assertNotIn('clear_stone_image',self.attempt)

    def test_single_negative_hand_result_is_insufficient(self):
        self.observe()
        self.finish()
        self.monitor._baseline.assert_not_called()
        self.monitor._picture.assert_not_called()

    def test_partial_finger_is_rejected_even_when_landmarks_miss(self):
        self.frame[12:30, 4:32] = (70, 112, 172)
        self.clear_sequence()
        self.assertEqual('PARTIAL_HAND_OVER_STONE',self.attempt['stone_clearance_status'])
        self.monitor._picture.assert_not_called()

    def test_early_acid_during_clearance_cannot_become_baseline(self):
        self.attempt['possible_acid_events']=[dict(timestamp=100.5,baseline_cutoff_eligible=True)]
        self.clear_sequence()
        self.monitor._baseline.assert_not_called()
        self.monitor._picture.assert_not_called()

    def test_pending_hand_check_does_not_block_capture_loop(self):
        self.observe();self.observe(100.4)
        self.monitor._picture.assert_not_called()
        self.assertEqual(1,self.monitor.baseline_hands.request.call_count)

    def test_fresh_associated_jewel_on_stone_prevents_fallback(self):
        self.attempt['jewel_id']=1
        self.observe(tracks=[dict(id=1,box=(10,10,20,20),det_seen=100.2)])
        self.monitor.baseline_hands.request.assert_not_called()

    def test_verified_mask_keeps_its_image(self):
        self.attempt['mask']={'verified':True}
        self.clear_sequence()
        self.monitor._baseline.assert_called_once()
        self.monitor._picture.assert_not_called()


if __name__=='__main__':unittest.main()
