"""Developer-mode defaults, controls, and shared landmark ownership."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import tempfile
from pathlib import Path
import json

import numpy as np
import packet_app
from PyQt5 import QtWidgets
from engines.sealing.workflow import MainWindow, PacketWorker
from engines.sealing.landmark_transfer import MODES
from engines.sealing.landmark_transfer import LandmarkTransfer
from engines.sealing.strip_verification import PackingFlow
from engines.sealing.packet_detection import LandmarkHands
from test_landmark_transfer import hand, gold


class TriggerModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_dropdown_defaults_to_original_and_is_locked_through_export(self):
        window = MainWindow(auto_connect=False)
        self.addCleanup(window.close)
        self.assertEqual(tuple(window.trigger_selector.itemText(i) for i in range(4)), MODES)
        self.assertEqual(window.trigger_selector.currentText(), 'Current Logic')
        window.trigger_selector.setCurrentText('Compare Only')
        worker = Mock(flow=None)
        worker.isRunning.return_value = False
        with patch('engines.sealing.workflow.PacketWorker', return_value=worker):
            window.connect_camera()
        self.assertEqual(worker.trigger_mode, 'Compare Only')
        self.assertFalse(window.trigger_selector.isEnabled())
        window.worker_finished()
        self.assertTrue(window.trigger_selector.isEnabled())

    def test_production_worker_defaults_to_original_implementation(self):
        worker = PacketWorker(0, [(0, 0), (100, 0), (100, 100)])
        self.assertEqual(worker.trigger_mode, 'Current Logic')
        self.assertIsNone(worker.landmark_transfer)
        with self.assertRaises(ValueError):
            PacketWorker(0, [], trigger_mode='unknown')

    def test_clearance_and_trigger_share_the_same_single_landmark_pass(self):
        detector = LandmarkHands.__new__(LandmarkHands)
        detector.last_ms = -1
        h = hand(100)
        h.box, h.scale = (50, 100, 160, 270), 60.
        detector.detector = Mock()
        detector.detector.detect.return_value = [h]
        frame = np.zeros((400, 600, 3), np.uint8)
        masks = detector.detect(frame)
        detector.detector.detect.assert_called_once()
        self.assertIs(detector.observations[0], h)
        self.assertEqual(masks[0].mask.shape, frame.shape[:2])

    def test_gallery_failure_keeps_provisional_recording_and_does_not_abort_sealing(self):
        frame = np.full((400, 600, 3), 240, np.uint8)
        d = gold(60, jid=None)
        track = SimpleNamespace(id=1, pos=d.c, box=d.box, det_mask=d.mask,
            det_origin=d.origin, det_seen=99., state='OCCLUDED')
        gallery = Mock(ready=True)
        gallery.decide.side_effect = RuntimeError('gallery unavailable')
        tracker = SimpleNamespace(tracks=[track], uncertain_ids={1}, continuous_identity={1:False},
            raw_detections=[d], raw_timestamp=100., id_model=gallery,
            roi=np.array([[0,0],[599,0],[599,399],[0,399]], np.float32))
        models = SimpleNamespace(last_hand_observations=(hand(60),), last_hand_frame_id=id(frame))
        with tempfile.TemporaryDirectory() as tmp:
            worker = SimpleNamespace(landmark_transfer=LandmarkTransfer(), tracker=tracker,
                flow=PackingFlow([1]), trigger_mode='Enhanced Landmark Transfer Logic', directory=Path(tmp))
            recorder = Mock()
            PacketWorker._observe_landmark_transfer(worker, frame, 100., None, models, recorder, Path(tmp))
            recorder.enabled.set.assert_called_once()
            self.assertFalse(worker.flow.sealed)
            self.assertTrue(worker.flow.packet_started)
            gallery.decide.assert_called_once()
            row = json.loads((Path(tmp)/'transfer_diagnostics.jsonl').read_text())
            self.assertEqual(row['gallery_queries'], 1)
            self.assertIn('gallery unavailable', row['gallery_errors'])
            self.assertTrue(all(e.identity == 'PENDING' for e in worker.landmark_transfer.episodes))


if __name__ == '__main__':
    unittest.main()
