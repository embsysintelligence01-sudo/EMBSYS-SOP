"""Source negotiation and calibrated pixels across the three USB modes."""
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from engines.purity import tracker
from engines.purity.stone_geometry import segmentation_geometry
from shared.camera.resolution import REFERENCE_SIZE, RESOLUTIONS, pixel_scale, project_points


class CameraResolutionTests(unittest.TestCase):
    def test_usb_source_requested_before_read_and_actual_frame_is_reported(self):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = (True, np.zeros((1080,1920,3), np.uint8))
        cap.get.return_value = 30
        captured = []
        grabber = tracker.RTSPGrabber(0, dict(resolution='1280x720', antiflicker=None))
        grabber.on_format = lambda mode: captured.append(mode)
        grabber.on_frame = lambda image,timestamp: (captured.append(image.shape), grabber.stop())
        with patch.object(tracker.cv2, 'VideoCapture', return_value=cap), patch.object(tracker.time, 'sleep'):
            grabber.run()
        cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        width_call = cap.mock_calls.index(call.set(cv2.CAP_PROP_FRAME_WIDTH, 1280))
        self.assertLess(width_call, cap.mock_calls.index(call.read()))
        self.assertEqual('1280x720', captured[0]['requested'])
        self.assertEqual((1920,1080), captured[0]['actual_size'])
        self.assertEqual((1080,1920,3), captured[1])

    def test_a_running_purity_session_does_not_mix_source_dimensions(self):
        cap = Mock()
        cap.isOpened.return_value = True
        correct = np.zeros((720,1280,3),np.uint8)
        wrong = np.zeros((1080,1920,3),np.uint8)
        cap.read.side_effect = [(True,correct),(True,wrong),(True,correct)]
        cap.get.return_value = 30
        grabber = tracker.RTSPGrabber(0, dict(resolution='1280x720', antiflicker=None))
        grabber.lock_resolution = True
        accepted = []

        def record(image, _):
            accepted.append(image.shape)
            if len(accepted) == 2:
                grabber.stop()

        grabber.on_frame = record
        with patch.object(tracker.cv2,'VideoCapture',return_value=cap), patch.object(tracker.time,'sleep'):
            grabber.run()
        self.assertEqual([correct.shape,correct.shape], accepted)

    def test_bench_stone_and_test_coordinates_track_actual_camera_pixels(self):
        roi = [[330,40],[2280,40],[2280,1399],[330,1399]]
        stone = [[1000,700],[1400,700],[1400,1100],[1000,1100]]
        placement = [[950,650],[1450,650],[1450,1150],[950,1150]]
        worker = tracker.Worker(0, roi, stone, test_pts=placement, visualization=False,
                                continuous=True, calibration_size=REFERENCE_SIZE)
        model = Mock()
        model.predict.return_value = [Mock(boxes=[])]
        for size in RESOLUTIONS.values():
            with self.subTest(size=size):
                worker._set_source_geometry(size)
                self.assertEqual(pixel_scale(size[::-1]), worker.camera_scale)
                np.testing.assert_array_equal(worker.roi[:,0], project_points(roi, REFERENCE_SIZE, size))
                np.testing.assert_array_equal(worker.test_roi[:,0], project_points(placement, REFERENCE_SIZE, size))
                x1,y1,x2,y2 = worker.stone_drawn
                mask = np.zeros(size[::-1], np.uint8)
                mask[y1:y2,x1:x2] = 255
                quad, _ = segmentation_geometry(mask, worker.stone_drawn)
                self.assertIsNotNone(quad)
                mapped_back = project_points(quad, size, REFERENCE_SIZE)
                np.testing.assert_allclose(mapped_back, stone, atol=3)
                worker.detect(model, np.zeros((*size[::-1],3), np.uint8), worker.roi)
                self.assertEqual(tracker.IMGSZ, model.predict.call_args.kwargs['imgsz'])
                self.assertEqual(tracker.CONF, model.predict.call_args.kwargs['conf'])
                shift = 79*worker.camera_scale
                track = Mock(pos=np.array([0.,0.]), last_seen=100)
                track.predicted.return_value = np.array([0.,0.])
                self.assertTrue(worker.gate_dist(track, Mock(c=np.array([shift,0.])),100)[1])


if __name__ == '__main__':
    unittest.main()
