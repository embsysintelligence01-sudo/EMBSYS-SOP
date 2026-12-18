import unittest
import numpy as np

from acid_test.openvino_detector import OpenVINOAcidDetector
from acid_test.runtime import DETECTOR_PATH, load_acid_detector


class OpenVINOAcidTests(unittest.TestCase):
    def test_class_filter_and_camera_coordinates(self):
        raw = np.zeros((1, 38, 3), np.float32)
        # Acid, stronger rubbed-mask class, and low-confidence acid.
        raw[0, :6, :] = np.array([[104, 200, 300], [156, 156, 156],
                                 [52, 52, 52], [52, 52, 52],
                                 [.7, .8, .2], [.1, .9, .1]])
        found = OpenVINOAcidDetector.postprocess(raw, (400, 800, 3), .52, 0, 104, .30)
        self.assertEqual(1, len(found))
        self.assertEqual((150, 50, 250, 150), found[0].bbox)
        self.assertAlmostEqual(.7, found[0].confidence)

    def test_single_class_decoder_does_not_compare_the_first_mask_coefficient(self):
        raw = np.zeros((1, 37, 1), np.float32)
        raw[0, :6, 0] = [320, 320, 160, 160, .7, .9]
        found = OpenVINOAcidDetector.postprocess(raw, (320, 640, 3), 1, 0, 160, .30)
        self.assertEqual((240, 80, 400, 240), found[0].bbox)
        self.assertAlmostEqual(.7, found[0].confidence)

    def test_active_stone_only_int8_session_runs_and_reuses_cpu_model(self):
        self.assertEqual('stoneonlyacid_int8', DETECTOR_PATH.parent.name)
        detector = load_acid_detector()
        session = detector.compiled
        for _ in range(2):
            found, elapsed = detector.predict(np.zeros((360, 640, 3), np.uint8), .30)
            self.assertEqual([], found)
            self.assertGreaterEqual(elapsed, 0)
        self.assertIs(session, detector.compiled)
        self.assertEqual({0: 'Acid'}, detector.names)
        self.assertTrue(detector.quantized)
        self.assertEqual(640, detector.input_size)
        self.assertEqual(64, len(detector.model_sha256))


if __name__ == '__main__':
    unittest.main()
