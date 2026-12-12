import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest

import numpy as np

from engines.purity.deferred_classification import AFTER_STOP, IDLE, DeferredClassification


class DeferredClassificationTests(unittest.TestCase):
    def setUp(self):
        self.inputs = np.zeros((3, 224, 224, 3), np.uint8)
        self.calls = []
        self.results = []

    def infer(self, triplet, ms, model):
        self.calls.append((triplet.copy(), model))
        return {'prediction': 'gold_22k', 'inference_calls': 1, 'inference_ms': 8, 'preprocessing_ms': ms}

    def test_after_stop_persists_and_resumes_exact_inputs(self):
        with TemporaryDirectory() as directory:
            model = {'path': '/model.onnx', 'sha256': 'original'}
            queue = DeferredClassification(directory, AFTER_STOP, self.infer, self.results.append, model=model)
            record = dict(cycle_id='cycle-1', jewel_id=4, classification_status='PENDING_CLASSIFICATION')
            queue.submit(record, [(None, self.inputs, 3)])
            self.assertEqual([], self.calls)
            persisted = json.loads(next(Path(directory).rglob('*.json')).read_text())
            self.assertEqual(4, persisted['record']['jewel_id'])
            resumed = DeferredClassification(directory, AFTER_STOP, self.infer, self.results.append)
            resumed.finish()
            self.assertEqual(1, len(self.calls))
            np.testing.assert_array_equal(self.inputs, self.calls[0][0])
            self.assertEqual(model, self.calls[0][1])
            self.assertEqual('gold_22k', self.results[0]['prediction']['prediction'])
            self.assertFalse(list(Path(directory).rglob('*.npy')))

    def test_publication_retry_does_not_repeat_inference(self):
        with TemporaryDirectory() as directory:
            def unavailable(record):
                raise OSError('report service unavailable')

            queue = DeferredClassification(directory, AFTER_STOP, self.infer, unavailable)
            queue.submit(dict(cycle_id='retry', jewel_id=1), [(None, self.inputs, 2)])
            with self.assertRaises(OSError):
                queue.finish()
            DeferredClassification(directory, AFTER_STOP, self.infer, self.results.append).finish()
            self.assertEqual(1, len(self.calls))
            self.assertAlmostEqual(.010, self.results[0]['performance_timings']['classification_seconds'])

    def test_one_inference_for_identical_regional_and_primary_inputs(self):
        with TemporaryDirectory() as directory:
            record = dict(cycle_id='compare', jewel_id=5, multi_region=dict(
                acid_tests=[dict(acid_test_id='A1', application_at=1,
                                 classification_status='PENDING_CLASSIFICATION')],
                untested_rub_ids=[]))
            queue = DeferredClassification(directory, AFTER_STOP, self.infer, self.results.append)
            queue.submit(record, [('A1', self.inputs, 0), (None, self.inputs, 0)])
            queue.finish()
            self.assertEqual(1, len(self.calls))
            self.assertEqual(1, self.results[0]['multi_region']['acid_tests'][0]['prediction']['inference_calls'])
            self.assertEqual(0, self.results[0]['prediction']['inference_calls'])

    def test_idle_queue_waits_for_headroom(self):
        with TemporaryDirectory() as directory:
            idle, published = threading.Event(), threading.Event()
            def publish(result):
                self.results.append(result)
                published.set()

            queue = DeferredClassification(directory, IDLE, self.infer, publish, idle.is_set)
            self.addCleanup(queue.finish)
            queue.submit(dict(cycle_id='idle', jewel_id=2), [(None, self.inputs, 0)])
            self.assertFalse(published.wait(.15))
            self.assertEqual([], self.calls)
            idle.set()
            queue.wake.set()
            self.assertTrue(published.wait(2))
            queue.finish()
            self.assertEqual(1, len(self.calls))


if __name__ == '__main__':
    unittest.main()
