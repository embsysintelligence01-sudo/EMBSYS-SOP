import threading
import time
import unittest

from shared.inference.resources import (
    InferenceResources, RESOURCE_MODES, _Admission, native_budget, native_threads,
    recovery_context,
)


class ResourceTests(unittest.TestCase):
    def test_budget_and_resource_contexts_restore_thread_defaults(self):
        for index, expected in ((0, 2), (1, 1), (2, 2), (3, 1)):
            with native_budget(RESOURCE_MODES[index]):
                self.assertEqual(expected, native_threads(2))
        self.assertEqual(2, native_threads(2))

    def test_nested_identity_and_recovery_are_profiled_without_second_admission(self):
        resources = InferenceResources(RESOURCE_MODES[3])
        with resources.slot('identity'):
            with resources.slot('identity_embedding'):
                self.assertEqual(1, native_threads(2))
        with recovery_context(), resources.measure('recovery'):
            with resources.slot('rubbed_mark'):
                pass
        resources.note_frame(.123)
        resources.count('expired_gold')
        result = resources.snapshot()
        self.assertEqual({'identity', 'identity_embedding', 'recovery', 'recovery_mark'}, set(result['tasks']))
        self.assertEqual(123, result['p95_frame_age_ms'])
        self.assertEqual({'expired_gold': 1}, result['counters'])

    def test_queued_grip_has_priority_over_background_inference(self):
        admission = _Admission(capacity=4)
        order = []

        def run(priority, name):
            with admission.claim(priority, 4, reorder=True):
                order.append(name)

        with admission.claim(0, 4, reorder=True):
            background = threading.Thread(target=run, args=(3, 'recovery'), daemon=True)
            grip = threading.Thread(target=run, args=(0, 'grip'), daemon=True)
            background.start()
            grip.start()
            deadline = time.monotonic() + 1
            while len(admission.waiting) < 2 and time.monotonic() < deadline:
                time.sleep(.001)
            self.assertEqual(2, len(admission.waiting))
        background.join(1)
        grip.join(1)
        self.assertEqual(['grip', 'recovery'], order)

    def test_priority_keeps_capacity_for_live_gold_under_verification_load(self):
        admission = _Admission(capacity=6)
        queued = threading.Event()
        ran = threading.Event()

        def verification():
            queued.set()
            with admission.claim(1, 2, reorder=True):
                ran.set()

        with admission.claim(2, 4, reorder=True):
            other = threading.Thread(target=verification, daemon=True)
            other.start()
            self.assertTrue(queued.wait(1))
            with admission.claim(0, 2, reorder=True):
                self.assertFalse(ran.is_set())
        other.join(1)
        self.assertTrue(ran.is_set())


if __name__ == '__main__':
    unittest.main()
