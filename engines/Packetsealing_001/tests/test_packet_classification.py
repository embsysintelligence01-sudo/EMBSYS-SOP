"""Five-class inference and occlusion-aware sealing behavior."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from engines.sealing.packet_classification import PacketClassifier, StablePacketState
from standalone.flow import PackingFlow


class PacketClassificationTests(unittest.TestCase):
    def classifier(self, root, values, labels=None):
        node = helper.make_node('Constant', [], ['logits'],
            value=numpy_helper.from_array(np.asarray([values], np.float32)))
        graph = helper.make_graph([node], 'fixture', [
            helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 320, 320])], [
            helper.make_tensor_value_info('logits', TensorProto.FLOAT, [1, 5])])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=9),
                  str(root / 'fixture.onnx'))
        (root / 'classes.json').write_text(json.dumps(labels or [
            'Back%20Side', 'Mouth%20Open', 'Strip%20Present', 'Strip%20hidden', 'sealed']))
        return PacketClassifier(root / 'fixture.onnx')

    def test_label_order_and_url_decoding_follow_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            classifier = self.classifier(Path(tmp), [10., 0., 0., 0., 0.], [
                'sealed', 'Strip%20hidden', 'Back%20Side', 'Mouth%20Open', 'Strip%20Present'])
            self.assertTrue(classifier.ready, classifier.info)
            result = classifier.classify(np.full((100, 180, 3), 180, np.uint8),
                                         SimpleNamespace(box=(0, 0, 180, 100)))
            self.assertEqual(result['status'], 'sealed')
            self.assertGreater(result['confidence'], .99)

    def test_uncertain_or_invalid_camera_frames_never_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            classifier = self.classifier(Path(tmp), [0.]*5)
            frame = np.full((100, 180, 3), 180, np.uint8)
            self.assertEqual(classifier.classify(frame, None)['status'], 'unclear')
            self.assertEqual(classifier.classify(frame, SimpleNamespace(box=(0, 0, 20, 20)))['status'], 'unclear')
            self.assertEqual(classifier.classify(frame, SimpleNamespace(box=(0, 0, 180, 100)))['status'], 'unclear')
            self.assertFalse(classifier.classify(None)['evidence_fresh'])
            self.assertFalse(classifier.classify(np.zeros((10, 10, 3), np.uint8))['evidence_fresh'])

    def test_full_frame_classification_does_not_require_or_crop_bag(self):
        with tempfile.TemporaryDirectory() as tmp:
            classifier = self.classifier(Path(tmp), [0., 0., 0., 0., 10.])
            frame = np.zeros((120, 240, 3), np.uint8)
            frame[:, :120] = (20, 100, 240)
            expected = classifier.preprocess(frame)
            from unittest.mock import patch
            with patch.object(classifier.session, 'run', wraps=classifier.session.run) as run:
                for bag in (None, SimpleNamespace(box=(0, 0, 10, 10)), SimpleNamespace(box=(120, 0, 240, 120))):
                    result = classifier.classify(frame, bag)
                    self.assertEqual(result['status'], 'sealed')
                    self.assertEqual(result['input_scope'], 'full_frame')
                    np.testing.assert_array_equal(run.call_args.args[1]['images'], expected)

    def test_first_frame_duplicate_and_long_gap_cannot_supply_fresh_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            classifier = self.classifier(Path(tmp), [0., 0., 0., 0., 10.])
            frame = np.zeros((100, 100, 3), np.uint8)
            first = classifier.classify(frame, timestamp=100.)
            self.assertEqual(first['status'], 'sealed')
            self.assertFalse(first['evidence_fresh'])
            self.assertEqual(first['display_status'], 'pending')
            self.assertFalse(classifier.classify(frame, timestamp=100.)['evidence_fresh'])
            self.assertFalse(classifier.classify(frame, timestamp=100.3)['evidence_fresh'])
            self.assertTrue(classifier.classify(frame, timestamp=100.6)['evidence_fresh'])
            after_gap = classifier.classify(frame, timestamp=104.)
            self.assertFalse(after_gap['evidence_fresh'])
            self.assertEqual(after_gap['display_status'], 'pending')

    def tracker(self, **changes):
        config = json.loads((Path(__file__).resolve().parents[3]/'configs/sealing_classifier.json').read_text())
        config.update(changes)
        return StablePacketState(['back_side', 'mouth_open', 'strip_present', 'strip_hidden', 'sealed'], config)

    def test_motion_holds_display_but_never_returns_fresh_sealed_evidence(self):
        tracker = self.tracker()
        sealed = np.array([.01, .01, .01, .01, .96])
        for _ in range(3):
            result = tracker.update(sealed, 'sealed', 0.)
        self.assertTrue(result['evidence_fresh'])
        held = tracker.update(np.array([.96, .01, .01, .01, .01]), 'back_side', 20.)
        self.assertEqual(held['display_status'], 'sealed')
        self.assertTrue(held['display_held'])
        self.assertFalse(held['evidence_fresh'])
        for _ in range(2):
            self.assertFalse(tracker.update(sealed, 'sealed', 0.)['evidence_fresh'])
        for _ in range(2):
            self.assertFalse(tracker.update(sealed, 'sealed', 0.)['evidence_fresh'])
        self.assertTrue(tracker.update(sealed, 'sealed', 0.)['evidence_fresh'])

    def test_switch_confidence_is_configurable_separately_from_raw_acceptance(self):
        tracker = self.tracker(switch_confidence=.62, switch_margin=.14)
        moderate = np.array([.2, .15, .15, .1, .4])
        for _ in range(5):
            result = tracker.update(moderate, 'sealed', 0.)
            self.assertFalse(result['evidence_fresh'])
        for _ in range(10):
            result = tracker.update(np.array([.01, .01, .01, .01, .96]), 'sealed', 0.)
        self.assertTrue(result['evidence_fresh'])
        self.assertEqual(result['display_status'], 'sealed')

    def test_backside_blocks_absence_even_when_smoothed_display_still_says_sealed(self):
        flow = PackingFlow([])
        self.step(flow, 100., 'strip_present', strip='present')
        for i in range(6):
            state = dict(status='back_side', confidence=.98, display_status='sealed',
                         display_held=True, evidence_fresh=False, input_scope='full_frame')
            self.step(flow, 100.3+i*.3, 'back_side', packet_state=state)
        self.assertFalse(flow.sealed)
        self.assertFalse(flow.strip_removed)
        self.assertEqual(flow.strip_absent_hits, 0)

    def test_held_sealed_predictions_never_accumulate_confirmation_votes(self):
        flow = PackingFlow([])
        for i in range(10):
            state = dict(status='sealed', confidence=.98, display_status='sealed',
                         display_held=True, evidence_fresh=False, input_scope='full_frame')
            self.step(flow, 100+i*.3, 'sealed', hands_clear=False, packet_state=state)
        self.assertEqual(flow.classifier_hits, 0)
        self.assertFalse(flow.sealed)

    def test_missing_model_and_nonfinite_outputs_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(PacketClassifier(root/'missing.onnx').ready)
            classifier = self.classifier(root, [float('nan'), 0., 0., 0., 0.])
            result = classifier.classify(np.zeros((100, 100, 3), np.uint8), SimpleNamespace(box=(0, 0, 100, 100)))
            self.assertEqual(result['status'], 'model_error')

    def test_top_class_above_25_percent_passes_without_old_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            classifier = self.classifier(Path(tmp), np.log([.24, .20, .16, .14, .26]))
            self.assertTrue(classifier.ready, classifier.info)
            result = classifier.classify(np.zeros((100, 100, 3), np.uint8),
                                         SimpleNamespace(box=(0, 0, 100, 100)))
            self.assertEqual(result['status'], 'sealed')
            self.assertAlmostEqual(result['confidence'], .26, places=5)
            self.assertEqual(result['threshold'], .25)

    def step(self, flow, t, state, **kwargs):
        args = dict(packet_ok=True, packet_context_ok=True, hands_clear=True,
                    strip='absent', packet_stationary=True, removal_ready=True,
                    packet_state=dict(status=state, confidence=.98))
        args.update(kwargs)
        flow.update(t, {}, **args)

    def test_sealed_with_hands_needs_five_fresh_observations_over_one_second(self):
        flow = PackingFlow([])
        for i in range(4):
            self.step(flow, 100+i*.3, 'sealed', hands_clear=False, strip='present')
            self.assertFalse(flow.sealed)
        self.step(flow, 101.2, 'sealed', hands_clear=False, strip='present')
        self.assertTrue(flow.sealed)
        self.assertEqual(flow.sealing_method, 'classifier_confirmed')
        self.assertFalse(flow.strip_removed)
        self.assertFalse(flow.classifier_confirmation['hands_clear'])
        self.assertEqual(flow.sealed_at, 101.2)
        self.step(flow, 102., 'back_side')
        self.assertTrue(flow.sealed)

    def test_hidden_backside_open_uncertain_or_errors_never_count_absence(self):
        for view in ('back_side', 'strip_hidden', 'mouth_open', 'unclear', 'model_error', 'packet_missing'):
            with self.subTest(view=view):
                flow = PackingFlow([])
                self.step(flow, 100., 'strip_present', strip='present')
                for i in range(10):
                    self.step(flow, 100.3+i*.3, view)
                self.assertFalse(flow.sealed)
                self.assertFalse(flow.strip_removed)
                self.assertEqual(flow.strip_absent_hits, 0)
                self.assertEqual(flow.sealing_diagnostic['blocker'], view)

    def test_hidden_view_or_gap_resets_classifier_votes(self):
        for state, pause in [('strip_hidden', .3), ('sealed', 1.5)]:
            flow = PackingFlow([])
            for i in range(4):
                self.step(flow, 100+i*.3, 'sealed', hands_clear=False)
            self.step(flow, 100.9+pause, state, hands_clear=False)
            self.assertFalse(flow.sealed)
            self.assertLess(flow.classifier_hits, 5)

    def test_clear_hands_strip_present_vetoes_classifier_sealed(self):
        flow = PackingFlow([])
        for i in range(10):
            self.step(flow, 100+i*.3, 'sealed', strip='present')
        self.assertFalse(flow.sealed)
        self.assertEqual(flow.classifier_hits, 0)

    def test_clear_visible_strip_removal_can_still_confirm(self):
        flow = PackingFlow([])
        self.step(flow, 100., 'strip_present', strip='present')
        for i in range(5):
            self.step(flow, 100.3+i*.3, 'sealed')
        self.assertTrue(flow.sealed)
        self.assertTrue(flow.strip_removed)
        self.assertEqual(flow.sealing_method, 'strip_removal_inferred')


if __name__ == '__main__':
    unittest.main()
