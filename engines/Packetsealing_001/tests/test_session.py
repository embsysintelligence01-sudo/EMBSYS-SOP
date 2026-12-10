"""Real coordinator/recorder/exporter with controlled gold and bag observations."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packet_app
import jewel_tracker_5 as original
import numpy as np

from standalone.app import PacketWorker
from standalone.evidence import Recorder
from standalone.models import Detection
from standalone.flow import INSIDE, PICKED, AT_PACKET
from standalone.tracking import TrackingBridge
from standalone.packet_opening import PacketOpening
from standalone.gold_transfer import GoldTransfer


class SessionTests(unittest.TestCase):
    def test_testing_handoff_runs_through_sealing_and_number_export(self):
        self.run_session(testing_handoff=True)

    def test_automatic_pickup_before_bag_then_overlap_disappearance_and_seal(self):
        self.run_session()

    def test_strip_absence_waits_for_bag_detection_to_return(self):
        self.run_session(drop_bag_after_baseline=True)

    def test_packet_classifier_observation_reaches_ui_and_export(self):
        self.run_session(with_classifier=True)

    def test_strip_starts_sealing_and_ocr_despite_unconfirmed_placement(self):
        self.run_session(missing_placement=True)

    def test_classifier_confirms_sealed_with_hand_and_early_number(self):
        self.run_session(sealed_with_hands=True)

    def test_stop_on_hidden_strip_exports_incomplete_pdf_and_early_number(self):
        self.run_session(stop_view='strip_hidden')

    def test_stop_on_backside_exports_incomplete_pdf_and_early_number(self):
        self.run_session(stop_view='back_side')

    def test_stop_before_identity_assignment_still_exports_number_and_hidden_reason(self):
        self.run_session(stop_view='strip_hidden', no_assignment=True)

    def test_sealing_classifier_runs_without_bag_or_identity_assignment(self):
        self.run_session(sealed_with_hands=True, no_assignment=True, no_bag=True)

    def test_enhanced_trigger_recovers_actual_pickup_and_preserves_uncertain_entry(self):
        self.run_session(trigger_mode='Enhanced Landmark Transfer Logic')

    def test_purity_style_trigger_records_separate_pickup_and_transfer_states(self):
        self.run_session(trigger_mode='Purity-style Trigger')

    def test_compare_only_preserves_original_placement_results(self):
        self.run_session(trigger_mode='Compare Only')

    def run_session(self, drop_bag_after_baseline=False, with_classifier=False, missing_placement=False, testing_handoff=False,
                    sealed_with_hands=False, stop_view=None, no_assignment=False, no_bag=False,
                    trigger_mode='Current Logic'):
        frame = np.full((240, 400, 3), 225, np.uint8)
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[50:200, 200:380] = 255
        bag = Detection(mask, (200, 50, 380, 200), .95)
        started = time.time()
        clock = dict(index=-1)
        class OCR:
            def __init__(self, root):
                self.calls = 0
                self.prepared_at = self.first_read_at = None
                self.preparation_status = 'not_started'
            def prepare(self):
                self.prepared_at = clock['index']
                self.preparation_status = 'ready'
                self.assert_not_sealed = worker.flow is None or not worker.flow.sealed
            def update(self, image, roi, t):
                if self.first_read_at is None:
                    self.first_read_at = clock['index']
                self.calls += 1
                status = 'confirmed' if self.calls >= 2 else 'reading'
                result = dict(status=status, text='PC123456', confidence=.98,
                              confirmed_at=t if status == 'confirmed' else None,
                              message='Packet number confirmed.' if status == 'confirmed' else 'Rotate the packet.')
                accepted = dict(crop=image[:60, :180], scene=image) if status == 'confirmed' else None
                return result, accepted
            def close(self):
                pass
        capture_flags, recorders, gold_updates = [], [], []
        det = original.Det(np.array([10, 90, 30, 110]), np.array([20., 100.]), 400., .95,
                           mask=np.full((20, 20), 255, np.uint8), origin=(10, 90))
        tr = original.Track(1, det, started)
        tr.thumb = frame[90:110, 10:30].copy()

        class Tracker:
            pickup_event = TrackingBridge.pickup_event
            def __init__(self, roi, previous=None):
                self.roi = np.asarray(roi, np.int32)
                self.mode = 'ARMING' if no_assignment else 'LOCKED'
                self.arm_count, self.stable = 1, .5
                self.tracks = [tr]
                self.id_model = Mock(ready=True)
                self.id_model.decide.return_value = ("jewel", 1, .95, {})
                self.identity_error = ""
                self.returners = {}
                self.recent_hand = {}
                self.continuous_identity = {1: True}
                self.moving_now = False

            def ensure_roi(self):
                pass

            def process(self, frame, t, capture):
                capture_flags.append(capture)
                i = clock["index"]
                tr.in_hand = 3 <= i <= 8
                if i >= 9:
                    tr.state, tr.spot = "OCCLUDED", "removed"
                    return []
                x = 20. if i < 4 else 100. if i == 4 else 175. if i == 5 else 225. if i == 6 else 250.
                tr.pos = np.array([x, 100.])
                tr.det_box = np.array([x - 10, 90, x + 10, 110])
                tr.det_origin = (int(x - 10), 90)
                tr.box = tr.det_box
                tr.det_seen = t
                tr.state, tr.spot = "OK", "jewel"
                self.raw_detections = [original.Det(tr.det_box.copy(), tr.pos.copy(), 400., .95,
                    mask=np.full((20, 20), 255, np.uint8), origin=(int(x-10), 90))]
                self.raw_timestamp = t
                return []

            def close(self):
                pass

        models = Mock()
        empty = np.zeros(frame.shape[:2], np.uint8)
        def inspect(frame, roi, context_mask=None):
            i = clock["index"]
            # Packet inference waits for the same frame's gold publication.
            deadline = time.monotonic() + 2
            timestamp = started + i * .3
            while (not gold_updates or gold_updates[-1] != timestamp) and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertEqual(gold_updates[-1], timestamp)
            if i == 3 and not no_assignment and trigger_mode in ('Current Logic', 'Compare Only'):
                self.assertTrue(recorders[0].enabled.is_set(), "Pickup must enable recording before the bag exists")
            if trigger_mode != 'Current Logic':
                from test_landmark_transfer import hand
                x = 20. if i < 4 else 100. if i == 4 else 175. if i == 5 else 225. if i == 6 else 250.
                models.last_hand_observations = (hand(x, 100.),) if 3 <= i <= 8 else ()
                models.last_hand_frame_id = id(frame)
            self.assertIsNone(context_mask)  # Sealing uses current detections, not a stored reference.
            observed_bag = bag if not no_bag and i >= 4 and not (drop_bag_after_baseline and 12 <= i < 16) else None
            return observed_bag, "present" if i < 12 else "absent", not (3 <= i <= 8), empty, empty
        models.inspect.side_effect = inspect
        classifier = Mock(info=dict(status='ready', classes=[
            'back_side', 'mouth_open', 'strip_present', 'strip_hidden', 'sealed']))
        def classify(image, observed_bag, *, timestamp=None):
            i = clock['index']
            status = ('sealed' if no_bag and sealed_with_hands else 'packet_missing' if observed_bag is None else stop_view if stop_view else
                      'sealed' if sealed_with_hands or i >= 12 else 'strip_present')
            return dict(status=status, confidence=.98, input_scope='full_frame', evidence_fresh=True)
        classifier.classify.side_effect = classify

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = PacketWorker("controlled-source", [(0, 0), (399, 0), (399, 239), (0, 239)], trigger_mode=trigger_mode)
            if testing_handoff:
                from types import SimpleNamespace
                worker.handoff = dict(worker=SimpleNamespace(camera=None), testing=dict(
                    directory=str(root/'testing'), jewels=[dict(id=1, rubbed=True, acid_done=True, identity_status='ASSIGNED',
                        prediction=dict(prediction='gold_22k', confidence=.98))]))
                def finish_late_analysis():
                    self.assertTrue(worker.flow.sealed)
                    self.assertEqual('confirmed', worker.flow.packet_number['status'])
                    worker.handoff['testing']['jewels'][0].update(
                        prediction=None, close_reason='PARTIAL_REACTION', test_status='INCOMPLETE')
                worker.handoff['testing_ready'] = Mock()
                worker.handoff['testing_ready'].wait.side_effect = finish_late_analysis


            worker.gold_transfers[1] = GoldTransfer(1, (20, 100), started)
            worker.packet_opening=PacketOpening(root/'missing.joblib')
            if missing_placement:
                worker._transfer_observations=lambda *args: {}
            if with_classifier:
                worker.packet_opening.loaded=True
                worker.packet_opening.classifier=Mock()
                worker.packet_opening.classifier.predict.return_value=('OPEN_SIDE',.95,{'OPEN_SIDE':.95})
                worker.packet_opening.model_info={'status':'ready','validation':{'accuracy':.6962}}
            exports, errors, states = [], [], []
            publish = worker.gold_overlay.publish
            def publish_gold(image, timestamp, **kwargs):
                publish(image, timestamp, **kwargs)
                gold_updates.append(timestamp)
            worker.gold_overlay.publish = publish_gold
            worker.exported.connect(exports.append)
            worker.failed.connect(errors.append)
            worker.state.connect(states.append)
            class Grabber:
                on_frame = None
                problem = ""
                def start(self):
                    pass
                def latest(self, after):
                    clock["index"] += 1
                    i = clock["index"]
                    if stop_view and i >= 16:
                        worker.stop()
                        return None, None
                    if i > 32:  # Allow packet reappearance, settling, absence checks and OCR.
                        raise AssertionError("Automatic session did not reach sealing completion")
                    t = started + i * .3
                    self.on_frame(frame, t)
                    return frame.copy(), t
                def stop(self):
                    pass
                def join(self, timeout):
                    pass
            def recorder_factory(work):
                recorder = Recorder(work)
                recorders.append(recorder)
                return recorder
            with patch("standalone.app.ROOT", root), patch("standalone.app.PacketModels", return_value=models), \
                 patch("standalone.app.PacketClassifier", return_value=classifier), \
                 patch("standalone.app.PacketOCR", OCR), \
                 patch("standalone.app.TrackingBridge", Tracker), patch("standalone.app.Recorder", side_effect=recorder_factory), \
                 patch("standalone.app.make_grabber", return_value=Grabber()):
                worker.run()
            self.assertEqual(errors, [])
            self.assertTrue(worker.ocr.assert_not_sealed)
            self.assertLessEqual(worker.ocr.prepared_at, worker.ocr.first_read_at)
            self.assertLess(worker.ocr.first_read_at, 4)  # Before packet visibility/sealing.
            self.assertTrue(capture_flags[0])
            self.assertEqual(len(exports), 1)
            result = exports[0]
            self.assertEqual(result['packet_number']['status'], 'confirmed')
            self.assertEqual(result['packet_number']['text'], 'PC123456')
            self.assertTrue((Path(result['directory'])/'packet_number_crop.jpg').is_file())
            if stop_view:
                self.assertFalse(result['sealed'])
                self.assertFalse(result['strip_removed'])
                self.assertIn(stop_view, result['packet_visibility_observations'])
                import subprocess
                pdf_text = subprocess.check_output(['pdftotext', str(Path(result['directory'])/'report.pdf'), '-'], text=True)
                self.assertIn('Sealing not verified', pdf_text)
                self.assertIn('strip area hidden' if stop_view == 'strip_hidden' else 'packet backside facing camera', pdf_text)
                self.assertIn('PC123456', pdf_text)
                return
            if no_assignment:
                self.assertTrue(result['sealed'])
                self.assertEqual(result['sealing_method'], 'classifier_confirmed')
                self.assertEqual(result['jewels'], [])
                self.assertTrue(result['unassigned_identity'])
                return
            self.assertTrue(result["sealed"], worker.flow.jewels[1].note)
            self.assertLess(result['packet_number']['confirmed_at'], result['sealing_ended_at'])
            if trigger_mode != 'Current Logic':
                self.assertEqual(result['trigger_mode'], trigger_mode)
                self.assertTrue((Path(result['directory'])/'transfer_diagnostics.jsonl').is_file())
                if trigger_mode == 'Compare Only':
                    self.assertEqual(result['jewels'][0]['status'], INSIDE)
                    self.assertEqual(result['trigger_comparison']['active_logic'], 'Current Logic')
                    self.assertFalse(result['jewels'][0]['trigger_state'])
                else:
                    record = result['jewels'][0]
                    self.assertEqual(record['trigger_state']['pickup'], 'VERIFIED')
                    self.assertEqual(record['trigger_state']['placement'], 'UNVERIFIED')
                    self.assertNotEqual(record['status'], INSIDE)
                    onset = record['pickup_evidence']
                    self.assertEqual(onset['status'], 'observed')
                    self.assertLess(onset['timestamp'], record['interaction_at'])
                    self.assertTrue((Path(result['directory'])/onset['frame']).is_file())
                    import subprocess
                    text = subprocess.check_output(['pdftotext', str(Path(result['directory'])/'report.pdf'), '-'], text=True)
                    self.assertIn('Jewellery transfer | Developer evidence', text)
                    self.assertIn('Placement: UNVERIFIED', text)
                return
            if sealed_with_hands:
                self.assertEqual(result['sealing_method'], 'classifier_confirmed')
                self.assertFalse(result['classifier_confirmation']['hands_clear'])
                self.assertFalse(result['strip_removed'])
            if with_classifier:
                self.assertTrue(any(s.get('packet_opening',{}).get('label')=='OPEN_SIDE' for s in states))
                self.assertEqual(result['packet_opening_model']['status'],'ready')
                observation=result['jewels'][0]['packet_opening_at_placement']
                self.assertEqual(observation['label'],'OPEN_SIDE')
                # Packet observations precede the actual moving-gold arrival.
                self.assertTrue(observation['consistent'])
                self.assertAlmostEqual(observation['timestamp'], started+1.8)
                self.assertEqual(observation['basis'],'single_placement_frame')
                self.assertEqual(observation['timestamp'],result['jewels'][0]['end'])
                directory=Path(result['directory'])
                self.assertTrue((directory/result['jewels'][0]['placement_frame']).is_file())
                self.assertTrue((directory/result['jewels'][0]['placement_packet_crop']).is_file())
            if testing_handoff:
                self.assertEqual(Path(result['directory']).parent, root/'outputs')
                self.assertNotIn('testing', Path(result['directory']).parts)
                self.assertEqual(1, result['testing_session']['jewels'][0]['id'])
                self.assertIsNone(result['testing_session']['jewels'][0]['prediction'])
                self.assertEqual('INCOMPLETE', result['testing_session']['jewels'][0]['test_status'])
                worker.handoff['testing_ready'].wait.assert_called_once()
            self.assertEqual(result['packet_number']['text'], 'PC123456')
            self.assertEqual(result['packet_number']['status'], 'confirmed')
            self.assertGreaterEqual(worker.ocr.calls, 2)
            self.assertTrue(result["all_budgets_met"])
            self.assertAlmostEqual(result["jewels"][0]["start"], started + .9)
            seen_states = [s["jewels"][0]["status"] for s in states]
            self.assertIn(PICKED, seen_states)
            # The gold route can confirm arrival without classifying hidden contents.
            if missing_placement:
                self.assertNotIn(INSIDE,seen_states)
                self.assertTrue(result['placement_review_required'])
                self.assertEqual(result['unconfirmed_placements'],[1])
                self.assertIsNone(result['jewels'][0]['end'])
                self.assertIn('Placement unconfirmed',worker.last_status)
                self.assertAlmostEqual(result['sealing_started_at'],started+1.2)
                self.assertTrue(states[4]['strip_armed'])
            else:
                self.assertIn(INSIDE, seen_states)
            self.assertFalse(states[3]["packet"])
            self.assertEqual(states[3]["jewels"][0]["status"], PICKED)
            directory = Path(result["directory"])
            for name in ("J1.avi", "report.pdf", "packet_sealing.avi", "evidence.json",
                         "packet_number_crop.jpg", "packet_number_scene.jpg"):
                self.assertTrue((directory / name).is_file(), name)
            self.assertEqual((directory / ".working").exists(),missing_placement)
            if drop_bag_after_baseline:
                missing = [s for s in states if s.get('sealing_diagnostic', {}).get('blocker') == 'packet_missing']
                self.assertTrue(missing)
                self.assertTrue(all(s['sealing_diagnostic']['absent_hits'] == 0 for s in missing))
                self.assertTrue(states[-1]['packet'])
                self.assertFalse(states[-1]['seal_context'])
                # The classifier may finish first while a reappearing packet is
                # still settling. It still needs fresh evidence after the gap.
                self.assertGreaterEqual(result['sealing_ended_at'], started+16*.3+1.)
                self.assertTrue(all(s['sealing_diagnostic']['classifier_hits'] == 0 for s in missing))
                self.assertIn(result['sealing_method'], ('strip_removal_inferred', 'classifier_confirmed'))


if __name__ == "__main__":
    unittest.main()
