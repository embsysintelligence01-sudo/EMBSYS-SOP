"""Exercise the real read-only Qt view with worker results, without a camera."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "engines/Jeweltracker"),
    str(ROOT / "engines/Packetsealing_001"),
    str(ROOT),
]
import numpy as np
from PyQt5 import QtWidgets
import jewel_tracker_5 as tracker
from services.adapters import PledgeAdapter
from services.debug_stream import DebugStream
from services.diagnostics import PurityDiagnostics, decode_image, image_payload
from ui.purity_diagnostics import PurityView

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class PurityDiagnosticsTests(unittest.TestCase):
    def test_independent_classification_selection_and_old_results_do_not_replace_current_cycle(self):
        window=tracker.MainWindow(auto_connect=False)
        window.rub_timer.stop();window.preview_timer.stop();window.packet_stage.timer.stop()
        try:
            self.assertEqual('Current Logic',window.reaction_classification_mode.currentText())
            window.reaction_classification_mode.setCurrentText('Independent Background Classification')
            from engines.purity.tracking_optimization import ExperimentalConfiguration
            window.worker=SimpleNamespace(experimental_configuration=ExperimentalConfiguration(
                classification_mode='Independent Background Classification'))
            window.set_running(True)
            self.assertFalse(window.reaction_classification_mode.isEnabled())
            window.reaction_classification_mode.setCurrentText('Current Logic')
            self.assertEqual('Independent Background Classification',window.reaction_classification_mode.currentText())
            window.multi_region_token='new-cycle';window.multi_region_status.setText('New jewel recording')
            window.show_reaction_result(dict(token='old-cycle',jewel_id=1,acid_test_id='A1',status='ERROR'))
            self.assertIn('J1 | A1 | ERROR',window.reaction_results.text())
            self.assertEqual('New jewel recording',window.multi_region_status.text())
        finally:
            window.worker=None;window.close()

    def test_disconnect_polls_export_without_blocking_qt_or_unlocking_session(self):
        window=tracker.MainWindow(auto_connect=False)
        window.rub_timer.stop();window.preview_timer.stop();window.packet_stage.timer.stop()
        worker=Mock();worker.wait.side_effect=[False,True]
        window.worker=worker
        try:
            self.assertFalse(window.stop_worker())
            worker.wait.assert_called_with(0)
            self.assertIs(worker,window.worker)
            self.assertTrue(window.disconnect_timer.isActive())
            self.assertFalse(window.btn_conn.isEnabled())
            window.finish_disconnect()
            self.assertIsNone(window.worker)
            self.assertFalse(window.disconnect_timer.isActive())
            self.assertTrue(window.btn_conn.isEnabled())
            self.assertTrue(window.tracking_optimization_mode.isEnabled())
        finally:
            window.worker=None;window.disconnect_timer.stop();window.close()

    def test_recorded_compare_locks_live_acquisition_and_reenables_idle_configuration(self):
        window=tracker.MainWindow(auto_connect=False)
        window.rub_timer.stop();window.preview_timer.stop();window.packet_stage.timer.stop()
        real_process=window.comparison_process
        process=Mock();process.state.return_value=tracker.QtCore.QProcess.NotRunning
        window.comparison_process=process
        try:
            with patch.object(QtWidgets.QFileDialog,'getExistingDirectory',return_value='/recorded/session'):
                window.compare_recorded_tracking()
            process.start.assert_called_once()
            self.assertIn('--session',process.setArguments.call_args.args[0])
            self.assertFalse(window.btn_conn.isEnabled())
            self.assertFalse(window.tracking_optimization_mode.isEnabled())
            process.state.return_value=tracker.QtCore.QProcess.Running
            window.toggle_connect()
            self.assertIsNone(window.worker)
            self.assertIn('Wait',window.lbl_status.text())
            process.state.return_value=tracker.QtCore.QProcess.NotRunning
            window.tracking_comparison_finished(0)
            self.assertTrue(window.btn_conn.isEnabled())
            self.assertTrue(window.tracking_optimization_mode.isEnabled())
        finally:
            window.comparison_process=real_process
            window.close()

    def test_all_experiment_controls_lock_until_session_finishes(self):
        window=tracker.MainWindow(auto_connect=False)
        window.rub_timer.stop();window.preview_timer.stop();window.packet_stage.timer.stop()
        try:
            active=dict(id='existing-jewel',acid_onset=100)
            monitor=SimpleNamespace(active=active,multi_region_mode='Current Logic')
            worker=SimpleNamespace(continuous_monitor=monitor,multi_region_mode='Current Logic')
            window.worker=worker
            window.set_running(True)
            self.assertFalse(window.multi_region_mode.isEnabled())
            self.assertFalse(window.tracking_optimization_mode.isEnabled())
            self.assertFalse(window.performance_profiling.isEnabled())
            window.multi_region_mode.setCurrentText('Multi-Region Logic')
            self.assertEqual('Current Logic',worker.multi_region_mode)
            self.assertEqual('Current Logic',monitor.multi_region_mode)
            self.assertIs(active,monitor.active)
            self.assertEqual(100,active['acid_onset'])
            self.assertIn('locked',window.multi_region_status.text())
            window.set_running(False)
            self.assertFalse(window.multi_region_mode.isEnabled())
            window.worker=None
            window.set_running(False)
            self.assertTrue(window.multi_region_mode.isEnabled())
        finally:
            window.worker=None
            window.close()

    def test_model_preparation_keeps_experiment_configuration_locked(self):
        window=tracker.MainWindow(auto_connect=False)
        window.rub_timer.stop();window.preview_timer.stop();window.packet_stage.timer.stop()
        try:
            worker=SimpleNamespace(continuous_monitor=None,multi_region_mode='Current Logic')
            window.worker=worker
            window.set_running(True)
            window.multi_region_mode.setCurrentText('Compare Only')
            self.assertEqual('Current Logic',worker.multi_region_mode)
        finally:
            window.worker=None
            window.close()

    def test_multi_region_modes_and_timers_reach_read_only_view(self):
        window=tracker.MainWindow(auto_connect=False)
        window.rub_timer.stop();window.preview_timer.stop();window.packet_stage.timer.stop()
        try:
            self.assertEqual(['Current Logic','Multi-Region Logic','Compare Only'],[
                window.multi_region_mode.itemText(i) for i in range(window.multi_region_mode.count())])
            self.assertEqual('Current Logic',window.multi_region_mode.currentText())
            diagnostic=PurityDiagnostics()
            data=dict(mode='Multi-Region Logic',rubbed_region_count=2,acid_application_count=1,
                acid_tests=[dict(acid_test_id='A1',rub_ids=['R1'],remaining=2.4,classification_status='COLLECTING_REACTION')])
            diagnostic.event(dict(kind='begin',token='old'))
            diagnostic.event(dict(kind='multi_region',token='old',data=data))
            payload=diagnostic.workflow['multi_region']['payload']
            json.dumps(payload)
            view=PurityView(window,tracker)
            view.event(dict(kind='begin',token='old'))
            view.event(payload)
            self.assertIn('Rubbed regions: 2',window.multi_region_status.text())
            self.assertIn('A1 (R1)',window.multi_region_status.text())
            self.assertIn('2.4 s left',window.multi_region_status.text())
            diagnostic.event(dict(kind='begin',token='new'))
            self.assertNotIn('multi_region',diagnostic.workflow)
            view.event(dict(kind='begin',token='new'))
            view.event(payload)
            self.assertNotIn('A1',window.multi_region_status.text())
        finally:window.close()

    def test_detected_acid_without_baseline_has_matching_table_and_viewer_wording(self):
        window=tracker.MainWindow(auto_connect=False)
        window.rub_timer.stop();window.preview_timer.stop();window.packet_stage.timer.stop()
        try:
            record=dict(jewel_id=3,cycle_id='baseline-missing',acid_onset=104,prediction=None,
                capture_complete=True,close_reason='INACTIVITY_TIMEOUT',record_path='/test/manifest.json',
                classification_blockers=['BASELINE_IMAGE_UNAVAILABLE'])
            window.show_table([[3,None,True,None,True,False,record,False,None]])
            self.assertEqual('DETECTED',window.table.item(0,4).text())
            self.assertIn('Baseline not validated',window.table.item(0,5).text())
            view=PurityView(window,tracker);view.event(dict(kind='result',record=record))
            self.assertIn('Acid detected',window.acid_instruction.text())
            self.assertIn('gold/non-gold classification unavailable',window.acid_instruction.text())
            self.assertIn('Baseline not validated',window.acid_instruction.text())
            image=np.zeros((80,80,3),np.uint8)
            view.event(dict(kind='baseline',image=image_payload(image),timestamp=100,reference_provisional=True))
            self.assertIn('PROVISIONAL',window.before_instruction.text())
            self.assertIsNone(window.worker)
        finally:window.close()

    def test_worker_snapshot_to_existing_ui_with_images_and_no_camera(self):
        image = np.full((800, 1000, 3), (20, 80, 170), np.uint8)
        diagnostic = PurityDiagnostics()
        diagnostic.event(
            dict(
                kind="hand_model", message="Hand model: ready", detail="existing worker"
            )
        )
        diagnostic.event(dict(kind="reference", photo=image, timestamp=100))
        diagnostic.event(dict(kind="begin", timestamp=101))
        diagnostic.event(dict(kind="activity_status",message="RECORDING — JEWEL ID UNRESOLVED\nActivity: raw-1"))
        diagnostic.event(
            dict(kind="contact", photo=image, timestamp=102, confirmed=True)
        )
        diagnostic.event(dict(kind="baseline", photo=image, timestamp=103))
        diagnostic.event(dict(kind="mask_decision", detected=False, pending=False))
        diagnostic.event(
            dict(
                kind="phase",
                phase="WAIT_FOR_ACID",
                jewel_id=1,
                message="Waiting for acid",
                remaining=3.5,
                residue_warning=None,
            )
        )
        diagnostic.log("Stone loaded", "info")
        worker = SimpleNamespace(
            continuous_monitor=SimpleNamespace(directory="/test/attempt/purity/session")
        )
        record = dict(
            prediction=None,
            rubbing_status="CONFIRMED_LIVE",
            close_reason="INACTIVITY_TIMEOUT",
            record_path="/test/manifest.json",
        )
        adapter = SimpleNamespace(
            status="LOCKED",
            diagnostics=diagnostic,
            worker=worker,
            table=[[1, image, True, image, False, False, record, False, image]],
            debug_frame=lambda: image.copy(),
        )
        with tempfile.TemporaryDirectory() as directory:
            stream = DebugStream.__new__(DebugStream)
            stream.directory, stream.last = Path(directory), 0
            stream.update(adapter)
            data = json.loads((Path(directory) / "status.json").read_text())
            self.assertLess((Path(directory) / "status.json").stat().st_size, 200_000)
            self.assertLessEqual(decode_image(data["table"][0][1]).shape[1], 128)
            # A viewer must never construct an inference worker or camera.
            with (
                patch.object(
                    tracker, "Worker", side_effect=AssertionError("duplicate worker")
                ),
                patch.object(
                    tracker, "RTSPGrabber", side_effect=AssertionError("second camera")
                ),
            ):
                window = tracker.MainWindow(auto_connect=False)
                window.rub_timer.stop()
                window.preview_timer.stop()
                window.packet_stage.timer.stop()
                view = PurityView(window, tracker)
                initial_logs = window.log.count()
                view.update(data)
                self.assertIn("RECORDING",window.activity_status_label.text())
                self.assertIn("JEWEL ID UNRESOLVED",window.activity_status_label.text())
                self.assertEqual(window.hand_model_status.text(), "Hand model: ready")
                self.assertIn("Baseline: CAPTURED", window.before_instruction.text())
                self.assertIn(
                    "Before stone: CAPTURED", window.before_instruction.text()
                )
                self.assertFalse(window.before_preview.pixmap().isNull())
                self.assertFalse(window.contact_preview.pixmap().isNull())
                for column in (1, 3, 6):
                    self.assertFalse(
                        window.table.cellWidget(0, column).pixmap().isNull()
                    )
                self.assertEqual(window.table.item(0, 4).text(), "INCOMPLETE")
                self.assertIn("NOT DETECTED", window.rub_instruction.text())
                self.assertIn("Waiting for acid", window.acid_instruction.text())
                view.event(
                    dict(kind="status", message="Recording", residue_warning=None)
                )
                self.assertEqual(window.acid_instruction.text().strip(), "Recording")
                self.assertIn(
                    "/test/attempt/purity/session", window.recordings_location.text()
                )
                self.assertEqual(window.log.count(), initial_logs + 1)
                view.update(data)
                self.assertEqual(window.log.count(), initial_logs + 1)
                data["purity"]["workflow"].append(
                    dict(
                        sequence=1000,
                        payload=dict(
                            kind="result",
                            record=dict(
                                cycle_id="older", close_reason="INACTIVITY_TIMEOUT"
                            ),
                        ),
                    )
                )
                data["purity"]["cycle_id"] = "active"
                data["purity"]["latest_token"] = "active"
                phase = window.phase_label.text()
                view.update(data)
                self.assertEqual(window.phase_label.text(), phase)
                data["purity"]["cycle_id"] = None
                view.update(data)
                self.assertEqual(window.phase_label.text(), phase)
                data["purity"]["latest_token"] = "older"
                view.update(data)
                self.assertIn("FINALIZED", window.phase_label.text())
                self.assertIn("Acid not confirmed", window.phase_label.text())
                self.assertIsNone(window.worker)
                window.close()

    def test_latest_events_bounded_and_new_cycle_clears_stale_captures(self):
        diagnostic = PurityDiagnostics()
        for i in range(200):
            diagnostic.event(dict(kind="status", message=str(i)))
            diagnostic.log(str(i), "info")
        diagnostic.event(
            dict(kind="baseline", timestamp=1, photo=np.zeros((10, 10, 3), np.uint8))
        )
        diagnostic.event(
            dict(kind="contact", timestamp=1, photo=np.zeros((10, 10, 3), np.uint8))
        )
        diagnostic.event(dict(kind="begin", timestamp=2))
        self.assertEqual(len(diagnostic.logs), 40)
        self.assertNotIn("contact", diagnostic.workflow)
        self.assertNotIn("baseline", diagnostic.workflow)
        self.assertEqual(diagnostic.workflow["status"]["payload"]["message"], "199")

    def test_original_hand_overlay_used_on_copy_without_inference(self):
        image = np.zeros((480, 640, 3), np.uint8)
        points = np.tile([200.0, 200.0], (21, 1))
        points[8] = [240.0, 200.0]
        preview = dict(
            shape=image.shape[:2],
            timestamp=1.0,
            hands=[
                dict(
                    points=points,
                    selected=True,
                    pinched=True,
                    in_area=True,
                    handedness="Right",
                    distance_px=40,
                )
            ],
            pinch_px=100,
            selection="Any",
            hold_seconds=0.5,
            state="Holding",
        )
        adapter = PledgeAdapter.__new__(PledgeAdapter)
        adapter.worker = SimpleNamespace(
            grabber=SimpleNamespace(latest=lambda: (image.copy(), 1.1)),
            preview=SimpleNamespace(render=lambda frame, stamp: frame),
            recording_hand_preview=preview,
        )
        adapter.current = {"activity": {"engine": "purity"}}
        adapter.tracker = tracker
        result = adapter.debug_frame()
        self.assertGreater(np.count_nonzero(result), 0)
        self.assertEqual(np.count_nonzero(image), 0)
        # Original freshness rule still prevents stale landmarks.
        stale = tracker.draw_hand_preview(image.copy(), 3.0, preview)
        self.assertEqual(np.count_nonzero(stale), 0)


if __name__ == "__main__":
    unittest.main()
