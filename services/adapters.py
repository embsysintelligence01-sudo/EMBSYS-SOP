"""Real existing Qt workers behind one UI-independent lifecycle. No alternate detectors."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from app.config import ROOT, JEWEL, PACKET, RELEASING
from services.evidence import publish
from services.handoff import SurveillanceHandoff, recovered_handoff
from services.identity import plain
from shared.inference.resources import RESOURCE_MODES, configure_cpu_libraries, native_budget
from engines.purity.deferred_classification import CURRENT, DEFERRED_MODES


class PledgeAdapter:
    def __init__(self, emit, debug=False):
        import jewel_tracker_5 as tracker
        from engines.sealing.workflow import PacketWorker

        self.tracker = tracker
        self.PacketWorker = PacketWorker
        self.emit = emit
        self.debug = debug
        self.worker = None
        self.current = None
        self.context = None
        self.purity = None
        self.purity_message = None
        self.results = {}
        self.errors = {}
        self.released = set()
        self.finished = set()
        self.thread_done = set()
        self.running = set()
        self.rub_models = None
        self.acid_models = None
        self.status = "IDLE"
        self.table = []
        self.sealing_state = {}
        self.identity_key = None
        self.identity_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="identity-audit")
        self.identity_checkpoint = None
        self.identity_handoff = None
        self.identity_final = None
        self.diagnostics = None
        self.prepared = {}
        self.resource_mode = os.environ.get('EMBSYS_PURITY_RESOURCE_MODE', RESOURCE_MODES[0])
        if self.resource_mode not in RESOURCE_MODES or self.resource_mode == RESOURCE_MODES[-1]:
            raise ValueError('Select a live EMBSYS_PURITY_RESOURCE_MODE')
        from engines.purity.hand_entry import TRIGGER_MODES
        from engines.purity.tracking_optimization import EVIDENCE_MODES
        self.evidence_mode = os.environ.get('EMBSYS_PURITY_EVIDENCE_MODE', EVIDENCE_MODES[0])
        if self.evidence_mode not in EVIDENCE_MODES[:-1]:
            raise ValueError('Select a live EMBSYS_PURITY_EVIDENCE_MODE')
        self.classification_mode = os.environ.get('EMBSYS_PURITY_CLASSIFICATION_MODE', CURRENT)
        if self.classification_mode not in (CURRENT, *DEFERRED_MODES):
            raise ValueError('Select a live EMBSYS_PURITY_CLASSIFICATION_MODE')
        self.trigger_mode = os.environ.get('EMBSYS_PURITY_TRIGGER_MODE', TRIGGER_MODES[0])
        if self.trigger_mode not in TRIGGER_MODES:
            raise ValueError('Select a valid EMBSYS_PURITY_TRIGGER_MODE')
        self.resources_configured = False
        self.readiness = None

    def prepare(self, engine):
        """Warm only reusable model resources, never a camera or a session."""
        if engine != "purity" or self.prepared:
            return
        with native_budget(self.resource_mode):
            self._prepare_purity()

    def _configure_resources(self):
        import cv2
        if not self.resources_configured:
            configure_cpu_libraries(self.resource_mode, self.tracker.TORCH_THREADS, cv2.getNumThreads())
            self.resources_configured = True

    def _prepare_purity(self):
        import numpy as np

        self._configure_resources()
        gold = self.tracker.SharedGoldModel(self.tracker.MODEL_PATH)
        self.prepared["gold"] = gold
        gold.predict(np.zeros((320, 320, 3), np.uint8), device="cpu", verbose=False)
        errors = []
        try:
            stone = self.tracker.StoneOnnxModel(self.tracker.STONE_MODEL_PATH)
            self.prepared["stone"] = stone
            stone.predict(np.zeros((640, 640, 3), np.uint8))
        except Exception as exc:
            errors.append(str(exc))
        try:
            extractor = self.tracker.JewelIdModel()
            extractor.features([np.zeros((224, 224, 3), np.uint8)])
            self.prepared["identity_extractor"] = extractor
        except Exception as exc:
            errors.append(str(exc))
        if errors:
            raise RuntimeError("; ".join(errors))

    def source_settings(self):
        from engines.sealing.settings import tracker_camera, tracker_source, tracker_roi

        text = os.environ.get("EMBSYS_REPLAY_SOURCE") or tracker_source()
        source = int(text) if str(text).isdigit() else text
        camera = tracker_camera(source)
        return source, camera, tracker_roi()

    def start(self, message):
        if self.worker is not None and self.worker.isRunning():
            from engines.purity.packet_handoff import camera_released

            if self.context is None or not camera_released(self.purity):
                raise RuntimeError("Previous live worker has not released acquisition")
        self.current = message
        from services.readiness import ReadinessGate

        self.readiness = ReadinessGate(message.get("initialization_timeout", 45.0))
        self.readiness.started = message.get(
            "initialization_started", self.readiness.started
        )
        activity = message["activity"]
        aid = message["attempt_id"]
        directory = Path(message["directory"])
        source, camera, roi = self.source_settings()
        grabber_factory = None
        if os.environ.get("EMBSYS_SHARED_CAMERA_SOCKET"):
            from monitoring.shared_frames import SharedGrabber

            grabber_factory = SharedGrabber
        if os.environ.get("EMBSYS_REPLAY_SOURCE"):
            from engines.sealing.camera import VideoFileGrabber

            self.tracker.RTSPGrabber = VideoFileGrabber
        if activity["engine"] == "purity":
            self._configure_resources()
            self.context = None
            self.identity_key = None
            zones = json.loads(Path(self.tracker.ZONES_FILE).read_text())
            self.rub_models = self.tracker.RubPhotoModels()
            self.acid_models = self.tracker.AcidModelCache()
            self.tracker.CAPTURE_DIR = str(directory / "purity")
            from shared.camera.resolution import REFERENCE_SIZE
            from engines.purity.selective_recovery import RECOVERY_MODES
            from engines.purity.tracking_optimization import EVIDENCE_MODES, ExperimentalConfiguration

            if not self.debug and isinstance(source, int):
                camera = dict(camera, resolution="1920x1080")

            worker = self.tracker.Worker(
                source,
                roi,
                zones.get("stone"),
                camera=camera,
                continuous=True,
                test_pts=zones.get("test"),
                rub_models=self.rub_models,
                acid_models=self.acid_models,
                visualization=self.debug,
                prepared_models=self.prepared,
                calibration_size=REFERENCE_SIZE,
                grabber_factory=grabber_factory,
            )
            worker.identity_extractor = self.prepared.pop("identity_extractor", None)
            worker.require_pickup_ownership = True
            optimization = ExperimentalConfiguration(
                recovery_mode=RECOVERY_MODES[0],
                resource_mode=self.resource_mode, classification_mode=self.classification_mode,
                evidence_mode=self.evidence_mode, trigger_mode=self.trigger_mode,
            )
            worker.configure_experiments(optimization)
            publish(directory / "purity-runtime.json", dict(
                schema="embsys.purity-runtime.v1",
                source_type="FILE" if os.environ.get("EMBSYS_REPLAY_SOURCE")
                            else "SHARED" if grabber_factory
                            else "USB" if isinstance(source, int) else "RTSP",
                requested_resolution=camera.get("resolution"),
                calibration_size=REFERENCE_SIZE,
                visualization=self.debug,
                cpu_threads=1 if worker.resources.budgeted else self.tracker.ORT_THREADS,
                gold_model=self.tracker.MODEL_PATH,
                gold_input_size=self.tracker.IMGSZ,
                gold_detection_confidence=self.tracker.CONF,
                gold_contact_confidence=self.tracker.RUB_GOLD_CONF,
                trigger_mode=self.trigger_mode,
                pickup_ownership_required_for_ambiguous_grips=(
                    self.trigger_mode == CURRENT and self.evidence_mode == EVIDENCE_MODES[0]),
                identity_confirmation_required_for_ownership=True,
                single_candidate_provisional=self.trigger_mode == CURRENT,
                optimization=optimization.manifest(),
            ))
            worker.initialization.connect(lambda value: self.check_readiness())
            worker.set_recording_settings(
                dict(
                    margin_percent=zones.get("stone_grip_margin_percent", 25),
                    hand=zones.get("pinch_hand", "Any"),
                    pinch_px=zones.get("pinch_px", 460),
                    gold_fallback=zones.get("box_gold_fallback", False),
                )
            )
            worker.preserve_gold_model = True
            if self.debug:
                from services.diagnostics import PurityDiagnostics

                self.diagnostics = PurityDiagnostics()
                worker.workflow.connect(self.diagnostics.event)
                worker.event.connect(self.diagnostics.log)
                worker.jewel_table.connect(lambda rows: setattr(self, "table", rows))
            worker.event.connect(lambda text, level: self.notice(aid, text))
            worker.status.connect(lambda text: self.notice(aid, text))
            self.purity = worker
            self.purity_message = message
        else:
            handoff = None
            if activity["linked"]:
                if self.context is not None:
                    handoff = self.context.payload()
                    native_roi = getattr(handoff['worker'], 'roi', None)
                    if native_roi is not None:
                        roi = native_roi.tolist()
                else:
                    handoff = recovered_handoff(
                        message.get("history"), source, camera, roi
                    )
            worker = self.PacketWorker(
                source,
                roi,
                handoff=handoff,
                output_root=directory / "sealing",
                visualization=self.debug,
                central_reports=True,
                grabber_factory=grabber_factory,
            )
            worker.notice.connect(lambda text: self.notice(aid, text))
            worker.failed.connect(lambda text: self.failed(aid, text))
            worker.exported.connect(lambda result: self.results.update({aid: result}))
            if self.debug:
                worker.state.connect(
                    lambda value: setattr(self, "sealing_state", value)
                )
        self.worker = worker
        worker.finished.connect(lambda: self.thread_done.add(aid))
        worker.start()

    def notice(self, aid, text):
        self.status = str(text)
        if "Model load failed" in text:
            self.failed(aid, text)

    def check_readiness(self):
        if (
            not self.current
            or self.worker is None
            or self.current["attempt_id"] in self.released
            or self.readiness is None
        ):
            return
        from services.readiness import pledge_facts

        facts = pledge_facts(
            self.worker,
            self.current["activity"]["engine"],
            self.current.get("readiness_frame_max_age", 2.5),
        )
        from services.readiness import surveillance_operational

        degraded = self.current["activity"][
            "engine"
        ] == "purity" and surveillance_operational(
            self.worker, self.current.get("readiness_frame_max_age", 2.5)
        )
        value = self.readiness.update(*facts, degraded_operational=degraded)
        if value is not None:
            engine = self.current["activity"]["engine"]
            tracker = (
                self.worker
                if engine == "purity"
                else getattr(self.worker, "tracker", None)
            )
            value["jewel_ids"] = [tr.id for tr in getattr(tracker, "tracks", [])]
            value["identity_reused"] = bool(
                engine == "packet" and self.current["activity"].get("linked")
            )
            self.emit("readiness", self.current["attempt_id"], **value)

    def failed(self, aid, text):
        if aid not in self.errors:
            self.errors[aid] = str(text)
            self.emit("error", aid, error=str(text))

    def stop(self):
        if self.worker:
            self.worker.stop()
            if not self.worker.isRunning():
                grabber = getattr(self.worker, "grabber", None)
                if grabber is not None and grabber.is_alive():
                    grabber.stop()

    def tick(self):
        if not self.current:
            return
        self.check_readiness()
        message = self.current
        aid = message["attempt_id"]
        worker = self.worker
        grabber = getattr(worker, "grabber", None)
        if aid in self.thread_done and aid not in self.released:
            self.stop()
        if (
            aid not in self.running
            and grabber is not None
            and getattr(grabber, "connected", False)
            and getattr(grabber, "frame", None) is not None
        ):
            self.running.add(aid)
            self.emit("running", aid)
        if message["activity"]["engine"] == "purity":
            from engines.purity.packet_handoff import camera_released, testing_snapshot

            if worker.running and getattr(worker, "frame_wh", None):
                key = (
                    tuple(getattr(t, "id", None) for t in worker.tracks),
                    worker.mode,
                    bool(getattr(worker.id_model, "ready", False)),
                )
                if key != self.identity_key and self.identity_checkpoint is None:
                    from services.identity import identity_snapshot, publish_identity

                    monitor = getattr(worker, "continuous_monitor", None)
                    directory = Path(message["directory"])
                    self.identity_checkpoint = self.identity_writer.submit(
                        publish_identity, directory, "tracking",
                        testing_snapshot(worker, getattr(monitor, "directory", directory)),
                        identity_snapshot(worker),
                    )
                    self.identity_key = key
            if (
                (not worker.running or aid in self.thread_done)
                and camera_released(worker)
                and aid not in self.released
            ):
                try:
                    self.context = SurveillanceHandoff(
                        worker, Path(message["directory"]), persist=False,
                    )
                except Exception as exc:
                    self.failed(aid, "Identity snapshot failed: " + str(exc))
                self.released.add(aid)
                self.emit("released", aid)
                if self.context is not None:
                    self.identity_handoff = self.identity_writer.submit(self.context.persist)
        elif (
            (
                (
                    getattr(worker, "capture_stopped", None) is not None
                    and worker.capture_stopped.is_set()
                )
                or aid in self.thread_done
            )
            and (grabber is None or not grabber.is_alive())
            and aid not in self.released
        ):
            self.released.add(aid)
            self.emit("released", aid)
        # The original purity worker drains its original ContinuousMonitor before finished.
        if self.purity_message:
            previous_id = self.purity_message["attempt_id"]
            for field in ("identity_checkpoint", "identity_handoff"):
                future = getattr(self, field)
                if future is not None and future.done():
                    self.identity_metrics(previous_id, future)
                    setattr(self, field, None)
            if (previous_id in self.released and previous_id in self.thread_done
                    and previous_id not in self.finished):
                if self.context is not None:
                    if self.identity_final is None:
                        self.identity_final = self.identity_writer.submit(self.context.finish)
                    if not self.identity_final.done():
                        return
                    self.identity_metrics(previous_id, self.identity_final)
                    self.identity_final = None
                    result = dict(self.context.testing)
                    report = Path(result["directory"]) / "report.pdf"
                    if report.is_file():
                        result["report"] = str(report)
                else:
                    result = dict(
                        evidence_status="INCOMPLETE", error=self.errors.get(previous_id)
                    )
                self.publish_finished(
                    self.purity_message,
                    result,
                    result.get("evidence_status", "INCOMPLETE"),
                )
                if self.rub_models:
                    self.rub_models.close()
                if self.acid_models:
                    self.acid_models.close()
        if (
            message["activity"]["engine"] == "packet"
            and aid in self.thread_done
            and aid not in self.finished
        ):
            result = self.results.get(aid, {})
            status = result.get("evidence_statuses", {}).get(
                "packet_sealing", "INCOMPLETE"
            )
            self.publish_finished(message, result, status)

    def identity_metrics(self, aid, future):
        try:
            self.emit("identity_snapshot", aid, **future.result())
        except Exception as exc:
            self.failed(aid, "Identity snapshot publication failed: " + str(exc))

    def publish_finished(self, message, result, status):
        aid = message["attempt_id"]
        if aid not in self.released:
            return  # Never replace the acquisition barrier with thread completion.
        value = dict(
            event="finished",
            attempt_id=aid,
            evidence_status="REVIEW_REQUIRED" if aid in self.errors else status,
            reports=plain(result),
            error=self.errors.get(aid),
        )
        from services.report_sources import source_reports

        value["source_reports"] = source_reports(
            message["activity"]["engine"],
            result,
            (
                getattr(getattr(self.purity, "continuous_monitor", None), "tests", None)
                if message["activity"]["engine"] == "purity"
                else None
            ),
        )
        publish(Path(message["directory"]) / "engine_result.json", value)
        self.finished.add(aid)
        self.emit(
            "finished",
            aid,
            **{k: v for k, v in value.items() if k not in ("event", "attempt_id")},
        )

    def busy(self):
        workers = [w for w in (self.worker, self.purity) if w is not None]
        return any(job is not None for job in
                   (self.identity_checkpoint, self.identity_handoff, self.identity_final)) or any(
            w.isRunning()
            or any(
                getattr(w, name, None) is not None and getattr(w, name).is_alive()
                for name in ("grabber", "stone", "id_training_thread")
            )
            for w in workers
        )

    def close(self):
        if self.busy():
            self.stop()
            return False
        model = getattr(self.purity, "model", None)
        if model is not None:
            model.close()
        if self.rub_models:
            self.rub_models.close()
        if self.acid_models:
            self.acid_models.close()
        if self.prepared.get("gold") is not None:
            self.prepared["gold"].close()
        self.prepared.clear()
        self.identity_writer.shutdown(wait=False)
        return True

    def debug_frame(self):
        worker = self.worker
        grabber = getattr(worker, "grabber", None)
        if grabber is None:
            return None
        frame, stamp = grabber.latest()
        if frame is None:
            return None
        if self.current["activity"]["engine"] == "purity":
            if getattr(worker, 'simplified_trigger', False):
                frame = worker.gold_preview.render(frame, stamp)
            frame = worker.preview.render(frame, stamp)
            frame = self.tracker.draw_hand_preview(
                frame, stamp, getattr(worker, "recording_hand_preview", None)
            )
        else:
            worker.live_overlay.render(frame, stamp)
            worker.gold_overlay.render(frame, stamp)
        return frame


class ReleaseAdapter:
    def __init__(self, emit, debug=False):
        self.emit = emit
        self.debug = debug
        self.worker = None
        self.current = None
        self.result = None
        self.paths = {}
        self.released = False
        self.done = False
        self.running = False
        self.errors = []
        self.status = "IDLE"
        self.live = {}
        self.system = {}
        self.compliance = {}
        self.manager = None
        self.readiness = None

    def prepare(self, engine):
        from workflow_monitor.config import WorkflowMonitorConfig
        from workflow_monitor.models import UnifiedModelManager

        if self.manager is not None:
            return
        self.manager = UnifiedModelManager(WorkflowMonitorConfig.load())
        self.manager.load_all_models(
            keys=tuple(k for k in self.manager.ALL_KEYS if k != "sam")
        )
        # The original predictor defaults are retained; this synthetic frame is
        # never sent to a session pipeline, tracker, OCR or evidence recorder.
        model = self.manager.get("packet")
        if model is not None:
            import numpy as np

            model.predict(
                np.zeros((640, 640, 3), np.uint8),
                device="cpu",
                verbose=False,
                save=False,
            )

    def start(self, message):
        from services.readiness import ReadinessGate

        self.readiness = ReadinessGate(message.get("initialization_timeout", 45.0))
        self.readiness.started = message.get(
            "initialization_started", self.readiness.started
        )
        self.result = None
        self.paths = {}
        self.released = False
        self.done = False
        self.running = False
        self.errors = []
        self.live = {}
        self.system = {}
        self.compliance = {}
        from packet_cut.desktop.worker import PacketWorker
        from packet_cut.desktop.automation import AutoPipelineConfig
        from workflow_monitor.config import WorkflowMonitorConfig
        from workflow_monitor.models import UnifiedModelManager

        cfg = WorkflowMonitorConfig.load()
        if self.manager is None:
            self.manager = UnifiedModelManager(cfg)
            self.manager.load_all_models(
                keys=tuple(k for k in self.manager.ALL_KEYS if k != "sam")
            )
        source = os.environ.get("EMBSYS_REPLAY_SOURCE") or 0
        if str(source).isdigit():
            source = int(source)
        candidates = [
            ROOT / "configs/releasing-camera.local.json",
            RELEASING / "packet_cut_outputs/testbed_roi.json",
            RELEASING / "automated_app/packet_cut_outputs/testbed_roi.json",
        ]
        roi_file = next((p for p in candidates if p.is_file()), None)
        if roi_file is None:
            raise RuntimeError(
                "Release ROI configuration is missing; configure it with the preserved development UI"
            )
        roi_data = json.loads(roi_file.read_text())
        roi = roi_data.get("roi")
        if not roi or len(roi) != 4:
            raise RuntimeError(
                "Configure the release camera ROI using its preserved development interface first"
            )
        pipe = AutoPipelineConfig(
            output_dir=str(Path(message["directory"]) / "release")
        )
        self.current = message
        aid = message["attempt_id"]
        shared_capture = None
        if os.environ.get("EMBSYS_SHARED_CAMERA_SOCKET"):
            from monitoring.shared_frames import SharedGrabber

            shared_capture = SharedGrabber()
        self.worker = PacketWorker(
            source,
            device="cpu",
            model_manager=self.manager,
            pipeline_config=pipe,
            manual_roi=tuple(roi),
            visualization=self.debug,
            shared_capture=shared_capture,
        )
        self.worker.acquisition_stopped.connect(self.release)
        self.worker.error.connect(self.error)
        self.worker.final_report_ready.connect(self.report)
        self.worker.finished.connect(self.finish)
        self.worker.live_monitoring_updated.connect(
            lambda value: setattr(self, "live", value)
        )
        self.worker.compliance_updated.connect(
            lambda value: setattr(self, "compliance", value)
        )
        self.worker.system_monitoring_updated.connect(self.monitor)
        self.worker.start()

    def monitor(self, value):
        self.system = value
        self.status = str(value.get("camera_status", "ACTIVE"))

    def error(self, text):
        self.errors.append(str(text))
        self.emit("error", self.current["attempt_id"], error=str(text))

    def release(self):
        if not self.released:
            self.released = True
            self.emit("released", self.current["attempt_id"])

    def report(self, result, paths):
        self.result = result
        self.paths = paths

    def finish(self):
        if self.done:
            return
        self.release()
        self.done = True
        # The real release report supplies individual check results. A completed session alone is not verification.
        checks = (self.result or {}).get("release_checks", [])
        status = (
            "VERIFIED"
            if checks and all(c.get("status") == "VERIFIED" for c in checks)
            else "INCOMPLETE"
        )
        value = dict(
            evidence_status="REVIEW_REQUIRED" if self.errors else status,
            reports=self.paths,
            check_statuses={c["key"]: c["status"] for c in checks},
            errors=self.errors,
            historical_pledge_id=self.current["activity"].get("pledge_id"),
            linkage=self.current["activity"].get("linkage"),
        )
        from services.report_sources import source_reports

        value["source_reports"] = source_reports("releasing", self.paths)
        publish(
            Path(self.current["directory"]) / "engine_result.json",
            dict(event="finished", attempt_id=self.current["attempt_id"], **value),
        )
        self.emit("finished", self.current["attempt_id"], **value)

    def stop(self):
        if self.worker:
            self.worker.stop()

    def tick(self):
        if self.worker and self.current and not self.done:
            now = time.monotonic()
            age = self.current.get("readiness_frame_max_age", 2.5)
            fresh = 0 <= now - getattr(self.worker, "operational_frame_at", 0) <= age
            processed = (
                self.worker.last_snapshot is not None
                and 0
                <= now - getattr(self.worker, "operational_processed_at", 0)
                <= age
            )
            loaded = set(self.manager.loaded)
            required = set(self.manager.ALL_KEYS) - {"sam"}
            missing = sorted(required - loaded)
            reasons = (
                (["fresh_camera_frames_missing"] if not fresh else [])
                + (["fresh_processing_pending"] if not processed else [])
                + ["model_unavailable:" + key for key in missing]
            )
            value = self.readiness.update(
                fresh and processed and not missing, fresh and processed, reasons
            )
            if value is not None:
                self.emit("readiness", self.current["attempt_id"], **value)
        if self.worker and self.worker.last_frame is not None and not self.running:
            self.running = True
            self.emit("running", self.current["attempt_id"])

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def close(self):
        if self.busy():
            self.stop()
            return False
        return True

    def debug_frame(self):
        snapshot = getattr(self.worker, "last_snapshot", None)
        if snapshot is not None:
            return snapshot.annotated_frame
        return self.worker.last_frame if self.worker else None
