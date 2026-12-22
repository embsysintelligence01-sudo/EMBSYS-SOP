"""PyQt packet sealing UI and the camera/inference coordinator."""
from shared.paths import PURITY_DATA, SEALING_DATA
from model_registry import model_path, asset_dir, resolve_model
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue, Empty
import json
import time
import uuid
import threading
import os
import copy
from contextlib import nullcontext

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import jewel_tracker_5 as original

from .evidence import Recorder, export_session, ffmpeg_path, image_save, TIMEZONE
from .strip_verification import PackingFlow, Jewel, Observation, Pickup, INSIDE, PICKED, AT_PACKET
from .packet_detection import PacketModels
from .jewel_transfer import TrackingBridge, draw_gold, packet_overlap
from .packet_region import PacketRegion
from .packet_motion import PacketMotion
from .transfer import TransferFollower
from .gold_transfer import GoldTransfer, packet_position, interaction_region
from .camera import make_grabber
from .settings import tracker_camera, tracker_roi, tracker_source
from .preview import DetectionPreview
from .packet_ocr import PacketOCR
from .packet_opening import PacketOpening
from .packet_classification import PacketClassifier
from .landmark_transfer import MODES, LandmarkTransfer, JewelSample, samples_from_tracker, grip, supports_gold

ROOT = SEALING_DATA


class PacketWorker(QtCore.QThread):
    state = QtCore.pyqtSignal(object)
    notice = QtCore.pyqtSignal(str)
    exported = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, source, roi, parent=None, *, handoff=None, output_root=None, visualization=True, central_reports=False,
                 trigger_mode='Current Logic', grabber_factory=None):
        super().__init__(parent)
        if trigger_mode not in MODES:
            raise ValueError('Unknown packet trigger mode')
        self.trigger_mode = trigger_mode
        self.landmark_transfer = None
        self.source, self.roi_points = source, roi
        self.handoff = handoff
        self.output_root = Path(output_root) if output_root is not None else None
        self.central_reports = central_reports
        self.last_processed_at = 0.
        self.visualization = visualization
        self.handoff_initialized = False
        self.commands = Queue()
        self.running = True
        self.capture_stopped = threading.Event()
        self.directory = None
        self.flow = None
        self.latest_observations = {}
        self.capture = True
        self.tracker = None
        self.grabber = None
        self.grabber_factory = grabber_factory or make_grabber
        self.last_frame = None
        self.last_t = None
        self.sealing_start = None
        self.first_all_packed = None
        self.last_status = "Session stopped before sealing verification."
        self.live_overlay = DetectionPreview()
        self.gold_overlay = DetectionPreview()
        self.gold_transfers = {}
        self.packet_gold_previous = []
        self.packet_gold_history = []
        self.transfer = TransferFollower()
        self.packet_motion = PacketMotion()
        self.identities_announced = False
        self.ocr = None
        self.sealed_state = None
        self.packet_classifier = None
        self.packet_number = dict(status='not_started', text=None, confidence=None, confirmed_at=None)
        self.last_packet_state = {}
        self.packet_opening = PacketOpening(model_path('sealing.opening'))

    def _testing_snapshot(self):
        with self.handoff.get('testing_lock', nullcontext()):
            return copy.deepcopy(self.handoff['testing'])

    def _restart_assignment(self):
        if self.handoff:
            self.notice.emit('Historical identities retained; handoff cannot renumber the batch.')
            return
        self.tracker.reset_assignment()
        self.flow = None
        self.latest_observations = {}
        self.capture = True
        self.gold_transfers = {}
        self.packet_gold_previous = []
        self.packet_gold_history = []
        self.transfer = TransferFollower()
        self.packet_motion = PacketMotion()
        self.identities_announced = False
        self.handoff_initialized = False
        self.gold_overlay.clear()
        self.live_overlay.clear()
        self.packet_opening.reset()
        if self.ocr is not None:
            self.ocr.close()
            self.ocr = None
        self.packet_number = dict(status='not_started', text=None, confidence=None, confirmed_at=None)
        self.last_packet_state = {}
        if self.landmark_transfer is not None:
            self.landmark_transfer = LandmarkTransfer(self.trigger_mode)
        if self.packet_classifier is not None:
            self.packet_classifier.reset()

    def command(self, name, value=None):
        self.commands.put((name, value))

    def stop(self):
        self.running = False
        if self.flow is None or not self.flow.sealed:
            self.last_status = 'Stopped by operator; sealing not verified.'

    def _commands(self):
        while True:
            try:
                name, value = self.commands.get_nowait()
            except Empty:
                return
            try:
                if name == "zones":
                    if self.handoff:
                        raise ValueError("Handoff preserves the batch and camera ROI; start a separate session to change it.")
                    if self.flow is not None and self.flow.packet_started:
                        raise ValueError("A pickup has started recording. Finish this session before changing the bench ROI.")
                    roi_changed = not np.array_equal(self.roi_points, value)
                    self.roi_points = value
                    if self.tracker:
                        self.tracker.roi = original.to_poly(self.roi_points)
                        self.tracker.roi_mask_key = None
                        if roi_changed:
                            self._restart_assignment()
                else:
                    raise ValueError("Pickup, inside verification and sealing run automatically; no process command is required.")
            except ValueError as exc:
                self.notice.emit(str(exc))

    def run(self):
        recorder = None
        models = None
        packet_pool = None
        exe = None
        error = None
        try:
            if self.trigger_mode not in MODES:
                raise ValueError('Unknown packet trigger mode')
            legacy_trigger = self.trigger_mode in ('Current Logic', 'Compare Only')
            if self.trigger_mode != 'Current Logic':
                self.landmark_transfer = LandmarkTransfer(self.trigger_mode)
            self.notice.emit("Loading packet models; retaining historical jewel IDs and uncertainty…" if self.handoff else
                             "Loading packet models and the SLIC jewel tracker…")
            exe = ffmpeg_path()
            models = PacketModels(asset_dir('packet'))
            self.packet_classifier = PacketClassifier()
            previous = self.handoff['worker'] if self.handoff else None
            self.tracker = TrackingBridge(self.roi_points, previous=previous) if previous is not None else TrackingBridge(self.roi_points)
            # Separate ownership: purity retention must never prune live packet files.
            self.directory = (self.output_root if self.output_root is not None else ROOT / "outputs") / (datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
            work = self.directory / ".working"
            work.mkdir(parents=True)
            recorder = Recorder(work)
            recorder.recover_frames = not legacy_trigger
            if self.handoff:
                # Record from the first packet frame even without any assignable ID.
                recorder.enabled.set()
            camera = self.handoff["worker"].camera if self.handoff else tracker_camera(self.source)
            self.grabber = self.grabber_factory(self.source, camera)
            self.grabber.on_frame = recorder.offer
            if self.handoff:
                self.flow = PackingFlow([tr.id for tr in self.tracker.tracks])
                self.flow.central_report_publication = self.central_reports
                self.flow.testing_session = self._testing_snapshot()
                self.flow.identity_statuses = {j.get('id'): j.get('identity_status', 'UNCERTAIN')
                    for j in self.flow.testing_session.get('jewels', []) if j.get('id') is not None}
                self.flow.identity_statuses.update({jid: 'UNCERTAIN' for jid in getattr(self.tracker, 'uncertain_ids', set())})
                self.flow.unassigned_identity = not self.tracker.tracks or any(
                    j.get('id') is None for j in self.flow.testing_session.get('jewels', []))
            self.grabber.start()
            self.notice.emit("Historical IDs retained. Unconfirmed identity/evidence remains unconfirmed; surveillance continues."
                             if self.handoff else "INT8 gold model ready. All jewels in the ROI will receive IDs automatically when stable.")
            packet_region = PacketRegion()
            last_camera_ts = None
            stale_notified = False
            packet_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="packet-models")
            while self.running:
                self._commands()
                frame, t = self.grabber.latest(last_camera_ts)
                if frame is None:
                    if getattr(self.grabber, "ended", False):
                        self.last_status = ("Video source finished; packet sealed, number capture incomplete."
                                            if self.flow and self.flow.sealed else
                                            "Video source finished before sealing checks passed.")
                        break
                    if last_camera_ts and time.time() - last_camera_ts > 2.5:
                        self.packet_opening.reset()
                        self.packet_classifier.reset()
                        if self.flow and not stale_notified:
                            self.flow.invalidate_packet("Camera stream interrupted. Pickup and placement results retained; evidence needs review.")
                        if not stale_notified:
                            self._log_sealing_diagnostic(None, time.time(), dict(timestamp=time.time(), blocker='camera_stream_interrupted'))
                        stale_notified = True
                        self.notice.emit("Camera stream interrupted. Packing and sealing are suspended.")
                    elif not last_camera_ts:
                        self.notice.emit(self.grabber.problem or "Connecting to camera…")
                    self.msleep(100)
                    continue
                stale_notified = False
                last_camera_ts = t
                self.last_frame, self.last_t = frame, t
                if time.time() - t > 1.5:
                    self.packet_opening.reset()
                    self.packet_classifier.reset()
                    self._log_sealing_diagnostic(None, t, dict(timestamp=t, blocker='stale_camera_frame', frame_age_seconds=time.time()-t))
                    self.notice.emit("Camera image is stale. Waiting for a fresh frame.")
                    continue
                self._read_packet_number(frame, t, work)
                if self.flow and self.flow.sealed:
                    if recorder.error:
                        raise OSError(recorder.error)
                    continue
                self.tracker.inactive_ids = ({jid for jid, j in self.flow.jewels.items() if j.started is not None
                                             and (legacy_trigger or j.trigger_state.get('pickup') == 'VERIFIED')}
                                             if self.flow else set())
                self.tracker.taken_ids = set(self.tracker.inactive_ids)
                self.tracker.transfer_active = bool(self.flow and any(
                    j.started is not None and j.status != INSIDE for j in self.flow.jewels.values()))
                self.tracker.frame_wh = (frame.shape[1], frame.shape[0])
                self.tracker.landmark_trigger_mode = not legacy_trigger
                self.tracker.ensure_roi()
                roi_mask = np.zeros(frame.shape[:2], np.uint8)
                cv2.fillPoly(roi_mask, [self.tracker.roi], 255)
                # Gold tracking and packet inspection have separate model owners.
                # Run them on the same timestamped image concurrently, preserving
                # verification alignment without making gold wait for all three models.
                # Current packet detection supplies the sealing inspection area.
                packet_result = packet_pool.submit(models.inspect, frame, roi_mask)
                detections = self.tracker.process(frame, t, capture=self.capture)
                pickup = self.tracker.pickup_event(t) if legacy_trigger else Pickup()
                # Preserve the original recorder trigger and pre-roll even
                # before hand-model validation assigns recording ownership.
                if pickup.active:
                    recorder.enabled.set()
                # Gold markings publish as soon as gold tracking completes. They
                # do not wait behind bag, strip, hand, or per-jewel verification.
                self._publish_gold(frame, t)
                bag, strip, clear, strip_mask, hand_mask = packet_result.result()
                if legacy_trigger and hasattr(self.tracker, "bench_anchors"):
                    pickup = self.tracker.pickup_event(t, hand_mask=hand_mask)
                if pickup.active:
                    recorder.enabled.set()
                if recorder.error:
                    raise OSError(recorder.error)
                self.packet_opening.update(frame, bag, t)
                packet_state = self.packet_classifier.classify(frame, bag, timestamp=t)
                self.last_packet_state = dict(packet_state, timestamp=t)
                # Finish inference against the source timestamp, never a reused result.
                if time.time() - t > 2.5:
                    self.packet_opening.reset()
                    self.packet_classifier.reset()
                    if self.flow:
                        self.flow.invalidate_packet("Inference exceeded the observation age limit. Pickup and placement results retained; evidence needs review.")
                    self._log_sealing_diagnostic(frame, t, dict(timestamp=t,
                        blocker='inference_too_slow', frame_age_seconds=time.time()-t))
                    self.notice.emit("Inference is too slow for reliable transfers at this camera resolution.")
                    self.live_overlay.clear()
                    continue
                # Classification and OCR do not wait for jewel identity assignment.
                if self.flow is None:
                    self.flow = PackingFlow([])
                    self.flow.central_report_publication = self.central_reports
                    self.flow.unassigned_identity = True
                if self.tracker.mode == "LOCKED" and not self.handoff_initialized:
                    self.capture = False
                    for tr in self.tracker.tracks:
                        self.flow.jewels.setdefault(tr.id, Jewel(tr.id))
                    if not self.handoff:
                        self.flow.unassigned_identity = not bool(self.tracker.tracks)
                    if self.handoff:
                        self.flow.testing_session = self._testing_snapshot()
                        self.flow.identity_statuses = {j.get('id'): j.get('identity_status', 'UNCERTAIN')
                            for j in self.flow.testing_session.get('jewels', []) if j.get('id') is not None}
                        self.flow.unassigned_identity = not self.tracker.tracks or any(
                            j.get('id') is None for j in self.flow.testing_session.get('jewels', []))
                    for tr in self.tracker.tracks:
                        j = self.flow.jewels[tr.id]
                        j.last_seen = t
                        if tr.id in getattr(self.tracker, 'uncertain_ids', set()):
                            j.status, j.note = 'Uncertain', 'Historical identity retained; current match unconfirmed. No named pickup or placement claim.'
                        thumb = getattr(tr, "thumb", None)
                        jewel_photo = thumb if thumb is not None and thumb.size else original.crop_box(frame, tr.box, pad=.12)
                        image_save(work / f"J{tr.id}_initial.jpg", jewel_photo)
                    self.handoff_initialized = True
                    image_save(work / "initial_scene.jpg", frame)
                    self.notice.emit(("Continuing with historical " if self.handoff else "Assigned ")
                                     + ", ".join(f"J{tr.id}" for tr in self.tracker.tracks)
                                     + (". Existing identities retained; begin packing." if self.handoff else
                                        ". Preparing SLIC/ResNet identities; keep the jewels visible."))
                self.last_processed_at = t
                packet_ok, packet_changed = packet_region.update(bag.mask if bag is not None else None, t, clear)
                if packet_changed and self.flow:
                    self.flow.pause_packet()
                self.latest_observations = (self._transfer_observations(frame, t, bag, hand_mask, pickup)
                                            if legacy_trigger else {})
                before = {jid: j.status for jid, j in self.flow.jewels.items()} if self.flow else {}
                if self.flow:
                    if self.landmark_transfer is not None:
                        self._observe_landmark_transfer(frame, t, bag, models, recorder, work)
                    self.flow.packet_number = dict(self.packet_number)
                    self.flow.packet_classifier_model = dict(self.packet_classifier.info)
                    self.flow.update(t, self.latest_observations, packet_ok=packet_ok,
                                     hands_clear=clear, strip=strip,
                                     identities_ready=self.tracker.id_model.ready, pickup=pickup,
                                     packet_stationary=packet_region.stationary,
                                     packet_context_ok=bag is not None,
                                     strip_view_ok=bag is not None,
                                     removal_ready=packet_ok and packet_region.stationary,
                                     packet_state=packet_state)
                    if self.landmark_transfer is not None and not legacy_trigger:
                        self.landmark_transfer.recover_pickup_frames(recorder, work, image_save)
                        self.landmark_transfer.apply(self.flow)
                    diagnostic = dict(self.flow.sealing_diagnostic)
                    if diagnostic:
                        details = getattr(models, 'last_diagnostic', {})
                        if isinstance(details, dict):
                            diagnostic['model'] = details
                        diagnostic['reference_required'] = False
                        diagnostic['sealing_check'] = 'five_class_closure_or_visible_hands_clear_strip_removal'
                        self._log_sealing_diagnostic(frame, t, diagnostic)
                    self.packet_opening.record(self.flow, t)
                    # Record sealing candidates independently of jewel placement.
                    if self.flow.sealing_started_at is not None:
                        recorder.enabled.set()
                        self.sealing_start = self.flow.sealing_started_at
                    for jid, j in self.flow.jewels.items():
                        if legacy_trigger and j.started == t:
                            image_save(work / f"J{jid}_pickup.jpg", self._draw(frame, bag, strip_mask, hand_mask))
                        if j.status != before.get(jid):
                            if j.status == PICKED and legacy_trigger:
                                image_save(work / f"J{jid}_pickup.jpg", self._draw(frame, bag, strip_mask, hand_mask))
                            elif j.status == AT_PACKET:
                                image_save(work / f"J{jid}_entry.jpg", self._draw(frame, bag, strip_mask, hand_mask))
                            elif j.status == INSIDE:
                                self.packet_opening.save_placement_frame(frame, j, t, work)
                                if legacy_trigger:
                                    image_save(work / f"J{jid}_entry.jpg", self._draw(frame, bag, strip_mask, hand_mask))
                                image_save(work / f"J{jid}_after.jpg", self._draw(frame, bag, strip_mask, hand_mask))
                    if self.flow.all_packed:
                        self.first_all_packed = self.first_all_packed or t
                    if self.handoff:
                        for jid in getattr(self.tracker, 'uncertain_ids', set()):
                            self.flow.identity_statuses[jid] = 'UNCERTAIN'
                    if self.tracker.identity_error and not self.flow.strip_removal_requested:
                        self.flow.message = self.tracker.identity_error
                    elif self.tracker.id_model.ready and not self.identities_announced:
                        self.identities_announced = True
                        self.notice.emit("Jewel identities ready. Pickup starts recording; the bag model supplies the full packet ROI automatically.")
                    if self.flow.sealed:
                        image_save(work / "sealed.jpg", self._draw(frame, bag, strip_mask, hand_mask))
                        for jewel in self.flow.jewels.values():
                            if jewel.clip_ended is None:
                                jewel.clip_ended = t
                        if self.flow.packet_number.get('status') != 'confirmed':
                            self.flow.message = "Packet sealed. Show its number for OCR or Finish / Save."+self.flow.placement_warning
                            self.last_status = "Packet sealed; packet-number capture pending."+self.flow.placement_warning
                        else:
                            self.last_status = 'Packet sealed; packet number confirmed.'+self.flow.placement_warning
                            self.running = False
                        self.gold_overlay.clear()
                        self.live_overlay.clear()
                    # Refresh labels after this frame's pickup/inside decision,
                    # retaining the source timestamp rather than extending age.
                    self._publish_gold(frame, t)
                # Publish geometry only. The GUI renders it over the newest camera
                # image on its own timer, independently of model completion.
                self._publish_packet(frame, t, bag, strip_mask)
                state = dict(
                    identity_status=('UNASSIGNED' if self.flow and getattr(self.flow, 'unassigned_identity', False) else
                        'UNCERTAIN' if getattr(self.tracker, 'uncertain_ids', set()) else 'ASSIGNED'),
                    phase=self.flow.message if self.flow else f"Auto assigning jewels: {self.tracker.arm_count} detected ({self.tracker.stable:.0%}). Keep all jewels separated in the ROI.",
                    packet=packet_ok, packet_source=self.packet_motion.source, strip=strip, clear=clear,
                    packet_opening=dict(self.packet_opening.current),
                    trigger_mode=self.trigger_mode,
                    landmark_transfer=dict(self.landmark_transfer.preview) if self.landmark_transfer is not None else {},
                    sealing_diagnostic=dict(self.flow.sealing_diagnostic) if self.flow else {},
                    packet_stationary=packet_region.stationary, packet_hand_scope=bag is not None, closure=self.flow.closure_status if self.flow else "pending_strip_removal",
                    closure_message="Sealing uses sustained sealed classification (hands allowed), or visible strip removal with hands clear. Hidden/backside views never prove strip absence.", strip_enabled=bool(self.flow),
                    packet_classification=dict(self.flow.packet_classification) if self.flow else packet_state,
                    packet_number=dict(self.packet_number),
                    strip_removed=bool(self.flow and self.flow.strip_removed),
                    strip_armed=bool(self.flow and self.flow.strip_removal_requested),
                    seal_context=False,
                    identities=self.tracker.id_model.ready,
                    ocr_preparation=self.ocr.preparation_status if self.ocr is not None else 'not_started',
                    jewels=[dict(id=tr.id, thumb=getattr(tr, "thumb", None),
                                 status=self.flow.jewels[tr.id].status, note=self.flow.jewels[tr.id].note)
                            for tr in self.tracker.tracks if tr.id in self.flow.jewels] if self.flow else [],
                    can_draw=not self.flow or not self.flow.packet_started,
                    directory=str(self.directory))
                self.state.emit(state)
                if self.flow and self.flow.sealed:
                    self.sealed_state = state
        except Exception as exc:
            error = str(exc)
            self.last_status = "Session interrupted: " + error
            if self.flow:
                self.flow.invalidate_packet(self.last_status)
            self.failed.emit(error)
        finally:
            if self.ocr:
                self.ocr.close()
            if packet_pool:
                packet_pool.shutdown(wait=True, cancel_futures=True)
            if models is not None:
                models.close()
            if self.grabber:
                self.grabber.on_frame = None
                self.grabber.stop()
                self.grabber.join(timeout=4)
                while hasattr(self.grabber, "is_alive") and self.grabber.is_alive():
                    self.notice.emit("Waiting for camera acquisition to release ownership…")
                    self.grabber.join(timeout=1)
            self.capture_stopped.set()  # Actual acquisition barrier; report jobs may still be pending.
            if self.tracker:
                self.tracker.close()
            if recorder:
                try:
                    recorder.close()
                except Exception as exc:
                    error = str(exc)
                    self.failed.emit(error)
                if self.flow is None:
                    self.flow = PackingFlow([])
                    self.flow.packet_number = dict(self.packet_number)
                    self.flow.packet_classification = dict(self.last_packet_state)
                    self.flow.packet_classifier_model = dict(self.packet_classifier.info) if self.packet_classifier else {}
                    self.flow.unassigned_identity = True
                if self.flow:
                    try:
                        if self.landmark_transfer is not None:
                            if not legacy_trigger:
                                self.landmark_transfer.recover_pickup_frames(recorder, work, image_save)
                                self.landmark_transfer.finish(self.last_t or time.time())
                                self.landmark_transfer.apply(self.flow)
                            self.flow.trigger_mode = self.trigger_mode
                        if self.handoff and self.handoff.get('testing_ready') is not None:
                            self.notice.emit("Packing saved; waiting for background jewel results before exporting the combined report…")
                            self.handoff['testing_ready'].wait()
                        if self.handoff:
                            self.flow.testing_session = self._testing_snapshot()
                        self.notice.emit("Exporting and checking PDF/video evidence…")
                        if self.last_frame is not None:
                            image_save(work / "final.jpg", self.last_frame)
                        result = export_session(self.directory, work, recorder, self.flow,
                                                self.last_t or time.time(), self.last_status, exe,
                                                self.sealing_start)
                        self.exported.emit(dict(directory=str(self.directory), **result))
                    except Exception as exc:
                        self.failed.emit(f"Export failed: {exc}. Source evidence retained in {work}")
                else:
                    import shutil
                    shutil.rmtree(self.directory)

    def _log_sealing_diagnostic(self, frame, t, diagnostic):
        if not diagnostic or self.directory is None:
            return
        record = dict(diagnostic)
        record['logged_at'] = time.time()
        record['source_timestamp'] = t
        record['phase'] = 'strip_removal' if self.flow and self.flow.strip_removal_requested else 'packing'
        blocker = record['blocker']
        if self.flow is not None and blocker in {'inference_too_slow', 'camera_stream_interrupted', 'stale_camera_frame'}:
            self.flow._reset_strip_progress()
            record.update(absent_hits=0, clear_seconds=0., required_hits=5, required_clear_seconds=1.)
            self.flow.sealing_diagnostic = dict(record)
            counts = self.flow.sealing_blocker_counts
            counts[blocker] = counts.get(blocker, 0)+1
        saved = getattr(self, '_diagnostic_images', set())
        if frame is not None and blocker not in saved:
            folder = self.directory / 'sealing_debug'
            folder.mkdir(exist_ok=True)
            name = 'sealing_debug/'+blocker+'.jpg'
            image_save(self.directory / name, frame)
            record['scene'] = name
            saved.add(blocker)
            self._diagnostic_images = saved
        with (self.directory / 'sealing_diagnostics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record)+'\n')

    def _observe_landmark_transfer(self, frame, t, bag, models, recorder, work):
        observations = getattr(models, 'last_hand_observations', ())
        if (not isinstance(observations, (tuple, list))
                or getattr(models, 'last_hand_frame_id', None) != id(frame)):
            observations = ()  # Missing/stale landmarks are uncertainty, not release.
        detections = getattr(self.tracker, 'raw_detections', ())
        gold_fresh = (isinstance(detections, (tuple, list))
                      and abs(getattr(self.tracker, 'raw_timestamp', -1e9)-t) <= .0001)
        if not gold_fresh:
            detections = ()
        cache, remaining = {}, [1]  # At most one existing-gallery recovery query/frame.
        gallery_errors = []
        def recover(detection):
            key = id(detection)
            if key in cache:
                return cache[key]
            result = getattr(detection, 'idres', None)
            if result is not None:
                jid, confidence = result
                answer = jid if confidence >= original.ID_MIN_PROB else None
            elif remaining[0] and getattr(self.tracker.id_model, 'ready', False):
                remaining[0] -= 1
                try:
                    verdict, jid, confidence, _ = self.tracker.id_model.decide(original.crop_box(frame, detection.box))
                    answer = jid if verdict == 'jewel' and confidence >= original.ID_MIN_PROB else None
                except Exception as exc:
                    answer = None
                    gallery_errors.append(str(exc))
            else:
                answer = None
            cache[key] = answer
            return answer
        samples = samples_from_tracker(self.tracker, t)
        for hand in observations:
            measurement = grip(hand)
            if measurement is None or not measurement['closed']:
                continue
            for detection in detections:
                if not supports_gold(measurement, detection):
                    continue
                if any(s.visible and supports_gold(measurement, s) for s in samples):
                    continue
                jid = recover(detection)
                existing = next((s for s in samples if s.id == jid), None)
                fresh = JewelSample(jid if existing is not None else -1, tuple(map(float, detection.c)),
                    tuple(map(float, detection.box)), detection.mask, tuple(detection.origin), True, existing is not None)
                if existing is not None:
                    samples.remove(existing)
                samples.append(fresh)  # -1 is temporary evidence, never a permanent jewel ID.
        preview = self.landmark_transfer.update(t, frame, observations,
            samples, detections, bag, self.tracker.roi, recover, gold_observation_valid=gold_fresh)
        if not self.landmark_transfer.shadow and self.landmark_transfer.episodes:
            recorder.enabled.set()  # Provisional recording precedes pickup confirmation.
            self.flow.recording_required = self.flow.packet_started = True
        self.flow.trigger_mode = self.trigger_mode
        if self.landmark_transfer.shadow:
            self.flow.trigger_comparison = dict(active_logic='Current Logic',
                shadow_logic='Enhanced Landmark Transfer Logic', episodes=preview.get('episodes', []))
        # Compact shadow/event audit. Never mutates active Current Logic outcomes.
        summary = [dict(event_id=e.event_id, jewel_id=e.jewel_id, hand_id=e.hand_id,
                        pickup=e.pickup, transfer=e.transfer, entry=e.entry,
                        release=e.release, placement=e.placement) for e in self.landmark_transfer.episodes]
        record = dict(timestamp=t, mode=self.trigger_mode, roles=preview.get('roles'), episodes=summary,
            events=[dict(kind=e['kind'], event_id=e['episode']['event_id']) for e in self.landmark_transfer.events],
            current_logic_before_update={str(jid): j.status for jid, j in self.flow.jewels.items()},
            shared_hands=len(observations), additional_hand_model_passes=0, gallery_queries=1-remaining[0])
        if gallery_errors:
            record['gallery_errors'] = gallery_errors
        with (self.directory/'transfer_diagnostics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record)+'\n')

    def _read_packet_number(self, frame, t, work):
        if self.ocr is None:
            self.ocr = PacketOCR(ROOT)
            self.ocr.prepare()
        previous = self.flow.packet_number if self.flow else self.packet_number
        if previous.get('status') == 'confirmed':
            result, accepted = previous, None
        else:
            result, accepted = self.ocr.update(frame, self.roi_points, t)
        self.packet_number = dict(result)
        if accepted is not None:
            image_save(work / "packet_number_crop.jpg", accepted['crop'])
            image_save(work / "packet_number_scene.jpg", accepted['scene'])
            self.packet_number.update(crop="packet_number_crop.jpg", scene="packet_number_scene.jpg")
        if self.flow:
            self.flow.packet_number = dict(self.packet_number)
        if self.flow and self.flow.sealed:
            self.flow.message = result['message']+self.flow.placement_warning
            self.last_status = ("Packet sealed; packet number confirmed." if result['status'] == 'confirmed'
                                else "Packet sealed; packet-number capture incomplete.")+self.flow.placement_warning
            if result['status'] == 'confirmed':
                self.running = False
            self.notice.emit(self.flow.message)
        elif result['status'] == 'confirmed':
            self.last_status = 'Packet number captured; sealing not verified.'
        if self.sealed_state:
            state = dict(self.sealed_state, phase=self.flow.message,
                         packet_number=dict(self.flow.packet_number),
                         ocr_preparation=self.ocr.preparation_status)
            self.state.emit(state)

    def _publish_gold(self, frame, t):
        if not self.visualization:
            return
        statuses = {jid: j.status for jid, j in self.flow.jewels.items()} if self.flow else None
        image = draw_gold(np.zeros_like(frame), self.tracker, t, statuses)
        # A real pickup must immediately remove its old bench box. Hold empty
        # detections only before assignment, never after an ownership change.
        self.gold_overlay.publish(image, t, hold_empty=self.tracker.mode == "ARMING")

    def _publish_packet(self, frame, t, bag, strip_mask):
        if not self.visualization:
            return
        motion = bag is None and self.packet_motion.source in ('motion', 'recent')
        if motion:
            bag = self.packet_motion.current
        for key, mask, color in (("bag", bag.mask if bag is not None else None, (0, 170, 255) if motion else (60, 200, 60)),
                                 ("strip", strip_mask, (0, 170, 255))):
            image = np.zeros_like(frame)
            if mask is not None:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, color, 2)
            if key == "bag" and motion:
                cv2.putText(image, 'Packet ROI - '+self.packet_motion.source, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
            if key == 'bag' and not motion:
                self.packet_opening.draw(image)
            if key == 'bag' and self.landmark_transfer is not None:
                from .hand_tracking import draw_hand
                from types import SimpleNamespace
                preview = self.landmark_transfer.preview
                if preview.get('timestamp') == t:
                    for hand in preview.get('hands', []):
                        points = np.asarray(hand['points'])
                        draw_hand(image, SimpleNamespace(points=points), thickness=2)
                        label = f"H{hand['hand_id']} {hand['role']} {hand['grip']}"
                        cv2.putText(image, label, tuple(np.rint(points[0]).astype(int)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 230, 230), 2)
            self.live_overlay.publish(image, t, key=key, hold_empty=True)

    def _transfer_observations(self, frame, t, bag, hand_mask, pickup):
        transfer_bag = self.packet_motion.update(frame, bag, t)
        observations = self._observations(frame, t, transfer_bag)
        if not self.flow or not self.flow.jewels:
            return observations
        raw_gold = (getattr(self.tracker, "raw_detections", [])
                    if abs(getattr(self.tracker, "raw_timestamp", t)-t) < .0001 else [])
        gold_bag = interaction_region(transfer_bag)
        anchors = getattr(self.tracker, "bench_anchors", {})
        for jid, jewel in self.flow.jewels.items():
            if jid not in self.gold_transfers and jid in anchors:
                self.gold_transfers[jid] = GoldTransfer(jid, anchors[jid][0], t)
        new_pickup = (pickup.active and not pickup.ambiguous and pickup.jewel_id in self.flow.jewels
                      and self.flow.jewels[pickup.jewel_id].started is None)
        self.packet_gold_history = [(stamp, relative, pixels) for stamp, relative, pixels in self.packet_gold_history
                                    if 0 <= t-stamp <= 2.5]
        prior_packet_gold = tuple(point for _, relative, _ in self.packet_gold_history for point in relative)
        prior_packet_pixels = tuple(point for _, _, pixels in self.packet_gold_history for point in pixels)
        for jid, path in self.gold_transfers.items():
            if self.flow.jewels[jid].started is None:
                path.blocked_packet_positions = prior_packet_gold
                path.blocked_packet_points = prior_packet_pixels
        gold_observations = {}
        priority = sorted(self.gold_transfers, key=lambda jid: (
            jid != self.flow.active_jewel_id, jid != pickup.jewel_id))
        claimed = set()
        for jid in priority:
            path = self.gold_transfers[jid]
            jewel = self.flow.jewels[jid]
            if jewel.status == INSIDE or jewel.clip_ended is not None:
                continue  # Never move an old path onto the next carried jewel.
            other_bench = [np.asarray(anchor[0]) for other, anchor in anchors.items()
                           if other != jid and self.flow.jewels[other].started is None]
            available = [det for det in raw_gold if id(det) not in claimed]
            result = path.observe(t, available, gold_bag, frame.shape, other_bench)
            if path.last_detection is not None:
                claimed.add(id(path.last_detection))
            if (result is None and new_pickup and jid == pickup.jewel_id
                    and path.last_interaction_t is not None and 0 <= t-path.last_interaction_t <= .8):
                result = path.last_interaction  # Transfer seen just before the pickup trigger completed.
            if result is not None:
                gold_observations[jid] = result
        packet_gold = [(position, tuple(det.c)) for det in raw_gold
                       if (position := packet_position(det.c, gold_bag, allow_box=True)) is not None]
        self.packet_gold_previous = [relative for relative, _ in packet_gold]
        self.packet_gold_history.append((t, self.packet_gold_previous, [pixels for _, pixels in packet_gold]))
        # Process the outgoing courier before starting the next one. Recording
        # ownership and transfer outcome are independent, even on the same frame.
        outgoing = self.flow.jewels.get(self.transfer.owner)
        if outgoing is not None and outgoing.status != INSIDE:
            interaction = self.transfer.observe(t, hand_mask, transfer_bag, frame.shape)
            if interaction is not None:
                observations[self.transfer.owner] = interaction
        if pickup.active and not pickup.ambiguous and pickup.jewel_id in self.flow.jewels:
            if self.flow.jewels[pickup.jewel_id].started is None:
                tr = next(tr for tr in self.tracker.tracks if tr.id == pickup.jewel_id)
                anchor = getattr(self.tracker, "bench_anchors", {}).get(tr.id, (tr.pos, None))[0]
                seed = getattr(self.tracker, "pickup_seeds", {}).get(tr.id, anchor)
                self.transfer.start(tr.id, seed, t)
                interaction = self.transfer.observe(t, hand_mask, transfer_bag, frame.shape)
                if interaction is not None:
                    observations[self.transfer.owner] = interaction
        # OR: a hand interaction wins when observed; otherwise use the moving
        # gold path owned by this pickup. Bench/old packet gold cannot claim it.
        for jid, result in gold_observations.items():
            jewel = self.flow.jewels[jid]
            if jewel.started is not None or (new_pickup and jid == pickup.jewel_id):
                existing = observations.get(jid)
                if existing is None or not existing.transfer_verified:
                    observations[jid] = result
        return observations

    def _observations(self, frame, t, bag):
        observations = {}
        if not self.flow:
            return observations
        expanded = None
        if bag is not None:
            x1, y1, x2, y2 = bag.box
            margin = max(12, round(max(x2 - x1, y2 - y1) * .04))
            expanded = cv2.dilate(bag.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
        for tr in self.tracker.tracks:
            if tr.id not in self.flow.jewels:
                continue
            if tr.id in getattr(self.tracker, "uncertain_ids", set()):
                continue
            if self.flow.jewels[tr.id].status == INSIDE:
                continue  # Completed placement is not queried again.
            if self.flow.jewels[tr.id].started is not None and getattr(self.tracker, "bench_anchors", None):
                continue
            det = self.tracker.returners.get(tr.id)
            if det is not None:
                point, box = det.c, det.box
                mask, origin = det.mask, det.origin
            elif abs(tr.det_seen - t) < .0001:
                point, box = tr.pos, tr.det_box
                mask, origin = tr.det_mask, tr.det_origin
            else:
                continue
            identity_ok = self.tracker.continuous_identity.get(tr.id, False)
            if self.tracker.id_model.ready and self.flow.jewels[tr.id].started is None:
                verdict, jid, _, _ = self.tracker.id_model.decide(original.crop_box(frame, box))
                if verdict != "ambiguous":
                    identity_ok = verdict == "jewel" and jid == tr.id
            observations[tr.id] = Observation(tuple(map(float, point)),
                packet_overlap=packet_overlap(mask, origin, bag.mask if bag is not None else None), identity_ok=identity_ok,
                near_packet=packet_overlap(mask, origin, expanded) >= .1,
                stationary_tolerance=max(3., frame.shape[1] * .005))
        return observations

    def _draw(self, frame, bag, strip_mask, hand_mask, *, include_gold=True):
        out = frame.copy()
        for mask, color in ((bag.mask if bag is not None else None, (60, 200, 60)),
                            (strip_mask, (0, 170, 255))):
            if mask is not None:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, contours, -1, color, 2)
        if self.tracker and self.tracker.roi is not None:
            cv2.polylines(out, [self.tracker.roi], True, (255, 190, 0), 2)
        if self.tracker and include_gold:
            draw_gold(out, self.tracker, self.last_t or time.time(),
                      {jid: j.status for jid, j in self.flow.jewels.items()} if self.flow else None)
        cv2.putText(out, datetime.fromtimestamp(self.last_t or time.time(), TIMEZONE).strftime("%Y-%m-%d %H:%M:%S IST"),
                    (12, out.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        self.packet_opening.draw(out)
        return out


class MainWindow(QtWidgets.QWidget):
    session_exported = QtCore.pyqtSignal(object)

    def __init__(self, *, auto_connect=False, handoff=None):
        super().__init__()
        self.setWindowTitle("Packet Sealing — Jewel Guard")
        self.worker = None
        self.handoff = handoff
        self.restart_pending = False
        self.regions_locked = False
        self.roi = []
        self.draft, self.drawing = [], None
        self.last_image = None
        self.output_directory = ROOT / "outputs"
        self.settings_path = ROOT / "packet_ui_settings.json"
        settings = {}
        if self.settings_path.is_file():
            try:
                settings = json.loads(self.settings_path.read_text())
            except (ValueError, OSError):
                pass
        # Older packet settings used a separate ROI at a different resolution.
        # Start from the tracker's actual zones unless explicitly redrawn here.
        self.roi_override = bool(settings.get("roi_override", False))
        self.roi = settings.get("roi", []) if self.roi_override else tracker_roi()
        self.source = QtWidgets.QLineEdit(settings.get("source") or tracker_source())
        self.source.setPlaceholderText("USB camera number, RTSP URL, or video path")
        self.connect_button = QtWidgets.QPushButton("Connect")
        self.connect_button.clicked.connect(self.connect_camera)
        self.finish_button = QtWidgets.QPushButton("Finish / Save")
        self.finish_button.clicked.connect(self.finish_session)
        self.finish_button.setEnabled(False)
        self.reset_button = QtWidgets.QPushButton("Reset / Start Over")
        self.reset_button.setToolTip("Save the current session, then restart jewel assignment and all packet checks from the beginning.")
        self.reset_button.clicked.connect(self.reset_process)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Camera / source:"))
        top.addWidget(self.source, 1)
        top.addWidget(self.connect_button)
        top.addWidget(self.finish_button)
        top.addWidget(self.reset_button)
        self.trigger_selector = QtWidgets.QComboBox()
        self.trigger_selector.addItems(MODES)
        self.trigger_selector.setCurrentText('Current Logic')
        self.trigger_selector.setToolTip('Developer trigger mode. Locked during acquisition and evidence export. Compare Only keeps Current Logic authoritative.')
        top.addWidget(QtWidgets.QLabel('Developer trigger:'))
        top.addWidget(self.trigger_selector)
        self.video = original.VideoLabel()
        self.video.setMinimumSize(640, 360)
        self.video.clicked.connect(self.click_video)
        self.roi_button = QtWidgets.QPushButton("Draw bench ROI")
        self.shared_roi_button = QtWidgets.QPushButton("Use Jewel Tracker ROI")
        self.shared_roi_button.clicked.connect(self.use_tracker_roi)
        self.roi_button.clicked.connect(lambda: self.begin_draw("roi"))
        self.folder_button = QtWidgets.QPushButton("Open saved PDFs / videos")
        self.folder_button.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.output_directory))))
        self.phase = QtWidgets.QLabel(("Camera starts automatically. " if auto_connect else
            "Choose the camera, ROI and developer trigger, then Connect. ")+"Lay all jewels separately in the ROI; J1, J2… assign when stable.")
        self.phase.setWordWrap(True)
        self.phase.setStyleSheet("font-weight:bold;font-size:16px;color:#075985;padding:8px")
        self.checks = QtWidgets.QLabel("Gold: INT8 | SLIC identities | Jewel Tracker ROI loaded" if self.roi else "Gold: INT8 | SLIC identities | Draw bench ROI")
        self.checks.setWordWrap(True)
        self.instruction = QtWidgets.QLabel("Pickup fixes the jewel ID and starts recording. Hand contact with the packet records an interaction only. Inferred transfer requires a continuous pickup-hand approach from outside across the packet boundary in two observations, or pickup-owned moving gold arriving from outside. The physical opening and hidden contents are not verified. Packet movement and brief detection gaps retain progress. The next pickup switches recording without failing the previous transfer. After all placements: put the packet on the test bed with its strip visible. Once verified, remove the strip. Keep the packet detected and hands clear while strip absence is checked. Confirmed strip removal completes sealing and stays retained. Then rotate the packet to show its number inside the bench ROI. Three matching OCR reads complete the session and save the PDF/videos.")
        self.instruction.setWordWrap(True)
        self.current_trigger_instruction = self.instruction.text()
        self.trigger_selector.currentTextChanged.connect(self.show_trigger_instruction)
        self.notice = QtWidgets.QLabel("")
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet("color:#9a3412;padding:6px")
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Jewel", "Initial photo", "Packing", "Evidence"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        self.table.setWordWrap(True)
        self.table.verticalHeader().hide()
        side = QtWidgets.QVBoxLayout()
        for widget in (self.shared_roi_button, self.roi_button, self.phase, self.checks,
                       self.instruction, self.table, self.notice, self.folder_button):
            side.addWidget(widget)
        panel = QtWidgets.QWidget()
        panel.setLayout(side)
        panel.setMinimumWidth(460)
        layout = QtWidgets.QHBoxLayout()
        layout.addWidget(self.video, 3)
        layout.addWidget(panel, 2)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addLayout(top)
        outer.addLayout(layout, 1)
        self.resize(1400, 850)
        self.preview_source_size = None
        self.preview_timestamp = None
        self.preview_timer = QtCore.QTimer(self)
        self.preview_timer.timeout.connect(self.refresh_preview)
        self.preview_timer.start(original.PREVIEW_INTERVAL_MS)
        if auto_connect:
            QtCore.QTimer.singleShot(0, self.connect_camera)

    def show_trigger_instruction(self, mode):
        if mode == 'Current Logic':
            self.instruction.setText(self.current_trigger_instruction)
        elif mode == 'Compare Only':
            self.instruction.setText('Current Logic remains authoritative. Enhanced landmark pickup and transfer run as shadow observations using the same hand pass. Compare their independent states in transfer diagnostics and the PDF; shadow results do not confirm pickup or placement.')
        else:
            self.instruction.setText('A grip starts provisional recording with pre-roll. Pickup needs jewel departure and same-hand movement. The carrier hand remains separate from the packet-supporting hand. Pickup, transfer, boundary entry, release and placement have independent states. Missing observations remain unverified. '+
                ('Purity-style Trigger verifies pickup and records transfer evidence; enhanced insertion inference is disabled. ' if mode == 'Purity-style Trigger' else
                 'Placement inference additionally requires carried-gold approach, boundary entry, grip release and actual hand withdrawal. ')+
                'The next jewel can start before the previous placement is verified. Strip checks, packet-number capture and Finish / Save remain independent.')

    def use_tracker_roi(self):
        if self.regions_locked:
            return
        roi = tracker_roi()
        if not roi:
            self.notice.setText("Jewel Tracker has no saved bench ROI.")
            return
        self.roi, self.roi_override = roi, False
        try:
            saved = json.loads(self.settings_path.read_text()) if self.settings_path.is_file() else {}
            saved.update(roi=self.roi, roi_override=False)
            self.settings_path.write_text(json.dumps(saved, indent=2))
        except (OSError, ValueError):
            pass
        self.send("zones", self.roi)
        self.notice.setText("Loaded the bench ROI from Jewel Tracker zones.json.")

    def refresh_preview(self):
        worker = self.worker
        grabber = worker.grabber if worker else None
        if grabber is None:
            return
        frame, timestamp = grabber.latest(self.preview_timestamp)
        if frame is None:
            return
        self.preview_timestamp = timestamp
        source_size = (frame.shape[1], frame.shape[0])
        worker.live_overlay.render(frame, timestamp)
        if hasattr(worker, "gold_overlay"):
            worker.gold_overlay.render(frame, timestamp)
        if self.roi:
            cv2.polylines(frame, [np.asarray(self.roi, np.int32)], True, (255, 190, 0), 2)
        if frame.shape[1] > 1280:
            frame = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])), interpolation=cv2.INTER_AREA)
        self.preview_source_size = source_size
        self.show_frame(original.to_qimage(frame).copy())

    def connect_camera(self):
        if self.worker is not None and self.worker.isRunning():
            return
        value = self.source.text().strip()
        if not value:
            self.notice.setText("Enter a camera number, RTSP URL, or video path.")
            return
        source = int(value) if value.isdigit() else value
        if not self.roi_override:
            self.roi = tracker_roi()
        self.preview_timestamp = None
        self.regions_locked = False
        previous = self.worker
        self.worker = (PacketWorker(source, self.roi, self, handoff=self.handoff) if self.handoff else
                       PacketWorker(source, self.roi, self))
        self.worker.trigger_mode = self.trigger_selector.currentText()
        if previous is not None and hasattr(previous, "deleteLater"):
            previous.deleteLater()
        self.worker.state.connect(self.show_state)
        self.worker.notice.connect(self.notice.setText)
        self.worker.failed.connect(self.show_error)
        self.worker.exported.connect(self.show_export)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()
        self.trigger_selector.setEnabled(False)
        self.connect_button.setEnabled(False)
        self.source.setEnabled(False)
        self.finish_button.setEnabled(True)
        self.roi_button.setEnabled(True)
        self.shared_roi_button.setEnabled(True)
        self.table.setRowCount(0)
        self.notice.clear()
        if self.handoff:
            self.source.setEchoMode(QtWidgets.QLineEdit.Password)
            for control in (self.reset_button, self.roi_button, self.shared_roi_button):
                control.setEnabled(False)
            self.phase.setText("Continue packing the tested jewels using their existing IDs.")

    def reset_process(self):
        if self.restart_pending:
            return
        self.restart_pending = True
        self.reset_button.setEnabled(False)
        self.drawing, self.draft = None, []
        if self.worker is not None and self.worker.isRunning():
            if self.worker.flow is None or not self.worker.flow.sealed:
                self.worker.last_status = "Process reset by operator; previous session saved incomplete."
            self.worker.stop()
            self.finish_button.setEnabled(False)
            self.roi_button.setEnabled(False)
            self.shared_roi_button.setEnabled(False)
            self.phase.setText("Resetting process — saving current session…")
            self.notice.setText("The new process starts automatically after evidence export finishes. Lay all jewels separately in the ROI.")
        else:
            self._restart_after_save()

    def _restart_after_save(self):
        if not self.restart_pending:
            return
        self.restart_pending = False
        previous, self.worker = self.worker, None
        if previous is not None and hasattr(previous, "deleteLater"):
            previous.deleteLater()
        self.regions_locked = False
        self.drawing, self.draft = None, []
        self.table.clearContents()
        self.table.setRowCount(0)
        self.preview_timestamp = self.preview_source_size = self.last_image = None
        self.video.clear()
        self.video.frame_size = None
        self.video.setText("Starting new process…")
        self.phase.setText("Starting from the beginning. Lay all jewels separately for fresh J1, J2… assignment.")
        self.checks.setText("Gold: INT8 | Packet: waiting | Strip: waiting | Sealing: waiting")
        self.checks.setToolTip("")
        self.reset_button.setEnabled(True)
        self.connect_camera()

    def send(self, name, value=None):
        if self.worker and self.worker.isRunning():
            self.worker.command(name, value)
        else:
            self.notice.setText("Connect the camera first.")

    def begin_draw(self, kind):
        if self.regions_locked:
            return
        self.drawing, self.draft = kind, []
        self.notice.setText(f"Draw {kind}: left-click corners; right-click to finish (at least 3 points).")

    def click_video(self, x, y, left):
        if not self.drawing or self.regions_locked:
            return
        if left:
            self.draft.append((x, y))
        elif len(self.draft) >= 3:
            polygon = np.asarray(self.draft, np.int32)
            if cv2.contourArea(polygon) < 100:
                self.notice.setText("Draw a larger polygon with corners in order.")
                return
            self.roi = list(self.draft)
            self.roi_override = True
            self.drawing, self.draft = None, []
            # Keep credentials out of the settings file.
            value = self.source.text().strip()
            self.settings_path.write_text(json.dumps(dict(roi=self.roi,
                roi_override=self.roi_override, source=value if value.isdigit() else None), indent=2))
            self.send("zones", self.roi)
            self.notice.setText("Bench ROI saved. The bag model defines the packet ROI automatically.")
        if self.last_image is not None:
            self.show_frame(self.last_image)

    def show_frame(self, image):
        self.last_image = image
        image = image.copy()
        painter = QtGui.QPainter(image)
        if self.preview_source_size:
            painter.scale(image.width() / self.preview_source_size[0], image.height() / self.preview_source_size[1])
        painter.setPen(QtGui.QPen(QtGui.QColor("yellow"), 3))
        if self.draft:
            points = [QtCore.QPoint(x, y) for x, y in self.draft]
            painter.drawPolyline(QtGui.QPolygon(points))
            for point in points:
                painter.drawEllipse(point, 5, 5)
        painter.end()
        self.video.set_frame(image, self.preview_source_size)

    def show_state(self, state):
        self.phase.setText(state["phase"])
        strip = ("removed (retained)" if state.get("strip_removed") else
                 state["strip"] if state["strip_enabled"] else "waiting for assignment")
        stationary = "test-bed baseline retained" if state.get("strip_armed") and not state["packet_stationary"] else str(state["packet_stationary"])
        hand_status = ('clear' if state['clear'] else 'present') if state.get('packet_hand_scope', True) else 'unverified'
        sealing = {'inferred_from_strip_removal': 'sealed (strip removal)',
                   'classifier_confirmed': 'sealed (classifier)'}.get(state['closure'], 'not verified')
        self.checks.setText(f"Gold: INT8 | Packet: {'verified' if state['packet'] else 'motion tracking' if state.get('packet_source') == 'motion' else 'visibility pending'} | Strip: {strip} | Packet hands: {hand_status} | Stationary: {stationary} | Sealing: {sealing} | SLIC IDs: {'ready' if state['identities'] else 'preparing'}")
        classification = state.get('packet_classification', {})
        number = state.get('packet_number', {})
        raw_score = classification.get('confidence')
        display_score = classification.get('display_confidence')
        raw_view = classification.get('status', 'unavailable').replace('_', ' ')
        if raw_score is not None:
            raw_view += f' {raw_score:.0%}'
        display_view = classification.get('display_status', 'pending').replace('_', ' ')
        if display_score is not None:
            display_view += f' {display_score:.0%}'
        display_view += ' (held)' if classification.get('display_held') else ' (fresh)'
        self.checks.setText(self.checks.text()+' | Current view: '+raw_view+' | Smoothed view: '+display_view
                           +' | Packet number: '+str(number.get('text') or 'not captured')+' ('+number.get('status', 'pending')+')')
        transfer = state.get('landmark_transfer', {})
        if transfer:
            episodes = transfer.get('episodes', [])
            if episodes:
                latest = episodes[-1]
                phases = ' / '.join(latest.get(key, 'PENDING') for key in ('pickup', 'transfer', 'entry', 'release', 'placement'))
                self.checks.setText(self.checks.text()+' | '+state.get('trigger_mode', '')+': '+phases)
        if state.get('identity_status') in ('UNASSIGNED', 'UNCERTAIN'):
            self.checks.setText(self.checks.text() + ' | Identity: ' + state['identity_status'] + ' — surveillance recording retained')
        self.checks.setToolTip(state["closure_message"])
        diagnostic = state.get('sealing_diagnostic', {})
        if diagnostic:
            self.checks.setText(self.checks.text()+f" | Removal: {diagnostic.get('absent_hits', 0)}/5, {diagnostic.get('clear_seconds', 0):.1f}/1.0 s | {diagnostic.get('blocker', '')}")
        opening=state.get('packet_opening',{})
        label=opening.get('label')
        description=(f"{label} {opening.get('probability',0):.0%} ({'consistent' if opening.get('consistent') else 'unconfirmed'})"
                     if label else opening.get('status','unavailable'))
        self.checks.setText(self.checks.text()+' | Packet view: '+description+
                            ' | OCR: '+state.get('ocr_preparation', 'not_started'))
        self.roi_button.setEnabled(state["can_draw"] and not self.handoff)
        self.shared_roi_button.setEnabled(state["can_draw"] and not self.handoff)
        self.regions_locked = not state["can_draw"]
        if self.regions_locked:
            self.drawing, self.draft = None, []
        self.output_directory = Path(state["directory"])
        selected = self.table.currentRow()
        if self.table.rowCount() != len(state["jewels"]):
            self.table.setRowCount(len(state["jewels"]))
        for row, item in enumerate(state["jewels"]):
            cell = self.table.item(row, 0)
            if cell is None:
                cell = QtWidgets.QTableWidgetItem()
                self.table.setItem(row, 0, cell)
            value = f"J{item['id']}"
            if cell.text() != value:
                cell.setText(value)
            label = self.table.cellWidget(row, 1)
            if label is None:
                label = QtWidgets.QLabel()
                label._packet_thumb = None
                self.table.setCellWidget(row, 1, label)
            if label._packet_thumb is not item["thumb"]:
                if item["thumb"] is not None:
                    label.setPixmap(QtGui.QPixmap.fromImage(original.to_qimage(item["thumb"])).scaled(90, 65, QtCore.Qt.KeepAspectRatio))
                else:
                    label.clear()
                label._packet_thumb = item["thumb"]
            for column, key in ((2, "status"), (3, "note")):
                cell = self.table.item(row, column)
                if cell is None:
                    cell = QtWidgets.QTableWidgetItem()
                    self.table.setItem(row, column, cell)
                if cell.text() != item[key]:
                    cell.setText(item[key])
                color = ("#dcfce7" if item["status"] == INSIDE else
                         "#ffedd5" if item["status"] == "Uncertain" else "transparent")
                if cell.background().color() != QtGui.QColor(color):
                    cell.setBackground(QtGui.QColor(color))
            if self.table.rowHeight(row) != 85:
                self.table.setRowHeight(row, 85)
        if 0 <= selected < self.table.rowCount() and self.table.currentRow() != selected:
            self.table.selectRow(selected)

    def finish_session(self):
        if self.worker:
            self.worker.stop()
            self.finish_button.setEnabled(False)
            self.roi_button.setEnabled(False)
            self.shared_roi_button.setEnabled(False)
            self.notice.setText("Finishing recording and exporting evidence. Please keep this window open.")

    def show_error(self, message):
        self.notice.setText(message)
        self.phase.setText("Attention required")

    def show_export(self, result):
        self.session_exported.emit(result)
        self.output_directory = Path(result["directory"])
        number = result.get('packet_number', {})
        phase = (f"Sealed — packet number: {number['text']}" if number.get('status') == 'confirmed' else
                 "Sealed — packet number not confirmed") if result['sealed'] else "Session saved — incomplete / review required"
        if result.get('placement_review_required'):
            phase += ' — jewel placements require review'
        self.phase.setText(phase)
        size = "All evidence groups met the 2 MB target." if result["all_budgets_met"] else "Some evidence exceeds 2 MB; source recording retained."
        self.notice.setText(f"{size}\nSaved to: {self.output_directory}")
        final = {j["id"]: j for j in result["jewels"]}
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is None:
                continue
            jewel = final.get(int(item.text()[1:]))
            if jewel:
                for column, key in ((2, "status"), (3, "note")):
                    cell = QtWidgets.QTableWidgetItem(jewel[key])
                    cell.setBackground(QtGui.QColor("#dcfce7" if jewel["status"] == INSIDE else "#ffedd5"))
                    self.table.setItem(row, column, cell)

    def worker_finished(self):
        self.trigger_selector.setEnabled(True)
        self.connect_button.setEnabled(not self.handoff or (self.worker is not None and self.worker.flow is None))
        self.connect_button.setText("New session / Connect")
        self.source.setEnabled(not self.handoff)
        self.finish_button.setEnabled(False)
        if self.restart_pending:
            QtCore.QTimer.singleShot(0, self._restart_after_save)
            return
        self.reset_button.setEnabled(not self.handoff)
        if self.worker and self.worker.flow is None:
            self.phase.setText("Session ended. No jewels were captured.")

    def closeEvent(self, event):
        self.restart_pending = False  # Closing cancels a queued automatic restart.
        if self.worker and self.worker.isRunning():
            self.finish_session()
            self.notice.setText("Saving evidence. Close the window after export finishes.")
            event.ignore()
        else:
            self.preview_timer.stop()
            event.accept()
