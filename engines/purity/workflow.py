"""Non-blocking pickup/rub/acid workflow with recorded-frame recovery.

Tracking evidence owns identity. The acid runtime owns the material prediction.
Neither a missed jewel nor a failed rub mask overwrites that prediction.
"""
from __future__ import annotations

from shared.paths import PURITY_DATA, SEALING_DATA
from contextlib import nullcontext
from engines.purity.deferred_classification import (CURRENT, OFFLINE, DEFERRED_MODES,
    DeferredClassification, predict_prepared)
from shared.inference.resources import native_budget, recovery_context, resource_slot, verification_deadline
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import copy
import threading
import time
import uuid
import json
import pickle
import os
from datetime import datetime
from collections import deque

import cv2
import numpy as np

from new_rub_detection.flow import RubCheck
from new_rub_detection.geometry import DEST, project_mask
from rub_preparation import clear_surface, draw_acid_roi
from session_evidence import FrameJournal, atomic_json, write_report
from acid_freshness import AcidHistory, FreshAcidGate, changed_pixels, footprint, normalized, DEST as ACID_DEST
from acid_application import AcidApplicationVerifier, ACID_ROI_MARGIN, acid_roi_support, acid_roi_interference, baseline_roi_interference, visible_patch
from acid_test.onnx_detector import ACID_DETECTION_CONFIDENCE, ACID_STONE_PADDING
from acid_area import AcidAreaMeasurement, region_box, compare_area
from acid_test.flow import pad_bbox
from classification_crop import ClassificationCrop, extract_crop
from rubbing_recovery import recover_contact
from sop_evidence import contact_region, validate_mark, local_motion

from engines.purity.box_trigger import BoxRecordingTrigger, StoneRecordingArea, HAND_CHECK_S, pixel_box
from engines.purity.hand_entry import (
    GOLD_MAX_AGE, IDENTITY_WINDOW, RETURN_WINDOW, SIMPLIFIED, WITHOUT_GRIP, HandEntries, LiveJewelEvidence,
    sample_hands, stone_region,
)
from engines.purity.rub_completion import observe_departure, outside_stone
from engines.purity.jewel_transfer import JewelTransferEvidence
from engines.purity.activity_observation import observe_activity, status_text
from engines.purity.baseline_policy import timing_rejection, resolved_candidate_times, baseline_ready_at
from engines.purity.baseline_capture import lock_baseline
from engines.purity.image_fallbacks import capture_clear_stone
from engines.purity.stone_clearance import CLEAR_SECONDS, MAX_CLEAR_GAP, comparison_obstruction
from engines.purity.result_status import material_result_text
from engines.purity.acid_visual_evidence import retain_candidate, save_visual_evidence
from shared.inference.model_registry import model_path
from engines.purity.multi_region import MultiRegionSession, MODES
from engines.purity.selective_recovery import (
    ACID_PRIORITY, RECOVERY_SLOT, COMPRESSION_ON_CLOSE, RECOVERY_MODES,
    ObservationCache, RecoveryBudget, sample_indices,
)


def _recording_hands():
    from engines.sealing.hand_tracking import HandKeypoints
    return HandKeypoints(model_path('sealing.hand_landmarks'), video=True,
                         detection_confidence=.25, presence_confidence=.25)


def recording_assignment(record):
    """A single pickup candidate is a display link, never a confirmed identity."""
    if record.get('jewel_id') is not None:
        return dict(recording_assignment='CONFIRMED', recording_candidate_id=None)
    if 'recording_candidate_ids' in record:
        ids = record['recording_candidate_ids']
        provisional = len(ids) == 1 and record.get('identity_status') != 'UNASSIGNED'
        return dict(recording_assignment='PROVISIONAL' if provisional else 'UNASSIGNED',
                    recording_candidate_id=ids[0] if provisional else None,
                    recording_candidate_ids=ids)
    trigger = record.get('recording_trigger') or {}
    ids = trigger.get('candidate_ids', [])
    if trigger.get('provisional') and len(ids) == 1 and isinstance(ids[0], int) and ids[0] > 0:
        return dict(recording_assignment='PROVISIONAL', recording_candidate_id=ids[0])
    return dict(recording_assignment='UNASSIGNED', recording_candidate_id=None)


from engines.purity.pickup_trigger import HAND, PICKUP_STATES, visibility, choose_hand_jewel
# Trial policy: covered jewels remain tracked, but cannot start a test cycle.

PICKUP_OWNERSHIP_WAIT_S = 1.25
UNVERIFIED_PICKUP_SECONDS = 12.
PICKUP_OWNERSHIP_REASONS = (
    'recognized_gold_arrival', 'unique_home_departure', 'home_departure_and_return',
)

PHASE_TITLES = {
    'WAIT_FOR_JEWEL_DEPARTURE': 'RUBBING END UNCONFIRMED — RECORDING CONTINUES',
    'WAIT_FOR_BASELINE': 'WAITING FOR BASELINE',
    'BASELINE_UNVERIFIED': 'BASELINE UNVERIFIED',
    'WAIT_FOR_CONTACT': 'WAITING FOR JEWEL / STONE OVERLAP',
    'WAIT_FOR_HAND_ENTRY': 'WAITING FOR HAND ENTRY',
    'WAIT_FOR_BOX': 'WAITING FOR GRIP NEAR STONE',
    'STONE_LOCALIZATION_PENDING': 'STONE LOCALIZATION PENDING — RECORDING BUFFER ACTIVE',
    'WAIT_FOR_GRIP': 'GRIP REGION AVAILABLE — WAITING FOR PICKUP / GRIP',
    'PROVISIONAL_GRIP': 'PROVISIONAL WORKING ZONE — RECORDING BUFFER ACTIVE',
    'CONTACT_POSSIBLE': 'POSSIBLE JEWEL CONTACT / RECORDING',
    'BEFORE_CAPTURE': 'CAPTURING BEFORE STONE', 'BEFORE_READY': 'BEFORE STONE CAPTURED',
    'WAIT_FOR_STONE': 'WAITING FOR CLEAR STONE', 'RUBBING': 'RUBBING CONTACT OBSERVED',
    'PICKUP': 'JEWEL IN HAND / CONTACT NOT CONFIRMED',
    'WAIT_FOR_PLACEMENT': 'ACID MONITORING / COMPARISON PENDING',
    'MASK_CHECK': 'CHECKING NEW RUBBED MASK', 'BASELINE': 'BASELINE CAPTURE',
    'WAIT_FOR_ACID': 'WAITING FOR ACID', 'REACTION': '5 SECOND REACTION',
    'ACID_CANDIDATE': 'RECORDING / VERIFYING ACID CANDIDATE',
    'PROCESSING': 'PROCESSING ACID RESULT', 'DONE': 'DONE',
    'CLASSIFICATION_PENDING':'Classification Pending', 'REACTION_RESULTS':'Reaction Results / Monitoring Stone',
    'INCOMPLETE':'FINALIZED / INCOMPLETE EVIDENCE',
    'PROVISIONAL_SAVED':'PROVISIONAL RECORDING SAVED',
}

BASELINE_VALIDATION_SECONDS = 3.
BASELINE_HISTORY_LIMIT = 12


def surface_ready_at(attempt):
    """A clear post-rub stone can arm capture without claiming jewel return."""
    return attempt.get('surface_ready_at') if attempt.get('surface_ready_at') is not None else attempt.get('returned')


def workflow_lines(state, completed=()):
    prefix = f"J{state['jewel_id']} | " if state.get('jewel_id') is not None else ''
    title = PHASE_TITLES.get(state.get('phase'), state.get('phase', 'STARTING'))
    lines = [prefix+'PROCESS: '+title]
    mask = state.get('mask_state')
    acid = state.get('acid_state')
    evidence = []
    if mask:
        evidence.append('NEW RUB: '+mask)
    if acid:
        evidence.append('ACID: '+acid)
    if evidence:
        lines.append(' | '.join(evidence))
    if state.get('remaining') is not None:
        lines.append(f"REACTION LEFT: {state['remaining']:.1f}/5.0 s")
    if state.get('mask_uncertain'):
        lines.append('MASK VISIBILITY UNCERTAIN - last position retained')
    if completed:
        lines.append('DONE: '+', '.join(f'J{jid}' for jid in completed))
    return lines


def draw_workflow(vis, state, completed=(), acid=None):
    """Development overlay only; original camera evidence stays unannotated."""
    lines = workflow_lines(state, completed)
    height = 28*len(lines)+12
    width = min(vis.shape[1]-20, 1100)
    cv2.rectangle(vis, (10, 48), (max(20, width), min(vis.shape[0]-1, 48+height)), (24, 24, 24), -1)
    colour = (80, 230, 130) if state.get('phase') in ('REACTION', 'DONE', 'BEFORE_READY') else (30, 210, 255)
    for index, line in enumerate(lines):
        while cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .6, 1)[0][0] > width-25 and len(line) > 5:
            line = line[:-4]+'...'
        cv2.putText(vis, line, (18, 73+28*index), cv2.FONT_HERSHEY_SIMPLEX, .6, colour, 1, cv2.LINE_AA)
    if acid and acid.get('bbox') is not None:
        box=np.asarray(acid['bbox'],float)
        if box.shape==(4,) and np.isfinite(box).all():
            x1,y1,x2,y2=map(int,box)
            cv2.rectangle(vis,(x1,y1),(x2,y2),(0,200,255),2)
            cv2.putText(vis,'Last acid candidate - unverified' if not acid.get('detected') else 'Acid patch observed',
                        (x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,200,255),2)
    return vis


def evidence_reason(message):
    message = str(message).replace('RETAKE - ', '').replace('Please rub on a clear area and retry.', '')
    replacements = {
        'remove hands and jewellery from the stone, then capture again': 'stone surface was covered',
        'stone corners unclear; expose the complete surface': 'stone corners were not fully visible',
        'expose one complete stone': 'complete stone surface was not detected',
    }
    for instruction, reason in replacements.items():
        message = message.replace(instruction, reason)
    return message.strip()






def box_of(quad):
    return tuple(np.r_[np.floor(quad.min(0)), np.ceil(quad.max(0))].astype(int))


def inside_roi(quad, roi):
    """Check the stone centre; edge/corner overhang must not block acid arming."""
    if quad is None or roi is None:
        return False
    centre = np.asarray(quad, np.float32).mean(axis=0)
    return cv2.pointPolygonTest(np.asarray(roi, np.float32),
                               tuple(map(float, centre)), False) >= 0


def surface_covered(frame, stone):
    """Broad bright/cloth coverage, separately from an uncertain pose/tool tip."""
    if stone is None:
        return False
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = np.clip(stone, [0, 0, 0, 0], [w, h, w, h]).astype(int)
    crop = frame[y1:y2, x1:x2]
    if not crop.size:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    skin = (hsv[:, :, 0] <= 14) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] > 60)
    light = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) > 110
    return float(light.mean()) > .65 and float(skin.mean()) < .10


def reaction_covered(frame, box):
    """Check only the acid detector ROI plus the shared small margin."""
    if box is None:return False
    h,w=frame.shape[:2]
    x1,y1,x2,y2=box
    x1,y1=max(0,int(x1)),max(0,int(y1))
    x2,y2=min(w,int(x2)),min(h,int(y2))
    if x2<=x1 or y2<=y1:return True
    region=np.zeros((h,w),np.uint8)
    region[y1:y2,x1:x2]=1
    support=acid_roi_support(region)
    x,y,cw,ch=cv2.boundingRect(support.astype(np.uint8))
    return acid_roi_interference(frame[y:y+ch,x:x+cw],support[y:y+ch,x:x+cw]) is not None


def reaction_region_covered(frame, box, source_quad, current_quad, clear, baseline=None):
    """Use the same stone-relative ROI and interference checks as confirmation."""
    # Whole-stone clearance is unrelated to whether this acid ROI is visible.
    if source_quad is None or current_quad is None or box is None:
        return True
    image=normalized(frame,current_quad)
    support=acid_roi_support(footprint(box,source_quad))
    return acid_roi_interference(image,support,baseline=baseline) is not None


class StonePose:
    """Cheap corner continuity between sparse model observations.

    Missing/covered geometry preserves the previous pose with uncertain=True.
    Corner transforms are explicitly recorded as a limited-motion assumption;
    a symmetric stone's rotation cannot be proven after complete occlusion.
    """
    def __init__(self):
        self.quad = None
        self.geometry_quad = None
        self.geometry_ts = None
        self.geometry_bounds = None
        self.uncertain = True
        self.last_clear = None
        self.stable_since = None
        self.recovery_quad = None
        self.recovery_since = None
        self.recovery_last = None
        self.recovery_frames = 0
        self.generation = 0
        self.recovered_at = None

    def _reset_recovery(self):
        self.recovery_quad = self.recovery_since = self.recovery_last = None
        self.recovery_frames = 0

    def monitoring_quad(self, stone=None):
        """Keep established coordinates through outline loss on a stationary bed.

        Detector-supported displacement invalidates this continuity assumption;
        outline recovery, rather than elapsed time, establishes the new pose.
        """
        quad = self.geometry_quad
        if quad is None:
            return None
        if stone is not None:
            old = self.geometry_bounds if self.geometry_bounds is not None else box_of(quad)
            low = np.maximum(old[:2], stone[:2])
            high = np.minimum(old[2:], stone[2:])
            intersection = float(np.prod(np.maximum(0, high-low)))
            old_area = max(1., (old[2]-old[0])*(old[3]-old[1]))
            new_area = max(1., (stone[2]-stone[0])*(stone[3]-stone[1]))
            if intersection/max(1., old_area+new_area-intersection) < .65:
                return None
        return quad.copy()

    def update(self, frame, timestamp, stone):
        if stone is None:
            self._reset_recovery()
            self.uncertain, self.stable_since = True, None
            return False
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(float, stone)
        pad = .18*max(x2-x1, y2-y1)
        x1, y1 = max(0, int(x1-pad)), max(0, int(y1-pad))
        x2, y2 = min(w, int(x2+pad)), min(h, int(y2+pad))
        region = frame[y1:y2, x1:x2]
        if not region.size:
            self._reset_recovery()
            self.uncertain, self.stable_since = True, None
            return False
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        dark = (gray < 110).astype(np.uint8)*255
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        expected = max(1., (stone[2]-stone[0])*(stone[3]-stone[1]))
        for contour in contours:
            area = cv2.contourArea(contour)
            if not .65*expected <= area <= 1.45*expected:
                continue
            corners = cv2.approxPolyDP(contour, .025*cv2.arcLength(contour, True), True)
            if len(corners) != 4 or not cv2.isContourConvex(corners):
                continue
            quad = corners.reshape(4, 2).astype(np.float32)+(x1, y1)
            # Do not initialize a reference from a dark hand/bench contour
            # extending substantially beyond the detected stone.
            detector_margin = .10*np.sqrt(expected)
            if (np.any(quad.min(0) < np.asarray(stone[:2])-detector_margin)
                    or np.any(quad.max(0) > np.asarray(stone[2:])+detector_margin)):
                continue
            center = quad.mean(0)
            quad = quad[np.argsort(np.arctan2(quad[:, 1]-center[1], quad[:, 0]-center[0]))]
            quad = np.roll(quad, -np.argmin(quad.sum(1)), axis=0)
            if self.quad is not None:
                quad = min((np.roll(quad, k, axis=0) for k in range(4)),
                           key=lambda q: float(np.linalg.norm(q-self.quad, axis=1).sum()))
            candidates.append(quad.astype(np.float32))
        if not candidates:
            self._reset_recovery()
            self.uncertain, self.stable_since = True, None
            return False
        quad = max(candidates, key=cv2.contourArea)
        jump = self.quad is not None and np.max(np.linalg.norm(quad-self.quad, axis=1)) > .4*np.sqrt(expected)
        if jump:
            # Reacquire only a repeated outline supported by the current stone
            # detector, never a single hand/cloth contour or stale camera frame.
            low, high = quad.min(0), quad.max(0)
            intersection = np.prod(np.maximum(0, np.minimum(high,stone[2:])-np.maximum(low,stone[:2])))
            union = expected + np.prod(high-low) - intersection
            supported = intersection/max(1.,union) >= .7
            if not supported:
                self._reset_recovery()
                self.uncertain, self.stable_since = True, None
                return False
            if (self.recovery_quad is None or self.recovery_last is None
                    or timestamp-self.recovery_last > .65
                    or np.max(np.linalg.norm(quad-self.recovery_quad,axis=1)) > 6):
                self.recovery_quad, self.recovery_since = quad.copy(), timestamp
                self.recovery_frames = 0
            if self.recovery_last is None or timestamp > self.recovery_last:
                self.recovery_frames += 1
                self.recovery_last = timestamp
            if self.recovery_frames < 3 or timestamp-self.recovery_since < .2:
                self.uncertain, self.stable_since = True, None
                return False
            self.generation += 1
            self.recovered_at = timestamp
            self._reset_recovery()
        else:
            self._reset_recovery()
        # Reliable boundary geometry can coexist with a hand away from the acid
        # ROI. Preserve it separately from whole-surface clearance for photos.
        self.geometry_quad, self.geometry_ts = quad.copy(), timestamp
        self.geometry_bounds = tuple(stone)
        mask = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), quad.astype(np.int32), 255)
        try:
            clear_surface(frame, mask)
        except RuntimeError:
            self.uncertain, self.stable_since = True, None
            return False
        moved = self.quad is None or np.max(np.linalg.norm(quad-self.quad, axis=1)) > 6
        if moved or self.uncertain or self.stable_since is None:
            self.stable_since = timestamp
        self.quad, self.uncertain, self.last_clear = quad, False, timestamp
        return True


class RubReference:
    def __init__(self, models, frame, timestamp, tracked_quad, revision=None):
        if tracked_quad is None:
            stone, marks, quad = models.photo(frame)
        else:
            quad = np.asarray(tracked_quad, np.float32).copy()
            stone = cv2.fillConvexPoly(np.zeros(frame.shape[:2], np.uint8), quad.astype(np.int32), 255)
            marks = models.marks(frame)
        self.check = RubCheck()
        self.before = self.check.before(frame, stone, marks, quad)
        self.quad, self.timestamp = quad, timestamp
        self.frame = frame
        self.revision = revision

    def after(self, models, frame, timestamp, tracked_quad, observe_marks=None):
        if timestamp <= self.timestamp:
            return dict(status='UNCONFIRMED', message='No pre-rubbing reference precedes this frame.')
        if tracked_quad is None:
            return dict(status='UNCONFIRMED', message='Stone corner position was uncertain in this frame.')
        quad = np.asarray(tracked_quad, np.float32).copy()
        stone = cv2.fillConvexPoly(np.zeros(frame.shape[:2], np.uint8), quad.astype(np.int32), 255)
        if observe_marks is not None:
            marks,boxes=observe_marks()
        elif callable(getattr(type(models),'mark_observation',None)):
            marks,boxes = models.mark_observation(frame)
        else:
            marks=models.marks(frame)
            contours,_=cv2.findContours(marks,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            boxes=[]
            for contour in contours:
                x,y,w,h=cv2.boundingRect(contour);boxes.append((x,y,x+w,y+h))
        result = self.check.after(frame, stone, marks, quad,
                    frame_to_reference=cv2.getPerspectiveTransform(quad.astype(np.float32), DEST),
                    alignment_detail='Tracked corner continuity; orientation assumed under limited motion')
        result['quad'], result['timestamp'] = quad, timestamp
        result['frame'] = frame
        result['photo_timestamp']=timestamp
        result['photo_quad']=quad
        result['observed_mark_mask'] = cv2.warpPerspective(marks,
            cv2.getPerspectiveTransform(quad, ACID_DEST), (256,256), flags=cv2.INTER_NEAREST)
        if result['status'] == 'NEW_RUB':
            result['roi_mask'] = project_mask(result['new_mask'], frame.shape, result['frame_to_reference'])
            # Keep the original detector rectangles for display. Pixel-change
            # evidence still checks newness/persistence; it is never presented
            # as segmentation from this box detector.
            display=np.zeros_like(result['new_mask'])
            selected=[]
            for box in boxes:
                x1,y1,x2,y2=box
                points=np.float32([[[x1,y1],[x2-1,y1],[x2-1,y2-1],[x1,y2-1]]])
                points=cv2.perspectiveTransform(points,result['frame_to_reference'])[0]
                normalized_box=cv2.fillConvexPoly(np.zeros_like(display),np.rint(points).astype(np.int32),255)
                if not np.any((normalized_box>0)&(result['new_mask']>0)):continue
                display |= normalized_box
                selected.append(list(map(int,box)))
            result['display_mask_reference']=display
            result['rub_detection_boxes']=selected
            result['rub_display_kind']='DETECTION_RECTANGLE'
            result['display_roi_mask']=project_mask(display,frame.shape,result['frame_to_reference'])
            result['photo']=draw_acid_roi(frame.copy(),result['display_roi_mask'])
            result['preview']=draw_acid_roi(cv2.warpPerspective(frame,result['frame_to_reference'],
                (display.shape[1],display.shape[0])),display)
        return result


def set_record_review_status(record):
    freshness_unverified = record.get('fresh_application_status') in ('UNVERIFIED', 'UNCERTAIN')
    identity_uncertain = (
        record.get('reference_provisional')
        or record.get('ownership_conflict')
        or record.get('recording_assignment') in ('PROVISIONAL', 'UNASSIGNED')
        or (record.get('rub_departure') or {}).get('association') == 'UNASSIGNED_ACTIVITY_OBJECT'
    )
    verified = (record.get('rubbing_verified') and record.get('mask_evidence_status')=='VERIFIED'
                and record.get('acid_onset') is not None and record.get('acid_area_bbox')
                and record.get('prediction') and record.get('reaction_coverage_status')=='COMPLETE'
                and record.get('acid_target_status')=='ACID_OVERLAPS_NEW_RUB' and not freshness_unverified)
    record['sop_review_status'] = 'VERIFIED' if verified and not identity_uncertain else 'REVIEW_REQUIRED'

class ContinuousMonitor(threading.Thread):
    def __init__(self, directory, snapshot, models, acid_models, emit, rub_observer=None, inactivity_seconds=None, pickup_debounce=None, require_pickup_ownership=False):
        super().__init__(name='continuous-tests', daemon=True)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        from evidence_archive import RetentionPolicy,SessionGuard
        self.retention_policy=RetentionPolicy.load()
        self.session_guard=SessionGuard(self.directory)
        self.journal = FrameJournal(self.directory,policy=self.retention_policy)
        self.last_storage_notice=-1e9
        self.snapshot,self.models,self.acid_models,self._emit_callback=snapshot,models,acid_models,emit
        self.emit=self._emit_versioned
        self.cycle_versions={}
        self.cycle_assignments={}
        self.rub_observer = rub_observer
        self.acid_history = AcidHistory()
        self.acid_context = None
        self.pending_acid_finalizations = []
        config=dict(acid_inactivity_seconds=12.,next_pickup_debounce_seconds=.3,
                    max_recovery_acid_frames=60,max_recovery_contact_frames=24)
        config_path=PURITY_DATA/'sop_config.json'
        if config_path.is_file():
            config.update(json.loads(config_path.read_text()))
        self.inactivity_seconds=max(.1,float(config['acid_inactivity_seconds'] if inactivity_seconds is None else inactivity_seconds))
        self.pickup_debounce=max(0.,float(config['next_pickup_debounce_seconds'] if pickup_debounce is None else pickup_debounce))
        self.recovery_acid_frames=max(1,int(config['max_recovery_acid_frames']))
        self.multi_region_mode = config.get('multi_region_acid_testing', 'Current Logic')
        self.classification_mode = CURRENT
        self.deferred_classification = None
        self.last_process_cpu = None
        self.reaction_jobs=None
        self.reaction_worker_lock=threading.Lock()
        if self.multi_region_mode not in MODES:
            self.multi_region_mode = 'Current Logic'
        self.evidence_mode = 'Current Logic'
        self.recovery_mode = RECOVERY_MODES[0]
        self.acid_observations = ObservationCache()
        self.mark_observations = ObservationCache(32)
        self.raw_mark_observations = ObservationCache(24)
        self.gold_observations = ObservationCache(384)
        self.performance_lock = threading.Lock()
        self.live_samples = deque(maxlen=4096)
        self.live_inference = deque(maxlen=4096)
        self.live_health_clock = time.monotonic(),time.process_time()
        self.recovery_contact_frames=max(1,int(config['max_recovery_contact_frames']))
        self.next_pickup=None
        self.box_trigger = BoxRecordingTrigger(_recording_hands)
        self.simplified_trigger = False
        self.without_grip = False
        self.hand_entries = None
        self.live_jewel_evidence = None
        self.entry_candidates = {}
        self.detached_reactions = []
        self.last_hand_error = None
        self.recording_area = StoneRecordingArea()
        self.recording_points = ()
        self.box_pool = None
        self.box_job = None
        self.box_grip_source = None
        self.box_ready = False
        self.box_last_sample = -float('inf')
        self.box_key = None
        self.box_error = None
        self.box_attempt_pending = False
        self.box_reported_hand_error = None
        self.clear_history=deque(maxlen=8)
        self.reference_owner=None
        self.detector_lock=threading.Lock()
        self.report_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='audit-pdf')
        self.report_future=None
        self.report_dirty=False
        self.final_lock=threading.Lock()
        self.final_pending=0
        self.release_evidence=None
        self.last_activity_status_emit=-float('inf')
        self.saved_activity=None
        self.saved_activity_state=None
        self.finalization_errors=[]
        self.deferred_dir=self.directory/"deferred_recovery"
        self.deferred_dir.mkdir(exist_ok=True)

        self.stop_event = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='live-rub-photo')
        self.detector_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='live-acid-roi')
        self.finish_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='clip-recovery')
        self.report_lock = threading.Lock()
        self.report_schedule_lock=threading.Lock()
        self.tests, self.jewels = [], {}
        self.intervals, self.recent_hand = {}, {}
        self.pose, self.reference = StonePose(), None
        self.reference_job = self.mask_job = self.acid_job = None
        self.area_job = None
        self.recovery_job = None
        self.active = None
        self.last_ts = self.last_photo = self.last_detection = self.last_reference = -1e9
        self.last_acid_ts, self.last_acid_present = -1e9, True
        self.placement = None
        self.placement_auto = False
        self.revision = None
        self.detector = self.classifier = None
        self.model_error = None
        self.last_notice = -1e9
        self.phase = None
        self.last_phase_emit = -1e9
        self.last_capture_end = -1e9
        self.captured_ids = set()
        self.ownership_lock = threading.Lock()
        # Candidate reservations suppress duplicate recordings without turning
        # a provisional association into a confirmed jewel identity.
        self.recorded_pickup_ids=set()
        self.require_pickup_ownership = require_pickup_ownership
        self.unverified_pickup = None
        self.pickup_overlap=None
        self.duplicate_pickups=[]
        self.acid_cancellations = {}
        self.last_cycle_id=None
        self.storage_worker=None
        self.baseline_hands = None
        self.geometry_manager = None
        self.surface_visibility = dict(state='UNKNOWN')
        self.surface_job = None
        self.surface_sample = None
        self.last_surface_request = -float('inf')
        self.geometry_alignment_revision = 0
        self.geometry_alignment_transform = np.eye(3,dtype=np.float64)
        self.calibration_zone_key = None
        self.aruco_reference = None
        self.aruco_status = dict(state='DISABLED')
        self.geometry_audit_future = None
        self.last_geometry_audit = -float('inf')

    def enable_geometry_manager(self, config=None):
        from engines.purity.stone_geometry import StoneGeometryManager
        self.geometry_manager = StoneGeometryManager(config)
        if self.baseline_hands is not None:self.baseline_hands.padding_ratio=self.geometry_manager.config['surface_hand_padding_ratio']
        if self.geometry_manager.config.get('aruco_enabled'):
            try:
                from engines.sealing.aruco_reference import ArucoReference
                self.aruco_reference = ArucoReference()
                self.aruco_status=dict(state='WAITING_MARKER',limitation='Single-marker planar reference; calibration fallback remains provisional.')
                if self.baseline_hands is not None:self.baseline_hands.reference_observer=self.aruco_reference
            except Exception as exc:self.aruco_status=dict(state='UNAVAILABLE',reason=str(exc))

    def _geometry_observe(self, snap):
        """Persistent localization and timestamped visibility have separate owners."""
        from engines.purity.stone_geometry import rectangle
        manager = self.geometry_manager
        ts, frame = snap['timestamp'], snap['frame']
        config = manager.config
        self.surface_sample = None
        if self.surface_job is not None:
            job, image, observed, quad, revision = self.surface_job
            if job is None or job.done():
                try:value = job.result() if job is not None else dict(status='UNAVAILABLE')
                except Exception as exc:value=dict(status='UNAVAILABLE',error=str(exc))
                age = ts-observed
                if not 0<=age<=config['hand_max_age_seconds']:state='STALE'
                elif value.get('status') not in ('OBSERVED','NO_HAND_OBSERVED'):state='UNKNOWN'
                else:
                    try:
                        state=clear_surface(None,np.ones((256,256),np.uint8),hand_observation=value,
                            require_landmarks=True,obstruction_limit=config['surface_hand_overlap'])['state']
                    except RuntimeError:state='OBSTRUCTED'
                self.surface_visibility = dict(state=state,timestamp=observed,hands=value.get('hands'),
                                               geometry_revision=revision,limitation='Landmarks are approximate; no detection is not proof of clearance.')
                if state in ('NO_OVERLAP_OBSERVED','NO_HAND_OBSERVED') and manager.geometry is not None and manager.geometry.get('quad') is not None and revision==manager.revision:
                    self.surface_sample = (observed,image,quad,revision)
                alignment=value.get('camera_alignment')
                if alignment is not None:self.aruco_status=dict(alignment)
                if alignment is not None and alignment['state']=='CAMERA_MOVED' and 0<=age<=config['hand_max_age_seconds']:
                    self.geometry_alignment_revision+=1
                    self.geometry_alignment_transform=np.asarray(alignment['matrix'])@self.geometry_alignment_transform
                    self.emit('camera_alignment_changed',timestamp=observed,
                        message='Camera alignment changed; historical jewel identities retained with positional uncertainty.')
                self.surface_job = None
        last = self.surface_visibility.get('timestamp')
        if last is None or not 0<=ts-last<=config['hand_max_age_seconds']:
            self.surface_visibility = dict(self.surface_visibility,state='STALE' if last is not None else 'UNKNOWN')
        previous_precise=manager.geometry is not None and manager.geometry.get('quad') is not None
        moved = manager.observe(snap.get('stone_observation'),ts,frame.shape,
                                obstruction=self.surface_visibility['state'],
                                alignment_revision=self.geometry_alignment_revision)
        if moved or (getattr(self,'last_geometry_revision',manager.revision)!=manager.revision and self.active is not None):
            a=self.active
            incompatible=previous_precise or a is not None and (a.get('baseline_at') is not None or a.get('reference') is not None)
            if a is not None and incompatible:
                if a.get('multi_region') is not None:
                    a['multi_region'].invalidate_geometry(ts)
                a.setdefault('invalidated_geometry',[]).append(copy.deepcopy(a.get('geometry_status',{})))
                a['invalidated_geometry']=a['invalidated_geometry'][-10:]
                a['geometry_invalidated_at']=ts
                a['geometry_epoch_start']=ts
                a['reference_alignment_uncertain']=True
                a['baseline_candidates']=[]
                a['baseline_hand_samples']={}
                a['validated_baseline']=None
                a.pop('_wipe_probe',None)
                a.pop('_wipe_job',None)
                if a.get('nonblocking_reference') and self.baseline_hands is not None:
                    self._baseline_rejected(a, a.get('baseline_at'), 'BASELINE_GEOMETRY_INVALIDATED')
                    self._mark_baseline_unverified(a, 'BASELINE_GEOMETRY_INVALIDATED')
                a['application_verifier']=None
                a['mask']=a['mask_candidate']=None
                a['reference']=None
                a['poses']=[];a['reaction_poses']=[]
                a['mask_evidence_status']='UNVERIFIED_STONE_MOVEMENT'
                a['issues'].append('Stone/camera movement confirmed; earlier baseline and rubbing alignment invalidated. Recording continued.')
                if a['acid_onset'] is None and not a.get('nonblocking_reference'):
                    a['baseline_at']=a['surface_ready_at']=a['returned']=None
                    a['fresh_gate']=None
                elif a.get('nonblocking_reference') and a.get('baseline_at') is not None:
                    a['reference_geometry_status']='ALIGNMENT_UNVERIFIED_AFTER_GEOMETRY_CHANGE'
            self.reference=None;self.clear_history.clear()
            if self.reference_job is not None:self.reference_job.cancel();self.reference_job=None
            if self.mask_job is not None:self.mask_job[0].cancel();self.mask_job=None
            self.reference_owner=None
            self.emit('status',message=('Stone/camera geometry changed; preserving recording and marking earlier alignment uncertain.' if incompatible else
                'Stone localization refined; provisional recording continues and new evidence can be checked independently.'))
        self.last_geometry_revision=manager.revision
        geometry=manager.geometry
        quad=None if geometry is None else geometry.get('quad')
        if quad is not None and not previous_precise and self.active is not None:
            a=self.active
            earliest=min(geometry.get('corner_source_timestamps') or [geometry['quad_timestamp']])
            a['geometry_epoch_start']=max(a.get('geometry_epoch_start',earliest),earliest)
            a['issues'].append('Precise stone geometry became available after provisional capture; only supported geometry frames are used for alignment.')
        self.pose.geometry_quad=None if quad is None else quad.copy()
        self.pose.quad=None if quad is None else quad.copy()
        self.pose.geometry_bounds=None if geometry is None else tuple(geometry['bbox'])
        self.pose.geometry_ts=None if geometry is None else geometry.get('quad_timestamp')
        self.pose.uncertain=self.surface_visibility['state'] not in ('NO_OVERLAP_OBSERVED','NO_HAND_OBSERVED')
        if quad is not None:self.pose.stable_since=geometry['timestamp']
        calibration=snap.get('stone_working_zone')
        key=tuple(np.asarray(calibration).reshape(-1)) if calibration is not None else None
        if key!=self.calibration_zone_key:
            self.calibration_zone_key=key
            self.geometry_alignment_transform=np.eye(3,dtype=np.float64)
        if calibration is not None and not np.array_equal(self.geometry_alignment_transform,np.eye(3)):
            zone=np.asarray(calibration,np.float32)
            if zone.shape==(4,):zone=rectangle(zone)
            calibration=cv2.perspectiveTransform(zone[None],self.geometry_alignment_transform)[0]
        grip=manager.grip(frame.shape,(snap.get('box_settings') or {}).get('margin_percent',25),calibration)
        self.grip_status=grip
        if ts-self.last_surface_request>=config['surface_sample_seconds'] and self.surface_job is None and self.baseline_hands is not None:
            support=quad if quad is not None else rectangle(grip['bbox']) if grip.get('bbox') is not None else None
            if support is not None:
                self.last_surface_request=ts
                self.surface_job=(self.baseline_hands.request(frame,support,ts),frame,ts,support.copy(),manager.revision)
        if geometry is not None and self.placement_auto:
            box=np.array(geometry['bbox'],dtype=float,copy=True);pad=.2*max(box[2:]-box[:2]);box+=(-pad,-pad,pad,pad)
            placement=rectangle(box)
            if self.placement is None or not np.array_equal(self.placement,placement):
                self.placement=placement;self.emit('placement',roi=placement,geometry_revision=manager.revision)
        if self.surface_sample is not None:
            observed,image,source_quad,source_revision=self.surface_sample
            compatible=(source_revision==manager.revision and image.shape[:2]==frame.shape[:2] and manager.geometry is not None and manager.geometry.get('quad') is not None)
            if compatible and (not self.clear_history or observed>self.clear_history[-1][0]):self.clear_history.append((observed,image,source_quad.copy()))
            if compatible and self.active is None and self.reference_job is None and observed-self.last_reference>=2:
                self.last_reference=observed;self.reference_owner=None
                self.reference_job=self.pool.submit(RubReference,self.models,image,observed,source_quad,self.revision)
        self.geometry_status=dict(manager.snapshot(ts),visibility=dict(self.surface_visibility),grip=dict(grip),aruco=dict(self.aruco_status))
        self.geometry_status['detector_error']=snap.get('stone_error')
        written=getattr(self.journal,'last_persisted_at',None)
        self.geometry_status['recording']=dict(state='OPERATIONAL' if not self.journal.closed and written is not None and 0<=ts-written<=config['max_source_age_seconds'] else 'PENDING_OR_STALLED',last_written=written)
        self.geometry_status['hand_runtime']=dict(state='UNAVAILABLE' if self.box_trigger.hand_error else 'READY' if self.box_trigger.hands is not None else 'INITIALIZING',error=self.box_trigger.hand_error)
        self.geometry_status['identity']=dict(state=snap['mode'],observed_ids=[tr['id'] for tr in snap['tracks']])
        self.geometry_status['evidence']=dict(recording_cycle=self.active['id'] if self.active is not None else None,
            assignment=recording_assignment(self.active) if self.active is not None else {},verification='INDEPENDENT_CHECKS_REQUIRED')
        trigger=self.box_trigger;pickup=trigger.pickup or {};preview=trigger.preview or {}
        self.geometry_status['pickup_trigger']=dict(pickup_id=pickup.get('pickup_id'),
            candidate_ids=list(pickup.get('candidate_ids',[])),jewel_id=pickup.get('jewel_id'),
            state=preview.get('state'),home_views=preview.get('detail'),
            last_hand_sample=trigger.last_ts,last_release=copy.deepcopy(trigger.last_release))
        if ts-self.last_geometry_audit>=1 and (self.geometry_audit_future is None or self.geometry_audit_future.done()):
            self.last_geometry_audit=ts
            self.geometry_audit_future=self.report_pool.submit(atomic_json,self.directory/'stone_state.json',
                dict(self.geometry_status,recording_buffer_last_written=getattr(self.journal,'last_persisted_at',None)))
            self.emit('geometry_status',data=self.geometry_status)
        self._publish_activity_status()
        return False  # Current-frame surface clearance is never inferred from an older landmark result.

    def _publish_activity_status(self, activity=None, state=None):
        a=activity or self.active
        now=time.time()
        if state is None and now-self.last_activity_status_emit<.5:return
        self.last_activity_status_emit=now
        if a is None and self.saved_activity is not None and self.saved_activity.get('cycle_id')==self.last_cycle_id:
            a=self.saved_activity;state=state or self.saved_activity_state
        if state is None:
            written=getattr(self.journal,'last_persisted_at',None)
            operational=not self.journal.closed and written is not None and 0<=now-written<=2.5
            state=('RECORDING' if a is not None else 'BUFFER RECORDING') if operational else 'RECORDER PENDING / STALLED'
            if a is None and self.final_pending:state='PROCESSING'
        token=(a.get('id') or a.get('cycle_id')) if a else self.last_cycle_id if self.final_pending else None
        assignment=recording_assignment(a) if a else {}
        data=dict(state=state,activity_id=token,jewel_id=a.get('jewel_id') if a else None,
                  candidate_id=assignment.get('recording_candidate_id'),
                  candidate_ids=assignment.get('recording_candidate_ids'))
        self.emit('activity_status',message=status_text(data),state=state,token=token)

    def enable_hand_baselines(self, checks=None):
        from engines.purity.baseline_hands import BaselineHandChecks
        self.baseline_hands = checks if checks is not None else BaselineHandChecks()
        if getattr(self, 'resources', None) is not None:
            self.baseline_hands.resources = self.resources

    def _request_baseline_hands(self, a, frame, quad, timestamp):
        if self.baseline_hands is None or quad is None:
            return
        samples = a.setdefault('baseline_hand_samples', {})
        if samples.get(timestamp) is None:
            with verification_deadline(timestamp):
                samples[timestamp] = self.baseline_hands.request(frame, quad, timestamp)
        keep = {item['timestamp'] for item in a.get('baseline_candidates', [])}
        keep.add(a.get('baseline_at'))
        a['baseline_hand_samples'] = {ts: result for ts, result in samples.items() if ts in keep}

    def _baseline_hand_check(self, a, wait=False):
        if self.baseline_hands is None:
            return None  # Non-running, explicitly model-free unit harnesses.
        return lambda support, ts: self.baseline_hands.reason(
            a.get('baseline_hand_samples', {}).get(ts), support, wait=wait)

    @staticmethod
    def _comparison_support(a, bbox=None, quad=None):
        if bbox is not None and quad is not None:
            return acid_roi_support(footprint(bbox,quad))
        mask = (a.get('mask') or {}).get('new_mask')
        if mask is None and a.get('live_rub'):
            mask = a.get('contact_region')
        if mask is not None and np.any(mask):
            return acid_roi_support(cv2.resize(mask.astype(np.uint8),(256,256),interpolation=cv2.INTER_NEAREST))
        return np.ones((256,256),bool)

    def _comparison_obstruction(self,a,image,support,ts,wait=False):
        check = a.get('baseline_hand_samples',{}).get(ts)
        if check is None or (not wait and not check.done()):
            return 'BASELINE_HAND_LANDMARKS_UNAVAILABLE'
        try:
            observation = check.result(timeout=5 if wait else 0)
            if observation.get('timestamp', ts) != ts:
                return 'BASELINE_STALE_HAND_CHECK'
            return comparison_obstruction(image,observation,support)
        except Exception:
            return 'BASELINE_HAND_LANDMARKS_UNAVAILABLE'

    def _update_baseline_visibility(self, a):
        if self.baseline_hands is None or a.get('baseline_at') is None or a.get('acid_onset') is not None:
            return
        samples = a.get('baseline_hand_samples', {})
        future = samples.get(a['baseline_at'])
        observation = future.result() if future is not None and future.done() else None
        clear = observation is not None and observation.get('status') in ('OBSERVED', 'NO_HAND_OBSERVED') and not np.any(observation['mask'])
        if not clear and self._first_acid_candidate(a) is None and not a.get('post_rub_baseline_locked'):
            for item in reversed(a.get('baseline_candidates', [])):
                check = samples.get(item['timestamp'])
                value = check.result() if check is not None and check.done() else None
                if value is not None and value.get('status') in ('OBSERVED', 'NO_HAND_OBSERVED') and not np.any(value['mask']):
                    self._adopt_recovered_baseline(a, dict(recovered_baseline=item['image'], recovered_baseline_timestamp=item['timestamp']))
                    observation, clear = value, True
                    break
        a['baseline_instruction'] = ('Baseline ready. Keep the comparison area visible.' if a.get('validated_baseline') and not a.get('geometry_invalidated_at') else
            'Provisional reference saved; rubbing end unconfirmed. Acid monitoring continues.' if a.get('reference_provisional') else
            'Baseline comparison available — apply acid. Keep the stone visible.' if clear else
            'Baseline visibility pending or obstructed — keep the stone visible. Recording and acid monitoring continue.')

    def _baseline_quality(self, a, wait=False):
        if self.baseline_hands is None:
            return dict(mode='LEGACY_MODEL_FREE_HARNESS', status='NOT_CHECKED')
        future = a.get('baseline_hand_samples', {}).get(a.get('baseline_at'))
        try:value = future.result(timeout=5 if wait else 0) if future is not None else {}
        except Exception:value={}
        info = {key: value[key] for key in ('status', 'timestamp', 'hands', 'error') if key in value}
        gate = a.get('fresh_gate')
        quad = a.get('acid_source_quad')
        if quad is None:quad = self._quad_at(a, a.get('acid_onset') or a.get('baseline_at') or a['started'])
        support = self._comparison_support(a,a.get('detector_bbox'),quad)
        reason = ('BASELINE_IMAGE_UNAVAILABLE' if gate is None or gate.baseline is None else
            timing_rejection(a,a.get('baseline_at',a['started']),self._first_acid_candidate(a)) or
            (self._comparison_obstruction(a,gate.baseline,support,a.get('baseline_at'),wait)
             if a.get('nonblocking_reference') else
             baseline_roi_interference(gate.baseline,support,self._baseline_hand_check(a,wait),a.get('baseline_at'))))
        return dict(mode='HAND_LANDMARKS', status='USABLE_COMPARISON' if reason is None else 'UNAVAILABLE_OR_OBSTRUCTED',
                    reason=reason, observation=info)

    def _recorded_inference_disabled(self):
        mode = getattr(self, 'evidence_mode', 'Current Logic')
        return mode == 'Live Only — No Recorded Inference' or (
            mode == 'Live First — Recovery After STOP' and not self.stop_event.is_set())

    def _recover_baseline_frames(self, a):
        """Finalizer-only, bounded lookup of genuine recorded pre-candidate frames."""
        if self.baseline_hands is None or self._recorded_inference_disabled():
            return
        ready = baseline_ready_at(a)
        contact = a.get('baseline_contact_at',a.get('post_rub_contact_at'))
        if a.get('departure_required') and ready is None and contact is None:return
        cutoff = self._first_acid_candidate(a)
        if cutoff is None:
            return
        if a.get('finished') is not None:
            cutoff = min(cutoff, a['finished'])
        if ready is not None and ready >= cutoff and contact is not None:
            ready = None  # The earlier comparison needs its own clearance evidence.
        start = max(a.get('last_rub') or a['started'],contact or a['started']) + .3
        if a.get('departure_required'):
            start = max(ready if ready is not None else contact+.01, a.get('geometry_epoch_start') or a['started'])
        if not a.get('live_rub') and (ready is not None or contact is None):
            start = max(start, surface_ready_at(a) or start)
        margin = .001 if ready is None and contact is not None else .25
        entries = self.journal.between(start, cutoff-margin, fps=4 if ready is None else 2)
        budget=a.get('_recovery_budget')
        limit=12 if budget is None or self.recovery_mode==RECOVERY_MODES[1] else 4
        if ready is None and contact is not None and limit == 4:
            entries = entries[-limit:]
        indices=sample_indices(entries,limit,(cutoff-margin,start))
        candidates = {item['timestamp']: item for item in a.get('baseline_candidates', []) if item['timestamp'] < cutoff-margin}
        for index in indices:
            entry = entries[index]
            ts = entry['timestamp']
            quad = self._quad_at(a, ts)
            if quad is None:
                continue
            frame = self.journal.read(entry)
            future = a.setdefault('baseline_hand_samples', {}).get(ts)
            if future is None:
                if budget is not None and not budget.allow('baseline_hand'):
                    continue
                future = self.baseline_hands.request(frame, quad, ts)
                a['baseline_hand_samples'][ts] = future
            if future is not None:
                try: future.result(timeout=5)
                except Exception: continue
                candidates[ts] = dict(timestamp=ts, image=normalized(frame, quad),entry=dict(entry),quad=quad.copy())
        # Preserve temporal coverage with the same twelve-comparison budget.
        ordered = sorted(candidates.values(), key=lambda item: item['timestamp'])
        selected = np.unique(np.linspace(0, len(ordered)-1, min(12, len(ordered)), dtype=int))
        a['baseline_candidates'] = [ordered[index] for index in selected]

    def _restore_missing_baseline(self, a):
        if self._recorded_inference_disabled():return
        """Finalizer-only: bootstrap from actual post-rub, pre-candidate recording."""
        if a.get('baseline_at') is not None or a.get('geometry_invalidated_at'):
            return
        self._recover_baseline_frames(a)
        for item in sorted(a.get('baseline_candidates',()),key=lambda item:item['timestamp']):
            if item.get('entry') is None:
                continue
            # Clearance of the eventual acid patch is checked independently.
            self._baseline(a,self.journal.read(item['entry']),item['timestamp'],item['quad'],source='RECORDED_POST_RUB_FRAME')
            if a.get('baseline_at') is not None:
                return

    def _resolve_transient_acid_candidates(self,a):
        """Finalizer-only resolution of clear, patch-free detector noise.

        A visible patch, occlusion, missing geometry or missing landmarks leaves
        the candidate uncertain. Disappearance after a visible patch may be
        cleaning and must never unlock a new baseline.
        """
        if self._recorded_inference_disabled():return
        if self.baseline_hands is None or a.get('geometry_invalidated_at'):return
        checks={e['timestamp']:e for e in a.get('prebaseline_acid_checks',()) if e.get('detections')}
        confirmed={e.get('candidate_at') for e in a.get('acid_candidate_events',()) if e.get('status')=='APPLICATION_VERIFIED'}
        resolved=resolved_candidate_times(a)
        budget=12
        for ts,item in sorted(checks.items())[:12]:
            if budget<2:break
            if ts in confirmed or ts in resolved:continue
            stop=min(ts+5,a.get('acid_onset') or a['finished'])
            # Actual source plus fresh subsequent recorder frames. No synthetic
            # baseline or post-cleaning image is used to dismiss this candidate.
            entries=self.journal.between(ts,stop,fps=2)[:3]
            if len(entries)<2 or abs(entries[0]['timestamp']-ts)>.001:continue
            clear=[]
            for entry in entries:
                if budget<=0:break
                budget-=1
                source=entry['timestamp'];quad=self._quad_at(a,source)
                if quad is None or not self._pose_known(a,source):break
                try:frame=self.journal.read(entry)
                except OSError:break
                if frame is None:break
                image=normalized(frame,quad)
                support=np.zeros((256,256),bool)
                origin_quad=self._quad_at(a,ts)
                if origin_quad is None:break
                for det in item['detections']:support|=acid_roi_support(footprint(det['bbox'],origin_quad))
                future=self.baseline_hands.request(frame,quad,source)
                if self.baseline_hands.reason(future,support,wait=True) is not None:break
                if acid_roi_interference(image,support) is not None or np.any(visible_patch(image,support)[0]):break
                clear.append(source)
            if len(clear)>=2 and clear[-1]-ts>=.1:
                a.setdefault('acid_candidate_resolutions',[]).append(dict(candidate_at=ts,
                    status='RESOLVED_NO_VISIBLE_PATCH',source_timestamps=clear,
                    reason='SOURCE_AND_SUBSEQUENT_CLEAR_ROI_HAVE_NO_VISIBLE_PATCH'))
        if a.get('baseline_candidate_cutoff') in resolved_candidate_times(a):
            a.pop('baseline_candidate_cutoff', None)
            a.pop('baseline_contact_at', None)

    def _handoff_recorded_baseline(self,a,recovered):
        if self._recorded_inference_disabled():return
        """Validate original post-rub/pre-acid recorder pixels before adoption."""
        requested=recovered['baseline_timestamp'];cutoff=self._first_acid_candidate(a)
        audit=dict(requested_timestamp=requested,requested_rejection=timing_rejection(a,requested,cutoff),
                   status='UNAVAILABLE',selected_timestamp=None)
        a['baseline_recovery_validation']=audit
        gate=a.get('fresh_gate')
        if gate is not None and gate.baseline is not None and self._baseline_quality(a,wait=True)['status']=='USABLE_COMPARISON':
            audit.update(status='EXISTING_VALIDATED_BASELINE_RETAINED',selected_timestamp=a['baseline_at'])
            return
        lower=(baseline_ready_at(a) if a.get('departure_required') else
               max(a['started'],a.get('post_rub_contact_at') or a['started'])+.3)
        if lower is None:
            audit['reason']='BASELINE_RUBBING_END_UNCONFIRMED';return
        end=min(cutoff if cutoff is not None else recovered['timestamp'],recovered['timestamp'])
        entries=self.journal.between(lower,end-.001,fps=2)
        # Cover the complete pre-acid interval: a hand may clear only near its end.
        indices=np.unique(np.linspace(0,len(entries)-1,min(12,len(entries)),dtype=int))
        entries=[entries[i] for i in indices]
        support=acid_roi_support(footprint(recovered['bbox'],np.float32(recovered['quad'])))
        rejected=[]
        for entry in entries:
            ts=entry['timestamp'];reason=timing_rejection(a,ts,cutoff)
            quad=self._quad_at(a,ts)
            if quad is None or not self._pose_known(a,ts):reason=reason or 'BASELINE_GEOMETRY_UNAVAILABLE'
            try:frame=self.journal.read(entry)
            except OSError:
                rejected.append(dict(timestamp=ts,reason='BASELINE_SOURCE_UNAVAILABLE'));continue
            if frame is None:reason=reason or 'BASELINE_SOURCE_UNAVAILABLE'
            if reason:
                rejected.append(dict(timestamp=ts,reason=reason));continue
            image=normalized(frame,quad)
            if self.baseline_hands is not None:
                future=a.setdefault('baseline_hand_samples',{}).get(ts)
                if future is None:
                    future=self.baseline_hands.request(frame,quad,ts);a['baseline_hand_samples'][ts]=future
            reason=(self._comparison_obstruction(a,image,support,ts,wait=True) if self.baseline_hands is not None else
                    baseline_roi_interference(image,support))
            if reason:
                rejected.append(dict(timestamp=ts,reason=reason));continue
            self._install_validated_comparison(a,frame,quad,ts,'VALIDATED_RECORDED_POST_RUB_FRAME')
            audit.update(status='VALIDATED',selected_timestamp=ts);break
        audit['rejections']=rejected
        if audit['status']=='UNAVAILABLE':audit['reason']=audit['requested_rejection'] or 'NO_USABLE_RECORDED_PRE_ACID_BASELINE'

    def _install_validated_comparison(self,a,frame,quad,ts,source):
        """Preserve the capture reference; only classifier comparison fields advance."""
        if 'initial_reference' not in a and a.get('baseline_start_image'):
            a['initial_reference']=dict(timestamp=a.get('baseline_at'),image=a['baseline_start_image'],
                source=a.get('baseline_source'),provisional=bool(a.get('reference_provisional')))
        previous=a.get('baseline_at');old_gate=a.get('fresh_gate')
        history=old_gate.old_mask if old_gate is not None else self.acid_history.mask
        a['fresh_gate']=FreshAcidGate(history,frame,quad)
        a.update(baseline_at=ts,baseline_source=source,return_frame=frame,return_frame_timestamp=ts,
                 surface_ready_at=ts,post_rub_baseline_locked=True,
                 recovery_cursor=ts,reference_provisional=False,
                 acid_monitoring_started_at=a.get('acid_monitoring_started_at') or ts)
        image=self._picture(a['directory'],f'validated_comparison_{ts:.6f}',normalized(frame,quad))
        a['baseline_start_image']=image
        a.setdefault('baseline_history',[]).append(dict(timestamp=ts,source=source,image=image,previous_timestamp=previous))
        a['validated_baseline']=dict(timestamp=ts,image=image,source=source,
                                    validation='POST_RUB_PRE_EVENT_GEOMETRY_AND_REGIONAL_VISIBILITY')
        a['baseline_validation_status'] = 'VALIDATED'
        a.pop('baseline_rejection_reason', None)
        a['reference_status']='VALIDATED_POST_RUB_COMPARISON_AVAILABLE'
        if a.get('acid_onset') is None:a['application_verifier']=None
        if a.get('finished') is None:
            self.emit('baseline',jewel_id=a['jewel_id'],token=a['id'],timestamp=ts,
                photo=self._stone_picture(frame,quad),path=image,nonblocking_reference=True,
                reference_provisional=False,comparison_validated=True)
            self.emit('status',message='Baseline validated. Acid monitoring continues.')

    @staticmethod
    def _baseline_rejected(a, ts, reason):
        reasons = a.setdefault('baseline_rejections', [])
        item = dict(timestamp=ts, reason=reason)
        if item not in reasons:
            reasons.append(item)
            del reasons[:-24]
        a['baseline_rejection_reason'] = reason

    def _promote_live_comparison(self, a, bbox=None, source_quad=None, boundary=None):
        """Validate bounded source frames, even while an acid candidate is pending."""
        if (not a.get('nonblocking_reference') or a.get('acid_onset') is not None
                or self.baseline_hands is None):
            return
        cutoff = self._first_acid_candidate(a)
        if boundary is not None:
            cutoff = min(cutoff, boundary) if cutoff is not None else boundary
        if a.get('geometry_invalidated_at'):
            self._baseline_rejected(a, a.get('baseline_at'), 'BASELINE_GEOMETRY_INVALIDATED')
            return
        support = self._comparison_support(a)
        support_key = None
        scope = 'STONE'
        if np.all(support) and bbox is not None:
            support = self._comparison_support(a, bbox, source_quad)
            support_key = (tuple(bbox), np.asarray(source_quad).tobytes())
            scope = 'ACID_CANDIDATE_REGION'
        elif a.get('mask') is not None:
            support_key = a['mask'].get('timestamp')
            scope = 'RUBBED_REGION'
        elif not np.all(support):
            support_key = ('contact', a.get('last_rub'))
            scope = 'RUB_CONTACT_REGION'
        ready = baseline_ready_at(a)
        baseline_at = a.get('baseline_at')
        gate = a.get('fresh_gate')
        if (a.get('validated_baseline') and not timing_rejection(a, baseline_at, cutoff)
                and gate is not None):
            return
        if a.get('validated_baseline'):
            a['validated_baseline'] = None
        candidates = {item['timestamp']: item for item in a.get('baseline_candidates', ())}
        if ready is not None and gate is not None and gate.baseline is not None:
            candidates.setdefault(baseline_at, dict(timestamp=baseline_at, image=gate.baseline))
        contact = a.get('baseline_contact_at',a.get('post_rub_contact_at'))
        clear = []
        for ts, item in sorted(candidates.items()):
            # Without a departure, three consecutive local observations establish
            # clearance from their own source times. They never assert a return.
            reason = timing_rejection(a, ts, cutoff, require_clearance=False)
            needs_clearance = ready is None or ts < ready
            if reason is None and not needs_clearance:
                reason = timing_rejection(a, ts, cutoff)
            if reason is None and needs_clearance and contact is None:
                reason = 'BASELINE_RUBBING_END_UNCONFIRMED'
            quad = self._quad_at(a, ts)
            if reason is None and (quad is None or not self._pose_known(a, ts)):
                reason = 'BASELINE_GEOMETRY_UNAVAILABLE'
            if reason is None and any(np.any((footprint(box, quad) > 0) & support)
                                      for box in item.get('held_jewels', ())):
                reason = 'JEWEL_OVER_COMPARISON_REGION'
            if reason is None:
                sample = a.get('baseline_hand_samples', {}).get(ts)
                checked = item.get('hand_check')
                if sample is None:
                    reason = 'BASELINE_HAND_LANDMARKS_UNAVAILABLE'
                elif not sample.done():
                    reason = 'BASELINE_HAND_LANDMARKS_PENDING'
                elif checked is not None and checked[0] == support_key:
                    reason = checked[1]
                else:
                    reason = self._comparison_obstruction(a, item['image'], support, ts)
                    item['hand_check'] = (support_key, reason)
            if reason is not None:
                self._baseline_rejected(a, ts, reason)
                clear.clear()
                continue
            if needs_clearance:
                if clear and (ts-clear[-1][0] > MAX_CLEAR_GAP
                              or np.max(np.abs(quad-clear[0][1])) > 6):
                    clear.clear()
                clear.append((ts, quad))
                if len(clear) < 3 or ts-clear[0][0] < CLEAR_SECONDS-1e-6:
                    self._baseline_rejected(a, ts, 'BASELINE_CLEARANCE_NOT_SUSTAINED')
                    continue
            frame = a.get('return_frame') if ts == a.get('return_frame_timestamp') else None
            if frame is None:
                frame = item.get('source_frame')
            if frame is None:
                entries = self.journal.between(ts, ts)
                if entries:
                    try:
                        frame = self.journal.read(entries[0])
                    except OSError:
                        pass
            if frame is None:
                self._baseline_rejected(a, ts, 'BASELINE_SOURCE_FRAME_UNAVAILABLE')
                continue
            source = 'VALIDATED_LIVE_POST_RUB_FRAME'
            if needs_clearance:
                a.update(hand_clear_at=ts, hand_clear_since=clear[0][0],
                         stone_clearance_status='SUSTAINED_CLEARANCE',
                         hand_clear_evidence=dict(first=clear[0][0], confirmed_at=ts,
                             observations=len(clear), method='BUFFERED_REGIONAL_HAND_CHECKS',
                             scope=scope,
                             rubbing_verified=False, identity_verified=False))
                source = 'SUSTAINED_HAND_CLEARANCE'
            self._install_validated_comparison(a, frame, quad, ts, source)
            if needs_clearance and a.get('mask') is None:
                photo = self._stone_picture(frame, quad)
                a['clear_stone_image'] = self._picture(a['directory'], 'clear_stone_unconfirmed_rub', photo)
                a['clear_stone_timestamp'] = ts
                if a.get('finished') is None:
                    self.emit('rub_photo', jewel_id=a['jewel_id'], token=a['id'], photo=photo,
                              path=a['clear_stone_image'], timestamp=ts, confirmed=False,
                              source='CLEAR_STONE_FALLBACK', label='Rub mark not confirmed')
            return

    def _baseline_wait_phase(self, a, ts):
        since = a.setdefault('baseline_validation_started_at', ts)
        cutoff = self._first_acid_candidate(a)
        pending = any(f is not None and not f.done() and source < (cutoff or float('inf'))
                      for source, f in a.get('baseline_hand_samples', {}).items())
        if (a.get('baseline_validation_status') == 'BASELINE_UNVERIFIED'
                or ts-since >= BASELINE_VALIDATION_SECONDS or cutoff is not None
                and ts-cutoff >= .6 and not pending):
            self._mark_baseline_unverified(a, 'NO_CLEAR_DRY_PRE_ACID_FRAME' if cutoff is not None
                                           else 'NO_VALIDATED_DRY_COMPARISON')
            reason = a['baseline_rejection_reason'].replace('_', ' ').lower()
            self._phase('BASELINE_UNVERIFIED',
                        'Baseline unverified. '+reason.capitalize()
                        +'. Keep the comparison area clear and wait for baseline validation before applying acid. Recording continues.', a)
        else:
            self._phase('WAIT_FOR_BASELINE',
                        'Keep the comparison area clear. Apply acid when the baseline is validated.', a)

    @staticmethod
    def _mark_baseline_unverified(a, reason):
        if not a.get('validated_baseline'):
            a['baseline_validation_status'] = 'BASELINE_UNVERIFIED'
            a['baseline_rejection_reason'] = a.get('baseline_rejection_reason') or reason

    def _repair_classification_baseline(self,a):
        if self._recorded_inference_disabled():return
        """Finalizer-only regional recovery, including live-confirmed acid cases."""
        if (not a.get('nonblocking_reference') or baseline_ready_at(a) is None or
                a.get('acid_onset') is None or a.get('detector_bbox') is None or
                self.baseline_hands is None or self._baseline_quality(a,wait=True)['status']=='USABLE_COMPARISON'):return
        quad=a.get('acid_source_quad')
        if quad is None:quad=self._quad_at(a,a['acid_onset'])
        if quad is None:return
        self._handoff_recorded_baseline(a,dict(baseline_timestamp=a.get('baseline_at'),
            timestamp=a['acid_onset'],bbox=a['detector_bbox'],quad=np.asarray(quad).tolist()))

    def _emit_versioned(self,kind,**data):
        record=data.get('record')
        if kind in ('baseline','mask'):
            data.setdefault('nonblocking_reference',bool(self.active and self.active['id']==data.get('token')
                                                       and self.active.get('nonblocking_reference')))
        revision=record.get('revision') if record is not None else self.cycle_versions.get(data.get('token'),self.revision)
        data.setdefault('revision',revision)
        assignment = recording_assignment(record) if record is not None else self.cycle_assignments.get(data.get('token'), {})
        for key, value in assignment.items():
            data.setdefault(key, value)
        self._emit_callback(kind,**data)

    def _prepare_test_models(self):
        try:
            resources = getattr(self, 'resources', None)
            with native_budget(resources.mode) if resources else nullcontext():
                self.models.marks(np.zeros((640, 640, 3), np.uint8))
                if self.classification_mode in DEFERRED_MODES:
                    self.detector, self.classifier = self.acid_models.get(warm_classifier=False)
                else:
                    self.detector, self.classifier = self.acid_models.get()
            if self.classification_mode in DEFERRED_MODES:
                self.deferred_classification = DeferredClassification(
                    self.directory, self.classification_mode,
                    lambda triplet, ms, model: predict_prepared(self, self.classifier, triplet, ms),
                    self._commit, self._classifier_idle,
                    model=dict(path=str(self.classifier.path), sha256=self.classifier.sha256))
            if hasattr(self.classifier, 'load_ms'):
                self._performance_log('reaction_model_initialization',
                                      dict(self.acid_models.classifier_initialization))
        except Exception as exc:
            self.model_error = str(exc)
            self.emit('status', message=f'Model preparation: {exc}. Recording continues.')

    def run(self):
        try:
            self.enable_hand_baselines()
            self.enable_geometry_manager()
            if self.retention_policy.enabled and self.retention_policy.simple_output:
                from live_retention import LiveRetention
                self.storage_worker=LiveRetention(self.directory,self.retention_policy,self.journal,self.emit,
                                                  defer_until_close=True, encoder_mode=COMPRESSION_ON_CLOSE)
                self.storage_worker.resources = getattr(self, 'resources', None)
                self.journal.copy_jpeg_packets = True
                self.storage_worker.start()
            # Recording is already running while models are prepared.
            self.emit('status', message='Preparing automatic test models; recording continues.')
            if self.simplified_trigger or self.without_grip:
                self.detector_pool.submit(self._prepare_test_models)
            else:
                self._prepare_test_models()
            while not self.stop_event.wait(.03):
                snap = self.snapshot()
                if snap is None:
                    continue
                try:
                    self.step(snap)
                except Exception as exc:
                    self.emit('status', message=f'Evidence processing: {exc}. Recording continues.')
            if self.pickup_overlap is not None:
                cue, snap, _ = self.pickup_overlap
                self.pickup_overlap = None
                self._begin_box_recording(cue, snap, None)
            if self.active is not None:
                self._finish(self.last_ts, 'Session ended during the test.',
                             reason='SESSION_STOP' if self.simplified_trigger else None)
            self._finish_detached_reactions(self.last_ts, stopping=True)
            self._clear_entry_candidates()
        finally:
            self._close_unverified_pickup(self.last_ts, 'SESSION_STOP')
            if self.box_pool is not None:
                self.box_pool.shutdown(wait=True, cancel_futures=True)
            self.box_trigger.close()
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.detector_pool.shutdown(wait=True, cancel_futures=True)
            self._collect_closing_acid_samples()
            self.journal.close()
            self.drain_finalization()
            self.finish_pool.shutdown(wait=True)
            if self.deferred_classification is not None:
                try:
                    self.deferred_classification.finish()
                except Exception as exc:
                    self.finalization_errors.append('Deferred classification: ' + str(exc))
            if self.reaction_jobs is not None:self.reaction_jobs.close()
            if self.baseline_hands is not None:self.baseline_hands.close()
            self.report_pool.shutdown(wait=True)
            self._close_intervals(self.last_ts)
            if self.storage_worker is not None:
                self.storage_worker.close()
            try:
                self.report()
                if self.retention_policy.enabled:
                    from evidence_archive import ArchiveManager,durable_json
                    if self.finalization_errors:raise OSError('A background finalizer failed: '+str(self.finalization_errors))
                    durable_json(self.directory/'session_closed.json',dict(closed_at=time.time(),jobs_drained=True))
                    if self.retention_policy.simple_output:
                        if (self.directory/'.live-retention').is_dir():
                            from live_retention import finalize_live_session
                            result=finalize_live_session(self.directory,self.retention_policy)
                        else:
                            from simple_session import finalize_simple_session
                            result=finalize_simple_session(self.directory,self.retention_policy,session_guard=self.session_guard)
                    else:
                        result=ArchiveManager(self.directory,self.retention_policy).finalize(quiescent=True,session_guard=self.session_guard)
                    self.emit('status',message='Evidence archive: '+result['status']+'.')
            except Exception as exc:
                from evidence_archive import durable_json
                durable_json(self.directory/'storage_error.json',dict(error=str(exc),updated_at=time.time()))
                self.emit('status', message=f'Archive/report finalization failed; raw evidence retained: {exc}')
            finally:
                resources = getattr(self, 'resources', None)
                try:
                    if resources is not None:
                        atomic_json(self.directory / 'inference_resources.json', resources.snapshot())
                except OSError:
                    pass
                finally:
                    self.session_guard.close()

    def stop(self):
        self.stop_event.set()

    def request_report(self):
        # Coalesce repeated requests: only one PDF writer runs at a time.
        with self.report_schedule_lock:
            self.report_dirty=True
            if self.report_future is None or self.report_future.done():
                self.report_dirty=False
                self.report_future=self.report_pool.submit(self.report)

    def set_experimental_configuration(self, configuration):
        if self.is_alive():raise RuntimeError('Session configuration cannot change while recording')
        self.experimental_configuration=copy.deepcopy(configuration)
        self.simplified_trigger = configuration.get('trigger_mode') == SIMPLIFIED
        self.without_grip = configuration.get('trigger_mode') == WITHOUT_GRIP
        requested = configuration.get('evidence_mode', 'Current Logic')
        self.evidence_mode = 'Current Logic' if requested == 'Offline Compare' else requested
        if self.evidence_mode != 'Current Logic':
            self.resources.evidence_mode = self.evidence_mode
        selected = configuration.get('classification_mode', CURRENT)
        if self.evidence_mode != 'Current Logic':
            from engines.purity.deferred_classification import AFTER_STOP
            selected = AFTER_STOP
        self.classification_mode = CURRENT if selected == OFFLINE else selected
        self.recovery_mode=configuration.get('recovery_mode',RECOVERY_MODES[0])
        self.experimental_configuration['effective_evidence_mode'] = self.evidence_mode
        self.experimental_configuration['effective_classification_mode'] = self.classification_mode
        self.experimental_configuration['effective_compression_mode'] = COMPRESSION_ON_CLOSE
        atomic_json(self.directory/'experimental_configuration.json',self.experimental_configuration)

    def report(self):
        started=time.perf_counter()
        with self.report_lock:
            with self.journal.lock:
                problems = copy.deepcopy(self.journal.problems)
            path = write_report(self.directory,[copy.deepcopy(j) for j in list(self.jewels.values())],copy.deepcopy(self.tests),problems)
        self.emit('report', path=path)
        self._performance_log('report',dict(wall_seconds=time.perf_counter()-started,logged_at=time.time()))

    def _picture(self, directory, name, frame):
        if frame is None:
            return None
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory/f'{name}.jpg'
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f'Could not save {name}')
        return str(path)

    def _track_visibility(self, track, ts, bench_moving):
        return visibility(track, ts, bench_moving)

    def _visibility(self, snap, ts):
        for tr in snap['tracks']:
            jid = tr['id']
            if jid not in self.jewels:
                image = self._picture(self.directory, f'J{jid}', tr.get('thumb'))
                self.jewels[jid] = dict(id=jid, image=image, visibility=[])
            elif not self.jewels[jid].get('image') and tr.get('thumb') is not None and tr['thumb'].size:
                self.jewels[jid]['image']=self._picture(self.directory,f'J{jid}',tr['thumb'])
            status = self._track_visibility(tr, ts, snap['bench_moving'])
            if status in PICKUP_STATES:
                self.recent_hand[jid] = ts
            current = self.intervals.get(jid)
            if current and current['status'] != status:
                self.jewels[jid]['visibility'].append(dict(current, end=ts))
                current = None
            if current is None:
                current = dict(jewel_id=jid, status=status, start=ts, end=ts)
                if status == 'MISSED':
                    current['image'] = self._picture(self.directory, f'J{jid}_missed_{ts:.3f}', snap['frame'])
                self.intervals[jid] = current
            current['end'] = ts

    def _close_intervals(self, ts):
        for jid, current in self.intervals.items():
            self.jewels[jid]['visibility'].append(dict(current, end=max(current['start'], ts)))
        self.intervals.clear()

    @staticmethod
    def _residue_snapshot(a, residue):
        old=a.get('residue_warning')
        if old in a['issues']:a['issues'].remove(old)
        a['previous_acid_state']=residue
        a['residue_warning']=None
        if residue['prior_location_known'] and residue['status']!='VISUALLY_CLEARED':
            warning=('Previous acid was still visible before rubbing; contamination possible.'
                     if residue['status']=='PREVIOUS_ACID_VISIBLE' else
                     'Previous acid clearance was not verified before rubbing; contamination possible.')
            a['residue_warning']=warning
            a['issues'].append(warning)

    def _multi_observe(self, a, frame, quad, found, timestamp, geometry_known):
        if quad is None:
            a['multi_region'].observe(frame, None, found, timestamp, None, False)
            return
        samples = a.setdefault('baseline_hand_samples', {})
        future = samples.get(timestamp)
        # Reuse fresh VIDEO landmarks already observed for the entire stone.
        # Reading these points does not change pickup or pinch decisions.
        preview = getattr(self.box_trigger, 'preview', None) or {}
        source = preview.get('timestamp', -float('inf'))
        if (future is None and 0 <= timestamp-source <= .25
                and getattr(self.box_trigger, 'hands', None) is not None
                and getattr(self.box_trigger, 'hand_error', None) is None
                and tuple(preview.get('shape', ())) == tuple(frame.shape[:2])):
            from types import SimpleNamespace
            from engines.purity.baseline_hands import obstruction_mask
            from concurrent.futures import Future
            points = [SimpleNamespace(points=np.asarray(h['points'])) for h in preview.get('hands', ())]
            mask = obstruction_mask(points, frame.shape)
            mask = normalized(cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),quad)[:,:,0]>0
            future = Future()
            future.set_result(dict(status='OBSERVED' if points else 'NO_HAND_OBSERVED',
                                   mask=mask,timestamp=source,source='EXISTING_VIDEO_LANDMARKS'))
        if future is None and self.baseline_hands is not None:
            future = self.baseline_hands.request(frame, quad, timestamp)
        a.setdefault('multi_observations', deque()).append(
            (frame, quad.copy(), copy.deepcopy(found), timestamp, geometry_known, future))
        self._multi_drain(a)

    def _multi_drain(self, a, wait=False, live=True):
        pending = a.setdefault('multi_observations', deque())
        while pending:
            frame, quad, found, timestamp, known, future = pending[0]
            if a.get('finished') is not None and timestamp >= a['finished']:
                pending.popleft()
                continue
            if future is not None and not future.done() and not wait and len(pending) <= 3:
                break
            pending.popleft()
            try:
                hands = future.result(timeout=5 if wait else 0) if future is not None else None
            except Exception:
                hands = None
            session = a['multi_region']
            session.observe(frame, quad, found, timestamp, hands, known)
            ends = [t['reaction_end'] for t in session.tests if t['reaction_end'] is not None]
            ends.extend(t['candidate_at']+5 for t in session.tests if t['state']=='CANDIDATE')
            if ends and session.mode == 'Multi-Region Logic':
                a['visual_reaction_until'] = max(ends)
            if live:
                self.emit('multi_region', token=a['id'], jewel_id=a['jewel_id'],
                          data=session.snapshot(timestamp))
        if live and self._independent(a):
            self._reaction_worker().submit(a,self.last_ts)

    def _independent(self,a):
        return a is not None and a.get('classification_mode')=='Independent Background Classification'

    def _reaction_worker(self):
        with self.reaction_worker_lock:
            if self.reaction_jobs is None:
                from engines.purity.reaction_jobs import ReactionJobs
                self.reaction_jobs=ReactionJobs(self)
        return self.reaction_jobs

    def _independent_tick(self, snap):
        if self.reaction_jobs is not None:
            self.reaction_jobs.poll()
        if self._independent(self.active):
            self._reaction_worker().submit(self.active, snap['timestamp'])

    def _new_cycle(self, jid, snap, ts, recording_trigger=None, before_source=None):
        pickup_at, pickup_frame = snap.get('pickup_source', (snap.get('timestamp', ts), snap['frame']))
        pickup = (recording_trigger or {}).get('pickup_id')
        if pickup:
            self.recorded_pickup_ids.add(pickup)
        # Finalizers keep saving earlier evidence, but may not run any more acid
        # searches after another jewellery cycle owns the camera process.
        for cancelled in self.acid_cancellations.values():cancelled.set()
        directory = self.directory/f"test_{len(self.tests)+1}_{uuid.uuid4().hex[:8]}"
        directory.mkdir()
        self.acid_cancellations[directory.name]=threading.Event()
        self.last_photo=-1e9
        self.last_detection=-1e9
        self.release_evidence=None
        if before_source is not None:
            self.reference = None
            if self.reference_job is not None:
                self.reference_job.cancel()
                self.reference_job = self.reference_owner = None
        self.active = dict(id=directory.name, directory=directory, jewel_id=jid,
            evidence_processing_mode=self.evidence_mode,
            started=ts, returned=None, acid_onset=None, finished=None,
            overlap_trigger_required=bool(snap.get('overlap_trigger_required',False)),rubbing_started_at=None,
            reference=self.reference, mask=None, mask_candidate=None, mask_status='UNCONFIRMED',
            mask_reason='No clear new rubbing mask confirmed yet.', live_rub=False,
            rubbing_status='UNCONFIRMED', identity_status='IN_HAND' if jid else 'MISSED_OR_AMBIGUOUS',
            issues=[], poses=[], reaction_poses=[], coverage_since=None, reaction_end=None,
            detector_bbox=None, pickup_image=self._picture(directory, 'pickup', pickup_frame),
            return_frame=None, version=snap['revision'], ph_status='Not observed in continuous capture',
            baseline_at=None, mask_decision_at=None, phase_events=[], acid_checks=[],
            stop_search=threading.Event(), recovery_cursor=None, last_recovery=-1e9)
        self.journal.pin_interval(directory.name,ts-4)
        self.last_cycle_id=directory.name
        self.cycle_versions[directory.name]=snap['revision']
        if recording_trigger is not None:
            self.active['recording_trigger']=copy.deepcopy(recording_trigger)
        self.cycle_assignments[directory.name]=recording_assignment(self.active)
        experiment = getattr(self, "live_identity", None)
        if experiment is not None:
            labels = self.cycle_assignments[directory.name]
            original = jid if jid is not None else labels.get("recording_candidate_id")
            experiment.begin(snap["revision"], directory.name, ts, labels["recording_assignment"],
                             f"J{original}" if original is not None else None)
        self.active.update(placement=None if self.placement is None else self.placement.copy(),contact=None, contact_region=None, mask_evidence_status="NOT_ESTABLISHED",
                           last_activity=ts, activity_frame=None, rejected_mask=None, unverified_mask=None,
                           pickup_image_timestamp=pickup_at,recovery_contact_frames=self.recovery_contact_frames,
                           previous_acid_mask=self.acid_history.mask.copy(), fresh_gate=None,
                           fresh_acid_status='WAITING_FOR_BASELINE', stone_observations=[],
                           application_verifier=None, acid_candidate_events=[],
                           contact_closed_at=None, contact_close_reason=None, return_probe=None)
        if self.geometry_manager is not None:
            self.active['departure_required']=True
            self.active['nonblocking_reference']=True
            self.active['initial_geometry']=copy.deepcopy(getattr(self,'geometry_status',{}))
            self.active['geometry_revision']=self.geometry_manager.revision
            if getattr(self,'grip_status',{}).get('provisional'):
                self.active['issues'].append('Recording started with provisional or retained stone localization; precise alignment is independently verified.')
        self._residue_snapshot(self.active,self.acid_history.snapshot(ts))
        mode = getattr(self, 'multi_region_mode', 'Current Logic')
        self.active['acid_testing_mode'] = mode
        self.active['classification_mode'] = (self.classification_mode if mode == 'Multi-Region Logic'
                                              or self.classification_mode in DEFERRED_MODES else CURRENT)
        if mode != 'Current Logic':
            self.active['multi_region'] = MultiRegionSession(mode, self.acid_history.mask)
        if self.active['reference'] is None and self.reference_job is None:
            candidates=[c for c in self.clear_history if ts-3<=c[0]<ts]
            if before_source is not None:
                candidates = [before_source]
            if candidates:
                source_ts,source_frame,quad=candidates[-1]
                self.reference_owner=directory.name
                self.reference_job=self.pool.submit(RubReference,self.models,source_frame,source_ts,quad,snap['revision'])
        if jid is None:
            self.active['issues'].append('Jewel identity was missed or multiple jewels were under hands; no identity was guessed.')
        if self.model_error:
            self.active['issues'].append('Model preparation: '+self.model_error)
        self.emit('begin', jewel_id=jid, token=directory.name, timestamp=ts, acid_testing_mode=mode,
                  pickup_photo=pickup_frame.copy(), pickup_image=self.active['pickup_image'])
        self._publish_activity_status(self.active)
        if not self.simplified_trigger:
            self._phase('PICKUP', 'Following pickup; rubbing contact is not yet confirmed.', self.active)

    def _phase(self, phase, message, a=None, **details):
        if self._independent(a) and phase in ('WAIT_FOR_ACID','REACTION','ACID_CANDIDATE','MASK_CHECK'):
            tests=a['multi_region'].tests
            if any(t.get('application_at') is not None for t in tests):
                from engines.purity.reaction_jobs import classification_phase
                phase=classification_phase(tests,self.last_ts)
                message='Individual reaction windows and classification results are shown below. Recording continues until the existing activity boundary.'
        token = a['id'] if a else None
        key = (token, phase)
        changed = key != self.phase
        if not changed and self.last_ts-self.last_phase_emit < .2:
            return
        self.phase, self.last_phase_emit = key, self.last_ts
        if a is not None:
            if changed:
                a.setdefault('phase_events', []).append(dict(phase=phase, timestamp=self.last_ts))
            a['phase'] = phase
        self.emit('phase', phase=phase, message=message, token=token,
                  jewel_id=a.get('jewel_id') if a else None,
                  departure_required=bool(a and a.get('departure_required')),
                  mask_state=('DETECTED / PREVIOUS ACID OVERLAP' if a.get('rub_contamination_possible') else
                              'DETECTED' if a.get('mask') is not None else
                              'NOT DETECTED' if a.get('mask_decision_at') is not None else 'CHECKING') if a else None,
                  acid_state=('APPLICATION LOCKED / MEASURING AREA' if a.get('acid_onset') is not None else
                              'CANDIDATE / RECORDING / NOT VERIFIED' if a.get('application_verifier') is not None and a['application_verifier'].pending else
                              'WAITING FOR ACID / CLEAR PATCH' if 'IGNORED' in a.get('fresh_acid_status', '') else
                              'WAITING FOR ACID / CLEAR PATCH') if a and a.get('baseline_at') is not None else None,
                  residue_warning=a.get('residue_warning') if a else None,
                  **details)

    def _baseline(self, a, frame, ts, quad=None, source='POST_RUB_COMPARISON', replace=False):
        if a.get('nonblocking_reference'):
            return self._capture_surveillance_reference(a,frame,ts,quad,source)
        if a.get('departure_required') and (baseline_ready_at(a) is None or ts<baseline_ready_at(a)):
            return  # A detection gap, mark or visible hand is not rubbing completion.
        if a.get('acid_onset') is not None or (a.get('baseline_at') is not None and not replace):
            return
        cutoff = self._first_acid_candidate(a)
        if cutoff is not None and ts >= cutoff:
            # A delayed placement/mask callback must not reset the verifier or
            # replace actual before-application pixels with a wet stone.
            rejected = dict(timestamp=ts, source=source, reason='AT_OR_AFTER_ACID_CANDIDATE')
            history = a.setdefault('baseline_rejections', [])
            if not history:
                self.emit('clearance_advisory', jewel_id=a['jewel_id'], token=a['id'], timestamp=ts,
                          message=('Acid candidate observed; retaining the earlier baseline. Recording and acid checks continue.'
                                   if a.get('baseline_at') is not None else
                                   'Acid candidate already observed; this later frame cannot be a baseline. Recording continues; earlier recorded comparisons remain available for recovery.'))
            history.append(rejected)
            a['baseline_rejections'] = history[-20:]
            return
        contact_end=a.get('post_rub_contact_at')
        if contact_end is not None and ts<=contact_end:
            return  # A rubbing frame is not an after-rubbing comparison.
        if timing_rejection(a,ts,cutoff):return
        if (a.get('post_rub_baseline_locked') and a.get('baseline_at') is not None
                and source in ('JEWEL_PLACED_IN_TEST_BED','VERIFIED_RUBBED_MASK_FRAME')):
            return  # Late callbacks must not discard the earliest comparison.
        quad = self.pose.quad if quad is None else quad
        a['baseline_source']=source
        if source == 'JEWEL_PLACED_IN_TEST_BED':
            a['jewel_placement_baseline_at']=ts
        a.setdefault('baseline_history',[]).append(dict(timestamp=ts,source=source))
        a['return_frame'],a['return_frame_timestamp']=frame,ts
        if (surface_ready_at(a) is None or source=='JEWEL_PLACED_IN_TEST_BED' or
                (source=='VERIFIED_RUBBED_MASK_FRAME' and ts<surface_ready_at(a))):a['surface_ready_at']=ts
        self._close_contact(a, ts, 'BASELINE_STARTED')
        a['baseline_at'] = ts
        if self.geometry_manager is not None or source in ('POST_RUB_CONTACT_END','RECORDED_POST_RUB_FRAME'):
            a['post_rub_baseline_locked']=True
        self._request_baseline_hands(a, frame, quad, ts)
        a['mask_decision_at']=a.get('mask_decision_at') or ts
        a['recovery_cursor'] = surface_ready_at(a)
        a['fresh_gate'] = FreshAcidGate(self.acid_history.mask,frame,quad)
        a['application_verifier'] = None
        a['fresh_acid_status'] = 'CLEAR_PATCH_NOT_CONFIRMED'
        a['acid_baseline_checked'] = False
        name=f'baseline_start_{ts:.6f}' if a.get('departure_required') else 'baseline_start'
        a['baseline_start_image'] = self._picture(a['directory'], name, frame)
        if a.get('finished') is not None:
            return  # Recovery metadata must not replace the active cycle's UI phase.
        self.emit('baseline', jewel_id=a['jewel_id'], token=a['id'], timestamp=ts,
                  photo=self._stone_picture(frame, quad), path=a['baseline_start_image'])
        self.emit('mask_decision', jewel_id=a['jewel_id'], token=a['id'], detected=a['mask'] is not None,
                  pending=self.mask_job is not None or a.get('mask_candidate') is not None,
                  reason=a['mask_reason'], timestamp=ts,
                  contamination_possible=a.get('rub_contamination_possible', False))
        self._phase('BASELINE',
                    'Baseline frame captured; checking hand landmarks. Keep the stone visible; acid monitoring continues.'
                    if source=='JEWEL_PLACED_IN_TEST_BED' else
                    'Baseline frame captured; checking visibility while acid monitoring and recording continue.', a)

    @staticmethod
    def _validate_rubbed_mark(a, candidate, frame, quad, timestamp, placement):
        previous = a.get('previous_acid_mask')
        changed = candidate.get('new_mask')
        if previous is not None and changed is not None and previous.shape == changed.shape:
            support = changed > 0
            if np.count_nonzero(support & (previous > 0)) >= .25*max(1, np.count_nonzero(support)):
                return 'REJECTED_PREVIOUS_ACID_OVERLAP', 'Candidate overlaps the recorded previous acid location.'
        return validate_mark(candidate, frame, quad, timestamp, a.get('contact_region'), placement)

    @staticmethod
    def _first_acid_candidate(a):
        stage=a.get('acid_monitoring_started_at')
        ready=baseline_ready_at(a)
        if a.get('nonblocking_reference') and stage is None and ready is None:
            return a.get('baseline_candidate_cutoff') or a.get('acid_onset')
        times=[e['candidate_at'] for e in a.get('acid_candidate_events',[]) if e.get('candidate_at') is not None]
        prebaseline = [e['timestamp'] for e in a.get('prebaseline_acid_checks',[])
                  if e.get('detections') and e['timestamp']>=a.get('last_rub',a['started'])]
        contact_end = a.get('post_rub_contact_at')
        if contact_end is None and a.get('hand_clear_since') is not None:
            times += [e['timestamp'] for e in a.get('possible_acid_events',())
                      if e['timestamp'] >= a['hand_clear_since'] and e.get('baseline_cutoff_eligible',True)]
            frozen=a.get('post_rub_acid_candidate_at')
            if frozen is not None and frozen>=a['hand_clear_since']:times.append(frozen)
        if contact_end is not None:
            # Raw model hits during observed jewellery contact remain audit
            # observations, not verified application timestamps.
            prebaseline = [ts for ts in prebaseline if ts > contact_end]
            times += [e['timestamp'] for e in a.get('possible_acid_events',())
                      if e['timestamp'] > contact_end and e.get('baseline_cutoff_eligible',True)]
            frozen=a.get('post_rub_acid_candidate_at')
            if frozen is not None and frozen>contact_end:times.append(frozen)
        placement = a.get('jewel_placement_baseline_at')
        if placement is not None and contact_end is None:
            # Initial pre-placement model hits can be dry-rub false positives.
            # Preserve the existing handling of those observations, but never
            # erase candidates already offered to the application verifier.
            prebaseline = [ts for ts in prebaseline if ts > placement]
        times += prebaseline
        resolved=resolved_candidate_times(a)
        times=[ts for ts in times if ts not in resolved]
        if a.get('nonblocking_reference'):
            lower=max(a.get('baseline_window_start',a['started']), a.get('hand_clear_since') or ready or stage or a['started'])
            times=[ts for ts in times if ts>=lower]
        frozen = a.get('baseline_candidate_cutoff')
        if frozen is not None and frozen not in resolved:
            times.append(frozen)
        if a.get('acid_onset') is not None:times.append(a['acid_onset'])
        return min(times) if times else None

    def _capture_surveillance_reference(self,a,frame,ts,quad,source):
        """Capture first; visibility, rubbing end and chemistry remain separate."""
        if a.get('baseline_at') is not None or a.get('acid_onset') is not None:return
        contact=a.get('post_rub_contact_at')
        provisional=source=='PROVISIONAL_TRACKING_UNCERTAINTY'
        sustained=source=='SUSTAINED_HAND_CLEARANCE' and a.get('hand_clear_at')==ts
        if not sustained and (contact is None or ts<=contact or (baseline_ready_at(a) is None and not provisional)):return
        if sustained and timing_rejection(a,ts,self._first_acid_candidate(a)):return
        a.update(baseline_at=ts,baseline_source=source,return_frame=frame,return_frame_timestamp=ts,
            surface_ready_at=ts,acid_monitoring_started_at=a.get('hand_clear_since',ts) if sustained else ts,
            recovery_cursor=ts,reference_provisional=provisional,
            reference_status='SUSTAINED_HAND_CLEAR_REFERENCE' if sustained else
                'PROVISIONAL_RUBBING_END_UNCONFIRMED' if provisional else 'OBSERVED_DEPARTURE_REFERENCE',
            reference_geometry_status='AVAILABLE' if quad is not None else 'UNAVAILABLE',
            post_rub_baseline_locked=True,application_verifier=None,acid_baseline_checked=False)
        history=dict(timestamp=ts,source=source,provisional=provisional)
        a.setdefault('baseline_history',[]).append(history)
        a['baseline_start_image']=self._picture(a['directory'],f'baseline_reference_{ts:.6f}',frame)
        history['image']=a['baseline_start_image']
        a.setdefault('initial_reference',dict(history))
        a['fresh_gate']=FreshAcidGate(self.acid_history.mask,frame,quad)
        self._request_baseline_hands(a,frame,quad,ts)
        if sustained:
            a['validated_baseline']=dict(timestamp=ts,image=history['image'],source=source,
                                         validation='SUSTAINED_HAND_CLEARANCE')
        if provisional:
            note='Reference captured while jewel tracking was uncertain; rubbing end and pre-acid validity remain unverified.'
            if note not in a['issues']:a['issues'].append(note)
        if a.get('finished') is not None:return
        if self.baseline_hands is not None and not sustained:
            self._baseline_wait_phase(a, self.last_ts)
            return
        self.emit('baseline',jewel_id=a['jewel_id'],token=a['id'],timestamp=ts,
            photo=self._stone_picture(frame,quad) if quad is not None else frame,
            path=a['baseline_start_image'],nonblocking_reference=True,reference_provisional=provisional,
            comparison_validated=sustained)
        self._phase('BASELINE','Provisional reference captured — rubbing end unconfirmed; acid monitoring active.' if provisional else
                    'Stone clearance confirmed; baseline captured and acid monitoring active.' if sustained else
                    'Post-rubbing reference captured; acid monitoring active.',a)

    @staticmethod
    def _buffer_baseline(a, frame, quad, timestamp, held_jewels=()):
        """Keep a small set of genuine timestamped post-contact observations."""
        if a.get('acid_onset') is not None or quad is None:
            return
        candidates = a.setdefault('baseline_candidates', [])
        ready = baseline_ready_at(a)
        cutoff = ContinuousMonitor._first_acid_candidate(a)
        if cutoff is not None and timestamp >= cutoff:
            candidates[:] = [item for item in candidates if item['timestamp'] < cutoff]
            # Keep audit timestamps only. Post-candidate pixels remain in the
            # recorder and cannot enter the comparison buffer.
            pending = a.setdefault('pending_baseline_candidates', [])
            if not pending or timestamp-pending[-1]['timestamp'] >= .2-1e-6:
                pending.append(dict(timestamp=timestamp))
                del pending[:-BASELINE_HISTORY_LIMIT]
            return
        contact = a.get('baseline_contact_at') or max(a.get('last_rub') or a['started'],
                                                       a.get('post_rub_contact_at') or a['started'])
        if a.get('departure_required') and ready is None and not a.get('nonblocking_reference'):
            return
        lower = (contact+.01 if a.get('nonblocking_reference') else
                 ready if ready is not None else contact+.3)
        candidates[:] = [item for item in candidates if item['timestamp'] >= lower]
        if timestamp < lower or timestamp-a.get('last_baseline_sample', -1e9) < .2-1e-6:
            return
        a['last_baseline_sample'] = timestamp
        # The sampled journal may miss this exact frame. Keep its source in
        # the bounded comparison buffer for every mode that validates it.
        candidates.append(dict(timestamp=timestamp, image=normalized(frame, quad), source_frame=frame,
                               held_jewels=tuple(tuple(box) for box in held_jewels)))
        if len(candidates) > BASELINE_HISTORY_LIMIT:
            candidates[:] = candidates[:4] + candidates[-8:]

    def _adopt_recovered_baseline(self,a,best):
        baseline=best.get('recovered_baseline')
        if baseline is None:return
        if a.get('post_rub_baseline_locked') and not best.get('application_verification'):
            return  # Clearer-looking frames alone cannot establish pre-acid pixels.
        ts=best['recovered_baseline_timestamp']
        cutoff=self._first_acid_candidate(a)
        if timing_rejection(a,ts,cutoff):return
        a.setdefault('baseline_hand_samples', {}).update(best.get('baseline_hand_samples', {}))
        if a.get('fresh_gate') is None:a['fresh_gate']=FreshAcidGate(self.acid_history.mask)
        if a.get('baseline_at')==ts and np.array_equal(a['fresh_gate'].baseline,baseline):return
        a['fresh_gate'].baseline=baseline.copy()
        a['baseline_at']=ts
        a['baseline_source']='RECORDED_PRE_ACID_FRAME'
        a.setdefault('baseline_history',[]).append(dict(timestamp=ts,source=a['baseline_source']))
        a['baseline_start_image']=self._picture(a['directory'],'recovered_baseline',baseline)
        self.emit('clearance_advisory',jewel_id=a['jewel_id'],token=a['id'],timestamp=ts,
                  message='Acid baseline recovered from an earlier pre-acid frame; confirmation continues.')

    def _candidate_acid(self,a,observed,best,recovered=False):
        # Resolve a possible J2 pickup before assigning a later application to J1.
        if self.next_pickup is not None and observed>=self.next_pickup['start']:
            a['pending_acid']=(observed,best,recovered)
            return
        self._set_acid(a,observed,best,recovered)

    def _application_verifier(self, a):
        if a.get('nonblocking_reference') and self.baseline_hands is not None and not a.get('validated_baseline'):
            return None
        if (a.get('nonblocking_reference') and baseline_ready_at(a) is not None
                and timing_rejection(a,a.get('baseline_at'),self._first_acid_candidate(a))):
            return None
        verifier = a.get('application_verifier')
        gate = a.get('fresh_gate')
        if verifier is None and gate is not None and gate.baseline is not None:
            verifier = a['application_verifier'] = AcidApplicationVerifier(gate.baseline, gate.old_mask,
                baseline_alternatives=a.get('baseline_candidates',()),baseline_timestamp=a.get('baseline_at'),
                baseline_hand_check=self._baseline_hand_check(a))
        cutoff=self._first_acid_candidate(a)
        if verifier is not None and cutoff is not None:
            verifier.first_candidate_timestamp=min(cutoff,verifier.first_candidate_timestamp) if verifier.first_candidate_timestamp is not None else cutoff
        return verifier

    def _verify_application(self, a, frame, quad, timestamp, clear, geometry_known):
        if a['acid_onset'] is not None:
            return
        verifier = self._application_verifier(a)
        if verifier is None or not verifier.pending:
            return
        previous_events=len(verifier.events)
        result = verifier.observe(frame, quad, timestamp, clear, geometry_known)
        a['acid_candidate_events'] = list(verifier.events)
        for event in verifier.events[previous_events:]:
            if event['status']=='BASELINE_ROI_REJECTED':
                self.emit('clearance_advisory',jewel_id=a['jewel_id'],token=a['id'],timestamp=timestamp,
                    message='Baseline ROI check: '+event['reason']+'. Searching earlier pre-acid comparison frames; recording continues.')
        if result is not None:
            observed, best = result
            self._adopt_recovered_baseline(a,best)
            self._candidate_acid(a, observed, best)
        elif verifier.pending:
            a['fresh_acid_status'] = 'CANDIDATE_RECORDING_UNVERIFIED'
        else:
            a['fresh_acid_status'] = 'CLEAR_PATCH_NOT_CONFIRMED'

    def _offer_buffered_application(self, a, timestamp):
        """Offer an observation received while pre-acid hand checks were pending."""
        candidate = self._first_acid_candidate(a)
        if (candidate is None or not 0 <= timestamp-candidate <= 5
                or candidate <= a['baseline_at']):
            return
        observations = [event for event in a.get('possible_acid_events', ())
                        if event['timestamp'] == candidate and event['baseline_cutoff_eligible']]
        quad = self._quad_at(a, candidate)
        if not observations or quad is None or not self._pose_known(a, candidate):
            return
        entries = self.journal.between(candidate, candidate)
        try:
            frame = self.journal.read(entries[0]) if entries else None
        except OSError:
            frame = None
        if frame is None:
            source = next((item.get('source_image') for item in a.get('acid_visual_candidates', ())
                           if item['timestamp'] == candidate), None)
            if source:
                frame = cv2.imread(str(source))
        if frame is None:
            return
        gate = a['fresh_gate']
        verifier = self._application_verifier(a)
        detections = [d for d in observations[0]['detections']
                      if cv2.pointPolygonTest(quad, ((d['bbox'][0]+d['bbox'][2])/2,
                                                    (d['bbox'][1]+d['bbox'][3])/2), False) >= 0]
        best, _ = gate.check(frame, quad, detections, candidate)
        if (verifier is not None and best is not None
                and self._comparison_obstruction(a, gate.baseline,
                    self._comparison_support(a, best['bbox'], quad), a['baseline_at']) is None):
            verifier.offer(frame, quad, best, candidate)

    @staticmethod
    def _note_previous_acid_overlap(a, best):
        a.setdefault('issues',[])
        a['fresh_acid_evidence'].update({key: best.get(key) for key in
            ('previous_acid_overlap', 'previous_acid_overlap_warning', 'freshness_warning', 'weak_change_warning',
             'patch_changed_fraction','patch_changed_pixels','visible_patch_pixels','fresh_application_status')})
        a['fresh_application_status']=best.get('fresh_application_status','UNVERIFIED')
        if best.get('freshness_warning'):
            warning=('Fresh application was not verified separately from a baseline/previous patch. '
                     'Freshness checking is advisory; the detector and clear-patch confirmation started this reaction. '
                     'The timer marks the observed patch, not a verified chemical application time.')
            if warning not in a['issues']:
                a['issues'].append(warning)
        if best.get('weak_change_warning'):
            note='Baseline visual change was weak; this was recorded for audit and did not delay acid capture or classification.'
            if note not in a['issues']:
                a['issues'].append(note)
        if best.get('previous_acid_overlap_warning'):
            note=('Application overlaps a remembered previous-acid location. '
                  'Cleaning was not verified; the stored location may be inaccurate. '
                  'Overlap is advisory and did not block this test; contamination is not confirmed.')
            if note not in a['issues']:
                a['issues'].append(note)

    @staticmethod
    def _retain_confirmed_region(a, best, observed):
        """Freeze only a clear-patch-confirmed box in its exact source pose."""
        if a.get('confirmed_classification_region') is not None:
            return
        frame,quad=best.get('source_frame'),best.get('quad')
        if not best.get('application_verification') or frame is None or quad is None:
            return
        q=np.asarray(quad,np.float32)
        box=np.asarray(best.get('bbox'),dtype=float)
        if q.shape!=(4,2) or box.shape!=(4,) or not np.isfinite(q).all() or not np.isfinite(box).all():
            return
        x1,y1,x2,y2=box
        h,w=frame.shape[:2]
        if not (0<=x1<x2<=w and 0<=y1<y2<=h) or abs(cv2.contourArea(q))<4:
            return
        if cv2.pointPolygonTest(q,((x1+x2)/2,(y1+y2)/2),False)<0:
            return
        a['confirmed_classification_region']=dict(bbox=box.astype(int).tolist(),
            quad=q.tolist(),timestamp=float(observed),
            verification=best['application_verification'],
            confidence=float(best.get('confidence',0.)))

    def _set_acid(self, a, observed, best, recovered=False):
        if a.get('acid_onset') is not None:
            return  # First qualifying application owns this cycle permanently.
        self._close_contact(a, observed, 'ACID_APPLICATION')
        a['acid_onset'], a['detector_bbox'] = observed, best['bbox']
        a['detector_confidence'], a['acid_recovered'] = best['confidence'], recovered
        a['acid_source_frame']=best.get('source_frame')
        self._retain_confirmed_region(a,best,observed)
        if best.get('candidate_events') is not None:
            a['acid_candidate_events'] = best['candidate_events']
        for key in ('application_candidate_at', 'application_verified_at', 'application_timing_status',
                    'application_verification', 'clear_patch_frames'):
            a[key] = best.get(key)
        a['fresh_acid_status'] = 'ACID_CONFIRMED_FRESHNESS_ADVISORY'
        a['fresh_acid_evidence'] = {key: best.get(key) for key in ('freshness', 'fresh_changed_fraction',
            'application_verification', 'clear_patch_frames')}
        self._note_previous_acid_overlap(a,best)
        quad = best.get('quad')
        if quad is None:
            quad = self._quad_at(a, observed)
        a['acid_source_quad'] = None if quad is None else np.asarray(quad).copy()
        gate = a.get('fresh_gate')
        if gate is not None and gate.baseline is not None and quad is not None:
            a['acid_area'] = AcidAreaMeasurement(gate.baseline, gate.old_mask, observed, best, quad)
            target=(cv2.resize(a['mask']['new_mask'],(256,256),interpolation=cv2.INTER_NEAREST)
                    if a.get('mask') is not None and a['mask']['timestamp']<best.get('application_candidate_at',observed) else None)
            a['classification_crop']=ClassificationCrop(gate.baseline,target)
        a['acid_area_requests'] = 0
        self.acid_history.remember([best], quad,baseline=gate.baseline if gate is not None else None)
        a.setdefault('stop_search', threading.Event()).set()
        mask_cutoff = best.get('application_candidate_at')
        if mask_cutoff is None:
            mask_cutoff = observed
        if a.get('mask') is not None and a['mask']['timestamp'] >= mask_cutoff:
            a['mask'], a['mask_status'] = None, 'UNCONFIRMED'
            a['mask_evidence_status']='REJECTED_ACID_OVERLAP'
            a['mask_reason'] = 'Mask frame overlaps possible acid application; searching earlier recorded frames.'
            self.emit('clear_mask', jewel_id=a['jewel_id'], token=a['id'])
        self.emit('acid_detection', jewel_id=a.get('jewel_id'), token=a['id'], detected=True,
                  bbox=best['bbox'], confidence=best['confidence'], timestamp=observed, recovered=recovered)
        self._phase('REACTION', 'Acid confirmed once. Recording the five-second reaction and measuring acid area.', a,
                    remaining=max(0., observed+5-self.last_ts))

    def _search_recording(self, a, start, end, audit_attempt=None):
        if self._recorded_inference_disabled():
            return None, None, start, []
        if start is None:
            start=a.get('baseline_at')
        if start is None or end<=start:
            return None,None,start if start is not None else end,[]
        if a.get('nonblocking_reference') and self.baseline_hands is not None and not a.get('validated_baseline'):
            return None,None,start,[]
        a = dict(a, baseline_candidates=list(a.get('baseline_candidates', ())),
                 baseline_hand_samples=dict(a.get('baseline_hand_samples', {})))
        self._recover_baseline_frames(a)
        baseline_recovery_checked = self._first_acid_candidate(a) is not None
        checked = start
        budget = a.get('_recovery_budget') or RecoveryBudget(self.recovery_mode)
        entries=self.journal.between(start,end,fps=5)
        if self.recovery_mode==RECOVERY_MODES[1]:
            indices=sample_indices(entries,self.recovery_acid_frames)
        else:
            anchors=[self._first_acid_candidate(a),a.get('post_rub_at')]
            cached_times={key[1] for key in a.get('_saved_acid_observations',{})}
            cached_times.update(key[1] for key,_ in self.acid_observations.snapshot() if key[0]==a['id'])
            eligible={e['timestamp']:e for e in entries}
            eligible.update((e['timestamp'],e) for e in self.journal.between(start,end)
                            if e['timestamp'] in cached_times)
            entries=[eligible[t] for t in sorted(eligible)]
            missing=[i for i,e in enumerate(entries) if e['timestamp'] not in cached_times]
            chosen=sample_indices([entries[i] for i in missing],6,anchors)
            # Observed frames feed the existing persistence checks at their own timestamps.
            indices=sorted({i for i,e in enumerate(entries) if e['timestamp'] in cached_times}
                           | {missing[i] for i in chosen})
        gate = a.get('fresh_gate')
        verifier = (AcidApplicationVerifier(gate.baseline, gate.old_mask,
                    baseline_alternatives=a.get('baseline_candidates',()),baseline_timestamp=a.get('baseline_at'),
                    baseline_hand_check=self._baseline_hand_check(a, wait=True))
                    if gate is not None and gate.baseline is not None else None)
        if verifier is not None:verifier.first_candidate_timestamp=self._first_acid_candidate(a)
        for index in indices:
            entry=entries[index]
            if a['stop_search'].is_set() or self._acid_cancelled(a['id']):
                break
            quad = self._quad_at(a, entry['timestamp'])
            if quad is None:
                continue
            frame = self.journal.read(entry)
            observed = entry['timestamp']
            found = self._replay_acid(a,frame,observed,box_of(quad),budget)
            checked = observed
            if found is None:
                found = []  # A frame can support pixel persistence without a detector observation.

            found=[d for d in found if cv2.pointPolygonTest(np.asarray(quad,np.float32),
                ((d['bbox'][0]+d['bbox'][2])/2,(d['bbox'][1]+d['bbox'][3])/2),False)>=0]
            if audit_attempt is not None and found and observed > start:
                retain_candidate(audit_attempt, observed, found)
            if gate is not None:
                best, _ = gate.check(frame, quad, found, observed,
                                     geometry_known=self._pose_known(a, observed))
                if best is not None and verifier is not None:
                    if not baseline_recovery_checked:
                        a.setdefault('acid_candidate_events', []).append(dict(candidate_at=observed))
                        self._recover_baseline_frames(a)
                        verifier.baseline_alternatives = list(a.get('baseline_candidates', ()))
                        baseline_recovery_checked = True
                    verifier.offer(frame, quad, best, observed)
                if verifier is not None:
                    result = verifier.observe(frame, quad, observed,
                        clear=not surface_covered(frame, box_of(quad)), geometry_known=self._pose_known(a, observed))
                    if result is not None:
                        supported, verified = result
                        verified['candidate_events'] = list(verifier.events)
                        verified['baseline_hand_samples'] = a.get('baseline_hand_samples', {})
                        return supported, verified, checked, gate.rejections
        return None, None, checked, a['fresh_gate'].rejections if a.get('fresh_gate') else []

    @staticmethod
    def _pose_known(a, timestamp):
        poses = list(a.get('poses', []))
        geometry_start = a.get('baseline_at') or a.get('acid_onset')
        if a.get('nonblocking_reference') or geometry_start is not None and timestamp >= geometry_start:
            poses += a.get('reaction_poses', [])
        return bool(poses) and min(abs(p[0]-timestamp) for p in poses) <= .65

    def _retain_acid_scan(self, a, observed, found, frame):
        if observed < a['started']:
            return
        a['last_live_acid_scan_at'] = observed
        anchor = retain_candidate(a, observed, found)
        if anchor is None or a.get('directory') is None:
            return
        occupied = {c.get('source_slot') for c in a['acid_visual_candidates'] if c is not anchor}
        slot = next(i for i in range(4) if i not in occupied)
        anchor['source_slot'] = slot
        try:
            anchor['source_image'] = self._picture(a['directory'], f'acid_detector_source_slot_{slot}', frame)
        except OSError as exc:
            anchor['source_error'] = str(exc)

    def _acid_observation(self, observed, cycle_id, found, context):
        a = self.active
        if self._acid_cancelled(cycle_id) or (cycle_id is not None and (a is None or a['id'] != cycle_id)):
            return
        if context is None:
            return  # A detection without its own source geometry cannot arm capture.
        frame, quad, clear, geometry_known = context[:4]
        baseline_sample = len(context)>4 and context[4]
        source_found=found
        if quad is not None:
            found=[d for d in found if cv2.pointPolygonTest(np.asarray(quad,np.float32),
                ((d['bbox'][0]+d['bbox'][2])/2,(d['bbox'][1]+d['bbox'][3])/2),False)>=0]
        if a is not None and a['id'] == cycle_id and a.get('multi_region') is not None:
            # One complete-stone inference feeds both implementations. Legacy
            # baseline replay frames are not new live observations.
            if not baseline_sample:
                self._multi_observe(a, frame, quad, found, observed, geometry_known)
            if a['multi_region'].mode == 'Multi-Region Logic':
                return
        if a is not None and a['id']==cycle_id and not baseline_sample:
            self._retain_acid_scan(a, observed, found, frame)
        if self.geometry_manager is not None and a is not None and a['id']==cycle_id and source_found and not baseline_sample:
            a.setdefault('possible_acid_first_at',observed)
            a.setdefault('possible_acid_events',[]).append(dict(timestamp=observed,
                detections=copy.deepcopy(source_found),verification='POSSIBLE_ONLY',baseline_available=a.get('baseline_at') is not None,
                baseline_cutoff_eligible=bool(found) and quad is not None,
                geometry_revision=self.geometry_manager.revision))
            a['possible_acid_events']=a['possible_acid_events'][-30:]
            contact_end=a.get('post_rub_contact_at')
            stage=a.get('acid_monitoring_started_at')
            frozen = a.get('baseline_candidate_cutoff')
            if (a.get('nonblocking_reference') and found and contact_end is not None
                    and (stage is not None or a.get('baseline_candidates') or a.get('mask') is not None)
                    and observed >= (a.get('post_rub_at') or contact_end)
                    and observed > contact_end and (frozen is None or observed < frozen)):
                a['baseline_candidate_cutoff'] = observed
                a['baseline_contact_at'] = contact_end
            comparison_start=contact_end if contact_end is not None else a.get('hand_clear_since')
            if (comparison_start is not None and observed>comparison_start and found and quad is not None
                    and (not a.get('nonblocking_reference') or stage is not None and observed>stage)):
                boundary=max(comparison_start,stage or comparison_start) if a.get('nonblocking_reference') else comparison_start
                departure=a.get('post_rub_at') if a.get('nonblocking_reference') else None
                old=a.get('post_rub_acid_candidate_at')
                if observed>boundary and (departure is None or observed>=departure):
                    stale=old is None or old<=boundary or departure is not None and old<departure
                    a['post_rub_acid_candidate_at']=observed if stale else min(old,observed)
        if (a is not None and a['id']==cycle_id and a.get('nonblocking_reference')
                and not baseline_sample and found and quad is not None):
            ready=baseline_ready_at(a)
            if ready is None or observed>=ready:
                best=max(found,key=lambda item:item.get('confidence',0))
                a['baseline_candidate_roi']=(observed,tuple(best['bbox']),quad.copy())
                self._promote_live_comparison(a,best['bbox'],quad)
        if a is not None and a['id']==cycle_id and a.get('nonblocking_reference') and not baseline_sample and (
                a.get('acid_monitoring_started_at') is None or observed<=a['acid_monitoring_started_at']):
            a.setdefault('prebaseline_acid_checks',[]).append(dict(timestamp=observed,
                detections=copy.deepcopy(found),status='AUDIT_BEFORE_REFERENCE'))
            a['prebaseline_acid_checks']=a['prebaseline_acid_checks'][-100:]
            return  # Earlier model jobs cannot become this interval's acid event.
        if (a is not None and a['id']==cycle_id and a['acid_onset'] is None
                and (a.get('baseline_at') is None or (found and observed<a['baseline_at'] and not baseline_sample))):
            checks=a.setdefault('prebaseline_acid_checks',[])
            checks.append(dict(timestamp=observed,detections=copy.deepcopy(found),
                               status='MODEL_CANDIDATE_WAITING_FOR_BASELINE' if found else 'SCANNING'))
            a['prebaseline_acid_checks']=checks[-100:]
            if found:
                best=max(found,key=lambda item:item.get('confidence',0))
                self.emit('acid_detection',jewel_id=a['jewel_id'],token=a['id'],detected=False,
                    provisional=True,waiting_for_baseline=True,bbox=best['bbox'],
                    confidence=best['confidence'],timestamp=observed)
            return
        if a is not None and a['id'] == cycle_id and a['acid_onset'] is not None:
            if a.get('reaction_end') is not None and observed > a['reaction_end']:
                return
            found=source_found  # Preserve existing reaction-footprint observations.
            area = a.get('acid_area')
            if area is not None and area.observe(frame, quad, found, observed, clear, geometry_known):
                self.acid_history.remember_region(area.mask,area.baseline)
                self.emit('acid_area', jewel_id=a['jewel_id'], token=a['id'], detected=True,
                          bbox=region_box(area.mask, quad, frame.shape), timestamp=observed,
                          confidence=a['detector_confidence'], area_status='ESTIMATED_PERSISTENT_FOOTPRINT')
            return
        baseline_sample = len(context) > 4 and context[4]
        if baseline_sample and a is not None and a['id'] == cycle_id and a.get('fresh_gate') is not None:
            if a.get('return_frame_timestamp') is not None and abs(observed-a['return_frame_timestamp'])>.001:
                return  # A late job for a superseded baseline cannot validate the new source.
            # The frozen return frame documents the baseline, not residue.
            # A detector false positive on a rubbed mark must not permanently
            # exclude a later application at that same location. Pixel change
            # and clear-patch persistence still verify subsequent applications.
            a['baseline_acid_detections'] = found
            a['acid_baseline_checked'] = True
            return
        idle_sample = a is None or observed < (surface_ready_at(a) or float('inf'))
        if idle_sample:
            if a is None or observed < a['started']:
                self.acid_history.observe_idle(frame, quad, found, observed, clear)
                state=self.acid_history.snapshot(observed)
                self.emit('residue',timestamp=observed,**state)
                if a and a.get('fresh_gate') is None:
                    a['previous_acid_mask'] = self.acid_history.mask.copy()
                    self._residue_snapshot(a,state)
            return
        if a['id'] != cycle_id or a.get('baseline_at') is None or a['acid_onset'] is not None:
            return
        if found and not a.get('nonblocking_reference'):
            best=max(found,key=lambda d:d.get('confidence',0))
            self._promote_live_comparison(a,best['bbox'],quad)
        gate = a.get('fresh_gate')
        if gate is None or gate.baseline is None:
            if found:
                best=max(found,key=lambda d:d.get('confidence',0))
                self.emit('acid_detection',jewel_id=a['jewel_id'],token=a['id'],detected=False,
                    provisional=True,acid_present=True,waiting_for_baseline=True,
                    bbox=best['bbox'],confidence=best['confidence'],timestamp=observed)
            return
        best, reason = gate.check(frame, quad, found, observed, geometry_known)
        a['fresh_acid_status'] = reason
        if best is not None:
            verifier = self._application_verifier(a)
            if (verifier is not None and a.get('nonblocking_reference') and self.baseline_hands is not None
                    and self._comparison_obstruction(a,gate.baseline,
                        self._comparison_support(a,best['bbox'],quad),a['baseline_at']) is not None):
                verifier=None
            if verifier is not None and verifier.offer(frame, quad, best, observed):
                self.emit('acid_detection', jewel_id=a['jewel_id'], token=a['id'], detected=False,
                          provisional=True, acid_present=True, freshness='CANDIDATE_RECORDING_UNVERIFIED',
                          bbox=best['bbox'], confidence=best['confidence'], timestamp=observed)
            elif verifier is None:
                self.emit('acid_detection',jewel_id=a['jewel_id'],token=a['id'],detected=False,
                          provisional=True,acid_present=True,waiting_for_baseline=True,
                          bbox=best['bbox'],confidence=best['confidence'],timestamp=observed)
            self._verify_application(a, frame, quad, observed, clear, geometry_known)
            return
        # Never declare cleaning from frames captured after this jewel's pickup
        # or rubbing. Residue checking belongs exclusively to clear-stone idle.
        a.setdefault('acid_checks', []).append(dict(timestamp=observed, detected=False,
                                                   acid_present=bool(found), reason=reason))
        a['acid_checks'] = a['acid_checks'][-200:]
        self.emit('acid_detection', jewel_id=a['jewel_id'], token=a['id'], detected=False,
                  acid_present=bool(found), freshness=reason, bbox=None, confidence=0., timestamp=observed)

    def _collect_jobs(self):
        if self.reference_job and self.reference_job.done():
            job, self.reference_job = self.reference_job, None
            owner,self.reference_owner=self.reference_owner,None
            try:
                ref = job.result()
                if ref.revision != self.revision:
                    return
                if self.active is None and ref.timestamp > self.last_capture_end:
                    self.reference = ref
                elif (self.active is not None and ref.timestamp < self.active['started'] and self.active['reference'] is None
                      and (owner==self.active['id'] or (owner is None and ref.timestamp>=self.active['started']-3))):
                    self.active['reference'] = ref
                else:
                    return
                ref.image_path = self._picture(self.directory/'references', f'before_stone_{ref.timestamp:.6f}',
                                               self._stone_picture(ref.frame, ref.quad))
                ref.frame_path = self._picture(self.directory/'references', f'before_frame_{ref.timestamp:.6f}', ref.frame)
                if self.retention_policy.simple_output:
                    # References used by finalizers are in-memory arrays and are
                    # copied into their test folder before its PDF is generated.
                    # Keep only the two newest idle snapshots on disk.
                    for prefix in ('before_stone_', 'before_frame_'):
                        for old in sorted((self.directory/'references').glob(prefix+'*.jpg'))[:-2]:
                            old.unlink(missing_ok=True)
                self.emit('reference', photo=self._stone_picture(ref.frame, ref.quad), path=ref.image_path,
                          timestamp=ref.timestamp, status=ref.before['status'])
                if self.active is None:
                    self._phase('BEFORE_READY','Before-stone photo saved; existing marks recorded. Automatic capture continues.')
            except Exception as exc:
                self.emit('status', message=f'Reference evidence unavailable: {evidence_reason(exc)}. Recording continues.')
        if self.mask_job and self.mask_job[0].done():
            future, cycle_id = self.mask_job
            self.mask_job = None
            a = self.active
            if a is not None and a['id'] == cycle_id:
                try:
                    result = future.result()
                    if result.get('observed_mark_mask') is not None and a.get('reference') is not None:
                        self.mark_observations.put((cycle_id,result['timestamp'],a['reference'].timestamp,
                                                    np.asarray(result['quad'],np.float32).tobytes()),
                            {key:value for key,value in result.items() if key not in ('frame','photo','preview','display_roi_mask','roi_mask')})
                    if a.get('multi_region') is not None and result.get('observed_mark_mask') is not None:
                        a['multi_region'].observe_marks(result['observed_mark_mask'], result['timestamp'])
                        self._retain_multi_rub(a,result,result['observed_mark_mask'],'MODEL_OBSERVED')
                    if a.get('multi_region') is not None and result['status'] == 'NEW_RUB':
                        a['multi_mark_candidate'] = result
                    if a.get('multi_region') is not None and a.get('mask') is not None:
                        return
                    if a['acid_onset'] is not None and result.get('timestamp', float('inf')) >= a['acid_onset']:
                        return
                    if result['status'] == 'NEW_RUB':
                        a['mask_candidate'] = result
                    else:
                        a['mask_reason'] = evidence_reason(result['message'])
                        a['mask_attempt_at'] = result.get('timestamp', self.last_ts)
                except Exception as exc:
                    a['mask_reason'] = evidence_reason(exc)
                    a['mask_attempt_at'] = self.last_photo

    @staticmethod
    def _retain_multi_rub(a,source,mask,verification):
        if a.get('multi_region') is None:return
        reference=a.get('reference')
        if reference is not None and getattr(reference,'revision',None) not in (None,a.get('version')):reference=None
        try:
            a['multi_region'].retain_rub_evidence(mask,source.get('frame'),source.get('quad'),
                source['timestamp'],reference=reference,verification=verification)
        except (cv2.error,ValueError,TypeError) as exc:
            a.setdefault('rub_image_retention_errors',[]).append(str(exc))

    @staticmethod
    def _stone_picture(frame, quad):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box_of(quad)
        return frame[max(0, y1-12):min(h, y2+12), max(0, x1-12):min(w, x2+12)].copy()

    @staticmethod
    def _contact_overlay(photo,quad,region):
        picture=photo.copy()
        if region is not None:
            projected=project_mask(region,picture.shape,cv2.getPerspectiveTransform(np.asarray(quad,np.float32),DEST))
            contours,_=cv2.findContours(projected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(picture,contours,-1,(255,220,0),2)
        return picture

    def _confirm_candidate(self, a, frame, ts, quad=None):
        candidate = a.get('mask_candidate')
        quad = self.pose.quad if quad is None else quad
        if candidate is None or quad is None or a['mask'] is not None or a['acid_onset'] is not None:
            return
        state,reason=self._validate_rubbed_mark(a,candidate,frame,quad,ts,self.placement)
        a['mask_evidence_status'],a['mask_reason']=state,reason
        if state=='CHECKING':
            return
        if state!='VERIFIED':
            candidate['validation_state'],candidate['validation_reason']=state,reason
            a['unverified_mask' if state.startswith('UNVERIFIED') else 'rejected_mask']=candidate
            a['mask_candidate']=None
            a['mask_attempt_at']=ts
            return
        transform=cv2.getPerspectiveTransform(quad.astype(np.float32),DEST)
        candidate['roi_mask']=project_mask(candidate['new_mask'],frame.shape,transform)
        display=candidate.get('display_mask_reference',candidate['new_mask'])
        candidate['display_roi_mask']=project_mask(display,frame.shape,transform)
        candidate['photo']=draw_acid_roi(frame.copy(),candidate['display_roi_mask'])
        candidate['photo_timestamp']=ts
        candidate['photo_quad']=quad.copy()
        if self.simplified_trigger:
            candidate['return_contact_at'] = a.get('post_rub_contact_at') or a.get('last_contact_ts')
        a['mask'],a['mask_status']=candidate,'CONFIRMED_LIVE'
        a['mask_decision_at']=ts
        self._close_contact(a, ts, 'NEW_MASK_CONFIRMED')
        a['mask_completed_at']=ts
        old = a.get('previous_acid_mask')
        target = cv2.resize(candidate['new_mask'], (256,256), interpolation=cv2.INTER_NEAREST) > 0
        contaminated = old is not None and np.any(target & (old > 0))
        a['rub_contamination_possible'] = bool(contaminated)
        if contaminated:
            note = 'New rubbing overlaps previous acid; contamination possible.'
            if note not in a['issues']:
                a['issues'].append(note)
        self.emit('mask', jewel_id=a['jewel_id'], token=a['id'], mask=candidate['roi_mask'],
                  display_mask=candidate['display_roi_mask'],
                  stone=box_of(quad), photo=candidate['photo'], timestamp=ts,
                  contamination_possible=bool(contaminated))

    def _close_contact(self, a, timestamp, reason):
        if a.get('departure_required') and reason not in ('ACID_APPLICATION','CYCLE_FINISHED'):return
        if a.get('contact_closed_at') is not None:
            return
        a['contact_closed_at'],a['contact_close_reason']=timestamp,reason
        self.emit('contact_gate',token=a['id'],jewel_id=a['jewel_id'],open=False,
                  timestamp=timestamp,reason=reason)

    @staticmethod
    def _reliable_return(a, own, visible, timestamp):
        if own is None or a.get('identity_status') == 'MISSED_DURING_PROCESS':
            return visible  # Existing identity-missed placement policy stays explicit.
        seen=own.get('det_seen',-1e9)
        if not visible or not a['started']<=seen<=timestamp or timestamp-seen>.4:
            a['return_probe']=None
            return False
        probe=a.get('return_probe')
        if probe is None or timestamp-probe['last_frame']>.75:
            probe=a['return_probe']=dict(start=timestamp,last_seen=seen,count=1,last_frame=timestamp)
        else:
            if seen>probe['last_seen']:
                probe['last_seen']=seen;probe['count']+=1
            probe['last_frame']=timestamp
        return probe['count']>=2 and timestamp-probe['start']>=.12

    def _contact(self,a,contact,owner_on_bed=False):
        if a.get('departure_required') and a.get('acid_onset') is not None:return
        if a.get('overlap_trigger_required') and a.get('rubbing_started_at') is None:
            return
        if owner_on_bed:return
        if (self.evidence_mode != 'Current Logic' and a.get('rub_departure') is not None
                and (a.get('return_status') == 'VERIFIED_RETURN' or a.get('validated_baseline')) and contact
                and not contact.get('confirmed')):
            self.resources.count('unassociated_contact_after_return')
            return
        if (not a.get('departure_required') and (a.get('contact_closed_at') is not None
                or a.get('returned') is not None or a.get('mask') is not None
                or a.get('baseline_at') is not None)):
            return
        if not contact or contact['timestamp']<a['started'] or (a['acid_onset'] is not None and contact['timestamp']>=a['acid_onset']):
            return
        if contact.get('cycle_token') is not None and contact['cycle_token']!=a['id']:
            return
        if a.get('last_contact_ts',-1)>=contact['timestamp']:
            return
        a['last_contact_ts']=contact['timestamp']
        if a.get('clear_stone_timestamp') is not None and contact['timestamp']>=a['clear_stone_timestamp']:
            a.pop('clear_stone_image',None)
            a.pop('clear_stone_timestamp',None)
            self.emit('rub_photo',jewel_id=a['jewel_id'],token=a['id'],photo=None,path=None,
                      timestamp=contact['timestamp'],confirmed=False,source=None,label='Rub mark not confirmed')
        if a.get('departure_required'):
            a.pop('departure_probe',None)
            frozen_candidate=self._first_acid_candidate(a) if a.get('nonblocking_reference') and a.get('baseline_at') is not None else None
            if frozen_candidate is not None and contact['timestamp']>=frozen_candidate:
                a['reference_status']='FROZEN_AFTER_CANDIDATE_CONTACT_RESUMED'
                note='Contact observed after an acid candidate; original reference retained, rubbing/acid alignment requires review.'
                if note not in a['issues']:a['issues'].append(note)
            ready_at=baseline_ready_at(a)
            if (ready_at is not None and contact['timestamp']>=ready_at
                    and frozen_candidate is None):
                a.setdefault('baseline_invalidations',[]).append(dict(timestamp=contact['timestamp'],
                    reason='JEWEL_CONTACT_RESUMED',baseline_at=a.get('baseline_at'),image=a.get('baseline_start_image'),
                    departure=a.get('rub_departure')))
                a['post_rub_at']=None;a['rub_departure']=None
                for key in ('hand_clear_at','hand_clear_since','hand_clear_evidence','_stone_clear_probe'):
                    a.pop(key,None)
                a.pop('baseline_candidate_roi',None)
                a['recovery_cursor']=None
                a['baseline_at']=a['surface_ready_at']=None
                if not a.get('nonblocking_reference'):a['returned']=None
                a['baseline_start_image']=a['baseline_source']=None
                a['return_frame']=a['return_frame_timestamp']=None
                a['jewel_placement_at']=a['jewel_placement_baseline_at']=None
                a['fresh_gate']=a['application_verifier']=None
                if a.get('nonblocking_reference'):
                    a['acid_monitoring_started_at']=None
                    a['reference_provisional']=False
                    a['validated_baseline']=None
                a['baseline_candidates']=[];a['baseline_hand_samples']={}
                a['post_rub_baseline_locked']=False
                a['fresh_acid_status']='WAITING_FOR_JEWEL_DEPARTURE'
                a['issues'].append('Jewellery contact resumed; earlier comparison retained as history. Recording and contact tracking continued.')
        if self.geometry_manager is not None:
            a['post_rub_contact_at']=contact['timestamp']
        quad=self._quad_at(a,contact['timestamp'])
        region=contact_region(contact,quad)
        if a.get('multi_region') is not None and contact.get('confirmed'):
            a['multi_region'].note_contact(region,contact['timestamp'])
        was_confirmed=a['live_rub']
        if contact.get('confirmed') and not was_confirmed:
            a['contact_region']=region
        elif contact.get('confirmed') or not was_confirmed:
            a['contact_region']=region if a.get('contact_region') is None else a['contact_region']|region
        if contact.get('confirmed'):
            a['live_rub']=True
            a['last_rub']=contact['timestamp']
            a['rubbing_status']='CONFIRMED_LIVE'
            a['last_activity']=contact['timestamp']
            if self.simplified_trigger and a['jewel_id'] is None:
                a['_identity_rubbing_contact'] = {
                    'timestamp': contact['timestamp'], 'box': tuple(contact['box']), 'confirmed': True,
                }
        old=a.get('contact')
        if (old is None or (contact.get('confirmed') and not old.get('confirmed'))
                or (bool(contact.get('confirmed'))==bool(old.get('confirmed')) and contact.get('area',0)>old.get('area',0)*1.2)):
            a['contact']=dict(contact)
            frame=contact['frame']
            image=frame.copy()
            ox,oy=contact['origin']
            mask=contact['mask']
            image[oy:oy+mask.shape[0],ox:ox+mask.shape[1]][mask>0]=(0,215,255)
            self.emit('contact',token=a['id'],jewel_id=a['jewel_id'],timestamp=contact['timestamp'],
                      box=contact['box'],confirmed=bool(contact.get('confirmed')),
                      photo=self._stone_picture(image,quad if quad is not None else np.float32([
                          contact['stone'][:2],(contact['stone'][2],contact['stone'][1]),
                          contact['stone'][2:],(contact['stone'][0],contact['stone'][3])])) )

    def _observe_wipe(self, a, frame, quad, ts):
        """Observe genuine removal of an established mark on aligned stone pixels."""
        mark, reference = a.get('mask'), a.get('reference')
        if (not a.get('nonblocking_reference') or mark is None or reference is None
                or quad is None or self.baseline_hands is None or a.get('geometry_invalidated_at')
                or mark.get('frame') is None or mark.get('quad') is None):
            return
        pending = a.get('_wipe_job')
        if (pending is not None and not pending[0].done()) or (
                pending is None and ts-a.get('_wipe_sample_at',-1e9) < .25):
            return
        region = cv2.resize(mark['new_mask'].astype(np.uint8), (256,256),
                            interpolation=cv2.INTER_NEAREST) > 0
        support = acid_roi_support(region)
        if not np.any(region):
            return
        dry = normalized(reference.frame, reference.quad)
        marked = normalized(mark['frame'], mark['quad'])
        changed = changed_pixels(dry, marked) & region
        if np.count_nonzero(changed) < 12:
            return
        if pending is not None:
            future, image, source, source_quad = a.pop('_wipe_job')
            try:
                obstructed = comparison_obstruction(normalized(image, source_quad), future.result(), support)
            except Exception:
                obstructed = 'HAND_CHECK_UNAVAILABLE'
            if not obstructed and source > (a.get('last_contact_ts') or a['started']):
                prior = a.get('_wipe_probe')
                first = prior['first'] if prior and source-prior['source'] <= MAX_CLEAR_GAP else source
                a['_wipe_probe'] = dict(first=first, source=source, frame=image, quad=source_quad,
                                        confirmed=source-first >= .2-1e-6)
        if (a.get('_wipe_job') is not None or ts-a.get('_wipe_sample_at',-1e9) < .25
                or ts <= max(mark['timestamp'], a.get('last_contact_ts') or a['started'])):
            return
        a['_wipe_sample_at'] = ts
        image = normalized(frame, quad)
        if (np.mean(changed_pixels(dry, image)[changed]) > .15
                or np.mean(changed_pixels(marked, image)[changed]) < .65
                or np.any(visible_patch(image, support)[0] & ~visible_patch(dry, support)[0])):
            a.pop('_wipe_probe', None)
            return
        future = self.baseline_hands.request(frame, quad, ts)
        if future is not None:
            a['_wipe_job'] = (future, frame, ts, quad.copy())

    def _restart_after_wipe(self, a, snap, contact, associated, owner_on_bed):
        wipe = a.get('_wipe_probe')
        if (wipe is None or not wipe['confirmed'] or owner_on_bed or not contact
                or a.get('geometry_invalidated_at')
                or not contact.get('confirmed') or contact.get('cycle_token') != a['id']
                or not wipe['source'] < contact['timestamp'] <= snap['timestamp']
                or contact['timestamp']-wipe['source'] > 2.5
                or associated is None or abs(associated['det_seen']-contact['timestamp']) > .5):
            return a
        box = associated.get('box')
        if box is None:
            return a
        region = cv2.resize(contact_region(contact,wipe['quad']), (256,256), interpolation=cv2.INTER_NEAREST)
        if not np.any((region > 0) & (footprint(box,wipe['quad']) > 0)):
            return a
        boundary = contact['timestamp']
        trigger = copy.deepcopy(a.get('recording_trigger'))
        if trigger is not None:
            trigger['pickup_id'] = self._recording_pickup_id(a)
        old_id = a['id']
        before = (wipe['source'], wipe['frame'], wipe['quad'])
        a['rerub_attempts'] = dict(wipe_first=wipe['first'], wipe_confirmed=wipe['source'], new_rub_at=boundary)
        self._handoff(a['jewel_id'], snap, boundary,
                      'Observed mark removal followed by confirmed rubbing of the same jewel.',
                      reason='WIPE_AND_RERUB', recording_trigger=trigger, before_source=before)
        active = self.active
        if self.simplified_trigger:
            active['_entry_identity'] = self.live_jewel_evidence.entry_episode(
                boundary, (trigger or {}).get('trigger_hands', ()))
        active.update(baseline_window_start=boundary, preceding_attempt=old_id,
                      rubbing_started_at=boundary, rubbing_trigger_confirmed_at=boundary)
        active['issues'].append('New rubbing attempt after observed mark removal. Earlier evidence retained in '+old_id+'.')
        self._contact(active, {**contact, 'cycle_token': active['id']})
        return active

    def _inactivity(self,a,snap,stone,previous_ts):
        ts=snap['timestamp']
        if ts<a.get('visual_reaction_until',-float('inf')):return False
        if self.geometry_manager is not None and a.get('possible_acid_first_at') is not None and ts<a['possible_acid_first_at']+5:
            return False  # Preserve candidate reaction footage; never declare it verified.
        monitoring = a.get('acid_monitoring_started_at') or a.get('post_rub_at') or surface_ready_at(a)
        if monitoring is not None:
            a['last_activity'] = max(a['last_activity'], monitoring)
        if previous_ts>0 and ts-previous_ts>1:
            # A missing stream is unknown time, not observed inactivity.
            a['last_activity']+=ts-previous_ts
        if stone is not None and ts-a.get('last_activity_sample',-1e9)>=.15:
            a['last_activity_sample']=ts
            a['activity_frame'],motion=local_motion(a.get('activity_frame'),snap['frame'],stone,allow_broad=True)
            if motion is not None:
                a['last_activity']=ts
        return ts-a['last_activity']>=self.inactivity_seconds

    def _detect(self, frame, ts, stone, cycle_id, background=False):
        cancelled=getattr(self,'acid_cancellations',{}).get(cycle_id)
        if cancelled is not None and cancelled.is_set():return ts,cycle_id,[]
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = stone
        pad = ACID_STONE_PADDING*max(x2-x1, y2-y1)
        x1, y1 = max(0, int(x1-pad)), max(0, int(y1-pad))
        x2, y2 = min(w, int(x2+pad)), min(h, int(y2+pad))
        if x2 <= x1 or y2 <= y1:
            return ts, cycle_id, []
        started = time.perf_counter()
        cache = getattr(self, 'acid_observations', None)
        key = (cycle_id, ts, tuple(stone))
        optimized = (getattr(getattr(self, 'resources', None), 'deduplicate', False)
                     or self.evidence_mode != 'Current Logic')
        with ACID_PRIORITY.slot(live=not background), self.detector_lock:
            if cancelled is not None and cancelled.is_set():
                return ts, cycle_id, []
            observed = cache.get(key) if optimized and cache is not None and cycle_id is not None else None
            if observed is not None:
                self.resources.count('acid_reused')
                return ts, cycle_id, observed[0]
            task = 'recovery_acid' if background else 'idle_acid' if cycle_id is None else 'acid'
            with resource_slot(self, task):
                dets, _ = self.detector.predict(frame[y1:y2, x1:x2], ACID_DETECTION_CONFIDENCE)
            if background and cancelled is not None and cancelled.is_set():
                return ts, cycle_id, []
            found = []
            for det in dets:
                box = tuple(int(v) + (x1 if i % 2 == 0 else y1) for i, v in enumerate(det.bbox))
                cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
                if stone[0] <= cx <= stone[2] and stone[1] <= cy <= stone[3]:
                    found.append(dict(bbox=box, confidence=det.confidence))
            if cache is not None and cycle_id is not None:
                cache.put(key, (found, 'recorded' if background else 'live'))
        if not background and hasattr(self, 'live_inference'):
            with self.performance_lock:
                self.live_inference.append((ts, time.perf_counter()-started))
        return ts, cycle_id, found

    def _replay_acid(self, a, frame, ts, stone, budget):
        cache = self.acid_observations
        key = (a['id'],ts,tuple(stone))
        observed = (a.get('_saved_acid_observations',{}).get(key) or cache.get(key)
                    if self.recovery_mode!=RECOVERY_MODES[1] else None)
        if observed is not None:
            budget.reuse('acid')
            return observed[0]
        if not budget.allow('acid'):
            return None
        found=self._detect(frame,ts,stone,a['id'],background=True)[2]
        if not self._acid_cancelled(a['id']):
            a.setdefault('_saved_acid_observations',{})[key]=(found,'recorded')
        return found

    def _acid_cancelled(self, cycle_id):
        event=self.acid_cancellations.get(cycle_id)
        return event is not None and event.is_set()

    def note_live_detection(self, timestamp, observation):
        now=time.monotonic()
        with self.performance_lock:
            self.live_samples.append((timestamp,now))
            previous,cpu=self.live_health_clock
            if now-previous<5.:
                health=None
            else:
                cpu_now=time.process_time()
                recent=[sample for _,sample in self.live_samples if sample>=previous]
                health=dict(logged_at=time.time(),sampling_seconds=now-previous,
                    gold_inference_fps=len(recent)/(now-previous),
                    application_cpu_percent_one_core=100*(cpu_now-cpu)/(now-previous),
                    recorder_pending_frames=self.journal.queue.qsize(),finalization_pending=self.final_pending,
                    finalization_spooled=sum(1 for _ in self.deferred_dir.glob('*.pkl')))
                self.last_process_cpu = health['application_cpu_percent_one_core']
                self.live_health_clock=(now,cpu_now)
        if self.active is not None or self.simplified_trigger:
            self.gold_observations.put(timestamp,observation)
        if health is not None:
            self._performance_log('live_sample',health)

    def _gold_contact_from_live(self,a,ts,frame,stone):
        observed=a.get('_saved_gold_observations',{}).get(ts) or self.gold_observations.get(ts)
        owner=getattr(self.rub_observer,'__self__',None)
        interpret=getattr(owner,'rub_evidence_from_observation',None)
        if observed is not None and interpret is not None:
            return (interpret(frame,stone,observed),)
        return None

    def _observe_raw_marks(self,frame,ts,cycle_id):
        resources = getattr(self, 'resources', None)
        cached = (self.raw_mark_observations.get((cycle_id, ts))
                  if resources and (resources.deduplicate or self.evidence_mode != 'Current Logic') else None)
        if cached is not None:
            resources.count('rubbed_mark_reused')
            shape, packed, boxes = cached
            return np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape) * 255, list(boxes)
        if callable(getattr(type(self.models),'mark_observation',None)):
            marks,boxes=self.models.mark_observation(frame)
        else:
            marks=self.models.marks(frame)
            contours,_=cv2.findContours(marks,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            boxes=[(x,y,x+w,y+h) for x,y,w,h in map(cv2.boundingRect,contours)]
        self.raw_mark_observations.put((cycle_id,ts),(marks.shape,np.packbits(marks>0),boxes))
        return marks,boxes

    def _live_mark_comparison(self,reference,frame,ts,quad,cycle_id):
        if not isinstance(reference,RubReference):
            return reference.after(self.models,frame,ts,quad)
        return reference.after(self.models,frame,ts,quad,
                               observe_marks=lambda:self._observe_raw_marks(frame,ts,cycle_id))

    def _measure_area_job(self, frame, ts, quad, cycle_id, area, crop_verifier=None, compare=False):
        _, _, found = self._detect(frame, ts, box_of(quad), cycle_id)
        area.observe(frame, quad, found, ts)
        if crop_verifier is not None:crop_verifier.observe(frame,quad,found,ts)
        result = (ts, cycle_id, area, crop_verifier)
        return result+(found,frame,quad) if compare else result

    def _box_cue(self, snap):
        self.box_grip_source = None
        settings = snap['box_settings']
        region_key = ('PERSISTENT_STONE',) if self.geometry_manager is not None else settings['points']
        key = (snap['revision'], region_key, settings['pinch_px'], settings['gold_fallback'],
               settings.get('hand', 'Any'))
        if key != self.box_key:
            self.box_key = key
            self.box_last_sample = -float('inf')
            self.box_ready = False
            self.box_error = None
            self.box_attempt_pending = False
            self.box_reported_hand_error = None
        if self.box_job is not None:
            job, job_key, preparing, *source = self.box_job
            if not job.done():
                return None
            self.box_job = None
            try:
                cue = job.result()
            except Exception as exc:
                if job_key == key:
                    self.box_error = str(exc)
                    self.box_ready = False
                    self.box_attempt_pending = False
                    self.emit('hand_model', message='Hand model: unavailable', detail=str(exc))
                    self.emit('status', message=f'Recording box hand check unavailable: {exc}. Rolling buffer is still running.')
                return None
            if preparing and job_key == key:
                self.box_ready = True
                if self.box_trigger.hand_error is None:
                    self.emit('hand_model', message='Hand model: ready')
            error = self.box_trigger.hand_error
            if job_key == key and error is not None and error != self.box_reported_hand_error:
                self.box_reported_hand_error = error
                self.emit('hand_model', message='Hand model: unavailable', detail=error)
                message = ('Selected gold fallback remains active.' if settings['gold_fallback']
                           else 'Gold fallback is disabled. Rolling capture continues.')
                self.emit('status', message=f'Hand model unavailable. {message}')
            if not preparing and job_key == key:
                self.box_attempt_pending = self.box_trigger.hold is not None
                self.emit('hand_preview', preview=self.box_trigger.preview)
            if (cue and job_key == key and (snap['mode'] == 'LOCKED' or
                    self.geometry_manager is not None and cue.get('provisional') and snap['mode']=='ARMING')
                    and 0 <= snap['timestamp'] - cue['confirmed_at'] <= (self.geometry_manager.config['grip_gap_seconds'] if self.geometry_manager is not None else .75)):
                if source and cue.get('event') == 'pickup':
                    self.box_grip_source = source[0]
                return cue
            if cue and job_key == key:
                self.box_trigger.discard_cue(cue)
        if self.box_error is not None:
            return None
        if not self.box_ready:
            if self.box_pool is None:
                self.box_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='recording-box')
            self.emit('hand_model', message='Hand model: loading…')
            self.box_job = self.box_pool.submit(self.box_trigger.prepare, key), key, True
            return None
        sample = snap.get('box_sample')
        if sample is None or (snap['mode'] != 'LOCKED' and not (self.geometry_manager is not None and snap['mode']=='ARMING')):
            return None
        frame, ts, tracks, dets = sample
        live_ts = snap['timestamp']
        if live_ts < ts or live_ts - self.box_last_sample < HAND_CHECK_S:
            return None
        self.box_last_sample = live_ts
        eligible = [track for track in tracks if track['id'] not in self.captured_ids]
        job = self.box_pool.submit(self.box_trigger.observe, key, frame, ts, eligible, dets, settings,
                                   live_frame=snap['frame'], live_ts=live_ts)
        self.box_job = job, key, False, (live_ts, snap['frame'])
        return None

    def _select_box_cycle(self, snap):
        cue = self._box_cue(snap)
        if cue is not None and self.box_grip_source is not None:
            timestamp, frame = self.box_grip_source
            self.box_grip_source = None
            snap = dict(snap, pickup_source=(timestamp, frame))
        if self.require_pickup_ownership and self.evidence_mode == 'Current Logic':
            cue, snap = self._verified_pickup_cue(cue, snap)
            if cue is None and self.unverified_pickup is not None:
                return
        if self.pickup_overlap is not None:
            deferred, first_snap, previous = self.pickup_overlap
            active = self.active
            same_owner = (
                cue is not None and cue.get('event') == 'identity_confirmation'
                and cue.get('pickup_id') == deferred['pickup_id']
                and self._same_pickup_departure(active, previous, deferred, cue)
            )
            if same_owner:
                active['current_pickup_id'] = deferred['pickup_id']
                active.setdefault('continued_pickups', []).append(copy.deepcopy(deferred))
                self.recorded_pickup_ids.add(deferred['pickup_id'])
                self._duplicate_pickup(deferred, 'SAME_VERIFIED_DEPARTURE')
                self.pickup_overlap = None
            elif ((cue is not None and not (cue.get('event') == 'pickup'
                                             and cue.get('pickup_id') == deferred['pickup_id']))
                  or active is not previous
                  or snap['timestamp'] >= deferred['confirmed_at']+PICKUP_OWNERSHIP_WAIT_S):
                self.pickup_overlap = None
                self._begin_box_recording(deferred, first_snap, None)
            else:
                return
        if cue is None:
            if self.geometry_manager is not None and self.active is None:
                grip=getattr(self,'grip_status',{})
                if not grip.get('points'):
                    self._phase('STONE_LOCALIZATION_PENDING', 'Stone localization pending; show the stone or configure its working zone. Session recording buffer remains active.')
                else:
                    self._phase('PROVISIONAL_GRIP' if grip.get('provisional') else 'WAIT_FOR_GRIP',
                        'Grip region available ('+grip.get('source','unknown')+'); waiting for jewellery pickup and a hand grip. Surface visibility is '+self.surface_visibility['state']+'.')
                return
            if self.active is None and not snap['box_settings']['points']:
                self._phase('WAIT_FOR_BOX', 'Waiting for a clear, settled stone to set the recording area.')
            elif self.active is None and not self.box_error and snap['mode'] == 'LOCKED':
                self._phase('WAIT_FOR_BOX', 'Waiting for a picked-up jewel and a grip inside the extended stone area.')
            return
        jid, boundary = cue['jewel_id'], cue['confirmed_at']
        if cue.get('event')=='activity_released':
            if self.active is not None and cue['release']['pickup_id']==self._recording_pickup_id(self.active):
                self.active['activity_release']=copy.deepcopy(cue['release'])
            return
        if cue.get('event') == 'identity_confirmation':
            active = self.active
            original = active.get('recording_trigger', {}) if active else {}
            reason = cue.get('ownership_reason')
            candidates = (original.get('ownership_candidates', original.get('candidate_ids', []))
                          if reason == 'recognized_gold_arrival' else original.get('candidate_ids', []))
            if (active is None or active['jewel_id'] is not None
                    or not cue.get('pickup_id') or cue['pickup_id'] != self._recording_pickup_id(active)
                    or jid not in candidates
                    or reason not in PICKUP_OWNERSHIP_REASONS
                    or jid in self.captured_ids or cue.get('provisional', True)):
                return  # Late/foreign recovery never opens or replaces a test.
            if (active.get('acid_onset') is not None and
                    (cue.get('ownership_at') is None or cue['ownership_at'] > active['acid_onset'])):
                return  # Later jewellery cannot inherit an earlier reaction.
            self._confirm_box_identity(active, cue)
            return
        pickup = cue.get('pickup_id')
        if pickup and pickup in self.recorded_pickup_ids:
            self._duplicate_pickup(cue, 'PICKUP_EPISODE_ALREADY_RECORDED')
            return
        # An uncertain cue carries hints for this episode, not session-wide
        # ownership. Only a confirmed ID can have a completed jewel recording.
        if cue.get('provisional'):
            jid = None
        used=self.captured_ids
        candidates={j for j in cue.get('candidate_ids',[]) if isinstance(j,int) and not isinstance(j,bool) and j>0}
        if jid is not None and jid in used:
            self._duplicate_pickup(cue,'ALREADY_RECORDED')
            return
        active = self.active
        if active is not None:
            previous_release=cue.get('previous_release') or {}
            new_trip=previous_release.get('pickup_id')==self._recording_pickup_id(active) and bool(previous_release)
            owner=active['jewel_id']
            returned = (previous_release.get('jewel_return_verified')
                        or previous_release.get('evidence')=='ORIGINAL_HOMES_RESTORED_AFTER_GRIP_RELEASE')
            departure = (cue.get('ownership_departures') or {}).get(str(jid))
            release_at = previous_release.get('source_timestamp')
            new_departure = new_trip and departure is not None and release_at is not None and departure > release_at
            regrip = jid is None and new_trip and not returned and candidates-used=={owner}
            continuity = self._verified_regrip(active, cue, jid)
            if continuity is not None:
                active['current_pickup_id'] = pickup
                active.setdefault('continued_pickups', []).append(copy.deepcopy(cue.get('original_trigger', cue)))
                active.setdefault('pickup_continuity', []).append(continuity)
                self.recorded_pickup_ids.add(pickup)
                if owner is None:
                    self._confirm_box_identity(active, continuity)
                self._associate_pickup_evidence(cue, active)
                self._duplicate_pickup(cue.get('original_trigger', cue),'SAME_VERIFIED_DEPARTURE')
                return
            if owner is not None and (jid==owner and not returned and not new_departure or regrip):
                # The J4 regression: a rearmed applicator grip had candidate J4
                # but no confirmed ID. Keep its acid/baseline in the same cycle.
                if pickup and (new_trip or cue.get('verified_ownership')):
                    active['current_pickup_id']=pickup
                    active.setdefault('continued_pickups',[]).append(
                        copy.deepcopy(cue.get('original_trigger', cue)))
                if pickup:
                    self.recorded_pickup_ids.add(pickup)
                self._associate_pickup_evidence(cue, active)
                self._duplicate_pickup(cue.get('original_trigger', cue),'CURRENT_JEWEL_CONTINUES')
                return
            # The trigger assigns a new episode ID only after its grip checks.
            # A new uncertain episode begins its own unassigned interval.
            if (jid is None and not pickup) or boundary <= active['started']:
                return
            assignment = recording_assignment(active)
            if (active['jewel_id'] is None
                    and assignment.get('recording_candidate_id') == jid
                    and not cue.get('provisional', False)
                    and not pickup
                    and not new_trip
                    and active.get('acid_onset') is None
                    and active.get('returned') is None):
                # A confirmed view of the same sole pickup candidate resolves
                # identity; it is not a second test or a camera handoff.
                self._confirm_box_identity(active, cue)
                return
            original = active.get('recording_trigger') or {}
            earlier_candidates = set(original.get('candidate_ids', ()))
            if (jid is None and pickup and owner is None and not previous_release
                    and not active.get('activity_release')
                    and len(earlier_candidates) == 1 and earlier_candidates < candidates):
                # Candidate expansion can emit another ID during the same
                # departure. Retain the new grip frame while ownership settles.
                self.pickup_overlap = (copy.deepcopy(cue), snap, active)
                return
        self._begin_box_recording(cue, snap, jid)

    def _verified_regrip(self, active, cue, jid):
        """Link grip IDs only across an independently observed home departure."""
        original = active.get('recording_trigger') or {}
        release = active.get('activity_release') or {}
        previous_release = cue.get('previous_release') or {}
        pickup = cue.get('pickup_id')
        if (jid is None or not pickup or active['jewel_id'] not in (None, jid)
                or cue.get('provisional') or cue['confirmed_at'] <= active['started']
                or release.get('evidence') != 'VISIBLE_PLACEMENT_AFTER_GRIP_RELEASE'
                or release.get('activity_id') != active['id']
                or previous_release.get('activity_id') != active['id']
                or release.get('pickup_id') != self._recording_pickup_id(active)
                or previous_release.get('pickup_id') != release.get('pickup_id')
                or previous_release.get('source_timestamp') != release.get('source_timestamp')
                or release.get('jewel_return_verified') or previous_release.get('jewel_return_verified')):
            return None
        if jid != active['jewel_id'] and jid not in original.get('candidate_ids', ()):
            return None
        departure = (cue.get('ownership_departures') or {}).get(str(jid))
        earlier = (release.get('ownership_departures') or {}).get(str(jid))
        released_at = release.get('source_timestamp')
        acid_at = active.get('acid_onset')
        if (departure is None or departure != earlier or released_at is None
                or not active['started']-.75 <= departure <= released_at <= cue['confirmed_at']
                or acid_at is not None and departure > acid_at):
            return None
        return dict(event='identity_confirmation', pickup_id=pickup, jewel_id=jid,
                    provisional=False, ownership_reason='same_verified_departure',
                    ownership_at=departure, confirmed_at=cue['confirmed_at'],
                    previous_pickup_id=release['pickup_id'], release=copy.deepcopy(release))

    def _verified_pickup_cue(self, cue, snap):
        """Require ownership evidence for a grip without one registered candidate."""
        pending = self.unverified_pickup
        if pending is not None:
            original, first_snap, evidence = pending
            pickup = original['pickup_id']
            deadline = evidence['started']+UNVERIFIED_PICKUP_SECONDS
            event = (cue or {}).get('event')
            if (snap['revision'] == first_snap['revision'] and event == 'identity_confirmation'
                    and cue.get('pickup_id') == pickup and cue['confirmed_at'] <= deadline):
                jid = cue.get('jewel_id')
                reason = cue.get('ownership_reason')
                eligible = original.get('ownership_candidates', original.get('candidate_ids', ())) if (
                    reason == 'recognized_gold_arrival') else original.get('candidate_ids', ())
                observed = cue.get('ownership_at')
                prior_release = (original.get('previous_release') or {}).get('source_timestamp')
                if (jid is not None and not cue.get('provisional', True)
                        and jid in eligible and jid not in self.captured_ids
                        and reason in PICKUP_OWNERSHIP_REASONS and observed is not None
                        and (self.active is None or jid == self.active['jewel_id']
                             or evidence['started'] > self.active['started'])
                        and (prior_release is None or prior_release <= observed)
                        and observed <= cue['confirmed_at']):
                    self.unverified_pickup = None
                    accepted = dict(original, jewel_id=jid, provisional=False,
                                    ownership_departures=cue.get('ownership_departures')
                                        or original.get('ownership_departures', {}),
                                    original_trigger=original, verified_ownership=cue,
                                    pickup_evidence=evidence)
                    return accepted, first_snap
            release = (cue or {}).get('release') or {}
            if release.get('pickup_id') == pickup:
                self._close_unverified_pickup(release['source_timestamp'], 'GRIP_RELEASED')
            elif snap['revision'] != first_snap['revision']:
                self._close_unverified_pickup(snap['timestamp'], 'ACQUISITION_CHANGED')
            elif snap['timestamp'] >= deadline:
                self._close_unverified_pickup(deadline, 'OWNERSHIP_TIMEOUT')
            elif cue is not None and event in (None, 'pickup') and cue.get('pickup_id') != pickup:
                self._close_unverified_pickup(cue['confirmed_at'], 'NEXT_GRIP')

        if cue is None or cue.get('event') not in (None, 'pickup'):
            return cue, snap
        pickup = cue.get('pickup_id')
        if cue.get('jewel_id') is not None and not cue.get('provisional', True):
            return cue, snap  # The existing trigger requires a confirmed home departure.
        if not pickup or pickup in self.recorded_pickup_ids:
            return None, snap
        candidate = recording_assignment({'recording_trigger': cue})['recording_candidate_id']
        if self.active is None and candidate in self.jewels and candidate not in self.captured_ids:
            return cue, snap
        if self.unverified_pickup is not None:
            return None, snap
        token = 'pickup_'+uuid.uuid4().hex
        directory = self.directory/'pending_review'/'unassigned_pickups'/token
        started = cue['confirmed_at']
        evidence = dict(id=token, directory=directory, started=started,
                        recording_assignment='UNASSIGNED', recording_trigger=copy.deepcopy(cue))
        self.journal.pin_interval(token, started-4., started+UNVERIFIED_PICKUP_SECONDS)
        pickup_at, pickup_frame = snap.get('pickup_source', (snap['timestamp'], snap['frame']))
        evidence['pickup_image_timestamp'] = pickup_at
        evidence['pickup_image'] = self._picture(directory, 'pickup', pickup_frame)
        atomic_json(directory/'manifest.json', dict(evidence, directory=str(directory)))
        self.unverified_pickup = (copy.deepcopy(cue), snap, evidence)
        self.emit('status', message='Grip recorded for review. Waiting for evidence of jewel ownership.')
        return None, snap

    def _close_unverified_pickup(self, ts, reason):
        if self.unverified_pickup is None:
            return
        cue, _, evidence = self.unverified_pickup
        self.unverified_pickup = None
        self.recorded_pickup_ids.add(cue['pickup_id'])
        end = max(evidence['started'], min(ts, evidence['started']+UNVERIFIED_PICKUP_SECONDS))
        evidence.update(finished=end, close_reason=reason, pickup_evidence_only=True)
        self.journal.finish_interval(evidence['id'], end)
        self._queue_finalization(evidence)

    def _associate_pickup_evidence(self, cue, active):
        evidence = cue.get('pickup_evidence')
        if evidence is None:
            return
        atomic_json(evidence['directory']/'manifest.json', dict(
            evidence, directory=str(evidence['directory']), recording_assignment='CONFIRMED',
            jewel_id=active['jewel_id'], test_cycle_id=active['id'],
            identity_confirmation=cue['verified_ownership'],
        ))
        self.journal.release_interval(evidence['id'])

    def _same_pickup_departure(self, active, previous, deferred, cue):
        if active is not previous or active.get('activity_release'):
            return False
        trigger = active.get('recording_trigger') or {}
        departed = cue.get('ownership_at')
        owner = cue.get('jewel_id')
        return (
            owner not in self.captured_ids and not cue.get('provisional', True)
            and trigger.get('candidate_ids') == [owner]
            and cue.get('ownership_reason') in ('unique_home_departure', 'home_departure_and_return')
            and departed is not None and trigger['timestamp']-.75 <= departed < deferred['timestamp']
            and (active.get('acid_onset') is None or departed <= active['acid_onset'])
        )

    def _begin_box_recording(self, cue, snap, jid):
        boundary = cue['confirmed_at']
        trigger = cue.get('original_trigger', cue)
        if 'margin_percent' in snap['box_settings']:
            trigger = dict(trigger, source=trigger['source'].replace('FIXED_BOX', 'STONE_AREA'))
        if self.active is None:
            self._new_cycle(jid, snap, boundary, recording_trigger=trigger)
        else:
            self._handoff(jid, snap, boundary, 'Next jewel triggered recording near the stone.',
                          recording_trigger=trigger)
        if cue.get('verified_ownership'):
            self._confirm_box_identity(self.active, cue['verified_ownership'])
        self._associate_pickup_evidence(cue, self.active)
        self._phase('CONTACT_POSSIBLE', 'Recording started near the stone. Checking rubbing evidence.',
                    self.active)

    @staticmethod
    def _recording_pickup_id(active):
        if active is None:return None
        return active.get('current_pickup_id') or (active.get('recording_trigger') or {}).get('pickup_id')

    def _duplicate_pickup(self,cue,reason):
        self.duplicate_pickups.append(dict(reason=reason,cue=copy.deepcopy(cue),
            active_cycle=self.active['id'] if self.active is not None else None))
        self.duplicate_pickups=self.duplicate_pickups[-40:]
        try:atomic_json(self.directory/'duplicate_pickups.json',self.duplicate_pickups)
        except OSError:pass  # An audit-write failure cannot reopen a duplicate.
        self.emit('status',message=('Same jewel candidate: continuing its existing recording and acid reaction clocks.'
                  if reason=='CURRENT_JEWEL_CONTINUES' else
                  'Duplicate pickup ignored: these jewel candidates already have a recording in this session.'))

    def _confirm_box_identity(self, active, cue, *, event='identity_confirmed'):
        """Attach recovered ownership to the existing evidence, once."""
        jid = cue['jewel_id']
        active['jewel_id'] = jid
        active['identity_status'] = ('RETURNED' if active.get('returned') is not None else
                                     'CONFIRMED' if self.simplified_trigger else 'IN_HAND')
        active['identity_confirmation'] = copy.deepcopy(cue)
        unresolved = 'Jewel identity was missed or multiple jewels were under hands; no identity was guessed.'
        active['issues'] = [issue for issue in active['issues'] if issue != unresolved]
        self.cycle_assignments[active['id']] = recording_assignment(active)
        transfer = {'transfer_kind': cue['transfer_kind']} if 'transfer_kind' in cue else {}
        self.emit(event, jewel_id=jid, token=active['id'], timestamp=cue['confirmed_at'], **transfer)

    def _hand_entry_cue(self, snap, region):
        """Schedule landmarks from camera frames, including frames without gold."""
        ts, frame = snap['timestamp'], snap['frame']
        if self.box_pool is None:
            self.box_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='recording-box')
            self.emit('hand_model', message='Hand model: loading…')
            job = self.box_pool.submit(self.box_trigger.prepare, (snap['revision'],))
            self.box_job = job, snap['revision'], True, ts, None
        cue = None
        if self.box_job is not None:
            job, revision, preparing, source, image = self.box_job
            if not job.done():
                return None
            self.box_job = None
            try:
                hands = job.result()
            except Exception as exc:
                if str(exc) != self.last_hand_error:
                    self.last_hand_error = str(exc)
                    self.emit('hand_model', message='Hand model: sample unavailable', detail=str(exc))
            else:
                if preparing:
                    error = self.box_trigger.hand_error
                    self.emit('hand_model', message='Hand model: unavailable' if error else 'Hand model: ready',
                              detail=error or '')
                elif revision == snap['revision'] and 0 <= ts-source <= GOLD_MAX_AGE and hands is not None:
                    if self.last_hand_error is not None:
                        self.last_hand_error = None
                        self.emit('hand_model', message='Hand model: ready')
                    self.live_jewel_evidence.observe_hands(source, hands)
                    sides = self.hand_entries.observe(source, hands)
                    preview = dict(timestamp=source, shape=image.shape[:2], hands=hands,
                                   state='Hand inside stone' if self.hand_entries.present else 'Waiting for hand entry',
                                   trigger_source=WITHOUT_GRIP if self.without_grip else SIMPLIFIED)
                    self.box_trigger.preview = preview
                    self.box_trigger.last_ts = source
                    self.emit('hand_preview', preview=preview)
                    if sides:
                        cue = dict(source='HAND_ENTRY', timestamp=source, confirmed_at=source,
                                   pickup_id=uuid.uuid4().hex, trigger_hands=list(sides), provisional=True), image
        if (region is not None and self.box_trigger.hands is not None
                and ts-self.box_last_sample >= HAND_CHECK_S):
            self.box_last_sample = ts
            homes = tuple({home.box for home in (*self.live_jewel_evidence.homes.values(),
                                                  *self.live_jewel_evidence.pickup_homes.values())})
            job = self.box_pool.submit(sample_hands, self.box_trigger, frame, ts, region, homes)
            self.box_job = job, snap['revision'], False, ts, frame
        return cue

    def _begin_hand_entry(self, trigger, image, snap, episode=None):
        at = trigger['timestamp']
        source = dict(snap, pickup_source=(at, image), overlap_trigger_required=False)
        if self.active is not None:
            deadline = self._reaction_deadline(self.active)
            previous = self._finish(at, reason='NEXT_JEWEL_PICKUP', enqueue=False)
            if deadline > at:
                previous['activity_finished'] = at
                previous['reaction_monitor_until'] = deadline
                if self.geometry_manager is not None:
                    previous['_reaction_geometry_revision'] = self.geometry_manager.revision
                self.journal.finish_interval(previous['id'], deadline)
                self.detached_reactions.append(previous)
        else:
            previous = None
            deadline = -float('inf')
        try:
            self._new_cycle(None, source, at, recording_trigger=trigger)
        finally:
            if previous is not None and deadline <= at:
                self._queue_finalization(previous)
        if episode is None:
            episode = self.live_jewel_evidence.entry_episode(at, trigger['trigger_hands'])
        self.active['_entry_identity'] = episode
        self._publish_entry_candidates(self.active, self.live_jewel_evidence.candidates(episode, self.captured_ids), at)
        self._phase('CONTACT_POSSIBLE', 'Hand entered the stone. Recording while jewellery evidence is checked.',
                    self.active)
        self._performance_log('hand_entry_activity', dict(activity_id=self.active['id'], **trigger))

    @staticmethod
    def _reaction_deadline(activity):
        onset = activity.get('acid_onset')
        deadline = onset+5. if onset is not None else -float('inf')
        session = activity.get('multi_region')
        if session is not None:
            deadline = max([deadline] + [test['reaction_end'] for test in session.tests
                                          if test.get('reaction_end') is not None and not test.get('merged_into')])
        return deadline

    def _finish_detached_reactions(self, ts, quad=None, stopping=False):
        for activity in self.detached_reactions[:]:
            deadline = activity['reaction_monitor_until']
            same_geometry = (self.geometry_manager is None or
                             self.geometry_manager.revision == activity.get('_reaction_geometry_revision'))
            if quad is not None and same_geometry:
                activity['reaction_poses'].append((ts, quad.copy()))
            if ts >= deadline or stopping:
                activity['finished'] = min(ts, deadline)
                self.journal.finish_interval(activity['id'], activity['finished'])
                self.detached_reactions.remove(activity)
                self._queue_finalization(activity)

    def _discard_entry_candidate(self, side, reason=None):
        trigger, _, evidence = self.entry_candidates.pop(side)
        if reason is not None:
            self._performance_log('hand_entry_candidate_closed', dict(
                pickup_id=trigger['pickup_id'], side=side, reason=reason,
                last_rejection=evidence.get('rejection')))
        if not any(other[0]['pickup_id'] == trigger['pickup_id'] for other in self.entry_candidates.values()):
            self.journal.release_interval(trigger['pickup_id'])

    def _clear_entry_candidates(self):
        for side in tuple(self.entry_candidates):
            self._discard_entry_candidate(side)

    def _select_hand_entry_cycle(self, snap, stone):
        ts = snap['timestamp']
        region = stone_region(snap, self.pose, stone)
        self._finish_detached_reactions(ts, self.pose.monitoring_quad(stone))
        latest_sample = snap.get('gold_sample')
        sample = latest_sample
        if sample is not None and not 0 <= ts-sample[1] <= GOLD_MAX_AGE:
            sample = None
        self.live_jewel_evidence.register(snap.get('registered_homes', ()))
        resources = getattr(self, 'resources', None)
        with resources.measure('registered_departure') if resources else nullcontext():
            departures = self.live_jewel_evidence.observe(sample, ts, stone)
        if getattr(self, 'experimental_configuration', {}).get('profiling'):
            for departure in departures:
                self._performance_log('registered_departure', departure)
        entry = self._hand_entry_cue(snap, region)
        self.live_jewel_evidence.observe_current_pickup(
            sample, ts, stone, bool(self.hand_entries.present),
            (snap.get('box_settings') or {}).get('margin_percent', 25))
        if entry is not None:
            trigger, image = entry
            self._performance_log('hand_roi_entry', trigger)
            if self.active is None:
                self._begin_hand_entry(trigger, image, snap)
                self._clear_entry_candidates()
            else:
                # Pin the source immediately. A distinct jewel can claim
                # this interval without exporting duplicate footage.
                self.journal.pin_interval(trigger['pickup_id'], trigger['timestamp']-4.)
                for side in trigger['trigger_hands']:
                    if side in self.entry_candidates:
                        self._discard_entry_candidate(side, 'REPLACED_BY_NEW_ENTRY_OF_SAME_HAND')
                    episode = self.live_jewel_evidence.entry_episode(trigger['timestamp'], trigger['trigger_hands'])
                    self.entry_candidates[side] = (trigger, image, episode)
                self._performance_log('hand_entry_support_candidate', dict(
                    activity_id=self.active['id'], **trigger))
        if self.active is None and entry is None:
            self._phase('WAIT_FOR_HAND_ENTRY', 'Waiting for a hand to enter the stone.' if region is not None
                        else 'Waiting for stone localization. The recording buffer is active.')

        active = self.active
        if (active is not None and active.get('baseline_validation_status') == 'BASELINE_UNVERIFIED'
                and not active.get('validated_baseline')):
            # A failed comparison must not keep the next hand entry attached
            # to the previous recording while waiting for jewel identity.
            next_entry = None
            if entry is not None and entry[0]['timestamp'] > active['started']:
                trigger, image = entry
                contact = snap.get('contact') or active.get('contact')
                contact_at = max(active.get('last_contact_ts', -float('inf')),
                                 (contact or {}).get('timestamp', -float('inf')))
                if trigger['timestamp']-GOLD_MAX_AGE <= contact_at <= ts:
                    # A support hand or re-entry during the existing rub
                    # cannot terminate it merely because a dry baseline is
                    # still unavailable. A distinct pickup can still hand off.
                    for side in trigger['trigger_hands']:
                        if side in self.entry_candidates:
                            self.entry_candidates[side][2]['support_during_contact'] = True
                else:
                    next_entry = (trigger, image, self.live_jewel_evidence.entry_episode(
                        trigger['timestamp'], trigger['trigger_hands']))
            elif active.get('baseline_validation_started_at') is not None:
                # The entry may have arrived while baseline validation was
                # still pending and failed on the next monitor iteration.
                next_entry = min(
                    (candidate for side, candidate in self.entry_candidates.items()
                     if side in self.hand_entries.present
                     and not candidate[2].get('support_during_contact')
                     and candidate[0]['timestamp'] >= active['baseline_validation_started_at']
                     and active['started'] < candidate[0]['timestamp']
                     and ts-candidate[0]['timestamp'] <= IDENTITY_WINDOW),
                    key=lambda candidate: candidate[0]['timestamp'], default=None)
            if next_entry is not None:
                trigger, image, episode = next_entry
                active['issues'].append('A new hand entered the stone before the baseline could be verified; previous activity ended for review.')
                self._begin_hand_entry(trigger, image, snap, episode=episode)
                self._clear_entry_candidates()
                return
        transfers = self.live_jewel_evidence.transfers
        # An entry from the other hand can be support. Give a distinctly
        # identified transfer its own clip before it can name the previous one.
        for side, (trigger, image, evidence) in tuple(self.entry_candidates.items()):
            boundary = trigger['timestamp']
            if side in self.hand_entries.present:
                evidence['last_inside'] = ts
            last_inside = evidence.get('last_inside', boundary)
            if ts-last_inside > IDENTITY_WINDOW or ts-boundary > self.inactivity_seconds:
                reason = ('HAND_EPISODE_ENDED' if ts-last_inside > IDENTITY_WINDOW
                          else 'PENDING_ENTRY_EXPIRED')
                self._discard_entry_candidate(side, reason)
                continue
            _, pickup_proof = self.live_jewel_evidence.current_pickup(
                evidence, ts, self.captured_ids)
            if pickup_proof is not None and active is not None:
                jid = pickup_proof['jewel_id']
                prior_ids = ({active['jewel_id']} if active['jewel_id'] is not None
                             else set(active.get('recording_candidate_ids') or ()))
                if jid in prior_ids:
                    if (active['jewel_id'] is None and prior_ids == {jid}
                            and (active.get('acid_onset') is None
                                 or pickup_proof['ownership_at'] <= active['acid_onset'])):
                        self._confirm_hand_entry_identity(active, pickup_proof)
                    self._discard_entry_candidate(side, 'SAME_JEWEL_CONTINUES')
                    continue
                previous_mark = (active.get('mask') or {}).get('photo_timestamp')
                if (prior_ids or not (active.get('contact') or active.get('mask'))
                        or previous_mark is not None and previous_mark < boundary):
                    self._confirm_hand_entry_return(active, before=boundary)
                    self._begin_hand_entry(trigger, image, snap, episode=evidence)
                    self._clear_entry_candidates()
                    self._confirm_hand_entry_identity(self.active, pickup_proof)
                    return
            candidate, appearance_proof = self.live_jewel_evidence.stone_appearance(
                boundary, ts, self.captured_ids)
            if candidate is not None and active is not None:
                previous_id = active['jewel_id']
                prior_ids = {previous_id} if previous_id is not None else set(active.get('recording_candidate_ids') or ())
                if candidate['jewel_id'] in prior_ids:
                    self._discard_entry_candidate(side, 'SAME_JEWEL_CONTINUES')
                    continue
                previous_mark = (active.get('mask') or {}).get('photo_timestamp')
                distinct_activity = (previous_id is not None or
                                     not prior_ids and not (active.get('contact') or active.get('mask')) or
                                     appearance_proof is not None and previous_mark is not None and previous_mark < boundary)
                if distinct_activity:
                    self._confirm_hand_entry_return(active, before=boundary)
                    self._begin_hand_entry(trigger, image, snap, episode=evidence)
                    self._clear_entry_candidates()
                    self.active['stone_appearance_candidate'] = candidate
                    self._publish_entry_candidates(self.active, {candidate['jewel_id']}, ts)
                    if appearance_proof is not None:
                        self._confirm_hand_entry_identity(self.active, appearance_proof)
                    return
            proof = transfers.resolve(boundary, self.captured_ids)
            old_mark = (active or {}).get('mask') or {}
            if (proof is None or active is None or proof['jewel_id'] == active['jewel_id']
                    or (active['jewel_id'] is None and old_mark.get('photo_timestamp', float('inf')) >= boundary)
                    or proof['confirmed_at'] < ts-GOLD_MAX_AGE):
                continue
            if old_mark:
                earlier = transfers.resolve(active['started'], self.captured_ids, before=boundary, mark=old_mark)
                if earlier is not None and active['jewel_id'] is None:
                    self._confirm_hand_entry_identity(active, earlier)
            self._confirm_hand_entry_return(active, before=trigger['timestamp'])
            self._begin_hand_entry(trigger, image, snap, episode=evidence)
            self._clear_entry_candidates()
            self._hint_partial_contact(self.active, proof, ts)
            return
        if active is not None and active['jewel_id'] is None:
            episode = active['_entry_identity']
            identity_at = min(ts, active['acid_onset']) if active.get('acid_onset') is not None else ts
            pickup_candidates, pickup_proof = self.live_jewel_evidence.current_pickup(
                episode, identity_at, self.captured_ids)
            if pickup_proof is not None and active.get('acid_onset') is not None:
                if pickup_proof['ownership_at'] > active['acid_onset']:
                    pickup_proof = None
            if pickup_candidates:
                active['current_pickup_candidate'] = next(iter(pickup_candidates)) if len(pickup_candidates) == 1 else None
            candidate, appearance_proof = self.live_jewel_evidence.stone_appearance(
                active['started'], identity_at, self.captured_ids)
            if candidate is not None:
                active['stone_appearance_candidate'] = candidate
                self._publish_entry_candidates(active, {candidate['jewel_id']}, ts)
            else:
                previous_candidate = active.get('stone_appearance_candidate')
                observations = self.live_jewel_evidence.stone_appearances
                if (previous_candidate and observations
                        and previous_candidate['timestamp'] < observations[-1][0] <= identity_at):
                    active.pop('stone_appearance_candidate', None)
            rubbing_contact = active.get('_identity_rubbing_contact') or active.get('contact')
            contact = rubbing_contact
            verified_activity = active.get('mask')
            if contact is None or not contact.get('confirmed'):
                contact = verified_activity
            hint = transfers.resolve(active['started'], self.captured_ids, after=ts-RETURN_WINDOW)
            self._hint_partial_contact(active, hint, ts)
            proof = (transfers.resolve(active['started'], self.captured_ids, mark=verified_activity)
                     if verified_activity is not None else None)
            if proof is None:
                proof = self.live_jewel_evidence.resolve_recognized_arrival(
                    active['started'], rubbing_contact, self.captured_ids)
            if proof is None:
                proof = appearance_proof
            if proof is None and contact and contact.get('confirmed') and contact.get('box') is not None:
                proof = transfers.resolve(active['started'], self.captured_ids, contact=contact)
            if proof is None:
                proof = pickup_proof
            if proof is None:
                proof = self.live_jewel_evidence.resolve(
                    episode, contact, self.captured_ids,
                    activity_confirmed=contact is not None)
            if (proof is not None and active.get('stone_appearance_candidate')
                    and proof['jewel_id'] != active['stone_appearance_candidate']['jewel_id']
                    and not (verified_activity is not None or rubbing_contact and rubbing_contact.get('confirmed'))):
                proof = None
            if proof is not None:
                if 'home_departure' in proof:
                    proof.setdefault('transfer_kind', 'FULL_TRANSFER')
                self._confirm_hand_entry_identity(active, proof)
            else:
                pending_appearance = active.get('stone_appearance_candidate')
                if pending_appearance is not None:
                    self._publish_entry_candidates(active, {pending_appearance['jewel_id']}, ts)
                elif pickup_candidates:
                    self._publish_entry_candidates(active, pickup_candidates, ts)
                elif active.get('current_pickup_candidate') is not None:
                    self._publish_entry_candidates(active, {active['current_pickup_candidate']}, ts)
                elif episode.get('rejection') is not None:
                    self._publish_entry_candidates(active, set(episode['rejection']['candidate_ids']), ts)
                    self._log_hand_entry_rejection(active, episode, ts, latest_sample)
        elif active is not None and active.get('mask') is not None and not active.get('ownership_conflict'):
            initial = active.get('identity_confirmation') or {}
            appearance_only = initial.get('source') in (
                'TWO_ON_STONE_APPEARANCE_MATCHES', 'CURRENT_LOGIC_UNIQUE_PICKUP', 'CURRENT_LOGIC_RECOGNIZED_ARRIVAL',
                'CURRENT_LOGIC_PICKUP_AND_MOVING_GOLD_ARRIVAL', 'CURRENT_LOGIC_RAW_MASK_TRANSFER')
            transfer = None
            if appearance_only:
                transfer = transfers.resolve(active['started'], self.captured_ids - {active['jewel_id']},
                                             mark=active['mask'])
                if (transfer is not None and transfer['jewel_id'] == active['jewel_id']
                        and 'transfer_kind' not in initial):
                    initial.update(transfer_kind=transfer['transfer_kind'],
                                   transfer_evidence=transfer['transfer_evidence'])
            proof = transfer or transfers.resolve(active['started'], self.captured_ids,
                                                  after=initial.get('confirmed_at'), mark=active['mask'])
            if (proof is not None and proof['jewel_id'] != active['jewel_id']
                    and (appearance_only or proof['confirmed_at'] >= ts-GOLD_MAX_AGE)):
                active['ownership_conflict'] = dict(proof, previous_jewel_id=active['jewel_id'])
                active['identity_status'] = 'CONFLICTING_TRANSFER'
                active['issues'].append('A different jewel was linked to stone contact during the same recording. Review the ownership evidence.')
                self._performance_log('hand_entry_ownership_conflict', dict(activity_id=active['id'], **proof))

        for side, (trigger, image, evidence) in list(self.entry_candidates.items()):
            boundary = trigger['timestamp']
            proof = self.live_jewel_evidence.resolve(evidence, None, self.captured_ids)
            candidates = {proof['jewel_id']} if proof is not None else set(evidence['rejection']['candidate_ids'])
            if len(candidates) != 1:
                continue
            prior_ids = set(active.get('recording_candidate_ids') or ()) if active is not None else set()
            if active is not None and active['jewel_id'] is not None:
                prior_ids = {active['jewel_id']}
            if candidates & prior_ids:
                self._discard_entry_candidate(side, 'SAME_JEWEL_CONTINUES')
            elif (not evidence.get('conflicting_arrival')
                  and (candidates <= evidence['departures'].keys()
                       or not prior_ids and not (active and (active.get('contact') or active.get('mask'))))):
                # Start a new provisional activity at this hand's own entry.
                # Keep the earlier activity's identity and reaction window.
                self._confirm_hand_entry_return(active, before=boundary)
                self._begin_hand_entry(trigger, image, snap, episode=evidence)
                self._clear_entry_candidates()
                if proof is not None:
                    proof['transfer_kind'] = 'FULL_TRANSFER'
                    self._confirm_hand_entry_identity(self.active, proof)
                return
        self._confirm_hand_entry_return(active)

    def _confirm_hand_entry_identity(self, activity, proof, *, recovered=False):
        jid = proof['jewel_id']
        with self.ownership_lock:
            if activity['jewel_id'] is not None or jid in self.captured_ids:
                return
            self.captured_ids.add(jid)
        activity.get('_entry_identity', {}).pop('rejection', None)
        event = 'identity_recovered' if recovered else 'identity_confirmed'
        self._confirm_box_identity(activity, proof, event=event)
        self._performance_log('hand_entry_identity', dict(activity_id=activity['id'], **proof))

    def _confirm_recorded_transfer(self, activity):
        history = activity.pop('_transfer_contacts', ())
        if (not history or activity['jewel_id'] is not None or activity.get('ownership_conflict')
                or activity.get('mask_evidence_status') != 'VERIFIED'):
            return
        accepted = activity.get('mask')
        if accepted is None:
            return
        contact = activity.get('contact') or {}
        mark = dict(accepted, photo_timestamp=activity.get('mask_completed_at') or accepted['timestamp'],
                    return_contact_at=contact.get('timestamp') or accepted.get('return_contact_at'))
        proof = JewelTransferEvidence.resolve_contacts(
            history, activity['started'], self.captured_ids.copy(), before=activity['finished'], mark=mark)
        if proof is not None and proof['confirmed_at'] <= activity['finished']:
            proof['source'] = 'MASK_CONTINUITY_AND_RECORDED_RUB'
            self._confirm_hand_entry_identity(activity, proof, recovered=True)

    def _hint_partial_contact(self, activity, proof, timestamp):
        if (proof is None or proof['transfer_kind'] != 'PARTIAL_TRANSFER'
                or timestamp-proof['confirmed_at'] > GOLD_MAX_AGE
                or (activity.get('_partial_contact_hint') or {}).get('confirmed_at') == proof['confirmed_at']):
            return
        activity['_partial_contact_hint'] = proof
        self.emit('partial_contact_candidate', token=activity['id'], jewel_id=proof['jewel_id'],
                  timestamp=proof['confirmed_at'])

    def _confirm_hand_entry_return(self, activity, *, before=float('inf')):
        if activity is None or activity['jewel_id'] is not None or activity.get('mask_status') != 'CONFIRMED_LIVE':
            return
        mark = activity['mask']
        contact_at = mark.get('return_contact_at')
        if contact_at is None:
            return
        episode = activity['_entry_identity']
        proof = self.live_jewel_evidence.resolve_return(
            episode, contact_at, mark['photo_timestamp'], self.captured_ids, before=before)
        if proof is not None:
            self._confirm_hand_entry_identity(activity, proof)

    def _publish_entry_candidates(self, activity, candidates, timestamp):
        ids = sorted(candidates)
        if activity.get('recording_candidate_ids') == ids:
            return
        activity['recording_candidate_ids'] = ids
        assignment = recording_assignment(activity)
        self.cycle_assignments[activity['id']] = assignment
        self.emit('identity_candidates', token=activity['id'], **assignment)
        self.last_activity_status_emit = -float('inf')
        self._publish_activity_status(activity)
        self._performance_log('hand_entry_identity_candidates', dict(
            activity_id=activity['id'], timestamp=timestamp, **assignment))

    def _log_hand_entry_rejection(self, activity, episode, timestamp, sample):
        rejection = episode.get('rejection')
        if rejection is None:
            return
        # Log a reason and candidate combination once per activity. Model
        # confidence may fluctuate on every frame with the same verdict.
        key = (rejection['reason'], tuple(rejection.get('candidate_ids', ())))
        logged = episode.setdefault('logged_rejections', set())
        if key not in logged:
            logged.add(key)
            self._performance_log('hand_entry_identity_rejected', dict(
                activity_id=activity['id'], timestamp=timestamp,
                source_timestamp=sample[1] if sample is not None else None, **rejection))

    def step(self, snap):
        ts, frame = snap['timestamp'], snap['frame']
        self._collect_closing_acid_samples()
        self._collect_jobs()
        if self.active is not None and self.active.get('multi_region') is not None:
            self._multi_drain(self.active)
        if self.recovery_job and self.recovery_job[0].done():
            future, cycle_id, baseline_at = self.recovery_job
            self.recovery_job = None
            a = self.active
            if (a is not None and a['id'] == cycle_id and a['acid_onset'] is None
                    and a.get('baseline_at') == baseline_at):
                try:
                    observed, best, checked, rejected = future.result()
                    if a.get('fresh_gate') is not None:
                        a['fresh_gate'].rejections.extend(rejected)
                        a['fresh_gate'].rejections = a['fresh_gate'].rejections[-100:]
                        if rejected and not any(note.startswith('Recorded acid observations also') for note in a['issues']):
                            a['issues'].append('Recorded acid observations also required changed-patch and clear-frame application evidence; uncertain observations were not confirmed.')
                    if rejected:
                        a['fresh_acid_status'] = rejected[-1]['reason']
                    a['recovery_cursor'] = checked+.000001
                    if best is not None:
                        self._candidate_acid(a, observed, best, recovered=True)
                except Exception as exc:
                    a['issues'].append('Recorded acid check: '+str(exc))
        if self.area_job and self.area_job.done():
            job,self.area_job=self.area_job,None
            owner=getattr(self,'area_job_owner',None)
            try:
                measured = job.result()
                measured_at,cycle_id,area,crop_verifier=measured[:4]
                a=self.active
                if a is not None and a['id']==cycle_id and len(measured)>4:
                    self._multi_observe(a,measured[5],measured[6],measured[4],measured_at,True)
                if (a is not None and a['id']==cycle_id and a['acid_onset']==area.onset
                        and (a.get('reaction_end') is None or measured_at<=a['reaction_end'])):
                    a['acid_area']=area
                    a['classification_crop']=crop_verifier
                    if np.any(area.mask):self.acid_history.remember_region(area.mask,area.baseline)
            except Exception as exc:
                if self.active and self.active['id']==owner:self.active['issues'].append('Acid-area measurement: '+str(exc))
        if self.acid_job and self.acid_job.done():
            job, self.acid_job = self.acid_job, None
            owner = getattr(self,'acid_job_owner',None)
            context, self.acid_context = self.acid_context, None
            try:
                observed, cycle_id, found = job.result()
                active_id = self.active['id'] if self.active is not None else None
                if cycle_id == active_id:
                    self.last_acid_ts, self.last_acid_present = observed, bool(found)
                self._acid_observation(observed, cycle_id, found, context)
            except Exception as exc:
                if self.active and self.active['id']==owner:
                    self.active['issues'].append('Live acid detector: '+str(exc))
        if ts <= self.last_ts or snap['mode'] not in ('ARMING', 'LOCKED'):
            return
        previous_ts=self.last_ts
        self.last_ts = ts
        self.journal.processed_through(ts)
        storage=self.journal.storage_status
        if storage.get('low_disk') and ts-self.last_storage_notice>=30:
            self.last_storage_notice=ts
            self.emit('status',message=f"Storage low: {storage['free_bytes']/1024**3:.2f} GiB free. Required active evidence is retained.")
        if self.report_dirty:
            self.request_report()
        if self.revision != snap['revision']:
            if self.simplified_trigger or self.without_grip:
                self.hand_entries = HandEntries()
                self.live_jewel_evidence = LiveJewelEvidence()
                self._clear_entry_candidates()
                self._finish_detached_reactions(previous_ts, stopping=True)
            if self.active:
                self._finish(previous_ts, 'Tracking ROI/reset changed; old cycle finalized without reusing its evidence.',
                             reason='ACQUISITION_CHANGED' if self.simplified_trigger else None)
                if self.mask_job is not None:
                    self.mask_job[0].cancel()
                    self.mask_job = None
            self.revision = snap['revision']
            self.recording_area = StoneRecordingArea()
            self.recording_points = ()
            self.box_attempt_pending = False
            self.emit('recording_area', points=())
            self.pose, self.reference = StonePose(), None
            self.clear_history.clear()
            if self.reference_job is not None:
                self.reference_job.cancel()
                self.reference_job=None
                self.reference_owner=None
            self.recent_hand.clear()
            self.placement = snap.get('placement')
            self.placement_auto = self.placement is None
            self.last_reference = -1e9
            if self.geometry_manager is not None:self.geometry_alignment_revision+=1
        self._visibility(snap, ts)
        stone = snap.get('stone')
        if stone is None and self.pose.quad is not None:
            stone = box_of(self.pose.quad)
        previous_generation = self.pose.generation
        clear = (self._geometry_observe(snap) if self.geometry_manager is not None else
                 self.pose.update(frame, ts, stone))
        if self._independent(self.active) or self.reaction_jobs is not None:
            self._independent_tick(snap)
        if self.geometry_manager is not None:
            known=self.geometry_manager.geometry
            stone=tuple(known['bbox']) if known is not None else tuple(self.grip_status['bbox']) if self.grip_status.get('bbox') is not None else None
        if self.pose.generation != previous_generation:
            self.reference = None
            self.clear_history.clear()
            self.last_reference = -1e9
            if self.reference_job is not None:
                self.reference_job.cancel()
                self.reference_job = None
            if self.mask_job is not None:
                self.mask_job[0].cancel()
                self.mask_job = None
            if self.active is not None:
                active = self.active
                active.setdefault('stone_pose_recoveries', []).append(dict(timestamp=ts,
                    quad=self.pose.quad.tolist(), generation=self.pose.generation))
                active['reference_alignment_uncertain'] = True
                active['baseline_candidates'] = []
                active['mask_reason'] = 'Stone outline recovered; the earlier mark-reference alignment is unverified.'
                active['mask_evidence_status'] = 'UNVERIFIED_STONE_RECOVERY'
                active['mask_candidate'] = None
                if active.get('mask') is not None:
                    active['unverified_mask'] = active['mask']
                    active['mask'], active['mask_status'] = None, 'UNCONFIRMED'
                    active['mask_evidence_status'] = 'UNVERIFIED_STONE_RECOVERY'
                    self.emit('clear_mask',jewel_id=active['jewel_id'],token=active['id'])
                active['issues'].append('Stone outline automatically recovered; acid monitoring continued. Earlier mark alignment remains unverified.')
            self.emit('status', message='Stone outline recovered automatically; acid monitoring continues.')
        if clear and (not self.clear_history or ts-self.clear_history[-1][0]>=.2):
            self.clear_history.append((ts,frame,self.pose.quad.copy()))
        if clear and (self.placement is None or (self.placement_auto and snap['mode'] == 'ARMING')):
            b = np.asarray(box_of(self.pose.quad), float)
            pad = .2*max(b[2:]-b[:2])
            b += [-pad, -pad, pad, pad]
            if self.placement is not None:
                # A hand can truncate the first stone observation. Grow only
                # during initial setup; never chase the stone during a test.
                previous = box_of(self.placement)
                b = np.array([min(b[0], previous[0]), min(b[1], previous[1]),
                              max(b[2], previous[2]), max(b[3], previous[3])])
            placement = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
            if self.placement is None or not np.array_equal(placement, self.placement):
                self.placement = placement
                self.emit('placement', roi=self.placement)
        eligible_tracks = [tr for tr in snap['tracks'] if tr['id'] not in self.captured_ids]
        current_hand = [] if self.simplified_trigger else [tr for tr in eligible_tracks if not tr.get('acid_done')
                            and visibility(tr, ts, snap['bench_moving']) in HAND]
        box_mode = not self.simplified_trigger and not self.without_grip and snap.get('box_settings') is not None
        if self.simplified_trigger:
            self._select_hand_entry_cycle(snap, stone)
            a = self.active
            current_hand = self.hand_entries.present
        elif box_mode:
            settings = snap['box_settings']
            if self.geometry_manager is not None:
                points=self.grip_status.get('points',())
                if points!=self.recording_points:
                    self.recording_points=points
                    self.emit('recording_area',points=points,quality=self.grip_status.get('source'),provisional=self.grip_status.get('provisional'))
                written=getattr(self.journal,'last_persisted_at',None)
                recording_continuous=(written is not None and 0<=ts-written<=self.geometry_manager.config['max_source_age_seconds'] and
                    not any(p['reason'].startswith('camera_gap') and p['end']>=ts-self.geometry_manager.config['grip_gap_seconds'] for p in self.journal.problems[-16:]))
                snap=dict(snap,stone=stone,box_settings=dict(settings,points=points,home_exclusion=stone,
                          recording_continuous=recording_continuous,grip_gap_seconds=self.geometry_manager.config['grip_gap_seconds'],
                          allow_provisional_without_identity=True,localization_provisional=self.grip_status.get('provisional',True),
                          activity_lifecycle=True,activity_release=self.release_evidence))
            elif 'margin_percent' in settings:
                observing = self.box_job is not None and not self.box_job[2]
                if observing and self.recording_points:
                    points = self.recording_points
                else:
                    points = self.recording_area.update(
                        snap.get('stone') if clear and snap.get('stone_detected', False) else None,
                        ts, frame.shape, settings['margin_percent'],
                        self.active is not None or self.box_attempt_pending)
                if points != self.recording_points:
                    self.recording_points = points
                    self.emit('recording_area', points=points)
                bounds = snap.get('stone')
                if bounds is not None:
                    x1, y1, x2, y2 = bounds
                    dx = (x2-x1)*settings['margin_percent']/100
                    dy = (y2-y1)*settings['margin_percent']/100
                    bounds = (x1-dx, y1-dy, x2+dx, y2+dy)
                snap = dict(snap, box_settings=dict(settings, points=points, home_exclusion=bounds))
            self._select_box_cycle(snap)
            a = self.active
        else:
            entry = (self._hand_entry_cue(snap, stone_region(snap, self.pose, stone))
                     if self.without_grip else None)
            candidate = choose_hand_jewel(eligible_tracks, ts, snap['bench_moving'], self.recent_hand)
            pickup = any(visibility(tr, ts, snap['bench_moving']) in PICKUP_STATES for tr in current_hand)
            a = self.active
            # Handoff requires repeated actual, fresh in-hand detections of J2.
            reliable=[tr for tr in eligible_tracks if tr.get('in_hand') and visibility(tr,ts,snap['bench_moving'])=='IN_HAND' and
                      0<=ts-tr['det_seen']<=.75 and (a is None or tr['id']!=a['jewel_id'])]
            if a and len(reliable)==1:
                tr=reliable[0]
                if self.next_pickup is None or self.next_pickup['id']!=tr['id'] or ts-self.next_pickup['last_frame']>.75:
                    self.next_pickup=dict(id=tr['id'],start=ts,last_seen=tr['det_seen'],count=1,last_frame=ts)
                elif tr['det_seen']>self.next_pickup['last_seen']:
                    self.next_pickup['last_seen']=tr['det_seen']
                    self.next_pickup['count']+=1
                self.next_pickup['last_frame']=ts
                if self.next_pickup['count']>=2 and ts-self.next_pickup['start']>=self.pickup_debounce:
                    boundary=self.next_pickup['start']
                    if self.without_grip and a['jewel_id'] is None:
                        self._confirm_box_identity(a, dict(jewel_id=tr['id'], confirmed_at=ts,
                            source='TRACKED_PICKUP_AFTER_HAND_ENTRY'))
                    else:
                        issue=('Acid not confirmed before the next jewel was reliably picked up.' if a['acid_onset'] is None else
                               'Next jewel picked up; previous reaction evidence ends at that pickup.')
                        self._handoff(tr['id'],snap,boundary,issue)
                        self.active['pickup_image_timestamp']=ts
                    a=self.active
                    self.next_pickup=None
            else:
                self.next_pickup=None
            if a is not None and self.next_pickup is None and a.get('pending_acid') is not None:
                observed,best,recovered=a.pop('pending_acid')
                self._set_acid(a,observed,best,recovered)
            start = entry is not None if self.without_grip else snap['mode'] == 'LOCKED' and pickup
            if a is None and start:
                if self.without_grip:
                    trigger, image = entry
                    source = dict(snap, pickup_source=(trigger['timestamp'], image), overlap_trigger_required=True)
                    self._new_cycle(candidate, source, trigger['timestamp'], recording_trigger=trigger)
                else:
                    self._new_cycle(candidate, snap, ts)
                a = self.active
            if self.without_grip:
                current_hand = self.hand_entries.present
        if a is not None:
            if self.geometry_manager is not None:
                a['geometry_status']=copy.deepcopy(self.geometry_status)
                geometry=self.geometry_manager.geometry
                if geometry is not None and geometry.get('quad') is not None and (not a['poses'] or geometry['quad_timestamp']>a['poses'][-1][0]):
                    a['poses'].append((geometry['quad_timestamp'],geometry['quad'].copy()))
            trigger=snap.get('rubbing_trigger')
            if (a.get('overlap_trigger_required') and a.get('rubbing_started_at') is None
                    and trigger and trigger.get('cycle_token')==a['id']
                    and trigger.get('frames',0)>=2 and a['started']<=trigger['timestamp']<=ts
                    and 0<=ts-trigger['confirmed_at']<=.75):
                a['rubbing_started_at']=trigger['timestamp']
                a['rubbing_trigger_confirmed_at']=trigger['confirmed_at']
                a['last_activity']=ts
                self._phase('CONTACT_POSSIBLE','Jewel overlaps stone in two inference frames; recording possible contact. Rubbing is not yet confirmed.',a)
            contact_armed=not a.get('overlap_trigger_required') or a.get('rubbing_started_at') is not None
            if stone is not None:
                a['stone_observations'].append((ts, tuple(int(v) for v in stone)))
            if clear:
                a['poses'].append((ts, self.pose.quad.copy()))
            local_quad = self.pose.monitoring_quad(stone)
            geometry_known = local_quad is not None
            if geometry_known:
                a.setdefault('reaction_poses', []).append((ts, local_quad.copy()))
                if self.pose.geometry_ts != ts:
                    a['stone_coordinate_mode'] = 'ESTABLISHED_COORDINATES_STATIONARY_BED'
            own = next((tr for tr in snap['tracks'] if tr['id'] == a['jewel_id']), None)
            if own and self._track_visibility(own, ts, snap['bench_moving']) == 'MISSED':
                a['identity_status'] = 'MISSED_DURING_PROCESS'
            returned = (own is not None and self._track_visibility(own, ts, snap['bench_moving']) == 'VISIBLE'
                        and stone is not None and not (stone[0] <= own['pos'][0] <= stone[2]
                                                      and stone[1] <= own['pos'][1] <= stone[3]))
            working_points = ()
            if box_mode:
                working_points = snap['box_settings'].get('points', ())
            elif self.simplified_trigger:
                working_points = getattr(self, 'grip_status', {}).get('points', ())
            work_box = pixel_box(working_points, frame.shape)
            if work_box is not None and returned:
                x1, y1, x2, y2 = work_box
                px, py = own['pos']
                returned = not (x1 <= px <= x2 and y1 <= py <= y2)
            if returned and own.get('box') is not None:
                b = own['box']
                intersection = max(0, min(b[2], stone[2])-max(b[0], stone[0]))*max(0, min(b[3], stone[3])-max(b[1], stone[1]))
                returned = intersection/max(1., (b[2]-b[0])*(b[3]-b[1])) < .05
            if own is None or a['identity_status'] == 'MISSED_DURING_PROCESS':
                # Keep the camera process moving, but never relabel this as a returned jewel.
                returned = False if a.get('departure_required') else clear and ts-a.get('last_rub', a['started']) >= 2
            contact=snap.get('contact')
            partial_contact = bool(contact and 0 <= ts-contact['timestamp'] <= GOLD_MAX_AGE
                                   and contact.get('cycle_token') == a['id']
                                   and (a.get('identity_confirmation') or {}).get('transfer_kind') == 'PARTIAL_TRANSFER')
            owner_on_bed=returned
            if a.get('departure_required'):
                gold_max_age = self.geometry_manager.config['max_source_age_seconds']
                local_object=observe_activity(a,snap,stone,self.box_trigger.preview,gold_max_age)
                candidate_id = recording_assignment(a).get('recording_candidate_id')
                associated=own or next((tr for tr in snap['tracks'] if tr['id']==candidate_id),None)
                if associated is not None and not 0<=ts-associated.get('det_seen',-float('inf'))<=gold_max_age:
                    associated=None
                owned_observation = associated
                if associated is None and local_object is not None:
                    associated=dict(box=local_object['box'],det_seen=local_object['source'])
                # A rubbed mark can still produce gold contact. Fresh detections
                # of this jewel outside the stone distinguish it from the mark.
                owner_on_bed=bool(associated is not None and outside_stone(associated.get('box'),stone)
                    and 0<=ts-associated['det_seen']<=gold_max_age
                    and (contact is None or associated['det_seen']>=contact['timestamp']) and not partial_contact)
            if a.get('nonblocking_reference'):
                # Use the active jewel's associated observation, never a nearby
                # unassigned object, to link new rubbing after the wipe.
                if own is not None or candidate_id is not None:
                    previous = a
                    a = self._restart_after_wipe(a, snap, contact, owned_observation, owner_on_bed)
                    if a is not previous:
                        return
                self._observe_wipe(a, frame, local_quad, ts)
            self._contact(a,contact,owner_on_bed=owner_on_bed)
            if not a.get('nonblocking_reference') or self.baseline_hands is None:
                capture_clear_stone(self,a,frame,local_quad,ts,snap['tracks'])
            if a.get('departure_required'):
                event=None if partial_contact else observe_departure(a,snap,stone,candidate_id,
                    max_source_age=gold_max_age,
                    observation_window=self.geometry_manager.config['window_seconds'],activity_object=local_object)
                if event is not None:
                    if baseline_ready_at(a) is None and a.get('nonblocking_reference') and a['acid_onset'] is None:
                        prior=a.get('application_verifier')
                        if prior is not None:
                            a.setdefault('pre_departure_acid_events',[]).extend(copy.deepcopy(prior.events))
                            a['application_verifier']=None
                            a['acid_candidate_events']=[]
                    a['rub_departure']=event
                    if a.get('multi_region') is not None:
                        a['multi_region'].rubbing_activity.departure(ts,'EXISTING_DEPARTURE_VERIFICATION')
                    a['post_rub_at']=event['first_observed_at']
                    if event['association']=='UNASSIGNED_ACTIVITY_OBJECT':
                        note='Rubbing departure used provisional object continuity; identity association requires review.'
                        if note not in a['issues']:a['issues'].append(note)
                if (associated is not None and outside_stone(associated.get('box'), stone)
                        and (a.get('post_rub_at') is not None or a.get('returned') is not None)):
                    self.release_evidence=dict(pickup_id=self._recording_pickup_id(a),
                        activity_id=a['id'],box=list(associated['box']),source_timestamp=associated['det_seen'])
                if baseline_ready_at(a) is not None and (geometry_known or a.get('nonblocking_reference')) and a.get('baseline_at') is None and a['acid_onset'] is None:
                    self._baseline(a,frame,ts,local_quad,source='POST_RUB_JEWEL_DEPARTURE')
                elif a.get('nonblocking_reference') and a.get('baseline_at') is None and a.get('post_rub_contact_at') is not None:
                    state=self._track_visibility(own,ts,snap['bench_moving']) if own is not None else 'MISSED'
                    uncertain=(state in ('UNDER_HAND','MISSED','NOT_SEEN') or a['jewel_id'] is None
                               or own is not None and (own.get('spot')=='hand' or
                                   own.get('in_hand') and own.get('det_seen',-float('inf'))<a['post_rub_contact_at']))
                    if uncertain:self._baseline(a,frame,ts,local_quad,source='PROVISIONAL_TRACKING_UNCERTAINTY')
            if geometry_known and (a['live_rub'] or a.get('baseline_at') is not None or a.get('post_rub_contact_at') is not None):
                held = [tr['box'] for tr in snap['tracks'] if tr.get('box') is not None
                        and tr.get('in_hand') and 0 <= ts-tr.get('det_seen', -1e9) <= .5]
                self._buffer_baseline(a, frame, local_quad, ts, held)
                if any(item['timestamp'] == ts for item in a.get('baseline_candidates', [])):
                    self._request_baseline_hands(a, frame, local_quad, ts)
            if not a.get('validated_baseline'):
                candidate_roi=a.get('baseline_candidate_roi')
                ready=baseline_ready_at(a)
                if candidate_roi is not None and (ready is None or candidate_roi[0]>=ready):
                    self._promote_live_comparison(a,candidate_roi[1],candidate_roi[2])
                else:
                    self._promote_live_comparison(a)
                if a.get('validated_baseline'):
                    self._offer_buffered_application(a, ts)
            if self.evidence_mode != 'Current Logic' and local_quad is not None:
                kept = a.setdefault('live_stone_frames', deque(maxlen=32))
                if not kept or ts - kept[-1][0] >= .2:
                    kept.append((ts, normalized(frame, local_quad), np.asarray(local_quad).copy()))
            self._update_baseline_visibility(a)
            multi_active = a.get('multi_region') is not None and a['multi_region'].mode == 'Multi-Region Logic'
            if not multi_active and a.get('baseline_at') is not None and a['acid_onset'] is None:
                self._verify_application(a,frame,local_quad,ts,clear,geometry_known)
            if a['acid_onset'] is None and self._inactivity(a,snap,stone,previous_ts):
                self._finish(ts,('Activity ended after SOP inactivity; all regional acid observations retained.'
                                 if multi_active else 'Acid not confirmed after genuine SOP inactivity.'),reason='INACTIVITY_TIMEOUT')
                return
            reliable_return=self._reliable_return(a,own,returned,ts)
            placement_track = own
            if placement_track is None:
                candidate_id = recording_assignment(a).get('recording_candidate_id')
                placement_track = next((tr for tr in snap['tracks'] if tr['id'] == candidate_id), None)
            placed = (placement_track is not None and stone is not None
                      and self._track_visibility(placement_track,ts,snap['bench_moving']) == 'VISIBLE'
                      and a['started'] <= placement_track['det_seen'] <= ts
                      and ts-placement_track['det_seen'] <= .4)
            if placed:
                px,py=placement_track['pos']
                placed=not (stone[0]<=px<=stone[2] and stone[1]<=py<=stone[3])
                b=placement_track.get('box')
                if b is not None:
                    intersection=max(0,min(b[2],stone[2])-max(b[0],stone[0]))*max(0,min(b[3],stone[3])-max(b[1],stone[1]))
                    placed=placed and intersection/max(1.,(b[2]-b[0])*(b[3]-b[1]))<.05
            if placed and work_box is not None:
                x1,y1,x2,y2=work_box
                placed=not (x1<=px<=x2 and y1<=py<=y2)
            if (placed and a['acid_onset'] is None
                    and a.get('jewel_placement_baseline_at') is None):
                # Capture the placement event without whole-bed visibility,
                # rubbed-mask, return-debounce or local interference gates.
                if a.get('jewel_placement_at') is None:
                    a['jewel_placement_at']=ts
                    a['last_activity']=ts
                    a['jewel_placement_image']=self._picture(a['directory'],'jewel_placement',frame)
                if local_quad is not None:
                    self._baseline(a,frame,ts,local_quad,source='JEWEL_PLACED_IN_TEST_BED',replace=True)
            # Prepare a candidate as soon as the stone clears, before waiting
            # for the tracker to mark the jewel's return. This work overlaps the
            # operator's handoff instead of adding a model pass after it.
            occupied = False
            if stone is not None:
                for tr in snap['tracks']:
                    b = tr.get('box')
                    if b is None or ts-tr['det_seen'] > .35:
                        continue
                    overlap = max(0, min(b[2], stone[2])-max(b[0], stone[0]))*max(0, min(b[3], stone[3])-max(b[1], stone[1]))
                    if overlap/max(1., (b[2]-b[0])*(b[3]-b[1])) >= .05:
                        occupied = True
            application_pending = a.get('application_verifier') is not None and bool(a['application_verifier'].pending)
            advisory_state = (bool(clear),bool(occupied),bool(geometry_known))
            if a.get('clearance_advisory_state') != advisory_state:
                a['clearance_advisory_state'] = advisory_state
                advisory = dict(timestamp=ts,whole_stone_clear=bool(clear),jewellery_box_overlap=bool(occupied),
                                geometry_available=bool(geometry_known),mode='ADVISORY_ONLY')
                a.setdefault('clearance_advisories',[]).append(advisory)
                a['clearance_advisories']=a['clearance_advisories'][-100:]
                if not clear or occupied:
                    self.emit('clearance_advisory',jewel_id=a['jewel_id'],token=a['id'],
                        message=f'Clearance advisory: whole stone clear={bool(clear)}; jewellery box overlap={bool(occupied)}; geometry available={bool(geometry_known)}. Region checks and recording continue.',**advisory)
            multi_marks = a.get('multi_region') is not None
            if (contact_armed and not a.get('reference_alignment_uncertain') and not application_pending
                    and (multi_marks or a['acid_onset'] is None and a['mask'] is None)
                    and (multi_active or a.get('mask_candidate') is None and a.get('multi_mark_candidate') is None)
                    and self.mask_job is None and geometry_known
                    and ts-self.last_photo >= .5 and a['reference'] is not None):
                self.last_photo = ts
                self.mask_job = (self.pool.submit(self._live_mark_comparison,a['reference'],frame,ts,
                                                 local_quad,a['id']), a['id'])
            if geometry_known and not application_pending:
                self._confirm_candidate(a,frame,ts,local_quad)
                candidate = a.get('multi_mark_candidate')
                if candidate is not None:
                    state, reason = self._validate_rubbed_mark(a,candidate,frame,local_quad,ts,self.placement)
                    if state == 'VERIFIED':
                        a['multi_region'].add_marks(candidate['new_mask'],candidate['timestamp'])
                        self._retain_multi_rub(a,candidate,candidate['new_mask'],'VERIFIED')
                    if state != 'CHECKING':
                        a.pop('multi_mark_candidate',None)
            confirmed_mask=a.get('mask')
            if (confirmed_mask is not None and confirmed_mask.get('frame') is not None
                    and confirmed_mask.get('quad') is not None and a['acid_onset'] is None
                    and a.get('jewel_placement_baseline_at') is None
                    and a.get('baseline_source') not in ('VERIFIED_RUBBED_MASK_FRAME','JEWEL_PLACED_IN_TEST_BED')):
                cutoff=self._first_acid_candidate(a)
                if cutoff is None or confirmed_mask['timestamp']<cutoff:
                    self._baseline(a,confirmed_mask['frame'],confirmed_mask['timestamp'],confirmed_mask['quad'],
                                   source='VERIFIED_RUBBED_MASK_FRAME',replace=True)
            if (contact_armed and a['returned'] is None and reliable_return
                    and (a.get('departure_required')
                         or local_quad is not None and inside_roi(local_quad, self.placement))):
                a['return_detected'] = a.get('return_detected', ts)
                a['returned'] = a['return_detected']
                self._close_contact(a,ts,'JEWEL_RETURNED')
                if a.get('surface_ready_at') is None:
                    a['return_frame'], a['return_frame_timestamp'] = frame, ts
                    a['decision_deadline'] = a['returned']+1.
                a['return_status'] = 'VERIFIED_RETURN'
                if a.get('multi_region') is not None:
                    a['multi_region'].rubbing_activity.departure(ts,'EXISTING_VERIFIED_RETURN')
                if a.get('baseline_at') is None:
                    self._phase('MASK_CHECK', 'Jewel return verified. Checking the new rubbed mask independently.', a)
            # A changed-mark candidate can start the bed checks after a box cue.
            # The existing contact and mask verification still decide the result.
            if (not a.get('departure_required') and contact_armed and surface_ready_at(a) is None
                    and (a['live_rub'] or a['mask'] is not None or (box_mode and a.get('mask_candidate') is not None))
                    and geometry_known
                    and ts-a.get('last_rub', a['started']) >= .6):
                region = a.get('contact_region')
                if a.get('mask') is not None:
                    region = a['mask']['new_mask']
                support = (acid_roi_support(cv2.resize(region,(256,256),interpolation=cv2.INTER_NEAREST))
                           if region is not None and np.any(region) else None)
                local_reason = baseline_roi_interference(normalized(frame,local_quad),support) if support is not None else None
                if local_reason is not None:
                    if a.get('baseline_region_status') != local_reason:
                        self.emit('clearance_advisory',jewel_id=a['jewel_id'],token=a['id'],
                            message='Local comparison region: '+local_reason+'. Acid model and recording continue; this comparison is unverified.',
                            region_reason=local_reason,timestamp=ts)
                    a['baseline_region_status']=local_reason
                else:
                    a['baseline_region_status']='LOCAL_REGION_VISIBLE' if support is not None else 'COMPARISON_FRAME_PENDING_ACID_ROI_CHECK'
                a['surface_ready_at'] = ts
                a['return_frame'], a['return_frame_timestamp'] = frame, ts
                a['decision_deadline'] = ts+1.
                a['return_status'] = 'UNVERIFIED_CLEAR_STONE_AFTER_RUB' if clear else 'UNVERIFIED_RETURN_LOCAL_BASELINE'
                a['issues'].append('Post-rub comparison frame captured independently of whole-stone clearance and verified jewel return.')
                self._close_contact(a,ts,'POST_RUB_COMPARISON_FRAME')
            if surface_ready_at(a) is not None:
                if a['reference'] is None:
                    a['mask_reason'] = 'No clear pre-rubbing reference was available.'
                if a.get('baseline_at') is None:
                    if local_quad is not None:
                        self._baseline(a, frame, ts,local_quad)
                if a['mask'] is not None and clear:
                    roi_mask = project_mask(a['mask']['new_mask'], frame.shape,
                                           cv2.getPerspectiveTransform(self.pose.quad.astype(np.float32), DEST))
                    self.emit('target', jewel_id=a['jewel_id'], token=a['id'], mask=roi_mask,
                              display_mask=project_mask(a['mask'].get('display_mask_reference',a['mask']['new_mask']),frame.shape,
                                  cv2.getPerspectiveTransform(self.pose.quad.astype(np.float32),DEST)),
                              stone=box_of(self.pose.quad), uncertain=False)
                elif a['mask'] is not None:
                    self.emit('target', jewel_id=a['jewel_id'], token=a['id'], uncertain=True)
                if multi_active and a['multi_region'].tests:
                    tests=a['multi_region'].tests
                    observed=sum(t['application_at'] is not None for t in tests)
                    reacting=any(t['reaction_end'] is not None and ts<t['reaction_end'] for t in tests)
                    pending=sum(t['state']=='CANDIDATE' for t in tests)
                    from engines.purity.reaction_jobs import classification_phase
                    phase=(classification_phase(tests,ts) if self._independent(a) else
                           'REACTION' if reacting else 'ACID_CANDIDATE' if pending else 'WAIT_FOR_ACID')
                    self._phase(phase,
                        f'{observed} acid applications observed; {pending} candidates pending. '
                        'Individual reaction clocks continue; monitoring the complete stone until activity ends.',a)
                elif a['acid_onset'] is not None:
                    self._phase('REACTION', 'Acid confirmed once; recording reaction and measuring estimated acid area.', a,
                                remaining=max(0., a['acid_onset']+5-ts))
                    # Coverage is local evidence; it never shortens or restarts the clock.
                    source_quad=a.get('acid_source_quad')
                    if source_quad is None:
                        source_quad=self._quad_at(a,a['acid_onset'])
                    area = a.get('acid_area')
                    coverage_box = a['detector_bbox']
                    if area is not None and np.any(area.mask):
                        if clear:
                            self.emit('acid_area',jewel_id=a['jewel_id'],token=a['id'],detected=True,
                                bbox=region_box(area.mask,self.pose.quad,frame.shape),timestamp=ts,
                                confidence=a['detector_confidence'],area_status='ESTIMATED_PERSISTENT_FOOTPRINT')
                    current_quad=self._quad_at(a,ts) if self._pose_known(a,ts) else None
                    if reaction_region_covered(frame,coverage_box,
                            source_quad,current_quad,clear,
                            baseline=a['fresh_gate'].baseline if a.get('fresh_gate') is not None else None):
                        a['coverage_since'] = a['coverage_since'] or ts
                    else:
                        a['coverage_since'] = None
                    if a['coverage_since'] and ts-a['coverage_since'] >= .3:
                        if a.get('reaction_interrupted_at') is None:
                            a['reaction_interrupted_at'] = a['coverage_since']
                            a['issues'].append('Acid ROI interference observed; five-second recording continued and obstructed frames are recorded separately.')
                    if ts >= a['acid_onset']+5:
                        self._finish(ts)
                elif a.get('nonblocking_reference') and self.baseline_hands is not None and not a.get('validated_baseline'):
                    self._baseline_wait_phase(a, ts)
                elif a.get('baseline_at') is not None:
                    provisional = a.get('application_verifier') is not None and bool(a['application_verifier'].pending)
                    if not provisional and ts-a['baseline_at']<2:
                        self._phase('BASELINE',a.get('baseline_instruction','Baseline captured — apply acid. Recording baseline context and checking for early application.'),a,
                                    remaining=max(0.,a['baseline_at']+2-ts))
                    else:
                        self._phase('ACID_CANDIDATE' if provisional else 'WAIT_FOR_ACID',
                            'Recording possible application; checking stone-relative movement and a persistent clear patch.' if provisional else
                            a.get('baseline_instruction','Waiting for acid detection and a clear persistent patch; freshness is recorded in the PDF.'), a)
                    can_retry=(not self._recorded_inference_disabled()) and (self.recovery_mode==RECOVERY_MODES[1] or
                               self.recovery_mode==RECOVERY_MODES[0] and not a.get('selective_live_retry'))
                    if (can_retry and not multi_active and not provisional and a.get('acid_baseline_checked')
                            and ts-a['baseline_at']>=2 and self.recovery_job is None and self.detector is not None
                            and ts-a['last_recovery']>=2):
                        a['last_recovery'] = ts
                        replay=dict(a,poses=list(a['poses']),fresh_gate=a['fresh_gate'].fork())
                        if self.recovery_mode==RECOVERY_MODES[0]:
                            a['selective_live_retry']=True
                            replay['_recovery_budget']=RecoveryBudget(self.recovery_mode,max_calls=4,seconds=3.)
                        self.recovery_job = (self.finish_pool.submit(self._search_recording,
                            replay,a['recovery_cursor'],ts-.2),
                            a['id'], a['baseline_at'])
            else:
                if (a.get('nonblocking_reference') and self.baseline_hands is not None
                        and (a.get('post_rub_contact_at') is not None or self._first_acid_candidate(a) is not None)):
                    self._baseline_wait_phase(a, ts)
                elif self.simplified_trigger and a.get('post_rub_contact_at') is None:
                    self._phase('CONTACT_POSSIBLE', 'Recording hand entry. Waiting for rubbing evidence.', a)
                elif a.get('departure_required') and baseline_ready_at(a) is None:
                    self._phase('WAIT_FOR_JEWEL_DEPARTURE','Recording continues. Rubbing end is uncertain until the associated jewel is observed outside the stone.',a)
                elif not contact_armed:
                    self._phase('WAIT_FOR_CONTACT','Waiting for jewel overlap inside the stone; movement or hand coverage alone does not start rubbing evidence.',a)
                elif returned:
                    message = 'Acid model and recording continue. Comparison evidence: '+a.get('baseline_region_status',
                        'stone coordinates unavailable' if not geometry_known else 'post-rub observation pending')+'. Whole-stone clearance is advisory.'
                    self._phase('WAIT_FOR_PLACEMENT', message, a)
                else:
                    self._phase('RUBBING' if a['live_rub'] else 'PICKUP',
                                'Following the held jewel; waiting for return and stone placement.',a)
        remaining_jewels = snap['mode'] == 'ARMING' or any(not tr.get('acid_done') for tr in eligible_tracks)
        scanning = (self.active is not None
                 and self.active['acid_onset'] is None and self.next_pickup is None)
        multi_scanning = (self.active is not None and self.active.get('multi_region') is not None
                          and self.active['multi_region'].mode == 'Multi-Region Logic' and self.next_pickup is None)
        scanning = scanning or multi_scanning
        armed = scanning and self.active.get('baseline_at') is not None
        idle = self.active is None and (remaining_jewels or np.any(self.acid_history.mask))
        measuring = (self.active is not None and self.active['acid_onset'] is not None
                     and self.active.get('acid_area') is not None
                     and clear and self.pose.stable_since is not None
                     and ts-self.pose.stable_since >= .1
                     and ts <= self.active['acid_onset']+5
                     and (self.active.get('reaction_end') is None or ts <= self.active['reaction_end'])
                     and self.active.get('acid_area_requests', 0) < 6)
        measuring = measuring and self.next_pickup is None
        measuring = measuring and not multi_scanning
        interval = .6 if measuring else .18 if scanning else .5
        if (measuring and stone is not None and self.detector is not None
                and self.area_job is None and self.acid_job is None and ts-self.last_detection>=interval):
            a=self.active
            a['acid_area_requests']=a.get('acid_area_requests',0)+1
            self.last_detection=ts
            self.area_job_owner=a['id']
            self.area_job=self.detector_pool.submit(self._measure_area_job,frame,ts,
                self.pose.quad.copy(),a['id'],a['acid_area'].fork(),copy.deepcopy(a.get('classification_crop')),
                a.get('multi_region') is not None)
        if ((scanning or idle) and stone is not None and self.detector is not None and self.acid_job is None
                and self.area_job is None
                and ts-self.last_detection >= interval):
            self.last_detection = ts
            a = self.active
            quad = self.pose.monitoring_quad(stone)
            baseline_sample = (armed and not a.get('acid_baseline_checked', False)
                               and not (multi_scanning and a['multi_region'].mode == 'Multi-Region Logic'))
            source, source_ts = frame, ts
            if baseline_sample:
                source = a['return_frame']
                source_ts = a.get('return_frame_timestamp',surface_ready_at(a))
                quad = self._quad_at(a, source_ts)
            self.acid_context = (source, quad, clear and self.pose.stable_since is not None
                                 and ts-self.pose.stable_since >= .1,
                                 quad is not None,
                                 baseline_sample)
            self.acid_job_owner=a['id'] if a else None
            self.acid_job = self.detector_pool.submit(self._detect, source, source_ts,
                box_of(quad) if baseline_sample and quad is not None else stone, a['id'] if a else None)
        # Before-stone photographs depend on current clear camera geometry,
        # never on an acid detector result or historical clearance status.
        if (self.active is None and not current_hand and clear and self.reference_job is None
                and ts-self.last_reference >= 2):
            self.last_reference = ts
            self._phase('BEFORE_CAPTURE', 'Capturing the clear stone before rubbing.')
            self.reference_owner=None
            self.reference_job = self.pool.submit(RubReference, self.models, frame, ts, self.pose.quad.copy(), self.revision)
        if idle and self.reference is None and self.reference_job is None and ts-self.last_notice >= 2:
            self.last_notice = ts
            self._phase('WAIT_FOR_STONE', 'Waiting for a clear stone to save the before image; recording continues.')

    def _handoff(self, jid, snap, boundary, issue, reason='NEXT_JEWEL_PICKUP', **cycle_options):
        previous = self._finish(boundary, issue, reason=reason, enqueue=False)
        try:
            self._new_cycle(jid, snap, boundary, **cycle_options)
        finally:
            self._queue_finalization(previous)

    def _finish(self, ts, issue=None, reason=None, enqueue=True):
        handoff = reason in ('NEXT_JEWEL_PICKUP', 'WIPE_AND_RERUB')
        if self.active is not None:
            job=self.active.get('_clear_stone_job')
            if job is not None and not handoff:
                capture_clear_stone(self,self.active,job[1],job[3],ts,(),allow_request=False)
            # Futures and retained raw camera frames must never enter the spool.
            self.active.pop('_clear_stone_job',None)
        if self.active is not None and self.active.get('multi_region') is not None:
            session = self.active['multi_region']
            if not handoff:
                self._multi_drain(self.active, wait=not self._independent(self.active))
                session.close(ts)
            # Only already established residue is available to the next cycle.
            for patch in session.patches:
                if patch['active'] and patch.get('last', ts) <= ts and session.mode == 'Multi-Region Logic':
                    self.acid_history.remember_region(patch['mask'].astype(np.uint8)*255,patch['dry'])
        a, self.active = self.active, None
        if a is None:
            return
        experiment = getattr(self, "live_identity", None)
        if experiment is not None:
            experiment.finish(a["version"], a["id"], ts)
        if a.get('ownership_conflict') is not None:
            self.emit('identity_disputed', jewel_id=a['jewel_id'], token=a['id'])
            with self.ownership_lock:
                self.captured_ids.discard(a['jewel_id'])
            a['jewel_id'] = None
            self.cycle_assignments[a['id']] = recording_assignment(a)
        self._close_contact(a,ts,'CYCLE_FINISHED')
        a['finished'] = ts
        self.journal.finish_interval(a['id'],ts)
        a.pop('pending_acid',None)
        a['close_reason']=reason or ('REACTION_COMPLETE' if a['acid_onset'] is not None else 'SESSION_STOP')
        a['acid_check_started_at'] = (a.get('acid_monitoring_started_at') or a.get('post_rub_at')
                                      or surface_ready_at(a))
        context = self.acid_context
        if (a['acid_onset'] is None and self.acid_job is not None
                and getattr(self, 'acid_job_owner', None) == a['id']
                and context is not None and not (len(context) > 4 and context[4])
                and (a.get('multi_region') is None or a['multi_region'].mode != 'Multi-Region Logic')):
            a['_closing_acid_sample'] = self.acid_job, context
        if self.simplified_trigger:
            a.pop('_identity_rubbing_contact', None)
            if a['jewel_id'] is None and not a.get('ownership_conflict'):
                a['_transfer_contacts'] = tuple(
                    (source, contacts) for source, contacts in self.live_jewel_evidence.transfers.contacts
                    if a['started']-GOLD_MAX_AGE <= source < ts)
            identity_window = a.pop('_entry_identity', {})
            a['identity_window_closed'] = dict(timestamp=ts, reason=a['close_reason'],
                                               last_rejection=identity_window.get('rejection'))
            self._performance_log('hand_entry_identity_cutoff', dict(
                activity_id=a['id'], jewel_id=a['jewel_id'], **a['identity_window_closed']))
            if a['jewel_id'] is None:
                self._clear_entry_candidates()
        if handoff:
            self.acid_cancellations[a['id']].set()
            a['acid_search_stopped_at']=ts
            for future, owner in ((self.acid_job, getattr(self,'acid_job_owner',None)),
                                  (self.area_job, getattr(self,'area_job_owner',None))):
                if future is not None and owner == a['id']:
                    future.cancel()
            if a.get('reference') is None and self.reference_owner==a['id'] and self.reference_job is not None:
                self.reference_job.cancel()
                self.reference_job=self.reference_owner=None
            if a.get('nonblocking_reference') and self.baseline_hands is not None:
                self._mark_baseline_unverified(a, 'ACTIVITY_CLOSED_WITHOUT_VALIDATED_DRY_FRAME')
        a.pop('_wipe_job', None)
        a.pop('_wipe_probe', None)
        self.next_pickup=None
        if self.mask_job is not None:
            self.mask_job[0].cancel()
            self.mask_job=None
        if self.recovery_job is not None:
            self.recovery_job[0].cancel()
            self.recovery_job=None
        if reason != 'WIPE_AND_RERUB':
            if a['jewel_id'] is not None:
                with self.ownership_lock:
                    self.captured_ids.add(a['jewel_id'])
        a.setdefault('stop_search', threading.Event()).set()
        self.last_capture_end = ts
        if a.get('overlap_trigger_required') and a.get('rubbing_started_at') is None:
            a['issues'].append('No two-frame jewellery overlap inside the stone was observed; rubbing evidence and baseline were not started.')
        if issue:
            a['issues'].append(issue)
        intervals = []
        for jewel in self.jewels.values():
            intervals.extend(jewel['visibility'])
        intervals.extend(self.intervals.values())
        a['visibility'] = [dict(i, start=max(i['start'], a['started']), end=min(i['end'], ts))
                           for i in intervals if i['end'] > a['started'] and i['start'] < ts and i['status'] != 'VISIBLE']
        # Keep a genuinely newer pre-pickup reference for the following jewel.
        if self.reference is a.get('reference'):
            self.reference = None
        complete = a['acid_onset'] is not None and ts >= a['acid_onset']+5
        if a.get('multi_region') is not None and a['multi_region'].mode == 'Multi-Region Logic':
            complete = bool(a['multi_region'].tests) and all(
                t['reaction_end'] is not None and ts>=t['reaction_end']
                for t in a['multi_region'].tests if not t.get('merged_into'))
        if not handoff:
            self._phase('PROCESSING', 'Reaction capture finished; calculating the acid result.' if complete else
                        'Session stopped; saving incomplete test evidence.', a)
            self._publish_activity_status(a,'PROCESSING')
        self.emit('captured', jewel_id=a['jewel_id'], token=a['id'], capture_complete=complete,
                  continuation=reason=='WIPE_AND_RERUB')
        if not handoff and self._independent(a):
            self._reaction_worker().submit(a,ts,force=True)
        if enqueue:
            self._queue_finalization(a)
        return a

    @staticmethod
    def _quad_at(a, ts):
        if ts<a.get('geometry_epoch_start',-float('inf')):return None
        poses = list(a['poses'])
        geometry_start = a.get('baseline_at') or a.get('acid_onset')
        if a.get('nonblocking_reference') or geometry_start is not None and ts >= geometry_start:
            poses += a.get('reaction_poses', [])
        return min(poses, key=lambda p: abs(p[0]-ts))[1] if poses else None

    def _collect_closing_acid_samples(self):
        pending, self.pending_acid_finalizations = self.pending_acid_finalizations, []
        for activity in pending:
            self._queue_finalization(activity)

    def _queue_finalization(self,a):
        sample = a.get('_closing_acid_sample')
        if sample is not None:
            job, context = sample
            if not job.done():
                self.pending_acid_finalizations.append(a)
                return
            del a['_closing_acid_sample']
            if not job.cancelled():
                try:
                    observed, owner, found = job.result()
                    end = a.get('activity_finished', a['finished'])
                    handoff = a['close_reason'] in ('NEXT_JEWEL_PICKUP', 'WIPE_AND_RERUB')
                    if owner == a['id'] and a['started'] <= observed <= end and not (handoff and observed == end):
                        frame, quad = context[:2]
                        if quad is not None:
                            found = [d for d in found if cv2.pointPolygonTest(np.asarray(quad, np.float32),
                                ((d['bbox'][0]+d['bbox'][2])/2, (d['bbox'][1]+d['bbox'][3])/2), False) >= 0]
                        self._retain_acid_scan(a, observed, found, frame)
                except Exception as exc:
                    a['issues'].append('Live acid detector: '+str(exc))
        self._performance_log('live_evidence_closed', {
            'cycle_id': a['id'], 'jewel_id': a.get('jewel_id'),
            'baseline_validation_status': a.get('baseline_validation_status'),
            'baseline_rejection_reason': a.get('baseline_rejection_reason'),
            'baseline_rejections': a.get('baseline_rejections', []),
            'rubbing_verified': bool((a.get('contact') or {}).get('confirmed')),
            'acid_onset': a.get('acid_onset'), 'logged_at': time.time(),
        })
        a['finalization_queued_at']=time.monotonic()
        a['performance_timings']={}
        if not a.get('pickup_evidence_only'):
            a['_saved_acid_observations']={key:item for key,item in self.acid_observations.snapshot() if key[0]==a['id']}
            a['_saved_mark_observations']={key:item for key,item in self.mark_observations.snapshot() if key[0]==a['id']}
            a['_saved_raw_mark_observations']={key:item for key,item in self.raw_mark_observations.snapshot() if key[0]==a['id']}
            a['_saved_gold_observations']={ts:item for ts,item in self.gold_observations.snapshot()
                                          if a['started']<=ts<=a['finished']}
        # At most two finalization snapshots retain camera-sized arrays in RAM.
        # Overload goes to a durable local spool, never an unbounded model queue.
        with self.final_lock:
            if self.final_pending>=2 or (self.evidence_mode != 'Current Logic' and not self.stop_event.is_set()):
                state=dict(a)
                state.pop('stop_search',None)
                if state.get('multi_observations'):
                    observations = deque()
                    for frame, quad, found, source, known, future in state['multi_observations']:
                        hands = (future.result() if future is not None and future.done()
                                 and not future.cancelled() and future.exception() is None else None)
                        observations.append((frame, quad, found, source, known, hands))
                    state['multi_observations'] = observations
                if self.baseline_hands is not None:
                    state['baseline_hand_observations'] = {
                        ts: job.result() for ts, job in state.pop('baseline_hand_samples', {}).items()
                        if job is not None and job.done() and not job.cancelled() and job.exception() is None}
                    # A verifier callback closes over the live worker; recreate
                    # it from recorded evidence instead of pickling that owner.
                    state['application_verifier'] = None
                temp=self.deferred_dir/(a['id']+'.tmp')
                with temp.open('wb') as handle:pickle.dump(state,handle,protocol=5)
                os.replace(temp,self.deferred_dir/(a['id']+'.pkl'))
                return
            self.final_pending+=1
        self.finish_pool.submit(self._finalize_one,a)

    def _limit_handoff_evidence(self, a):
        """A debounced pickup can establish an earlier camera time boundary."""
        if a.get('close_reason') not in ('NEXT_JEWEL_PICKUP', 'WIPE_AND_RERUB'):
            return
        end = a.get('activity_finished', a['finished'])
        excluded = {}
        for field in ('possible_acid_events', 'acid_visual_candidates', 'prebaseline_acid_checks'):
            events = a.get(field, ())
            outside = [event for event in events if event['timestamp'] >= end]
            if outside:
                if field == 'possible_acid_events':
                    excluded[field] = outside
                a[field] = [event for event in events if event['timestamp'] < end]
        first = a.get('possible_acid_first_at')
        if first is not None and first >= end:
            a['possible_acid_first_at'] = None
        if a.get('last_live_acid_scan_at', -float('inf')) >= end:
            a.pop('last_live_acid_scan_at')
        a['acid_candidate_events'] = [event for event in a.get('acid_candidate_events', ())
                                      if event.get('candidate_at') is None or event['candidate_at'] < end]
        if a.get('application_candidate_at') is not None and a['application_candidate_at'] >= end:
            a['application_candidate_at'] = None
        for field in ('returned', 'post_rub_at', 'hand_clear_at', 'jewel_placement_at'):
            if a.get(field) is not None and a[field] >= end:
                excluded[field] = a[field]
                a[field] = None
        if 'hand_clear_at' in excluded:
            a['hand_clear_since'] = a['hand_clear_evidence'] = None
        if 'post_rub_at' in excluded:
            a['rub_departure'] = None
        baseline_at = a.get('baseline_at')
        if baseline_at is not None and (baseline_at >= end or
                timing_rejection(a, baseline_at, end) is not None and a.get('validated_baseline')):
            excluded['baseline_at'] = baseline_at
            self._baseline_rejected(a, baseline_at, 'BASELINE_OUTSIDE_VALIDATED_ACTIVITY_WINDOW')
            a.update(baseline_at=None, surface_ready_at=None, return_frame=None,
                     return_frame_timestamp=None, validated_baseline=None, fresh_gate=None,
                     baseline_validation_status='BASELINE_UNVERIFIED')
        mask = a.get('mask')
        if mask is not None and max(mask['timestamp'], a.get('mask_completed_at') or mask['timestamp']) >= end:
            excluded['mask_at'] = mask['timestamp']
            a.update(mask=None, unverified_mask=mask, mask_status='UNCONFIRMED',
                     mask_evidence_status='UNVERIFIED_ACTIVITY_BOUNDARY',
                     mask_reason='Rubbed-mask verification was outside this activity interval.')
        onset = a.get('acid_onset')
        if onset is not None and max(onset, a.get('application_verified_at') or onset) >= end:
            excluded['acid_onset'] = onset
            a.update(acid_onset=None, application_verified_at=None, application_verification=None,
                     acid_source_frame=None, detector_bbox=None,
                     fresh_acid_status='APPLICATION_UNVERIFIED_ACTIVITY_BOUNDARY')
        area = a.get('acid_area')
        if area is not None and area.updated_at is not None and area.updated_at >= end:
            a['acid_area'] = a['classification_crop'] = None
        a['handoff_excluded_observations'] = excluded

    def _finalize_one(self,a):
        try:
            if a.get('pickup_evidence_only'):
                self._save_unverified_pickup(a)
            else:
                self._recover_and_save(a)
        except Exception as exc:
            self.finalization_errors.append(str(exc))
            raise
        finally:
            with self.final_lock:
                self.final_pending-=1
            self._schedule_deferred()

    def _save_unverified_pickup(self, evidence):
        self.journal.flush_through(evidence['finished'])
        clip = self.journal.clip(evidence['started']-4., evidence['finished'],
                                 evidence['directory']/'unassigned_pickup.avi')
        document = dict(evidence, directory=str(evidence['directory']), provisional_clip=clip)
        document.pop('stop_search', None)
        atomic_json(evidence['directory']/'manifest.json', document)
        with self.journal.lock:
            self.journal.problems.append(dict(
                reason='PICKUP_OWNERSHIP_UNVERIFIED: '+evidence['close_reason'],
                start=evidence['started'], end=evidence['finished'], count=1,
                recording_assignment='UNASSIGNED', pickup_id=evidence['recording_trigger']['pickup_id'],
                event_id=evidence['id'], provisional_manifest=str(evidence['directory']/'manifest.json'),
                pickup_image=evidence['pickup_image'],
                provisional_clip=clip if clip.get('path') else {},
            ))
        if clip.get('path'):
            self.journal.release_interval(evidence['id'])
        else:
            self.finalization_errors.append('No recorded frames for unassigned pickup '+evidence['id'])

    def _schedule_deferred(self):
        # Only files written by this process's private session spool are loaded.
        with self.final_lock:
            if self.evidence_mode != 'Current Logic' and not self.stop_event.is_set():return
            paths=sorted(self.deferred_dir.glob('*.pkl'))
            if not paths or self.final_pending>=2:return
            path=paths[0]
            with path.open('rb') as handle:a=pickle.load(handle)
            from concurrent.futures import Future
            if a.get('multi_observations'):
                pending = a['multi_observations']
                for index, (frame, quad, found, source, known, hands) in enumerate(pending):
                    future = Future()
                    future.set_result(hands)
                    pending[index] = (frame, quad, found, source, known, future)
            for ts, observation in a.pop('baseline_hand_observations', {}).items():
                future = Future()
                future.set_result(observation)
                a.setdefault('baseline_hand_samples', {})[ts] = future
            path.unlink()
            if not a.get('pickup_evidence_only'):
                a['stop_search']=threading.Event()
            self.final_pending+=1
        try:self.finish_pool.submit(self._finalize_one,a)
        except RuntimeError:
            # Explicit test/executor shutdown: finish the already loaded item.
            self._finalize_one(a)

    def drain_finalization(self):
        while True:
            self._collect_closing_acid_samples()
            self._schedule_deferred()
            with self.final_lock:
                pending=self.final_pending
            if not pending and not self.pending_acid_finalizations and not list(self.deferred_dir.glob('*.pkl')):return
            time.sleep(.01)

    def _recover_and_save(self, a):
        try:
            resources = getattr(self, 'resources', None)
            measure = resources.measure('recovery') if resources else nullcontext()
            with RECOVERY_SLOT, recovery_context(), measure:
                queued_at=a.get('finalization_queued_at',time.monotonic())
                a.setdefault('performance_timings', {})['queue_seconds'] = time.monotonic()-queued_at
                self._save(a)
        except Exception as exc:
            # Preserve a visible terminal record even if a model/file operation failed.
            a['issues'].append('Recovery/save error: '+str(exc))
            a['backup']=dict(status='REVIEW_REQUIRED',reason=str(exc))
            record = a.get('saved_record') or self._record(a)
            try:save_visual_evidence(self,a,record)
            except (OSError,ValueError,cv2.error) as visual_error:
                record.setdefault('acid_visual_evidence',{})['error']=str(visual_error)
            self._commit(record)

    def _record(self, a):
        keys = ('current_pickup_id','continued_pickups','pickup_continuity','classification_mode','activity_finished','reaction_monitor_until','jewel_id', 'started', 'returned', 'acid_onset', 'finished', 'rubbing_status',
                'mask_status', 'mask_reason', 'identity_status', 'ph_status', 'issues', 'visibility', 'pickup_image',
                'baseline_at', 'mask_decision_at', 'baseline_start_image', 'phase_events', 'acid_checks',
                'fresh_acid_status', 'fresh_acid_evidence', 'baseline_acid_detections', 'acid_jewel_association',
                'close_reason','mask_evidence_status','pickup_image_timestamp','reaction_end','coverage_since','reaction_interrupted_at','confirmed_classification_region','overlap_trigger_required','rubbing_started_at','rubbing_trigger_confirmed_at')
        keys += ('jewel_placement_at','jewel_placement_image','jewel_placement_baseline_at','identity_confirmation','surface_ready_at','return_status','application_candidate_at','application_verified_at','application_timing_status',
                 'application_verification','clear_patch_frames','acid_candidate_events',
                 'stone_coordinate_mode','stone_pose_recoveries','reference_alignment_uncertain','prebaseline_acid_checks','clearance_advisories','baseline_region_status','baseline_source','baseline_history','baseline_rejections',
                 'contact_closed_at','contact_close_reason','previous_acid_state','residue_warning','acid_search_stopped_at', 'recording_trigger',
                 'post_rub_contact_at','post_rub_at','post_rub_acid_candidate_at',
                 'hand_clear_at','hand_clear_since','hand_clear_evidence','stone_clearance_status',
                 'departure_required','rub_departure','baseline_invalidations','fresh_application_status',
                 'activity_object','activity_release','pickup_extensions',
                 'baseline_validation_status','baseline_rejection_reason','rerub_attempts','baseline_window_start',
                 'preceding_attempt','handoff_excluded_observations','baseline_contact_at','baseline_candidate_cutoff',
                 'baseline_recovery_validation','acid_candidate_resolutions','workflow_history_notes','acid_visual_candidates',
                 'nonblocking_reference','reference_provisional','reference_status','reference_geometry_status','acid_monitoring_started_at',
                 'initial_reference','validated_baseline','pre_departure_acid_events','stone_appearance_candidate',
                 'current_pickup_candidate')
        record = {key: a.get(key) for key in keys}
        if 'identity_window_closed' in a:
            record['identity_window_closed'] = a['identity_window_closed']
        if a.get('ownership_conflict') is not None:
            record['ownership_conflict'] = copy.deepcopy(a['ownership_conflict'])
        if hasattr(self,'experimental_configuration'):
            record['experimental_configuration']=copy.deepcopy(self.experimental_configuration)
        record['acid_testing_mode'] = a.get('acid_testing_mode', 'Current Logic')
        if a.get('multi_region') is not None:
            record['multi_region'] = a['multi_region'].snapshot(a.get('finished'))
        record['pending_baseline_timestamps']=[item['timestamp'] for item in a.get('pending_baseline_candidates',())]
        record['provisional_reference_timestamps']=[item['timestamp'] for item in a.get('provisional_reference_frames',())]
        assignment = recording_assignment(a)
        if (self.simplified_trigger and record.get('jewel_id') is None
                and ((record.get('stone_appearance_candidate') is None and record.get('current_pickup_candidate') is None)
                     or record.get('ownership_conflict'))):
            assignment.update(recording_assignment='UNASSIGNED', recording_candidate_id=None,
                              identity_status='UNASSIGNED')
        record.update(assignment)
        photo_id=record.get('jewel_id') if record.get('jewel_id') is not None else record.get('recording_candidate_id')
        jewel_image=self.jewels.get(photo_id,{}).get('image')
        record['recording_jewel_image']=jewel_image or a.get('pickup_image')
        record['recording_jewel_image_source']='JEWEL_CROP' if jewel_image else 'GRIP_TRIGGER_FALLBACK'
        record['clear_stone_image']=a.get('clear_stone_image')
        record['clear_stone_timestamp']=a.get('clear_stone_timestamp')
        record['rub_photo_label']='Rub mark not confirmed' if a.get('mask') is None else 'Confirmed rubbed mark'
        record['rub_photo_source']=('VERIFIED_MASK' if a.get('mask') is not None else
                                    'CLEAR_STONE_FALLBACK' if a.get('clear_stone_image') else 'CONTACT_PHOTO')
        if record['recording_assignment']=='PROVISIONAL':
            record['recording_assignment_note']='Single pickup candidate only; jewel identity remains unconfirmed.'
        detected_at = a.get('possible_acid_first_at')
        monitoring = a.get('acid_check_started_at')
        last_scan = a.get('last_live_acid_scan_at')
        if a.get('acid_onset') is not None:
            acid_status = 'CONFIRMED'
        elif detected_at is not None:
            acid_status = 'DETECTED_UNVERIFIED'
        elif (a.get('close_reason') == 'INACTIVITY_TIMEOUT' and monitoring is not None
                and last_scan is not None and last_scan >= monitoring):
            acid_status = 'NOT_DETECTED'
        else:
            acid_status = 'CHECK_INCOMPLETE'
        record.update(cycle_id=a['id'],revision=a.get('version'),prediction=None, acid_status=acid_status,
                      acid_check_started_at=monitoring, last_live_acid_scan_at=last_scan,
                      possible_acid_first_at=detected_at, record_path=str(a['directory']/'manifest.json'),
                      detector_bbox=list(a['detector_bbox']) if a.get('detector_bbox') else None,
                      actual_label=None, schema='jewel_continuous_prediction_v1',
                      alignment_mode='tracked_corners_limited_motion_assumption',
                      decision_deadline=a.get('decision_deadline'), mask_completed_at=a.get('mask_completed_at'))
        record['test_attempt_id'] = a['id']
        record['backup']=copy.deepcopy(a.get('backup'))
        record['performance_timings']=a.setdefault('performance_timings',{})
        record['evidence_source']=a.get('evidence_source','LIVE_OR_EXISTING_RECOVERY')
        record['evidence_processing_mode'] = self.evidence_mode
        backup=a.get('backup') or {}
        record['rub_evidence_source']=backup.get('rub',{}).get('source',
            'RECORDED_MODEL_RECOVERY' if a.get('mask_status')=='RECOVERED_FROM_CLIP' else 'LIVE_DETECTION' if a.get('mask') is not None else 'UNVERIFIED')
        record['acid_evidence_source']=backup.get('acid',{}).get('source',
            'RECORDED_MODEL_RECOVERY' if a.get('acid_recovered') else 'LIVE_DETECTION' if a.get('acid_onset') is not None else 'UNVERIFIED')
        record['acid_detector_input'] = 'PADDED_STONE_CROP'
        if self.geometry_manager is not None:
            record['stone_initialization']=dict(initial=a.get('initial_geometry'),latest=a.get('geometry_status'),
                alignment_status='INVALIDATED_BY_MOVEMENT' if a.get('geometry_invalidated_at') else 'INDEPENDENT_EVIDENCE_CHECKS',
                events=[dict(event) for event in self.geometry_manager.events if event['timestamp']<=(a.get('finished') or max(self.last_ts,a['started']))],
                invalidated=a.get('invalidated_geometry',[]))
            record['possible_acid_events']=copy.deepcopy(a.get('possible_acid_events',[]))
            record['geometry_verification']='UNVERIFIED_MOVEMENT' if a.get('geometry_invalidated_at') else 'INDEPENDENT_VERIFICATION_REQUIRED'
            record['alignment_mode']=('INVALIDATED_GEOMETRY_REVISION' if a.get('geometry_invalidated_at') else
                'PERSISTENT_MODEL_CORNERS_LIMITED_MOTION' if (a.get('geometry_status') or {}).get('geometry')=='VALIDATED_CORNERS' else
                'PROVISIONAL_LOCALIZATION_NO_PRECISE_ALIGNMENT')
        record['issues'] = list(record.get('issues', []))
        multi_active = a.get('multi_region') is not None and a['multi_region'].mode == 'Multi-Region Logic'
        record['baseline_hand_check'] = (dict(status='PER_ACID_TEST',mode='REGION_HAND_LANDMARKS')
                                         if multi_active else self._baseline_quality(a,wait=True))
        if not multi_active and self.baseline_hands is not None and record['baseline_hand_check']['status'] != 'USABLE_COMPARISON':
            note = 'Baseline unavailable or obstructed — classification unavailable; available recordings retained for review.'
            if note not in record['issues']:record['issues'].append(note)
        record['acid_detection_confidence'] = ACID_DETECTION_CONFIDENCE
        record['acid_stone_padding'] = ACID_STONE_PADDING
        record['rubbed_region_kind'] = vars(self.models).get('mark_evidence_kind',
            getattr(type(self.models), 'mark_evidence_kind', 'SEGMENTATION'))
        if self.detector is not None and isinstance(getattr(self.detector,'path',None),Path):
            record['acid_detector_model']=str(self.detector.path)
            record['acid_detector_backend']=('ONNX Runtime CPU' if self.detector.path.suffix=='.onnx'
                                             else 'OpenVINO CPU INT8 segmentation')
            record['acid_detector_sha256']=getattr(self.detector,'model_sha256',None)
            record['acid_detector_class_names']=getattr(self.detector,'names',None)
        model_path = vars(self.models).get('rub_model_path')
        if model_path is not None:
            record['rubbed_model'] = str(model_path)
        record['capture_complete'] = a['acid_onset'] is not None and a['finished'] >= a['acid_onset']+4.99
        gate = a.get('fresh_gate')
        record['fresh_acid_rejections'] = list(gate.rejections) if gate else []
        return record

    def _recover_acid_area(self, a, onset, end):
        """Bounded finalizer work; never arms capture or runs on the camera loop."""
        area = a.get('acid_area')
        gate = a.get('fresh_gate')
        quad = self._quad_at(a, onset)
        if area is None and gate is not None and gate.baseline is not None and quad is not None:
            area = a['acid_area'] = AcidAreaMeasurement(gate.baseline, gate.old_mask,
                onset, dict(bbox=a['detector_bbox']), quad)
        if area is None or np.any(area.mask) or self.detector is None or self._acid_cancelled(a['id']):
            return area
        # Replay with a fresh measurement object so older recorded timestamps
        # cannot be rejected by a partially sampled live object's last_ts.
        area = AcidAreaMeasurement(area.baseline, area.old_mask,
            onset, dict(bbox=a['detector_bbox']), quad)
        entries = self.journal.between(onset, min(end, onset+5), fps=3)
        indices = np.unique(np.linspace(0, len(entries)-1, min(8, len(entries)), dtype=int))
        for index in indices:
            if self._acid_cancelled(a['id']):break
            entry = entries[index]
            ts = entry['timestamp']
            current = self._quad_at(a, ts)
            if current is None or not self._pose_known(a, ts):
                continue
            frame = self.journal.read(entry)
            if surface_covered(frame, box_of(current)):
                continue
            try:
                found = self._replay_acid(a,frame,ts,box_of(current),a.get('_recovery_budget') or RecoveryBudget(self.recovery_mode))
                if found is None:continue
            except Exception as exc:
                a['issues'].append('Acid-area recovery unavailable: '+str(exc))
                break
            area.observe(frame, current, found, ts)
        a['acid_area'] = area
        return area

    def _classification_crop(self,a,onset,end):
        existing=a.get('classification_crop')
        if (existing is not None and existing.best is not None
                and existing.best['timestamp']<=end):return existing
        gate=a.get('fresh_gate')
        baseline=gate.baseline if gate is not None else None
        if baseline is None and a.get('return_frame') is not None:
            quad=self._quad_at(a,a.get('returned') or onset)
            if quad is not None:baseline=normalized(a['return_frame'],quad)
        target=(cv2.resize(a['mask']['new_mask'],(256,256),interpolation=cv2.INTER_NEAREST)
                if a.get('mask') is not None else None)
        verifier=ClassificationCrop(baseline,target)
        entries=self.journal.between(onset,min(end,onset+5),fps=5)
        indices=np.unique(np.linspace(0,len(entries)-1,min(25,len(entries)),dtype=int))
        for index in indices:
            if self.detector is None or self._acid_cancelled(a['id']):break
            entry=entries[index];ts=entry['timestamp'];quad=self._quad_at(a,ts)
            if quad is None:continue
            frame=self.journal.read(entry)
            clear=self._pose_known(a,ts) and not surface_covered(frame,box_of(quad))
            if not clear:
                verifier.observe(frame,quad,[],ts,False);continue
            found=self._replay_acid(a,frame,ts,box_of(quad),a.get('_recovery_budget') or RecoveryBudget(self.recovery_mode))
            if found is not None:verifier.observe(frame,quad,found,ts)
        return verifier

    def _multi_rub_overview(self,a):
        """Display available source observations independently of acid results."""
        context=dict(contact_status='CONFIRMED_LIVE' if a.get('live_rub') else 'NOT_CONFIRMED',
                     mask_status=a.get('mask_evidence_status','NOT_ESTABLISHED'),missing=[])
        if a.get('rub_image_retention_errors'):context['errors']=list(a['rub_image_retention_errors'])
        reference=a.get('reference')
        source=next((a[k] for k in ('mask','unverified_mask','mask_candidate','rejected_mask')
                     if a.get(k) is not None and a[k].get('frame') is not None),None)
        def save(name,frame,quad,timestamp):
            if frame is None or quad is None:
                context['missing'].append(name.upper()+'_IMAGE_UNAVAILABLE');return
            try:
                context[name+'_image']=self._picture(a['directory'],'rubbing_'+name,normalized(frame,quad))
                context[name+'_at']=timestamp
            except (OSError,cv2.error) as exc:context.setdefault('errors',[]).append(str(exc))
        if reference is not None:
            save('reference',reference.frame,reference.quad,reference.timestamp)
            first=getattr(a['multi_region'],'first_contact_at',None)
            context['reference_status']=('PRE_CONTACT_REFERENCE' if first is not None and reference.timestamp<first
                else 'REFERENCE_TIMING_UNVERIFIED')
        else:context['missing'].append('REFERENCE_IMAGE_UNAVAILABLE')
        if source is not None:save('after',source.get('frame'),source.get('quad'),source.get('timestamp'))
        else:context['missing'].append('AFTER_RUB_IMAGE_UNAVAILABLE')
        contact=a.get('contact') or {}
        save('contact',contact.get('frame'),self._quad_at(a,contact['timestamp']) if contact.get('timestamp') is not None else None,
             contact.get('timestamp'))
        return context

    def _classifier_idle(self):
        if (self.active is not None or self.unverified_pickup is not None
                or self.box_attempt_pending or self.final_pending
                or self.acid_job is not None or self.area_job is not None
                or self.last_process_cpu is None):
            return False
        resources = getattr(self, 'resources', None)
        return resources is not None and resources.classification_headroom(self.last_process_cpu)

    def _submit_reaction_record(self, record, jobs):
        queue = getattr(self, 'deferred_classification', None)
        if jobs and queue is not None:
            try:
                queue.submit(record, jobs)
                self._performance_log('reaction_classification_queued', {
                    'cycle_id': record['cycle_id'], 'jewel_id': record.get('jewel_id'),
                    'tests': len(jobs), 'logged_at': time.time(),
                })
                return
            except (OSError, ValueError) as exc:
                self.finalization_errors.append(str(exc))
                record['issues'].append('Could not queue material classification: ' + str(exc))
                record['classification_status'] = 'ERROR'
        self._commit(record)

    def _save(self, a):
        # Allow the independent recorder to persist the newest queued evidence.
        self.journal.flush_through(a['finished'])
        self._limit_handoff_evidence(a)
        a['_recovery_budget'] = RecoveryBudget('Live Observations Only' if self.evidence_mode == 'Live Only — No Recorded Inference' else self.recovery_mode)
        a['_finalization_started'] = time.perf_counter()
        a['_cpu_started'] = time.process_time()
        pending_classifications = []
        deferred = getattr(self, 'deferred_classification', None) is not None
        compare_prediction = {}

        def infer_reaction(triplet, summary_ms):
            if getattr(a.get('multi_region'), 'mode', None) != 'Compare Only':
                return predict_prepared(self, self.classifier, triplet, summary_ms)
            key = triplet.tobytes()
            if key not in compare_prediction:
                result = predict_prepared(self, self.classifier, triplet, summary_ms)
                compare_prediction[key] = result
                return result
            return dict(compare_prediction[key], inference_calls=0, inference_ms=0,
                        inference_caller_cpu_ms=0, preprocessing_ms=summary_ms,
                        classification_reused=True)
        if a.get('multi_region') is not None:
            self._multi_drain(a, wait=True, live=False)
            session = a['multi_region']
            session.close(a['finished'])
            if self._independent(a):
                a['multi_region_result'] = self._reaction_worker().finish(a)
            else:
                a['multi_region_result'] = session.classify(
                    self.journal, self.classifier, self._picture, a['directory'],
                    defer=pending_classifications if deferred else None, infer=infer_reaction)
            session.export_rub_evidence(self._picture,a['directory'])
            a['multi_region_result']=session.snapshot(a['finished'])
            if session.mode == 'Multi-Region Logic':
                record = self._record(a)
                record['multi_region'] = a['multi_region_result']
                record['schema'] = 'jewel_multi_region_prediction_v1'
                record['sop_review_status'] = 'REVIEW_REQUIRED'
                record['classification_status'] = record['multi_region']['result_status']
                record['acid_status'] = 'MULTI_REGION'
                record['rubbing_contact_status']='CONFIRMED_LIVE' if a.get('live_rub') else 'NOT_CONFIRMED'
                record['rubbing_verified']=bool((a.get('contact') or {}).get('confirmed'))
                record['rubbing_evidence']=self._multi_rub_overview(a)
                errors=[rub['evidence']['errors'] for rub in session.regions if rub.get('evidence',{}).get('errors')]
                if record['rubbing_evidence'].get('errors'):errors.append(record['rubbing_evidence']['errors'])
                if errors:
                    record['rub_evidence_export_failed']=True
                    record['issues'].append('Rubbing evidence export failed; source recordings retained for review: '+str(errors))
                record['capture_complete'] = bool(session.tests) and not record['multi_region']['untested_rub_ids'] and all(
                    t['classification_status']=='COMPLETE' for t in session.tests if not t.get('merged_into'))
                record['rubbing_clip'] = self.journal.clip(a['started']-4,a['finished'],a['directory']/'jewel_activity.avi')
                # One activity clip is shared by all test records.
                record['acid_clip'] = record['rubbing_clip']
                self._attach_processing_metrics(a,record)
                self._submit_reaction_record(record, pending_classifications)
                return
        a.setdefault('performance_timings',{})
        recovery_started=time.perf_counter()
        start, end = a['started'], a['finished']
        if not self._acid_cancelled(a['id']):
            self._resolve_transient_acid_candidates(a)
        candidate_roi=a.get('baseline_candidate_roi')
        if a.get('nonblocking_reference') and not a.get('validated_baseline') and a.get('acid_onset') is None:
            bbox, quad = candidate_roi[1:] if candidate_roi is not None else (None, None)
            self._promote_live_comparison(a, bbox, quad, boundary=end)
            if not a.get('validated_baseline'):
                self._recover_baseline_frames(a)
                self._promote_live_comparison(a, bbox, quad, boundary=end)
            if self.baseline_hands is not None:
                self._mark_baseline_unverified(a, 'NO_VALIDATED_DRY_COMPARISON')
        if (a.get('nonblocking_reference') and not a.get('validated_baseline')
                and candidate_roi is not None and not self._acid_cancelled(a['id'])):
            observed,bbox,quad=candidate_roi
            self._handoff_recorded_baseline(a,dict(baseline_timestamp=a.get('baseline_at'),
                                                 timestamp=observed,bbox=bbox,quad=quad))
        if a.get('baseline_at') is None and self._first_acid_candidate(a) is not None and not self._acid_cancelled(a['id']):
            self._restore_missing_baseline(a)
        if (a['acid_onset'] is None and surface_ready_at(a) is not None and self.detector is not None
                and a.get('fresh_gate') is not None and not self._acid_cancelled(a['id'])
                and a.get('close_reason')!='NEXT_JEWEL_PICKUP'):
            if not a.get('acid_baseline_checked'):
                quad = self._quad_at(a, surface_ready_at(a))
                if quad is not None and a.get('return_frame') is not None:
                    baseline_found = self._replay_acid(a,a['return_frame'],surface_ready_at(a),box_of(quad),a['_recovery_budget'])
                    # Match live handling: baseline boxes are observations only.
                    if baseline_found is not None:
                        a['baseline_acid_detections'] = baseline_found
                        a['acid_baseline_checked'] = True
            recovery = dict(a, fresh_gate=a['fresh_gate'].fork())
            # The active search is cancelled at stop; this bounded export uses
            # its own cancellation token and uses the same detector/clear-patch checks as live capture.
            recovery['stop_search'] = threading.Event()
            observed, best, _, rejected = self._search_recording(recovery, surface_ready_at(a), end, audit_attempt=a)
            a['fresh_gate'].rejections.extend(rejected)
            if best is not None and not self._acid_cancelled(a['id']):
                self._adopt_recovered_baseline(a,best)
                a['acid_onset'], a['detector_bbox'] = observed, best['bbox']
                a['acid_recovered'] = True
                a['acid_source_frame']=best.get('source_frame')
                self._retain_confirmed_region(a,best,observed)
                for key in ('application_candidate_at','application_verified_at','application_timing_status',
                            'application_verification','clear_patch_frames'):
                    a[key] = best.get(key)
                if best.get('candidate_events') is not None:
                    a['acid_candidate_events'] = best['candidate_events']
                a['fresh_acid_status'] = 'ACID_CONFIRMED_FRESHNESS_ADVISORY'
                a['fresh_acid_evidence'] = {key: best.get(key) for key in ('freshness', 'fresh_changed_fraction',
                    'application_verification','clear_patch_frames')}
                self._note_previous_acid_overlap(a,best)
        a['performance_timings']['acid_verification_seconds']=time.perf_counter()-recovery_started
        rubbing_started=time.perf_counter()
        onset = a['acid_onset']
        mask_cutoff = a.get('application_candidate_at')
        if mask_cutoff is None:
            mask_cutoff = onset
        if onset is not None and a.get('mask') is not None and a['mask']['timestamp'] >= mask_cutoff:
            a['mask'],a['mask_status']=None,'UNCONFIRMED'
            a['mask_evidence_status']='REJECTED_ACID_OVERLAP'
            a['mask_reason']='Mask frame overlaps possible acid application; searching earlier recorded frames.'
        if a.get('application_timing_status') == 'ONSET_OBSCURED_USING_FIRST_CLEAR_PATCH':
            a['issues'].append('Application onset was obscured or moving; reaction timing starts at the first supported clear patch, not an unverified tool detection.')
        verifier = a.get('application_verifier')
        if onset is None and verifier is not None and verifier.pending:
            a['fresh_acid_status'] = 'CLEAR_PATCH_NOT_CONFIRMED'
            reasons = sorted({c['reason'] for c in verifier.pending})
            a['issues'].append('Acid candidates remained unverified: '+', '.join(reasons)+'. Applicator/hand visibility and patch persistence are visual checks only.')
        rub_end = a.get('activity_finished', end)
        rubbing_attempt = dict(a, finished=rub_end) if rub_end < end else a
        contact=recover_contact(self.journal,rubbing_attempt,self.rub_observer,self._picture,
            observation_lookup=(lambda ts,frame,stone:self._gold_contact_from_live(a,ts,frame,stone))
                               if self.recovery_mode!=RECOVERY_MODES[1] else None,
            budget=a['_recovery_budget'],
            allow_replay=self.evidence_mode != 'Live Only — No Recorded Inference')
        recovered_region=contact.pop('_contact_region',None)
        if recovered_region is not None and not a['live_rub']:
            a['contact_region']=recovered_region if a.get('contact_region') is None else a['contact_region']|recovered_region
        if contact['rubbing_verified']:
            a['rubbing_status']='CONFIRMED_LIVE' if a['live_rub'] else 'RUBBING_RECOVERED_FROM_CLIP'
        # Mark recovery obeys the same persistence and contact constraints as live.
        if (self.evidence_mode != 'Live Only — No Recorded Inference'
                and a['mask'] is None and a['reference'] is not None and not a.get('reference_alignment_uncertain')):
            until=mask_cutoff-.05 if onset is not None else rub_end
            entries=self.journal.between(a['returned'] or start,until,fps=5)
            indices=np.unique(np.linspace(0,len(entries)-1,min(4,len(entries)),dtype=int))
            candidates=[c for c in (a.get('unverified_mask'),a.get('rejected_mask')) if c is not None and c['timestamp']<until]
            for index in indices:
                entry=entries[index]
                try:
                    ts=entry['timestamp']
                    quad=self._quad_at(a,ts)
                    key=(a['id'],ts,a['reference'].timestamp,np.asarray(quad,np.float32).tobytes())
                    cached=(a.get('_saved_mark_observations',{}).get(key) or self.mark_observations.get(key)
                            if self.recovery_mode!=RECOVERY_MODES[1] else None)
                    source_key=(a['id'],ts)
                    cached_mask=(a.get('_saved_raw_mark_observations',{}).get(source_key) or
                                 self.raw_mark_observations.get(source_key)
                                 if self.recovery_mode!=RECOVERY_MODES[1] else None)
                    if cached is not None:
                        a['_recovery_budget'].reuse('mark')
                        result=dict(cached)
                        if result['status']=='NEW_RUB':
                            frame=self.journal.read(entry)
                            result['frame']=frame
                            result['roi_mask']=project_mask(result['new_mask'],frame.shape,result['frame_to_reference'])
                            result['display_roi_mask']=project_mask(result['display_mask_reference'],frame.shape,result['frame_to_reference'])
                            result['photo']=draw_acid_roi(frame.copy(),result['display_roi_mask'])
                    elif quad is not None and cached_mask is not None:
                        a['_recovery_budget'].reuse('mark')
                        shape,packed,boxes=cached_mask
                        frame=self.journal.read(entry)
                        marks=np.unpackbits(packed,count=shape[0]*shape[1]).reshape(shape)*255
                        result=a['reference'].after(self.models,frame,ts,quad,observe_marks=lambda:(marks,boxes))
                    elif quad is not None and a['_recovery_budget'].allow('mark'):
                        result=a['reference'].after(self.models,self.journal.read(entry),ts,quad)
                    else:
                        continue
                    if result['status']=='NEW_RUB':candidates.append(result)
                    else:a['mask_reason']=evidence_reason(result['message'])
                except Exception as exc:a['mask_reason']=evidence_reason(exc)
            for candidate in candidates:
                candidate['clear_frames']=[]
                later=[e for e in entries if e['timestamp']>=candidate['timestamp']][:8]
                for entry in later:
                    quad=self._quad_at(a,entry['timestamp'])
                    if quad is None or not self._pose_known(a,entry['timestamp']):continue
                    state,reason=self._validate_rubbed_mark(a,candidate,self.journal.read(entry),quad,
                                                           entry['timestamp'],a.get('placement'))
                    a['mask_evidence_status'],a['mask_reason']=state,reason
                    if state=='VERIFIED':
                        a['mask'],a['mask_status']=candidate,'RECOVERED_FROM_CLIP'
                        a['mask_completed_at']=entry['timestamp']
                        break
                    if state.startswith('REJECTED'):
                        candidate['validation_state'],candidate['validation_reason']=state,reason
                        a['rejected_mask']=candidate
                        break
                    if state.startswith('UNVERIFIED'):
                        candidate['validation_state'],candidate['validation_reason']=state,reason
                        a['unverified_mask']=candidate
                if a['mask'] is not None:break
        if a['mask'] is None and a.get('mask_evidence_status')=='CHECKING':
            if a.get('unverified_mask') is not None:
                a['mask_evidence_status']='UNVERIFIED_CONTACT_LOCATION'
                a['mask_reason']='Persistent new-looking mark has no verified jewellery-contact location.'
            elif a.get('rejected_mask') is not None:
                a['mask_evidence_status']=a['rejected_mask'].get('validation_state','REJECTED')
                a['mask_reason']=a['rejected_mask'].get('validation_reason','Rejected mark candidate.')
            else:
                a['mask_evidence_status']='NOT_ESTABLISHED'
                a['mask_reason']='Insufficient independent clear frames before acid/session end.'
        a['performance_timings']['rubbing_verification_seconds']=time.perf_counter()-rubbing_started
        a['performance_timings']['existing_recovery_seconds']=time.perf_counter()-recovery_started
        self._confirm_recorded_transfer(a)
        if onset is not None:
            outdated=[note for note in a['issues'] if note.startswith('Acid not confirmed after genuine SOP inactivity.')]
            if outdated:
                a.setdefault('workflow_history_notes',[]).extend(outdated)
                a['issues']=[note for note in a['issues'] if note not in outdated]
        self._repair_classification_baseline(a)
        record = self._record(a)
        a['saved_record'] = record
        if a['reference'] is not None:
            saved_reference=None if self.retention_policy.simple_output else getattr(a['reference'], 'image_path', None)
            record['before_image'] = saved_reference or self._picture(
                a['directory'], 'before_stone', self._stone_picture(a['reference'].frame, a['reference'].quad))
            record['before_timestamp'] = a['reference'].timestamp
            record['before_status'] = a['reference'].before['status']
        else:
            record['before_status'] = 'NOT_CAPTURED'
            record['issues'].append('A clear before-stone reference was not captured before rubbing.')
        if a['mask'] is not None:
            record['rub_display_kind']=a['mask'].get('rub_display_kind','DETECTION_RECTANGLE')
            record['rub_detection_boxes']=a['mask'].get('rub_detection_boxes',[])
            record['mask_timestamp']=a['mask'].get('photo_timestamp',a['mask']['timestamp'])
            quad=a['mask'].get('photo_quad',a['mask']['quad'])
            picture=a['mask']['photo'].copy()
            record['mask_image']=self._picture(a['directory'],'new_rub',self._stone_picture(picture,quad))
            cv2.imwrite(str(a['directory']/'new_rub_mask.png'), a['mask']['roi_mask'])
        else:
            a['issues'].append('New rubbed mask could not be confirmed: '+a['mask_reason'])
        record.update(contact)
        if contact.get('rubbing_return_precedes_contact'):
            a['issues'].append('Tracking reported return before the saved live contact; the rubbing evidence interval includes that later pre-acid contact.')
        if not contact['rubbing_verified']:
            a['issues'].append(contact['rubbing_contact_reason'])
        candidate=a.get('rejected_mask') or a.get('unverified_mask')
        if candidate is not None and a['mask'] is None:
            photo=candidate.get('photo')
            if photo is not None:
                quad=candidate.get('photo_quad',candidate['quad'])
                picture=photo.copy()
                record['candidate_mask_timestamp']=candidate.get('photo_timestamp',candidate['timestamp'])
                record['candidate_mask_image']=self._picture(a['directory'],'unverified_mark_candidate',
                    self._stone_picture(picture,quad))
        contact_end=contact['rubbing_evidence_interval'][1]
        pre_roll = 4 if a.get('recording_trigger') else 1
        clip_end = max(a['returned'] or rub_end, contact_end)
        record['rubbing_clip'] = self.journal.clip(start-pre_roll, clip_end, a['directory']/'pickup_rubbing_return.avi')
        if onset is not None:
            reaction_end = min(onset+5, end)
            record['acid_status'] = ('RECOVERED_FROM_CLIP' if a.get('acid_recovered') else
                'VERIFIED_LIVE_PERSISTENT_PATCH' if a.get('application_verification') else 'DETECTED_LIVE_ONE_HIT')
            record['acid_clip'] = self.journal.clip(onset-2, min(onset+5, end), a['directory']/'acid_2s_before_5s_after.avi')
            source = a.get('acid_source_frame')
            if source is None:
                source = a.get('return_frame')
            if source is None and a.get('reference') is not None:
                source = a['reference'].frame
            if source is None:
                source = cv2.imread(a['pickup_image'])
            h, w = source.shape[:2]
            area = self._recover_acid_area(a, onset, reaction_end)
            measured = area is not None and np.any(area.mask)
            onset_quad = self._quad_at(a, onset)
            record['acid_visual_overlay']='DISABLED_UNMASKED_SOURCE'
            record['acid_area_status'] = 'ESTIMATED_PERSISTENT_VISUAL_ACID_AREA' if measured else 'AREA_UNAVAILABLE'
            record['acid_area_samples'] = area.samples if area is not None else 0
            record['acid_area_rejections'] = dict(area.rejections) if area is not None else {}
            record['acid_area_updated_at'] = area.updated_at if measured else None
            area_box = (region_box(area.mask, onset_quad, source.shape[:2])
                        if measured and onset_quad is not None and source is not None else None)
            record['acid_area_bbox'] = list(area_box) if area_box else None
            # Classifier input stays identical to the legacy AcidSequence.
            # The independently measured area is only visual audit evidence.
            confirmed=a.get('confirmed_classification_region')
            # A confirmed source box belongs to this cycle permanently. Later
            # detector-pair observations are advisory and cannot replace it.
            crop_check=(a.get('classification_crop') or ClassificationCrop(None)) if confirmed else self._classification_crop(a,onset,reaction_end)
            verified_crop=confirmed or crop_check.best
            record['classification_roi_status']=('CONFIRMED_APPLICATION_DETECTOR_BOX' if confirmed else
                'VERIFIED_FULL_FRAME_DETECTOR_PAIR' if verified_crop else 'UNVERIFIED_APPLICATION_REGION')
            record['classification_roi_checks']=crop_check.checks
            record['classification_advisory_status']=('DETECTOR_PAIR_OBSERVED' if crop_check.best else
                'SEARCH_CANCELLED_AFTER_NEXT_PICKUP' if self._acid_cancelled(a['id']) else 'NO_ADDITIONAL_PAIR_OBTAINED')
            record['classification_detector_input']=('RECORDED_VERIFIED_REGION' if a.get('backup',{}).get('acid') else 'FULL_CAMERA_FRAME')
            source_quad=a.get('acid_source_quad')
            if source_quad is None:source_quad=onset_quad
            if verified_crop:
                source_quad=np.asarray(verified_crop['quad'],np.float32)
                detector_box=verified_crop['bbox']
                record['classification_detector_timestamp']=verified_crop['timestamp']
            else:
                detector_box=a['detector_bbox']
                a['issues'].append('No retained confirmed application box or verified detector pair was available; classification could not select a supported crop.')
            record['classification_detector_bbox']=list(detector_box)
            box = pad_bbox(detector_box,.45,w,h)
            rub = cv2.resize(a['mask']['new_mask'], (256,256), interpolation=cv2.INTER_NEAREST) if a['mask'] is not None else None
            record.update(compare_area(area.mask if measured else None, rub))
            if not measured:
                a['issues'].append('Application confirmed, but the acid area could not be measured in successive clear frames; location comparison unavailable. Reaction crop uses the initial detector box.')
            elif record['acid_target_status'] in ('ACID_AT_DIFFERENT_LOCATION','ACID_PARTIALLY_OVERLAPS_NEW_RUB'):
                a['issues'].append('Estimated persistent acid footprint '+('does not overlap' if record['acid_target_status']=='ACID_AT_DIFFERENT_LOCATION' else 'partially overlaps')+' the new rubbed mask; this is not a chemical boundary measurement.')
            if measured:
                record['acid_area_mask'] = self._picture(a['directory'], 'acid_area_stone_relative', area.mask)
            onset_quad = self._quad_at(a, onset)
            reaction_times=[]
            training_frame_times = []
            rejected_reaction=[]
            decode_ms = decode_cpu_ms = 0.0
            def frames(lo, hi, verify_reaction=False, fps=5, limit=None, verify_baseline=False):
                nonlocal decode_ms, decode_cpu_ms
                result = []
                selected_times = []
                entries=self.journal.between(lo,hi,fps=fps)
                if limit is not None:entries=entries[-limit:]
                for entry in entries:
                    read_started, read_cpu = time.perf_counter(), time.thread_time()
                    frame = self.journal.read(entry)
                    decode_ms += (time.perf_counter() - read_started) * 1000
                    decode_cpu_ms += (time.thread_time() - read_cpu) * 1000
                    quad=self._quad_at(a,entry['timestamp'])
                    if verify_baseline:
                        source=entry['timestamp']
                        if (timing_rejection(a,source,self._first_acid_candidate(a))
                                or quad is None or source_quad is None):
                            continue
                        check=(self.baseline_hands.request(frame,quad,source)
                               if self.baseline_hands is not None else None)
                        hand_check=(lambda region,timestamp: self.baseline_hands.reason(check,region,wait=True)) if self.baseline_hands is not None else None
                        support=acid_roi_support(footprint(detector_box,source_quad))
                        if hand_check is not None and hand_check(support,source) is not None:
                            continue
                        if a.get('nonblocking_reference') and check is not None:
                            if comparison_obstruction(normalized(frame,quad),check.result(),support) is not None:
                                continue
                    crop = extract_crop(frame,box,source_quad,quad)
                    if verify_reaction:
                        known=self._pose_known(a,entry['timestamp'])
                        covered=(not crop.size or reaction_region_covered(frame,detector_box,source_quad,quad,True,
                            baseline=a['fresh_gate'].baseline if a.get('fresh_gate') is not None else None))
                        if not known or covered:
                            rejected_reaction.append(dict(timestamp=entry['timestamp'],
                                reason='REACTION_GEOMETRY_UNCERTAIN' if not known else 'REACTION_REGION_COVERED'))
                            continue
                        reaction_times.append(entry['timestamp'])
                    if crop.size:
                        result.append(crop.copy())
                        selected_times.append(entry['timestamp'])
                training_frame_times.append(selected_times)
                return result
            baseline_start=a.get('baseline_at')
            if baseline_start is None:
                baseline_start=a.get('returned') if a.get('returned') is not None else onset-2
            baseline_end=min(baseline_start+2,a.get('application_candidate_at') or onset,
                             self._first_acid_candidate(a) or onset,onset)
            baseline = frames(baseline_start,baseline_end-.001,limit=20,verify_baseline=True)
            # A recorded gap must not discard a previously validated real anchor.
            anchor=a.get('return_frame')
            if (not baseline and anchor is not None and source_quad is not None
                    and a.get('return_frame_timestamp')==baseline_start and baseline_start<baseline_end):
                anchor_quad=self._quad_at(a,baseline_start)
                if (anchor_quad is not None and not timing_rejection(a,baseline_start,self._first_acid_candidate(a))
                        and self._baseline_quality(a,wait=True)['status']=='USABLE_COMPARISON'):
                    baseline=[extract_crop(anchor,box,source_quad,anchor_quad)]
                    training_frame_times[0]=[baseline_start]
            baseline,training_frame_times[0],capture=lock_baseline(
                baseline,training_frame_times[0],cutoff=baseline_end,window_start=baseline_start)
            record.update(capture)
            transition = frames(baseline_end,onset,fps=15,limit=225)
            if not transition and a.get('acid_source_frame') is not None:
                source=a['acid_source_frame']
                transition=[extract_crop(source,box,source_quad,a.get('acid_source_quad'))]
                training_frame_times[1] = [onset]
            observation = frames(onset, reaction_end,verify_reaction=True)
            record['performance_timings'].update(classification_decode_ms=decode_ms, classification_decode_caller_cpu_ms=decode_cpu_ms)
            record['frame_counts'] = dict(baseline=len(baseline), application=len(transition), reaction=len(observation))
            record['reaction_bbox'] = list(box)
            record['reaction_crop_alignment'] = 'verified_detector_box_with_stone_motion_alignment'
            record['classification_roi_source']='DETECTOR_BOX_PLUS_45_PERCENT_PADDING'
            record['classification_baseline_window']=[baseline_start,baseline_end]
            record['available_baseline_seconds']=capture['baseline_capture_available_seconds']
            record['reaction_observation_end']=reaction_end
            record['reaction_visibility_scope']='ACID_DETECTOR_ROI_WITH_MARGIN'
            record['reaction_roi_margin']=ACID_ROI_MARGIN
            record['reaction_clock_mode']='CONTINUOUS_FROM_FIRST_CONFIRMED_CLEAR_PATCH'
            record['classification_transition_window']=[baseline_end,onset]
            record['classification_capture_fps']=5
            record['classification_transition_fps']=15
            record['acid_window_mode'] = '2s_before_first_detection_5s_after_source_timestamp'
            times=reaction_times
            record['reaction_rejected_frames']=rejected_reaction
            gaps=[b-a for a,b in zip(times,times[1:])]
            complete=(not rejected_reaction and len(times)>=10 and times[0]-onset<=.35 and reaction_end-times[-1]<=.35
                      and max(gaps,default=0)<=.6 and reaction_end>=onset+4.9)
            record['reaction_coverage_status']='COMPLETE' if complete else 'PARTIAL'
            typical=float(np.median(gaps)) if gaps else .2
            missing=sum(max(0,g-typical) for g in gaps if g>.6)
            span=times[-1]-times[0]+typical-missing if times else 0
            if times:
                span-=sum(typical for e in rejected_reaction if times[0]<e['timestamp']<times[-1])
            record['usable_reaction_seconds']=max(0.,min(reaction_end-onset,span))
            if not complete:
                a['issues'].append('Reaction recording incomplete: insufficient duration/frames or a source-frame gap; no material prediction generated.')
            if rejected_reaction:
                a['issues'].append(f'{len(rejected_reaction)} saved reaction frames were excluded for coverage or uncertain stone geometry; see reaction_rejected_frames in the manifest.')
            if reaction_end < onset+4.9:
                a['issues'].append(f'Only {max(0., reaction_end-onset):.2f} seconds of reaction evidence available before session end.')
            if baseline_end-baseline_start<1.9:
                a['issues'].append('Acid/application candidate appeared before the two-second baseline finished; only available pre-application baseline frames were used.')
            if baseline:
                record['baseline_image'] = self._picture(a['directory'], 'baseline', baseline[-1])
            if observation:
                if verified_crop:
                    record['reaction_first_image']=self._picture(a['directory'],'reaction_first',observation[0])
                if times:
                    record['reaction_first_timestamp']=times[0]
                    record['reaction_last_timestamp']=times[-1]
                if verified_crop:
                    record['acid_image'] = self._picture(a['directory'], 'acid_reaction', observation[-1])
            detection_frames = self.journal.between(onset-.15,onset+.15)
            detection=a.get('acid_source_frame')
            detection_ts=onset
            if detection is not None:
                record['acid_confirmation_source_frame']=self._picture(a['directory'],'acid_confirmation_source',detection)
            if measured:
                detection=area.source_frame
                detection_ts=area.updated_at
            if detection is None and detection_frames:
                entry=min(detection_frames,key=lambda e:abs(e['timestamp']-onset))
                detection=self.journal.read(entry)
                detection_ts=entry['timestamp']
            if detection is not None:
                detection=detection.copy()
                placement_quad=area.source_quad if measured else self._quad_at(a,detection_ts)
                record['acid_source_frame']=self._picture(a['directory'],'acid_application_source',detection)
                record['acid_placement_timestamp']=detection_ts
                comparison = detection.copy()
                if a['mask'] is not None:
                    current_quad = placement_quad
                    rub_mask = project_mask(a['mask'].get('display_mask_reference',a['mask']['new_mask']), comparison.shape,
                        cv2.getPerspectiveTransform(current_quad.astype(np.float32), DEST))
                    draw_acid_roi(comparison,rub_mask)
                if measured and a.get('backup',{}).get('acid'):
                    acid_pixels=project_mask(area.mask,comparison.shape,
                        cv2.getPerspectiveTransform(np.asarray(placement_quad,np.float32),ACID_DEST))>0
                    contours,_=cv2.findContours(acid_pixels.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(comparison,contours,-1,(0,255,255),2)
                    record['acid_visual_overlay']='BACKUP_VERIFIED_REGION_YELLOW_OUTLINE'
                crop = self._stone_picture(comparison, placement_quad)
                legend = np.full((75, max(500, crop.shape[1]), 3), 245, np.uint8)
                cv2.putText(legend, ('MAGENTA: new rub | YELLOW: backup acid' if measured and a.get('backup',{}).get('acid') else 'MAGENTA: new rub | ACID SOURCE: unmasked'), (8,25), cv2.FONT_HERSHEY_SIMPLEX, .45, (40,40,40), 1)
                cv2.putText(legend, record['acid_target_status'], (8,53), cv2.FONT_HERSHEY_SIMPLEX, .5, (40,40,40), 1)
                canvas = np.full((crop.shape[0]+75, legend.shape[1], 3), 245, np.uint8)
                canvas[:crop.shape[0], :crop.shape[1]] = crop
                canvas[crop.shape[0]:] = legend
                record['acid_rub_comparison_image'] = self._picture(a['directory'], 'rub_and_acid_locations', canvas)
                record['acid_detection_image'] = self._picture(a['directory'], 'acid_detected', detection)
            baseline_usable = (self.baseline_hands is None or record['baseline_hand_check']['status'] == 'USABLE_COMPARISON') and not a.get('geometry_invalidated_at')
            blockers=[]
            if not baseline_usable:blockers.append(record['baseline_hand_check'].get('reason') or 'BASELINE_NOT_VALIDATED')
            if a.get('geometry_invalidated_at'):blockers.append('BASELINE_GEOMETRY_INVALIDATED')
            if not verified_crop:blockers.append('APPLICATION_REGION_UNVERIFIED')
            if not baseline:blockers.append('BASELINE_FRAMES_UNAVAILABLE')
            if not transition:blockers.append('APPLICATION_FRAMES_UNAVAILABLE')
            if not observation:blockers.append('REACTION_FRAMES_UNAVAILABLE')
            if self.classifier is None:blockers.append('CLASSIFIER_UNAVAILABLE')
            if record['reaction_coverage_status']!='COMPLETE':blockers.append('REACTION_INCOMPLETE')
            record['classification_blockers']=blockers
            record['classification_status']='UNAVAILABLE' if blockers else 'PROCESSING'
            if baseline_usable and verified_crop and baseline and transition and observation and self.classifier is not None and record['reaction_coverage_status']=='COMPLETE':
                # Preserve the exact supported runtime output, even with process warnings.
                real_runtime = callable(getattr(type(self.classifier), 'predict_prepared', None))
                triplet, summary_ms = None, 0.0
                if real_runtime or self.retention_policy.enabled:
                    from acid_test.model_training.session_dataset import prepare_temporal_triplet
                    preprocessing_started = time.perf_counter()
                    triplet = prepare_temporal_triplet(baseline, transition, observation)
                    summary_ms = (time.perf_counter() - preprocessing_started) * 1000
                if self.retention_policy.enabled:
                    try:
                        record['classifier_input_images']={}
                        for stage,image in zip(('baseline','application','reaction'),triplet):
                            path=a['directory']/('classifier_input_'+stage+'.png')
                            if not cv2.imwrite(str(path),cv2.cvtColor(image,cv2.COLOR_RGB2BGR)):
                                raise OSError('Exact classifier input could not be saved')
                            record['classifier_input_images'][stage]=str(path)
                        record['classifier_input_origin']='exact_pre_normalization_rgb_summaries_from_live_arrays'
                    except Exception as exc:
                        record['classifier_input_archive_error']=str(exc)
                        a['issues'].append('Exact classifier-input archive failed; raw evidence retained: '+str(exc))
                classification_started = time.perf_counter()
                if deferred and not real_runtime:
                    record['classification_status'] = 'UNAVAILABLE'
                    record['classification_blockers'].append('DEFERRED_RUNTIME_UNAVAILABLE')
                elif deferred:
                    pending_classifications.append((None, triplet, summary_ms))
                    record['classification_status'] = 'PENDING_CLASSIFICATION'
                elif real_runtime:
                    record['prediction'] = infer_reaction(triplet, summary_ms)
                else:
                    with resource_slot(self, 'classification'):
                        record['prediction'] = self.classifier.predict(baseline, transition, observation)
                if not deferred:
                    record['classification_status'] = 'GENERATED' if record['prediction'] else 'UNAVAILABLE'
                    record['performance_timings']['classification_seconds'] = time.perf_counter() - classification_started
            else:
                a['issues'].append('Acid model not run: a complete usable reaction, baseline/application frames, or model were unavailable.')
            for folder, images in [('baseline', baseline), ('application', transition), ('reaction', observation)]:
                for index, image in enumerate(images):
                    self._picture(a['directory']/folder, f'{index:04d}', image)
            # A separate lossless export retains the arrays actually used for
            # classification, with measured timestamps for manual lab review.
            if baseline_usable and verified_crop and baseline and transition and observation and complete:
                export = dict(dataset_version='jewel_acid_prediction_v1',
                    created_at=datetime.fromtimestamp(a['started']).astimezone().isoformat(),
                    camera_shape=[h,w,3], baseline_seconds=capture['baseline_capture_available_seconds'],
                    observation_seconds=reaction_end-onset, capture_fps=5,
                    detector_model=record.get('acid_detector_model', ''),
                    detector_sha256=record.get('acid_detector_sha256'),
                    detector_bbox=list(detector_box), reaction_bbox=list(box),
                    detector_confidence=a.get('detector_confidence', 0.),
                    acid_grade='', transition_fps=15)
                export.update(capture)
                for phase, images, timestamps in zip(
                        ('baseline','transition','observation'),
                        (baseline,transition,observation), training_frame_times):
                    folder = a['directory']/'training_sequence'/phase
                    folder.mkdir(parents=True, exist_ok=True)
                    entries=[]
                    for index,(image,timestamp) in enumerate(zip(images,timestamps)):
                        relative=f'training_sequence/{phase}/frame_{index:04d}.png'
                        if not cv2.imwrite(str(a['directory']/relative),image):
                            raise OSError('Could not save temporal training frame')
                        entry=dict(path=relative)
                        if phase == 'baseline':
                            entry['source_timestamp']=timestamp
                        else:
                            entry['offset_seconds']=timestamp-(baseline_end if phase=='transition' else onset)
                        entries.append(entry)
                    export[phase+'_frames']=entries
                record['temporal_training_capture']=export
        else:
            record['acid_clip'] = self.journal.clip((a['returned'] or start)-2, end, a['directory']/'acid_search.avi')
            a['issues'].append('Acid application was not verified in live or recorded footage; no acid model result was fabricated.')
            a['issues'].append('Acid not confirmed; visibility/tool/patch checks did not confirm acid; freshness was advisory.')
        candidate_times = [e['candidate_at'] for e in a.get('acid_candidate_events', []) if e.get('candidate_at') is not None]
        if candidate_times:
            first_candidate = min(candidate_times)
            record['first_acid_candidate_at'] = first_candidate
            record['acid_candidate_clip'] = (self.journal.clip(first_candidate-2, min(end,onset+5),
                a['directory']/'provisional_acid_candidate.avi') if onset is not None and first_candidate < onset-2
                else record['acid_clip'])
        old = a.get('previous_acid_mask')
        if old is not None:
            record['previous_acid_mask_image'] = str(a['directory']/'previous_acid_stone_relative.png')
            cv2.imwrite(record['previous_acid_mask_image'], old)
            if a['mask'] is not None:
                target = cv2.resize(a['mask']['new_mask'], (256,256), interpolation=cv2.INTER_NEAREST) > 0
                record['rub_previous_acid_overlap'] = float(np.count_nonzero(target & (old > 0))/max(1,np.count_nonzero(target)))
                if record['rub_previous_acid_overlap'] > 0:
                    note = 'New rubbing overlaps previous acid; contamination possible.'
                    if note not in a['issues']:
                        a['issues'].append(note)
        try:save_visual_evidence(self,a,record)
        except (OSError,ValueError,cv2.error) as exc:
            record.setdefault('acid_visual_evidence',{})['error']=str(exc)
        self._attach_processing_metrics(a,record)
        self._submit_reaction_record(record, pending_classifications)

    def _attach_processing_metrics(self,a,record):
        record['recovery_metrics']=a['_recovery_budget'].summary()
        record['recovery_metrics'].update(
            acid_recovered=bool(a.get('acid_recovered')),
            rubbing_recovered=a.get('rubbing_status')=='RUBBING_RECOVERED_FROM_CLIP',
            mask_recovered=a.get('mask_status')=='RECOVERED_FROM_CLIP')
        record['performance_timings']['finalization_seconds']=time.perf_counter()-a['_finalization_started']
        record['performance_timings']['process_cpu_seconds_during_finalization']=time.process_time()-a['_cpu_started']
        with self.performance_lock:
            samples=[t for ts,t in self.live_samples if a['started']<=ts<=a['finished']]
            inference=[elapsed for ts,elapsed in self.live_inference if a['started']<=ts<=a['finished']]
        if len(samples)>1 and samples[-1]>samples[0]:
            record['performance_timings']['live_gold_fps']=(len(samples)-1)/(samples[-1]-samples[0])
        if inference:
            record['performance_timings']['live_acid_mean_seconds']=float(np.mean(inference))
        record['performance_timings']['journal_frames']=len(self.journal.between(a['started'],a['finished']))
        record['performance_timings']['finalizer_pending']=self.final_pending
        record['performance_timings']['finalizer_spooled']=sum(1 for _ in self.deferred_dir.glob('*.pkl'))
        acid_rows=dict(a.get('_saved_acid_observations',{}))
        acid_rows.update((key,item) for key,item in self.acid_observations.snapshot() if key[0]==a['id'])
        rows=[dict(source_timestamp=key[1],stone=list(key[2]),detections=value[0],origin=value[1])
              for key,value in sorted(acid_rows.items())]
        record['acid_model_observations']=rows
        record['rub_model_observations']=[
            dict(source_timestamp=key[1],reference_timestamp=key[2],status=item['status'],
                 boxes=item.get('rub_detection_boxes',[]))
            for key,item in a.get('_saved_mark_observations',{}).items()]
        record['gold_contact_observations']=[
            dict(source_timestamp=ts,boxes=item[2].tolist(),confidence=item[1].tolist())
            for ts,item in a.get('_saved_gold_observations',{}).items()]
        record['geometry_observations']=[
            dict(source_timestamp=ts,quad=np.asarray(quad).tolist()) for ts,quad in a.get('poses',())]
        record['hand_observations']=[]
        for ts,future in a.get('baseline_hand_samples',{}).items():
            if future is None or not future.done() or future.cancelled() or future.exception() is not None:
                continue
            observation=future.result()
            record['hand_observations'].append(dict(source_timestamp=ts,status=observation.get('status'),
                                                    landmarks=observation.get('landmarks',[])))
        audit=self.directory/'observations'/f"{a['id']}.json"
        audit.parent.mkdir(exist_ok=True)
        fields=('acid_model_observations','rub_model_observations','gold_contact_observations',
                'geometry_observations','hand_observations')
        atomic_json(audit,dict(cycle_id=a['id'],**{key:record.pop(key) for key in fields}))
        record['model_observation_log']=str(audit)

    def _performance_log(self, event, payload):
        with self.performance_lock:
            try:
                with (self.directory/'pipeline_performance.jsonl').open('a',encoding='utf-8') as handle:
                    handle.write(json.dumps(dict(event=event,**payload))+'\n')
            except OSError:
                pass  # Diagnostics must not block capture or evidence publication.

    def _commit(self, record):
        set_record_review_status(record)
        timings = record.setdefault('performance_timings', {})
        for test in [record, *((record.get('multi_region') or {}).get('acid_tests') or ())]:
            prediction = test.get('prediction') or {}
            if 'inference_calls' in prediction:
                self._performance_log('reaction_classification_result', {
                    'cycle_id': record.get('cycle_id'), 'jewel_id': record.get('jewel_id'),
                    'acid_test_id': test.get('acid_test_id'), 'logged_at': time.time(),
                    'capture_stop_requested': prediction.get('capture_stop_requested'),
                    **{name: prediction[name] for name in ('inference_calls', 'inference_ms',
                       'inference_caller_cpu_ms', 'preprocessing_ms')},
                })
        metrics = dict(cycle_id=record.get('cycle_id'), logged_at=time.time(),
                       status=record['sop_review_status'], recovery=record.get('recovery_metrics', {}),
                       **timings)
        self._performance_log('finalization', metrics)
        archived=False
        try:
            atomic_json(record['record_path'], record)
            archived=True
            if record.get('temporal_training_capture'):
                from acid_review_queue import preserve_review_sample
                record['review_capture_path'] = preserve_review_sample(record['record_path'])
            elif not record.get('prediction') and record.get('baseline_hand_check', {}).get('mode') == 'HAND_LANDMARKS':
                from acid_review_queue import preserve_incomplete_capture
                record['incomplete_review_path'] = preserve_incomplete_capture(record['record_path'])
        except OSError as exc:
            record['issues'].append('Prediction archive write failed: '+str(exc))
        with self.report_lock:
            existing = next((i for i, test in enumerate(self.tests) if test['record_path'] == record['record_path']), None)
            if existing is None:
                self.tests.append(record)
            else:
                self.tests[existing] = record
        self.emit('result', record=record)
        if self.active is None and record.get('cycle_id')==self.last_cycle_id:
            self.saved_activity=record
            self.saved_activity_state='SAVED' if archived else 'ARCHIVE FAILED'
            self._publish_activity_status(record,self.saved_activity_state)
        if (self.active is None and record.get('revision')==self.revision
                and record.get('cycle_id')==self.last_cycle_id):
            from session_evidence import prediction_text
            phase = ('PROVISIONAL_SAVED' if record.get('recording_assignment')=='PROVISIONAL' else
                     'DONE' if record.get('prediction') and record.get('capture_complete') else 'INCOMPLETE')
            self._phase(phase, material_result_text(record,prediction_text)+('; audit saved.' if archived else '; audit archive failed — review recording storage.'),
                        dict(id=record.get('cycle_id'),jewel_id=record.get('jewel_id')))
        try:
            self.request_report()
        except RuntimeError:
            self.report()  # Tests/explicit shutdown may already have drained the report executor.
        if self.storage_worker is not None:
            jewel=copy.deepcopy(self.jewels.get(record.get('jewel_id'),dict(id=record.get('jewel_id'))))
            self.storage_worker.submit(record,jewel)
