"""Bounded, image-mode hand checks for immutable before-application frames.

Historical frames cannot use the grip tracker's monotonic VIDEO model. This
single lazy IMAGE model never opens a camera or changes jewel tracking.
"""

from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
import threading
import time
from contextvars import copy_context
from shared.inference.resources import resource_slot
import cv2
import numpy as np
from engines.purity.acid_freshness import normalized


def obstruction_mask(hands, shape, padding_ratio=.08):
    """Approximate palm and finger support, never a skin-colour test."""
    mask = np.zeros(shape[:2], np.uint8)
    for hand in hands:
        points = np.asarray(hand.points, np.float32)
        if points.shape != (21, 2) or not np.isfinite(points).all():
            raise ValueError('Invalid hand-landmark result')
        scale = max(1., float(np.linalg.norm(points[0]-points[9])), float(np.linalg.norm(points[5]-points[17])))
        radius = max(1, round(scale*(.04+padding_ratio)))
        pixels = np.rint(points).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(pixels[[0,1,2,5,9,13,17]]), 255)
        for finger in ((0,1,2,3,4),(0,5,6,7,8),(0,9,10,11,12),(0,13,14,15,16),(0,17,18,19,20)):
            for a,b in zip(finger,finger[1:]):cv2.line(mask, tuple(pixels[a]), tuple(pixels[b]), 255, radius*2+1)
        if padding_ratio>0:
            padding=max(1,round(scale*padding_ratio))
            mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*padding+1,2*padding+1)))
    return mask


class BaselineHandChecks:
    def __init__(self, factory=None, padding_ratio=.08):
        self.factory = factory or self._factory
        self.model = None
        self.error = None
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="baseline-hands"
        )
        self.slots = threading.BoundedSemaphore(2)
        self.closed = False
        self.padding_ratio = padding_ratio
        self.reference_observer = None
        self.last_reference_timestamp = -float('inf')
        self.cache_lock = threading.Lock()
        self.requests = {}
        self.source_hands = OrderedDict()

    @staticmethod
    def _factory():
        from engines.sealing.hand_tracking import HandKeypoints
        from shared.inference.model_registry import model_path

        return HandKeypoints(
            model_path("sealing.hand_landmarks"),
            video=False,
            detection_confidence=0.25,
            presence_confidence=0.25,
        )

    def request(self, frame, quad, timestamp):
        # Baseline, surface and multi-region consumers share the exact same
        # immutable-frame result, including while inference is still pending.
        key=(float(timestamp),np.asarray(quad,np.float32).tobytes())
        with self.cache_lock:
            return self._request(frame,quad,timestamp,key)

    def _request(self, frame, quad, timestamp, key):
        if self.closed:return None
        cached=self.requests.get(key)
        if cached is not None:return cached
        from shared.inference.resources import recorded_inference_disabled
        if recorded_inference_disabled(self):
            return None
        if self.closed or not self.slots.acquire(blocking=False):
            return None
        # The immutable camera frame stays referenced only until this bounded
        # job finishes; alternative buffers retain small normalized images.
        try:
            future = self.pool.submit(
                copy_context().run, self._observe, frame, np.asarray(quad).copy(), timestamp,
                time.monotonic()
            )
        except Exception:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        self.requests[key]=future
        while len(self.requests)>16:
            self.requests.pop(next(iter(self.requests)))
        return future

    def _observe(self, frame, quad, timestamp, queued_at=None):
        try:
            resources = getattr(self, 'resources', None)
            if resources is not None and queued_at is not None:
                resources.note_baseline_hand_queue(time.monotonic() - queued_at)
            if self.error:
                return dict(status="UNAVAILABLE", timestamp=timestamp, error=self.error)
            if self.model is None:
                self.model = self.factory()
            key=(timestamp,tuple(frame.shape))
            hands = self.source_hands.get(key)
            if hands is None:
                with resource_slot(self, 'baseline_hand'):
                    hands = tuple(self.model.detect(frame))
                self.source_hands[key]=hands
                while len(self.source_hands)>96:
                    self.source_hands.popitem(last=False)
            mask = obstruction_mask(hands, frame.shape, self.padding_ratio)
            result = dict(
                status="OBSERVED" if hands else "NO_HAND_OBSERVED",
                timestamp=timestamp,
                hands=len(hands),
                landmarks=[np.asarray(hand.points, np.float32).tolist() for hand in hands],
                mask=normalized(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), quad)[:, :, 0]
                > 0,
            )
            if self.reference_observer is not None and timestamp>self.last_reference_timestamp:
                self.last_reference_timestamp=timestamp
                reference=self.reference_observer
                reference.detect(frame)
                if reference.reference is None:reference.freeze()
                result['camera_alignment']=reference.alignment(frame.shape)
                if result['camera_alignment'] is not None and result['camera_alignment']['state']=='CAMERA_MOVED':reference.freeze()
            return result
        except Exception as exc:
            self.error = str(exc)
            return dict(status="UNAVAILABLE", timestamp=timestamp, error=self.error)

    @staticmethod
    def reason(future, support, wait=False):
        if future is None:
            return "BASELINE_HAND_LANDMARKS_UNAVAILABLE"
        if not wait and not future.done():
            return "BASELINE_HAND_LANDMARKS_PENDING"
        try:
            observation = future.result(timeout=5 if wait else 0)
        except Exception:
            return "BASELINE_HAND_LANDMARKS_UNAVAILABLE"
        if observation["status"] not in ("OBSERVED", "NO_HAND_OBSERVED"):
            return "BASELINE_HAND_LANDMARKS_UNAVAILABLE"
        if not np.any(support):
            return "BASELINE_ACID_ROI_UNAVAILABLE"
        if float(observation["mask"][support].mean()) > 0.2:
            return "BASELINE_HAND_OVER_ACID_ROI"
        # A successful negative model observation is not a guarantee of an empty
        # bed. Its provenance/status remains in the audit, distinct from errors.
        return None

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.model is not None:
            self.model.close()
