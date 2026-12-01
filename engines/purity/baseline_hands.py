"""Bounded, image-mode hand checks for immutable before-application frames.

Historical frames cannot use the grip tracker's monotonic VIDEO model. This
single lazy IMAGE model never opens a camera or changes jewel tracking.
"""

from concurrent.futures import ThreadPoolExecutor
import threading
import cv2
import numpy as np
from engines.purity.acid_freshness import normalized


class BaselineHandChecks:
    def __init__(self, factory=None):
        self.factory = factory or self._factory
        self.model = None
        self.error = None
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="baseline-hands"
        )
        self.slots = threading.BoundedSemaphore(2)
        self.closed = False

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
        if self.closed or not self.slots.acquire(blocking=False):
            return None
        # The immutable camera frame stays referenced only until this bounded
        # job finishes; alternative buffers retain small normalized images.
        try:
            future = self.pool.submit(
                self._observe, frame, np.asarray(quad).copy(), timestamp
            )
        except Exception:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        return future

    def _observe(self, frame, quad, timestamp):
        try:
            if self.error:
                return dict(status="UNAVAILABLE", timestamp=timestamp, error=self.error)
            if self.model is None:
                self.model = self.factory()
            hands = self.model.detect(frame)
            mask = np.zeros(frame.shape[:2], np.uint8)
            for hand in hands:
                points = np.asarray(hand.points, np.float32)
                if points.shape != (21, 2) or not np.isfinite(points).all():
                    raise ValueError("Invalid hand-landmark result")
                # A conservative palm/finger hull, not skin-colour segmentation.
                cv2.fillConvexPoly(
                    mask, cv2.convexHull(np.rint(points).astype(np.int32)), 255
                )
            return dict(
                status="OBSERVED" if hands else "NO_HAND_OBSERVED",
                timestamp=timestamp,
                hands=len(hands),
                mask=normalized(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), quad)[:, :, 0]
                > 0,
            )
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
