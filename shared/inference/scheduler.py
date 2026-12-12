"""Bounded live inference scheduling and a preview with no frame queue."""
import threading
import time
from concurrent.futures import Future

import cv2


class StaleInference(RuntimeError):
    """A frame expired before its prediction could start."""


class InferenceDispatcher:
    """One model owner, two bounded pending slots, and priority for guarding.

    Callers wait for a result before submitting another frame. Mask decoding
    and tracking can overlap with the next prediction without sharing the
    mutable Ultralytics predictor across threads.
    """

    def __init__(self, predict):
        self.predict = predict
        self.condition = threading.Condition()
        self.pending = []
        self.closed = False
        self.thread = threading.Thread(target=self._run, name='gold-inference', daemon=True)
        self.thread.start()

    def submit(self, kind, source, kwargs, expires_at=None):
        future = Future()
        with self.condition:
            # Reserve a pending slot for bench inference even when several
            # recorded or still-image callers arrive together.
            self.condition.wait_for(lambda: self.closed or (
                len(self.pending) < 2 and
                (kind == 'bench' or not any(item[0] != 'bench' for item in self.pending))
            ))
            if self.closed:
                raise RuntimeError('Gold inference is stopped')
            self.pending.append((kind, source, kwargs, expires_at, future))
            self.condition.notify_all()
        return future

    def _run(self):
        while True:
            with self.condition:
                while not self.pending and not self.closed:
                    self.condition.wait()
                if self.closed:
                    return
                index = next((i for i, item in enumerate(self.pending) if item[0] == 'bench'), 0)
                _, source, kwargs, expires_at, future = self.pending.pop(index)
                self.condition.notify_all()
            if not future.set_running_or_notify_cancel():
                continue
            if expires_at is not None and time.monotonic() > expires_at:
                future.set_exception(StaleInference('Camera frame expired before inference'))
                continue
            try:
                future.set_result(self.predict(source, **kwargs))
            except Exception as exc:
                future.set_exception(exc)

    def close(self):
        with self.condition:
            self.closed = True
            pending, self.pending = self.pending, []
            self.condition.notify_all()
        for *_, future in pending:
            if not future.done():
                future.set_exception(RuntimeError('Gold inference is stopped'))
        self.thread.join()


class LatestPreview:
    """Share only the latest immutable overlay, never captured video frames.

    The GUI applies it to the newest camera frame without acquiring the
    tracking/model lock. Expired overlays cannot present old boxes as live.
    """

    def __init__(self, max_age=0.3, history_age=0.):
        self.max_age = max_age
        self.history_age=history_age
        self.history_boxes=()
        self.last_display_status='UNAVAILABLE'
        self.delayed=False
        self.recovery_observations=0
        self.recovery_source=None
        self.lock = threading.Lock()
        self.overlay = None
        self.scaled_overlay = None

    def publish(self, image, captured_at, boxes=()):
        mask = cv2.bitwise_not(cv2.inRange(image, (0, 0, 0), (0, 0, 0)))
        with self.lock:
            self.overlay = (image, mask, captured_at)
            self.history_boxes=tuple((str(item[0]),tuple(float(v) for v in item[1]),
                float(item[2]) if len(item)>2 else captured_at) for item in boxes)
            self.scaled_overlay = None

    def clear(self):
        with self.lock:
            self.overlay = None
            self.history_boxes=()
            self.last_display_status='UNAVAILABLE'
            self.delayed=False
            self.recovery_observations=0
            self.recovery_source=None
            self.scaled_overlay = None

    def render(self, frame, captured_at, source_shape=None):
        """Compose at display size when the original camera shape is supplied.

        Cache resized overlays per observation; camera pixels and evidence are
        never resized here. A changed source shape still invalidates old boxes.
        """
        with self.lock:
            overlay = self.overlay
            scaled = self.scaled_overlay
            boxes=self.history_boxes
        self.last_display_status='UNAVAILABLE'
        if overlay is not None:
            image, mask, ts = overlay
            if source_shape is not None and tuple(image.shape[:2]) != tuple(source_shape[:2]):
                return frame
            age=captured_at-ts
            # Display-only hysteresis prevents colour/label flashing when
            # inference times oscillate around the expiry boundary. Recovery
            # requires two distinct, promptly delivered model observations.
            if boxes and self.history_age>0 and age>self.max_age:
                self.delayed=True;self.recovery_observations=0
            if self.delayed and self.recovery_source!=ts:
                self.recovery_source=ts
                self.recovery_observations=(self.recovery_observations+1 if 0<=age<=self.max_age*.5 else 0)
                if self.recovery_observations>=2:self.delayed=False
            if not 0<=age<=self.max_age or self.delayed:
                # Only neutral historical jewellery outlines may persist. Old
                # acid masks, alerts, timers and pinch states are never held.
                if boxes and 0<=age<=self.history_age and source_shape is not None:
                    self.last_display_status='HISTORICAL'
                    sx,sy=frame.shape[1]/image.shape[1],frame.shape[0]/image.shape[0]
                    for label,box,observed_at in boxes:
                        if not 0<=captured_at-observed_at<=self.history_age:continue
                        x1,y1,x2,y2=(round(box[0]*sx),round(box[1]*sy),round(box[2]*sx),round(box[3]*sy))
                        color=(160,160,160)
                        for x in range(x1,x2,14):
                            cv2.line(frame,(x,y1),(min(x+7,x2),y1),color,1)
                            cv2.line(frame,(x,y2),(min(x+7,x2),y2),color,1)
                        for y in range(y1,y2,14):
                            cv2.line(frame,(x1,y),(x1,min(y+7,y2)),color,1)
                            cv2.line(frame,(x2,y),(x2,min(y+7,y2)),color,1)
                        cv2.putText(frame,label+' last observed',(max(0,x1),max(14,y1-5)),
                                    cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                else:self.last_display_status='EXPIRED'
                return frame
            self.last_display_status='FRESH'
            if image.shape != frame.shape:
                if source_shape is None:
                    return frame
                size = (frame.shape[1], frame.shape[0])
                if scaled is None or scaled[0] is not overlay or scaled[1] != size:
                    # Area sampling preserves thin outlines that nearest-neighbor
                    # sampling could drop entirely as a box moves between pixels.
                    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                    mask = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
                    scaled = (overlay, size, image, mask)
                    with self.lock:
                        if self.overlay is overlay:
                            self.scaled_overlay = scaled
                image, mask = scaled[2:]
            cv2.copyTo(image, mask, frame)
        return frame
