"""One capture thread per configured camera, with independent consumers."""

from collections import deque
from dataclasses import dataclass
import logging
import os
import socketserver
import sys
import threading
import time

import cv2
import numpy as np

from shared.camera.linux_controls import LINUX_AF_DEFAULT, apply_linux_antiflicker
from shared.compat import bind_definition
from .shared_frames import HEADER

LOGGER = logging.getLogger(__name__)
bind_definition("shared/camera/acquisition.py", "open_usb_camera", globals())


@dataclass(frozen=True)
class Sample:
    sequence: int
    wall: float
    stamp: float
    frame: np.ndarray
    fps: float


class Camera:
    def __init__(self, config):
        self.config = config
        self.id = config["id"]
        self.source = config["source"]
        self.resolution = config.get("resolution", "1920x1080")
        self.fps = float(config.get("fps", 25))
        self.monitoring = True
        self.recorder = None
        self.sample = None
        self.sequence = 0
        self.recent = deque(maxlen=240)
        self.condition = threading.Condition()
        self.stopping = threading.Event()
        self.error = ""
        self.af = config.get("antiflicker", LINUX_AF_DEFAULT)
        self.af_revision = 0
        self.thread = threading.Thread(target=self.run, daemon=True, name=f"capture-{self.id}")

    def status(self):
        with self.condition:
            now = time.monotonic()
            recent = [stamp for stamp in self.recent if now - stamp < 3]
            rate = (len(recent) - 1) / max(recent[-1] - recent[0], .001) if len(recent) > 1 else 0
            sample = self.sample
            return dict(id=self.id, label=self.config.get("label", self.id),
                        appraiser=self.config.get("appraiser", ""), monitoring=self.monitoring,
                        available=bool(sample and now - sample.stamp < 2),
                        fps=round(rate, 1), frames=self.sequence,
                        resolution=list(sample.frame.shape[1::-1]) if sample else None,
                        error=self.error, recording=self.recorder.status())

    def publish(self, frame, fps):
        with self.condition:
            stamp, wall = time.monotonic(), time.time()
            self.sequence += 1
            sample = Sample(self.sequence, wall, stamp, frame, fps)
            self.sample = sample
            self.recent.append(stamp)
            self.condition.notify_all()
        self.recorder.offer(sample)

    def next_sample(self, previous, timeout=0.25):
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != previous or self.stopping.is_set(), timeout)
            if self.sample and self.sequence != previous and not self.stopping.is_set():
                if time.monotonic() - self.sample.stamp < 1:
                    return self.sample
            return None

    def synthetic(self):
        width, height = map(int, self.resolution.split("x"))
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        palette = ((60, 35, 20), (30, 75, 145), (170, 125, 20), (120, 65, 125))
        for index, color in enumerate(palette):
            start = index * width // len(palette)
            frame[:, start:(index + 1) * width // len(palette)] = color
        fps = self.fps
        deadline = time.monotonic()
        while not self.stopping.is_set():
            image = frame.copy()
            offset = (self.sequence * 9) % width
            cv2.rectangle(image, (offset, height // 3), (offset + 36, height // 2), (245, 245, 245), -1)
            self.publish(image, fps)
            deadline += 1 / fps
            self.stopping.wait(max(0, deadline - time.monotonic()))
            deadline = max(deadline, time.monotonic() - 1 / fps)

    def capture(self):
        if isinstance(self.source, int):
            cap = open_usb_camera(self.source, self.resolution)
            if self.config.get("fps"):
                cap.set(cv2.CAP_PROP_FPS, self.fps)
        else:
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3500,
            ])
        applied = -1
        af_state = {}
        try:
            if not cap.isOpened():
                self.error = "Camera unavailable"
                return
            reported = cap.get(cv2.CAP_PROP_FPS)
            fps = reported if 0 < reported <= 240 else self.fps
            while not self.stopping.is_set():
                if isinstance(self.source, int) and applied != self.af_revision:
                    applied = self.af_revision
                    try:
                        LOGGER.info("%s: %s", self.id, apply_linux_antiflicker(cap, self.af, af_state, self.source))
                    except (OSError, ValueError, RuntimeError) as exc:
                        LOGGER.warning("%s camera profile: %s", self.id, exc)
                ok, frame = cap.read()
                if not ok:
                    self.error = "Camera interrupted; reconnecting"
                    return
                self.error = ""
                self.publish(frame, fps)
        finally:
            cap.release()

    def run(self):
        if self.source == "test":
            self.synthetic()
            return
        while not self.stopping.is_set():
            try:
                self.capture()
            except (OSError, cv2.error):
                self.error = "Camera unavailable; reconnecting"
            self.stopping.wait(1)

    def stop(self):
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(6)


class FrameHandler(socketserver.BaseRequestHandler):
    def handle(self):
        camera = self.server.camera
        self.request.settimeout(1)
        try:
            mode = self.request.recv(1)
            if mode == b"A":
                with self.request.makefile("rb") as stream:
                    settings = json.loads(stream.read(2048))
                if not isinstance(settings, dict):
                    return
                if isinstance(camera.source, int):
                    camera.af = settings
                    camera.af_revision += 1
                    self.request.sendall(b"Anti-flicker change queued on the branch camera")
                else:
                    self.request.sendall(b"Anti-flicker is available for the USB camera")
                return
            if mode != b"S":
                return
            previous = 0
            while not camera.stopping.is_set():
                sample = camera.next_sample(previous)
                if sample is None:
                    continue
                previous = sample.sequence
                height, width = sample.frame.shape[:2]
                self.request.sendall(HEADER.pack(previous, sample.wall, sample.stamp, width, height, sample.fps))
                self.request.sendall(memoryview(sample.frame).cast("B"))
        except (OSError, ValueError):
            pass


class FrameServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path, camera):
        self.camera = camera
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if path.is_socket():
            path.unlink()
        super().__init__(str(path), FrameHandler)
        os.chmod(path, 0o600)
        self.thread = threading.Thread(target=self.serve_forever, daemon=True, name="sop-frames")
        self.thread.start()

    def close(self):
        self.shutdown()
        self.server_close()
        self.thread.join()
        self.path.unlink(missing_ok=True)
