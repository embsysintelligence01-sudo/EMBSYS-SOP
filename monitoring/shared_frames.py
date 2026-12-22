"""Local raw-frame transport between the branch agent and SOP subprocesses."""

import json
import os
import socket
import struct
import threading
import time

import numpy as np

# Capture sequence, wall and monotonic capture times, width, height and advertised FPS.
HEADER = struct.Struct("!QddIId")
MAX_FRAME_BYTES = 100_000_000


def read_exact(connection, size):
    buffer = bytearray(size)
    view = memoryview(buffer)
    offset = 0
    while offset < size:
        count = connection.recv_into(view[offset:])
        if not count:
            raise EOFError("Shared camera disconnected")
        offset += count
    return buffer


class SharedGrabber(threading.Thread):
    """Preserve the grabber contract used by purity and sealing."""

    def __init__(self, source=None, camera=None):
        super().__init__(daemon=True)
        self.path = os.environ["EMBSYS_SHARED_CAMERA_SOCKET"]
        self.frame = None
        self.ts = 0.0
        self.monotonic_ts = 0.0
        self.sequence = 0
        self.started_at = time.monotonic()
        self.connected = False
        self.problem = "Waiting for branch camera"
        self.lock_resolution = False
        self.source_format = None
        self.on_format = self.on_frame = self.on_af = None
        self.af_busy_until = 0.0
        self.ended = False
        self.condition = threading.Condition()
        self.stopping = threading.Event()

    def run(self):
        self.started_at = time.monotonic()
        while not self.stopping.is_set():
            try:
                with socket.socket(socket.AF_UNIX) as connection:
                    connection.settimeout(0.8)
                    connection.connect(self.path)
                    connected_at = time.monotonic()
                    connection.sendall(b"S")
                    while not self.stopping.is_set():
                        _, wall, stamp, width, height, fps = HEADER.unpack(read_exact(connection, HEADER.size))
                        size = width * height * 3
                        if not 0 < size <= MAX_FRAME_BYTES:
                            raise ValueError("Invalid shared frame size")
                        frame = np.frombuffer(read_exact(connection, size), dtype=np.uint8).reshape(height, width, 3)
                        if stamp < connected_at or wall == self.ts:
                            continue
                        resolution = (width, height)
                        if self.source_format and resolution != self.source_format["actual_size"] and self.lock_resolution:
                            self.problem = "Camera frame size changed during a locked SOP session"
                            continue
                        if self.source_format is None or resolution != self.source_format["actual_size"]:
                            self.source_format = dict(actual_size=resolution, requested=None, source="SHARED",
                                                      advertised_fps=fps or None, fourcc="")
                            if self.on_format:
                                self.on_format(self.source_format)
                        if self.on_frame:
                            self.on_frame(frame, wall)
                        with self.condition:
                            self.frame, self.ts, self.monotonic_ts = frame, wall, stamp
                            self.sequence += 1
                            self.connected, self.problem = True, ""
                            self.condition.notify_all()
            except (OSError, EOFError, ValueError):
                with self.condition:
                    self.connected = False
                    self.problem = "Waiting for fresh frames from the branch agent"
                self.stopping.wait(0.2)

    def latest(self, after_ts=None, copy_frame=True):
        with self.condition:
            if self.frame is None:
                return None, 0.0
            if self.ts == after_ts:
                return None, self.ts
            return self.frame.copy() if copy_frame else self.frame, self.ts

    def next_sample(self, previous, timeout=0.15):
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != previous or self.stopping.is_set(), timeout)
            if not self.connected or self.sequence == previous or self.stopping.is_set():
                return None
            return self.sequence, self.frame.copy(), self.monotonic_ts

    def next_frame(self, previous):
        return self.next_sample(previous)

    @property
    def closed(self):
        last = self.monotonic_ts or self.started_at
        grace = 7 if self.monotonic_ts else 30
        return self.stopping.is_set() or time.monotonic() - last > grace

    @property
    def error(self):
        return self.problem or "Shared camera stream ended"

    @property
    def preview_rate(self):
        return (self.source_format or {}).get("advertised_fps") or 0

    def request_antiflicker(self, settings):
        try:
            with socket.socket(socket.AF_UNIX) as connection:
                connection.settimeout(0.4)
                connection.connect(self.path)
                connection.sendall(b"A" + json.dumps(settings).encode())
                connection.shutdown(socket.SHUT_WR)
                reply = connection.recv(512).decode()
        except OSError:
            reply = "Branch camera is unavailable for anti-flicker adjustment"
        if self.on_af:
            self.on_af(reply)

    def stop(self):
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()
