"""Local, lossless, source-resolution surveillance recordings."""

from datetime import datetime, timezone
from fractions import Fraction
import json
import os
from pathlib import Path
import queue
import shutil
import threading
import time
import uuid

import av

TIME_BASE = Fraction(1, 1000)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_state(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


class Segment:
    def __init__(self, root, index, sample):
        self.finished = root / f"{index:05d}"
        self.directory = root / f".{index:05d}.partial"
        self.directory.mkdir()
        self.video = self.directory / "video.mkv"
        self.container = av.open(str(self.video), mode="w", format="matroska")
        self.width, self.height = sample.frame.shape[1::-1]
        rate = Fraction(sample.fps).limit_denominator(1001)
        self.stream = self.container.add_stream("ffv1", rate=rate, options={"slicecrc": "1", "level": "3"})
        self.stream.width, self.stream.height = self.width, self.height
        self.stream.pix_fmt = "bgr0"
        self.stream.codec_context.thread_count = 2
        self.stream.codec_context.time_base = TIME_BASE
        self.stream.time_base = TIME_BASE
        self.index = (self.directory / "frames.jsonl").open("w", encoding="utf-8")
        self.first = self.last = sample
        self.pts = -1
        self.count = 0

    def write(self, sample):
        frame = av.VideoFrame.from_ndarray(sample.frame, format="bgr24")
        self.pts = max(self.pts + 1, round((sample.stamp - self.first.stamp) * 1000))
        frame.pts, frame.time_base = self.pts, TIME_BASE
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.index.write(json.dumps(dict(sequence=sample.sequence, captured_at=sample.wall,
                                         monotonic=sample.stamp, pts_ms=self.pts)) + "\n")
        self.last = sample
        self.count += 1

    def close(self, publish=True):
        try:
            if publish:
                for packet in self.stream.encode(None):
                    self.container.mux(packet)
        finally:
            try:
                self.container.close()
            finally:
                with self.index:
                    self.index.flush()
                    os.fsync(self.index.fileno())
        if publish:
            with self.video.open("rb") as stream:
                os.fsync(stream.fileno())
            write_state(self.directory / "segment.json",
                        dict(frames=self.count, width=self.width, height=self.height,
                             first_sequence=self.first.sequence, last_sequence=self.last.sequence,
                             first_capture=self.first.wall, last_capture=self.last.wall, duration_ms=self.pts))
            self.directory.rename(self.finished)
            sync_directory(self.finished.parent)


class Recorder:
    def __init__(self, root, machine, branch, camera, segment_seconds, min_free_bytes, queue_size, *, appraiser=""):
        self.root, self.machine, self.branch, self.camera = Path(root), machine, branch, camera
        self.appraiser = appraiser
        self.segment_seconds, self.min_free_bytes, self.queue_size = segment_seconds, min_free_bytes, queue_size
        self.lock = threading.Lock()
        self.thread = None
        self.queue = None
        self.accepting = False
        self.frames = self.dropped = self.segments = 0
        self.started = 0
        self.error = ""
        self.session = None

    def status(self):
        with self.lock:
            return dict(active=self.accepting, finalizing=bool(self.thread and self.thread.is_alive() and not self.accepting),
                        frames=self.frames, dropped=self.dropped, segments=self.segments, error=self.error,
                        session=self.session.name if self.session else None,
                        fps=round(self.frames / max(time.monotonic() - self.started, 1), 1) if self.accepting else 0)

    def start(self):
        with self.lock:
            if self.accepting:
                return
            if self.thread and self.thread.is_alive():
                raise RuntimeError("Previous recording is still finalizing")
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.check_space()
            name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:10]
            self.session = self.root / name
            self.session.mkdir(mode=0o700)
            self.frames = self.dropped = self.segments = 0
            self.started = time.monotonic()
            self.error = ""
            self.queue = queue.Queue(maxsize=self.queue_size)
            self.manifest("recording")
            self.accepting = True
            self.thread = threading.Thread(target=self.run, daemon=True, name=f"record-{self.camera}")
            self.thread.start()

    def stop(self, wait=False):
        with self.lock:
            self.accepting = False
            thread = self.thread
        if thread and wait:
            thread.join(25)
            if thread.is_alive():
                raise RuntimeError("Recording finalization exceeded 25 seconds")

    def offer(self, sample):
        with self.lock:
            if self.accepting:
                try:
                    self.queue.put_nowait(sample)
                except queue.Full:
                    self.dropped += 1

    def check_space(self):
        if shutil.disk_usage(self.root).free < self.min_free_bytes:
            raise RuntimeError("Recording disk is below its configured free-space floor")

    def manifest(self, status):
        write_state(self.session / "session.json",
                    dict(status=status, branch=self.branch, machine=self.machine, camera=self.camera, appraiser=self.appraiser,
                         codec="ffv1", pixel_format="bgr0", frames=self.frames, dropped=self.dropped,
                         segments=self.segments, error=self.error))

    def run(self):
        segment = None
        next_space_check = 0
        try:
            while True:
                with self.lock:
                    if not self.accepting and self.queue.empty():
                        break
                try:
                    sample = self.queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                now = time.monotonic()
                if now >= next_space_check:
                    self.check_space()
                    next_space_check = now + 2
                if segment and (sample.stamp - segment.first.stamp >= self.segment_seconds or
                                sample.frame.shape[1::-1] != (segment.width, segment.height)):
                    current, segment = segment, None
                    current.close()
                    self.segments += 1
                if segment is None:
                    segment = Segment(self.session, self.segments + 1, sample)
                segment.write(sample)
                self.frames += 1
            if segment:
                current, segment = segment, None
                current.close()
                self.segments += 1
            self.manifest("complete_with_drops" if self.dropped else "complete" if self.frames else "empty")
        except Exception as exc:
            with self.lock:
                self.accepting = False
                self.error = f"Recording failed: {exc}"
                self.dropped += self.queue.qsize()
            if segment:
                try:
                    segment.close(publish=False)
                except Exception:
                    pass
            try:
                self.manifest("failed")
            except OSError:
                pass
