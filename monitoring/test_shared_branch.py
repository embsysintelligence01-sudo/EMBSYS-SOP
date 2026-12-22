"""Regression checks for recorded pixels, shared camera timing and the SOP gate."""

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import av
import numpy as np

from core.config import Settings
from core.controller import Controller
from core.store import Conflict, Store
from monitoring.capture import Camera, FrameServer
from monitoring.recording import Recorder, write_state
from monitoring.shared_frames import SharedGrabber


class Host:
    supports_prepare = True

    def __init__(self, controller, activity):
        self.session_id = activity["session_id"]
        self.closed = False
        self.messages = []

    def send(self, message):
        self.messages.append(message)

    def close(self):
        self.closed = True


class SharedBranchTests(unittest.TestCase):
    def test_shared_camera_and_recording_keep_original_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = Camera(dict(id="bench", source="test", resolution="128x72", fps=20))
            camera.recorder = Recorder(root / "recordings", "machine", "branch", camera.id, 2, 1, 12)
            camera.recorder.start()
            server = FrameServer(root / "camera.sock", camera)
            with patch.dict(os.environ, EMBSYS_SHARED_CAMERA_SOCKET=str(server.path)):
                worker = SharedGrabber()
            camera.thread.start()
            worker.start()
            try:
                sample = worker.next_sample(0, timeout=3)
                self.assertIsNotNone(sample)
                sequence, frame, captured_at = sample
                self.assertLess(time.monotonic() - captured_at, 1)
                self.assertEqual(frame.shape, (72, 128, 3))
                another = worker.next_sample(sequence, timeout=3)
                self.assertGreater(another[2], captured_at)
            finally:
                worker.stop()
                worker.join(2)
                camera.stop()
                camera.recorder.stop(wait=True)
                server.close()
            video = next(camera.recorder.session.glob("[0-9]*/video.mkv"))
            with av.open(str(video)) as recorded:
                frames = list(recorded.decode(video=0))
            # The same unmodified BGR frame must appear in the raw recording.
            self.assertTrue(any(np.array_equal(item.to_ndarray(format="bgr24"), frame) for item in frames))
            self.assertEqual(camera.recorder.dropped, 0)

    def test_disabled_sop_denies_start_and_requests_normal_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gate = root / "inference.json"
            settings = Settings(runtime=root, enabled=("purity",), inference_gate=str(gate),
                                shared_camera_socket=str(root / "camera.sock"))
            store = Store(root / "queue.sqlite3")
            self.addCleanup(store.close)
            controller = Controller(store, settings, Host)
            controller.enqueue("GL99899", ["purity"])
            controller._prepare_next()
            self.assertFalse(controller.hosts)
            self.assertFalse(controller.state()["controls"]["start"])
            with self.assertRaises(Conflict):
                controller.command("disabled-start", "START")
            write_state(gate, {"enabled": True})
            controller._prepare_next()
            host = next(iter(controller.hosts.values()))
            self.assertEqual(host.messages[0]["command"], "PREPARE")
            controller.command("enabled-start", "START")
            write_state(gate, {"enabled": False})
            controller._apply_inference_gate()
            self.assertEqual([item["command"] for item in host.messages], ["PREPARE", "START", "STOP"])
            self.assertEqual(host.messages[-1]["reason"], "STOP")
            self.assertFalse(controller.state()["controls"]["start"])
