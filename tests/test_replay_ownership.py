"""Recorded fixtures can be checked while a separate live camera is in use."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from services.ownership import CameraOwnership,RecordedSourceOwnership


class ReplayOwnershipTests(unittest.TestCase):
    def test_live_guard_remains_exclusive_and_file_replay_has_a_separate_lock(self):
        with tempfile.TemporaryDirectory() as tmp,patch('services.ownership.tempfile.gettempdir',return_value=tmp):
            source=Path(tmp)/'fixture.avi';source.write_bytes(b'fixture')
            with patch('services.ownership.camera_owners',return_value=[]):
                with CameraOwnership() as live:
                    with self.assertRaises(RuntimeError):CameraOwnership().acquire()
                    with patch('services.ownership.camera_owners',side_effect=AssertionError('replay must not probe a camera')):
                        with RecordedSourceOwnership(source):
                            with self.assertRaises(RuntimeError):RecordedSourceOwnership(source).acquire()

    def test_devices_directories_and_missing_sources_cannot_use_replay_ownership(self):
        for source in ('/dev/null','/dev','/missing-replay-source'):
            with self.subTest(source=source),self.assertRaises((ValueError,FileNotFoundError)):
                RecordedSourceOwnership(source)
