"""The offline check must preserve original frame indices and timestamps."""
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from development.replay_multi_region import VideoJournal, fingerprint


class ReplayVideoTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'activity.avi'
        writer=cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'MJPG'),15,(40,32))
        self.assertTrue(writer.isOpened())
        for i in range(16):writer.write(np.full((32,40,3),(i*11,i*7,i*3),np.uint8))
        writer.release()
        self.clip=dict(path=str(self.path),timestamps=[10+i/15 for i in range(16)])

    def test_forward_skips_and_backward_seeks_read_the_original_frame(self):
        source=cv2.VideoCapture(str(self.path));expected=[]
        while True:
            ok,frame=source.read()
            if not ok:break
            expected.append(frame)
        source.release()
        journal=VideoJournal(self.clip)
        try:
            for index in (0,3,4,15,1,8):
                np.testing.assert_array_equal(expected[index],journal.read(journal.entries[index]))
        finally:journal.close()

    def test_resampled_video_cannot_silently_use_original_frame_timestamps(self):
        with self.assertRaisesRegex(ValueError,'frame count'):
            VideoJournal(dict(self.clip,timestamps=self.clip['timestamps'][:-1]))

    def test_cache_fingerprint_changes_if_source_geometry_or_time_changes(self):
        record=dict(cycle_id='cycle',rubbing_clip=self.clip,
                    stone_initialization=dict(initial=dict(quad=[[0,0],[1,0],[1,1],[0,1]])))
        original=fingerprint(record)
        record['rubbing_clip']['timestamps'][0]+=.01
        self.assertNotEqual(original,fingerprint(record))


if __name__=='__main__':unittest.main()
