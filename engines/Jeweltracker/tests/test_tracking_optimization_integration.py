"""Synthetic functional coverage; these are not recorded accuracy benchmarks."""
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import jewel_tracker_5 as tracker
from engines.purity.tracking_optimization import ExperimentalConfiguration,TRACKING_MODES,StrategyMatcher
from test_sop_revision import monitor_case


class TrackingOptimizationIntegrationTests(unittest.TestCase):
    def detection(self,x,y):
        return tracker.Det(np.array([x-10,y-10,x+10,y+10],float),np.array([x,y],float),400,.95)

    def worker(self,mode):
        w=tracker.Worker(0,[[0,0],[799,0],[799,599],[0,599]],continuous=True,visualization=False)
        w.configure_experiments(ExperimentalConfiguration(mode,profiling=True))
        for name in ('update_rubbing','update_acid','evaluate','check_done'):setattr(w,name,Mock())
        w.mode='LOCKED'
        return w

    def test_all_counts_allow_arbitrary_positions_and_multiple_movers_without_fake_timestamps(self):
        for count in (1,3,5,8,11,15):
            for mode in TRACKING_MODES:
                with self.subTest(count=count,mode=mode):
                    w=self.worker(mode)
                    centres=[(60+(i%5)*120,60+(i//5)*120) for i in range(count)]
                    if count>1:centres[-1]=(635,415)  # beside stone, never a fixed resting zone
                    w.stone_drawn=(650,400,740,490)
                    w.tracks=[tracker.Track(i+1,self.detection(x,y),10) for i,(x,y) in enumerate(centres)]
                    frame=np.full((600,800,3),200,np.uint8)
                    w.optimization_hand_observation=dict(status='NO_HAND_OBSERVED',timestamp=10.1,landmarks=[])
                    dets=[self.detection(x+(8 if i<2 else 0),y) for i,(x,y) in enumerate(centres)]
                    w.update_tracks(dets,10.1,frame)
                    self.assertEqual(list(range(1,count+1)),[t.id for t in w.tracks])
                    for i,t in enumerate(w.tracks):np.testing.assert_array_equal(dets[i].box,t.box)
                    w.optimization_hand_observation['timestamp']=10.2
                    w.update_tracks(dets[1:],10.2,frame)
                    self.assertEqual(10.1,w.tracks[0].det_seen)
                    self.assertEqual(count,len(w.tracks))

    def test_detector_thresholds_resolution_and_source_timestamp_are_unchanged_for_every_mode(self):
        calls=[]
        for mode in TRACKING_MODES:
            w=self.worker(mode)
            model=SimpleNamespace(predict=Mock(return_value=[SimpleNamespace(boxes=None)]))
            frame=np.zeros((600,800,3),np.uint8)
            w.detect(model,frame,w.roi,captured_at=123.4)
            calls.append(model.predict.call_args.kwargs)
            self.assertEqual(123.4,calls[-1]['_captured_at'])
        for call in calls[1:]:self.assertEqual(calls[0],call)

    def test_failed_optimizer_returns_to_the_original_matcher_without_touching_tracks(self):
        w=self.worker('Complete Optimized Tracking')
        base=w.id_model;base.ready=True
        w.id_model=w.tracking_strategy.wrap(base)
        self.assertIsInstance(w.id_model,StrategyMatcher)
        tracks=[SimpleNamespace(id=1,det_seen=10)];w.tracks=tracks
        w.restore_current_tracking(RuntimeError('injected optimization failure'))
        self.assertIs(base,w.id_model);self.assertIsNone(w.tracking_strategy)
        self.assertIs(tracks,w.tracks);self.assertEqual(10,tracks[0].det_seen)
        w.configure_experiments(ExperimentalConfiguration())
        self.assertIs(base,w.id_model);self.assertIsNone(w.tracking_strategy)

    def test_worker_rejects_configuration_change_once_running(self):
        w=self.worker('Current Logic')
        with patch.object(w,'isRunning',return_value=True):
            with self.assertRaises(RuntimeError):w.configure_experiments(ExperimentalConfiguration('SLIC Cache Optimization'))
        self.assertEqual('Current Logic',w.experimental_configuration.tracking_mode)

    def test_selected_configuration_is_in_final_session_manifest(self):
        with monitor_case() as (monitor,events):
            config=ExperimentalConfiguration('Complete Optimized Tracking','Multi-Region Logic',True).manifest()
            monitor.set_experimental_configuration(config)
            monitor.report()
            manifest=json.loads((monitor.directory/'session.json').read_text())
            self.assertEqual(config,manifest['experimental_configuration'])
            with patch.object(monitor,'is_alive',return_value=True):
                with self.assertRaises(RuntimeError):monitor.set_experimental_configuration(ExperimentalConfiguration().manifest())
            self.assertEqual(config,json.loads((monitor.directory/'experimental_configuration.json').read_text()))


if __name__=='__main__':unittest.main()
