"""Prove default isolation, exact caches, scoring margins and dynamic priority."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from engines.purity import jewel_identity as identity
from engines.purity.tracking_optimization import (ExperimentalConfiguration,TRACKING_MODES,
    ExactCache,PerformanceProfiler,TrackingStrategy,make_strategy,original_matcher,diagnostics_text)


class Extractor:
    def __init__(self):self.calls=0
    def features(self,crops):
        self.calls+=1
        result=np.zeros((len(crops),8),np.float32);result[:,0]=1
        return result


class StrategyTests(unittest.TestCase):
    def test_cache_only_mode_skips_unused_per_jewel_movement_analysis(self):
        strategy=make_strategy(ExperimentalConfiguration('SLIC Cache Optimization'))
        # No tracks, hand model, or resized movement crops should be needed.
        strategy.prepare(object(),[],10.,None)
        self.assertEqual({},strategy.states)

    def test_defaults_are_original_logic_and_profiling_is_off(self):
        config=ExperimentalConfiguration()
        self.assertIsNone(make_strategy(config))
        self.assertEqual('Current Logic',config.acid_mode)
        self.assertFalse(config.profiling)
        with self.assertRaises(ValueError):ExperimentalConfiguration(tracking_mode='fast')

    def test_compare_only_uses_current_live_pipeline(self):
        config=ExperimentalConfiguration('Compare Mode','Multi-Region Logic')
        self.assertIsNone(make_strategy(config))
        self.assertEqual('Current Logic',config.manifest()['live_tracking_mode'])
        self.assertEqual('OFFLINE_SEQUENTIAL',config.manifest()['comparison_execution'])
        strategy=make_strategy(ExperimentalConfiguration('Compare Mode',profiling=True))
        self.assertFalse(strategy.dynamic);self.assertFalse(strategy.targeted);self.assertFalse(strategy.cache.enabled)

    def test_exact_cache_rejects_changed_inputs_and_returns_defensive_copies(self):
        now=[0.];profile=PerformanceProfiler(True,lambda:now[0])
        cache=ExactCache(True,profile,limit=2,ttl=1,clock=lambda:now[0]);calculate=Mock(return_value=np.array([1.,2.]))
        image=np.zeros((8,8,3),np.uint8)
        result=cache.get('sig',image,calculate,lambda x:True);result[0]=99
        self.assertEqual(1,cache.get('sig',image.copy(),calculate,lambda x:True)[0])
        self.assertEqual(1,calculate.call_count)
        altered=image.copy();altered[0,0]=1
        cache.get('sig',altered,calculate,lambda x:True)
        self.assertEqual(2,calculate.call_count)
        now[0]=2
        cache.get('sig',image,calculate,lambda x:True)
        self.assertEqual(3,calculate.call_count)

    def test_failed_or_disabled_results_are_never_cached(self):
        profile=PerformanceProfiler();image=np.zeros((2,2,3),np.uint8)
        for enabled,valid in ((False,True),(True,False)):
            cache=ExactCache(enabled,profile);calculate=Mock(return_value=None)
            for _ in range(2):cache.get('sig',image,calculate,lambda x:valid)
            self.assertEqual(2,calculate.call_count)

    def test_cache_is_bounded_and_shared_between_inference_consumers(self):
        cache=ExactCache(True,PerformanceProfiler(),limit=2)
        calculate=Mock(side_effect=lambda:(time.sleep(.02),np.array([1.]))[1]);image=np.zeros((4,4,3),np.uint8)
        threads=[threading.Thread(target=lambda:cache.get('x',image,calculate,lambda x:True)) for _ in range(4)]
        for thread in threads:thread.start()
        for thread in threads:thread.join(2)
        self.assertEqual(1,calculate.call_count)
        for i in range(5):cache.get('x',image+i,lambda:np.array([1.]),lambda x:True)
        self.assertLessEqual(len(cache.items),2)

    def test_targeted_scores_preserve_original_decision_margins(self):
        extractor=Extractor();base=identity.IdentityMatcher(extractor);base.ready=True;base.labels=list(range(1,16))
        vectors=np.zeros((16,8),np.float32);vectors[:,0]=-1;vectors[:2,0]=1
        base.index=identity._Index(8);base.index.add(vectors);base.owner=np.array(list(range(1,16))+[-1])
        q=(np.zeros((1,4),np.float32),np.ones(1,np.float32),100)
        base.sigs={j:[q] for j in base.labels}
        strategy=TrackingStrategy(ExperimentalConfiguration('Complete Optimized Tracking',profiling=True))
        optimized=strategy.wrap(base);crop=np.full((40,40,3),(0,200,220),np.uint8)
        with patch.object(identity,'superpixel_signature',return_value=q),patch('engines.purity.tracking_optimization.superpixel_signature',return_value=q):
            for difference in (0.,1.,5.,5.69,5.8,9.,20.,40.):
                gallery=np.zeros((1,4),np.float32);gallery[0,0]=difference
                base.sigs[2]=[(gallery,np.ones(1,np.float32),100)]
                expected=base.predict(crop);actual=optimized.predict(crop)
                self.assertEqual(expected[0],actual[0]);self.assertAlmostEqual(expected[1],actual[1],places=12)
                scores = base.signature_scores(crop)
                self.assertEqual(expected, base.predict(crop, signature_scores=scores))
                self.assertEqual(actual, optimized.predict(crop, signature_scores=scores))
        self.assertGreater(strategy.profile.totals.get('pruned',0),0)
        self.assertIs(base,original_matcher(optimized))
        self.assertIs(extractor,optimized.extractor.base)

    def test_dynamic_priority_has_no_fixed_resting_zone_and_keeps_all_tracks(self):
        strategy=TrackingStrategy(ExperimentalConfiguration('Dynamic Active/Resting Tracking'))
        tracks=[];dets=[]
        for jid,(x,y) in enumerate(((20,20),(180,180),(300,80)),1):
            box=np.array([x,y,x+20,y+20],float)
            tracks.append(SimpleNamespace(id=jid,box=box,det_seen=10.,state='OK',in_hand=False))
            dets.append(SimpleNamespace(box=box.copy(),c=np.array([x+10,y+10],float),idres=(jid,.99)))
        worker=SimpleNamespace(tracks=tracks,id_model=SimpleNamespace(ready=True),
            optimization_hand_observation=dict(status='NO_HAND_OBSERVED',timestamp=10.,landmarks=[]))
        frame=np.full((400,400,3),100,np.uint8)
        strategy.prepare(worker,dets,10,frame)
        worker.optimization_hand_observation['timestamp']=10.1
        strategy.prepare(worker,dets,10.1,frame)
        self.assertEqual(3,sum(v['state']=='RESTING' for v in strategy.states.values()))
        for d in dets[:2]:d.box+=50;d.c+=50
        worker.optimization_hand_observation['timestamp']=10.2
        strategy.prepare(worker,dets,10.2,frame)
        self.assertEqual('ACTIVE',strategy.states[1]['state']);self.assertEqual('ACTIVE',strategy.states[2]['state'])
        self.assertEqual(3,len(strategy.ordered(dets)))
        self.assertEqual(10.,tracks[0].det_seen)

    def test_cache_failure_returns_original_prediction(self):
        base=Mock(spec=['ready','predict']);base.ready=True;base.predict.return_value=(1,.95)
        strategy=TrackingStrategy(ExperimentalConfiguration('SLIC Cache Optimization'))
        matcher=strategy.wrap(base)
        with patch.object(strategy.cache,'get',side_effect=RuntimeError('cache unavailable')):
            self.assertEqual((1,.95),matcher.predict(np.zeros((8,8,3),np.uint8)))
        self.assertEqual('cache unavailable',strategy.failure)
        self.assertIs(base,original_matcher(matcher))
        self.assertEqual((1,.95),matcher.predict(np.zeros((8,8,3),np.uint8)))

    def test_missing_hands_or_identity_uncertainty_never_marks_jewel_resting(self):
        strategy=TrackingStrategy(ExperimentalConfiguration('Dynamic Active/Resting Tracking'))
        box=np.array([20.,20.,40.,40.]);track=SimpleNamespace(id=1,box=box,det_seen=10.,state='OK',in_hand=False)
        det=SimpleNamespace(box=box,c=np.array([30.,30.]),idres=(None,0.))
        worker=SimpleNamespace(tracks=[track],id_model=SimpleNamespace(ready=True))
        for t in (10.,10.1):strategy.prepare(worker,[det],t,np.zeros((80,80,3),np.uint8))
        self.assertEqual('ACTIVE',strategy.states[1]['state'])

    def test_profile_counts_actual_recorded_frames_and_observations(self):
        now=[0.];profile=PerformanceProfiler(True,lambda:now[0])
        profile.add('gold',2);profile.add('tracking',3);profile.add('cache_requests',4);profile.add('cache_hits',2)
        profile.add('missed');profile.add('rejected',2);profile.latency('identity',.003,1);now[0]=1.
        data=profile.snapshot([1,2],{1:dict(state='RESTING'),2:dict(state='ACTIVE')},SimpleNamespace(total_written=15),.2)
        self.assertEqual(2.,data['jewellery_inference_fps']);self.assertEqual(15.,data['camera_recording_fps'])
        self.assertEqual(.5,data['cache_hit_rate']);self.assertEqual(1,data['resting_jewel_count'])
        self.assertEqual(200.,data['frame_age_ms']);self.assertIn('Recording: 15.0',diagnostics_text(data))


if __name__=='__main__':unittest.main()
