"""Opt-in identity strategies. Current Logic keeps the original worker path.

Every dynamic mode consumes fresh full-frame gold detections. Caches contain
only exact-input mathematical results, never detections or detection times.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass, asdict
import copy
import hashlib
import math
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from engines.purity.jewel_identity import (IdentityMatcher, superpixel_signature,
    signature_similarity, TOP_K_MEAN, W_EMB, SIG_SIDE, SIG_MIN_VALID_PX, jewel_pixel_mask)

from shared.inference.resources import RESOURCE_MODES
from engines.purity.hand_entry import TRIGGER_MODES

TRACKING_MODES=('Current Logic','SLIC Cache Optimization','Dynamic Active/Resting Tracking',
                'Complete Optimized Tracking','Compare Mode')
ACID_MODES=('Current Logic','Multi-Region Logic','Compare Only')
from engines.purity.reaction_jobs import CLASSIFICATION_MODES
from engines.purity.selective_recovery import RECOVERY_MODES, COMPRESSION_MODES, COMPRESSION_ON_CLOSE


EVIDENCE_MODES = ('Current Logic', 'Live First — Recovery After STOP',
                  'Live Only — No Recorded Inference', 'Offline Compare')


@dataclass(frozen=True)
class ExperimentalConfiguration:
    tracking_mode: str='Current Logic'
    acid_mode: str='Current Logic'
    profiling: bool=False
    classification_mode: str='Current Logic'
    recovery_mode: str=RECOVERY_MODES[0]
    compression_mode: str=COMPRESSION_ON_CLOSE
    resource_mode: str=RESOURCE_MODES[0]
    evidence_mode: str=EVIDENCE_MODES[0]
    trigger_mode: str=TRIGGER_MODES[0]

    def __post_init__(self):
        if self.tracking_mode not in TRACKING_MODES:raise ValueError('Unknown tracking mode')
        if self.acid_mode not in ACID_MODES:raise ValueError('Unknown acid mode')
        if not isinstance(self.profiling,bool):raise ValueError('Profiling must be a boolean')
        if self.classification_mode not in CLASSIFICATION_MODES:raise ValueError('Unknown classification mode')
        if self.recovery_mode not in RECOVERY_MODES:raise ValueError('Unknown recovery mode')
        if self.compression_mode not in COMPRESSION_MODES:raise ValueError('Unknown compression mode')
        if self.evidence_mode not in EVIDENCE_MODES:raise ValueError('Unknown evidence mode')
        if self.resource_mode not in RESOURCE_MODES:raise ValueError('Unknown resource mode')
        if self.trigger_mode not in TRIGGER_MODES:raise ValueError('Unknown recording trigger mode')

    def manifest(self):
        return dict(asdict(self),live_tracking_mode=(
            'Current Logic' if self.tracking_mode=='Compare Mode' else self.tracking_mode),
            comparison_execution='OFFLINE_SEQUENTIAL' if self.tracking_mode=='Compare Mode' else None,
            live_resource_mode=RESOURCE_MODES[0] if self.resource_mode==RESOURCE_MODES[-1] else self.resource_mode,
            schema='purity_experimental_features_v1')


def exact_key(crop):
    array=np.ascontiguousarray(crop)
    return (array.shape,array.dtype.str,hashlib.blake2b(array,digest_size=16).digest())


class ExactCache:
    def __init__(self, enabled, profiler, limit=256, ttl=1., clock=time.monotonic):
        self.enabled=enabled;self.profiler=profiler;self.limit=limit;self.ttl=ttl;self.clock=clock
        self.items=OrderedDict()
        self.lock=threading.RLock()

    def get(self, kind, crop, calculate, valid):
        with self.lock:return self._get(kind,crop,calculate,valid)

    def _get(self, kind, crop, calculate, valid):
        if not self.enabled or crop is None or not getattr(crop,'size',0):return calculate()
        key=(kind,exact_key(crop));now=self.clock();entry=self.items.get(key)
        self.profiler.add('cache_requests')
        if entry is not None and 0<=now-entry[0]<=self.ttl:
            self.profiler.add('cache_hits');self.items.move_to_end(key)
            return copy.deepcopy(entry[1])
        if entry is not None:self.items.pop(key)
        value=calculate()
        if valid(value):
            self.items[key]=(now,copy.deepcopy(value))
            while len(self.items)>self.limit:self.items.popitem(last=False)
        return value

    def clear(self):
        with self.lock:self.items.clear()


class PerformanceProfiler:
    def __init__(self,enabled=False,clock=time.monotonic):
        self.enabled=enabled;self.clock=clock;self.lock=threading.RLock()
        self.events=deque(maxlen=16384);self.latencies={};self.individual={};self.totals={}
        self.started=clock();self.cpu_at=time.process_time();self.sample_at=self.started
        self.recorded_at=self.started;self.recorded_count=0

    def add(self,name,value=1):
        if not self.enabled:return
        with self.lock:
            self.events.append((self.clock(),name,value))
            self.totals[name]=self.totals.get(name,0)+value

    def latency(self,name,seconds,jewel_id=None):
        if not self.enabled:return
        ms=max(0.,float(seconds)*1000)
        with self.lock:
            self.latencies[name]=ms
            if jewel_id is not None:self.individual[str(jewel_id)]=ms

    def snapshot(self,tracks=(),states=None,journal=None,frame_age=None):
        now=self.clock();elapsed=max(.001,now-self.sample_at);cpu=time.process_time()
        with self.lock:
            while self.events and now-self.events[0][0]>2:self.events.popleft()
            window=max(.001,min(2.,now-self.started));counts={}
            for _,name,value in self.events:counts[name]=counts.get(name,0)+value
            written=getattr(journal,'total_written',0) if journal is not None else None
            recording_fps=None
            if written is not None:
                recording_fps=max(0,written-self.recorded_count)/max(.001,now-self.recorded_at)
                self.recorded_count=written;self.recorded_at=now
            rss=None
            try:rss=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/1024**2
            except (OSError,ValueError,IndexError):pass
            states=states or {};resting=sum(v['state']=='RESTING' for v in states.values())
            result=dict(enabled=self.enabled,jewellery_inference_fps=counts.get('gold',0)/window,
                tracking_update_fps=counts.get('tracking',0)/window,camera_recording_fps=recording_fps,
                jewellery_count=len(tracks),active_jewel_count=len(tracks)-resting,resting_jewel_count=resting,
                slic_calls_per_second=counts.get('slic',0)/window,
                identity_recognition_calls_per_second=counts.get('identity',0)/window,
                identity_feature_calls_per_second=counts.get('features',0)/window,
                cache_hit_rate=counts.get('cache_hits',0)/max(1,counts.get('cache_requests',0)),
                processing_latency_ms=dict(self.latencies),individual_processing_latency_ms=dict(self.individual),
                frame_age_ms=None if frame_age is None else max(0.,float(frame_age)*1000),
                cpu_percent=max(0.,(cpu-self.cpu_at)/elapsed*100),memory_mb=rss,
                missed_observations=self.totals.get('missed',0),rejected_observations=self.totals.get('rejected',0),
                unmatched_jewel_observations=self.totals.get('unmatched_jewels',0),
                identity_pruned_labels=self.totals.get('pruned',0),totals=dict(self.totals),
                jewel_states={str(k):dict(v) for k,v in states.items()})
            self.sample_at=now;self.cpu_at=cpu
            return result


class FeatureView:
    """Delegates to the already loaded extractor; no new network is created."""
    def __init__(self,base,strategy):self.base=base;self.strategy=strategy
    def __getattr__(self,name):return getattr(self.base,name)
    def features(self,crops,batch=32):
        if not self.strategy.cache.enabled:
            self.strategy.profile.add('features')
            return self.base.features(crops)
        rows=[]
        for crop in crops:
            def calculate(crop=crop):
                self.strategy.profile.add('features')
                return self.base.features([crop])[0]
            rows.append(self.strategy.cache.get('features',crop,calculate,
                lambda f:np.isfinite(f).all() and np.linalg.norm(f)>0))
        return np.asarray(rows,np.float32)


class StrategyMatcher(IdentityMatcher):
    def __init__(self,base,strategy):
        self.__dict__.update(base.__dict__)
        self.original=base
        self.strategy=strategy
        self.extractor=FeatureView(base.extractor,strategy)

    def _signature(self,crop):
        def calculate():
            if self.strategy.profile.enabled:
                self.strategy.profile.add('signature_requests')
                h,w=crop.shape[:2];factor=SIG_SIDE/max(h,w)
                sample=(cv2.resize(crop,(max(1,int(w*factor)),max(1,int(h*factor))),interpolation=cv2.INTER_AREA)
                        if factor<1 else crop)
                if int(jewel_pixel_mask(sample).sum())>=SIG_MIN_VALID_PX:self.strategy.profile.add('slic')
            return superpixel_signature(crop)
        return self.strategy.cache.get('signature',crop,calculate,
            lambda q:q is not None and np.isfinite(q[0]).all() and np.isfinite(q[1]).all())

    def signature_scores(self,crop):
        if self.strategy.failure:return self.original.signature_scores(crop)
        try:
            q=self._signature(crop)
            return {j:max((signature_similarity(q,g) for g in self.sigs[j]),default=0.)
                    if q is not None else 0. for j in self.labels}
        except Exception as exc:
            self.strategy.fail(exc)
            return self.original.signature_scores(crop)

    def scores(self,crop,*,signature_scores=None):
        if not self.strategy.targeted:
            return super().scores(crop,signature_scores=signature_scores)
        feat=self.extractor.features([crop]);sims,idx=self.index.search(feat,max(len(self.owner),1))
        sims,owners=sims[0],self.owner[idx[0]]
        emb={j:float(sims[owners==j][:TOP_K_MEAN].mean()) if np.any(owners==j) else 0. for j in self.labels}
        neg=sims[owners==-1];negative=float(neg[:TOP_K_MEAN].mean()) if len(neg) else 0.
        q=self._signature(crop) if signature_scores is None else None
        sig={};values=[]
        # Bound signature similarity by 1 (plus float roundoff). A label is
        # skipped only when it provably cannot enter the best two scores.
        for j in sorted(self.labels,key=lambda j:emb[j],reverse=True):
            upper=W_EMB*emb[j]+(1-W_EMB)*(1+1e-6)
            if len(values)>=2 and upper<sorted(values,reverse=True)[1]-1e-7:
                sig[j]=0.;self.strategy.profile.add('pruned');continue
            if signature_scores is not None:
                sig[j]=signature_scores[j]
            else:
                sig[j]=max((signature_similarity(q,g) for g in self.sigs[j]),default=0.) if q is not None else 0.
            values.append(W_EMB*emb[j]+(1-W_EMB)*sig[j])
        return {j:W_EMB*emb[j]+(1-W_EMB)*sig[j] for j in self.labels},emb,sig,negative

    def predict(self,crop,*,signature_scores=None):
        if self.strategy.failure:return self.original.predict(crop)
        start=time.perf_counter();self.strategy.profile.add('identity')
        try:return super().predict(crop,signature_scores=signature_scores)
        except Exception as exc:
            self.strategy.fail(exc)
            return self.original.predict(crop)
        finally:self.strategy.profile.latency('identity',time.perf_counter()-start,self.strategy.current_jewel)


class ProfiledLegacyMatcher:
    def __init__(self,base,strategy):self.base=base;self.strategy=strategy
    def __getattr__(self,name):return getattr(self.base,name)
    @property
    def ready(self):return self.base.ready
    @ready.setter
    def ready(self,value):self.base.ready=value
    def train(self,*args,**kwargs):self.strategy.cache.clear();return self.base.train(*args,**kwargs)
    def predict(self,crop):
        def calculate():
            self.strategy.profile.add('identity');self.strategy.profile.add('features')
            return self.base.predict(crop)
        if self.strategy.failure:return self.base.predict(crop)
        try:return self.strategy.cache.get('legacy_verdict',crop,calculate,
                lambda r:r[0] is not None and math.isfinite(float(r[1])))
        except Exception as exc:
            self.strategy.fail(exc);return self.base.predict(crop)


class TrackingStrategy:
    def __init__(self,config):
        self.config=config;self.mode=config.tracking_mode
        self.dynamic=self.mode in ('Dynamic Active/Resting Tracking','Complete Optimized Tracking')
        self.targeted=self.mode=='Complete Optimized Tracking'
        self.profile=PerformanceProfiler(config.profiling)
        self.cache=ExactCache(self.mode in ('SLIC Cache Optimization','Complete Optimized Tracking'),self.profile)
        self._context=threading.local()
        self.failure=None
        self.states={};self.previous={};self.priorities={};self.current_jewel=None;self.gates={}

    @property
    def current_jewel(self):return getattr(self._context,'jewel',None)

    @current_jewel.setter
    def current_jewel(self,value):self._context.jewel=value

    def fail(self,error):
        if self.failure is None:self.failure=str(error)
        self.cache.clear()

    def wrap(self,matcher):
        if matcher is None:return None
        if isinstance(matcher,(StrategyMatcher,ProfiledLegacyMatcher)):return matcher
        self.cache.clear()
        return StrategyMatcher(matcher,self) if isinstance(matcher,IdentityMatcher) else ProfiledLegacyMatcher(matcher,self)

    def prepare(self,worker,dets,t,frame):
        self.gates.clear();self.priorities={};new={}
        # Cache-only mode must not pay for movement/appearance analysis of
        # every jewel when neither dynamic scheduling nor profiling needs it.
        if not self.dynamic and not self.profile.enabled:return
        preview=getattr(worker,'recording_hand_preview',None) or {}
        trigger=getattr(getattr(worker,'continuous_monitor',None),'box_trigger',None)
        hand_known=(0<=t-preview.get('timestamp',-float('inf'))<=.5 and trigger is not None
                    and getattr(trigger,'hands',None) is not None and getattr(trigger,'hand_error',None) is None)
        points=[np.asarray(h['points']) for h in preview.get('hands',())] if hand_known else []
        observation=getattr(worker,'optimization_hand_observation',None)
        if observation and 0<=t-observation.get('timestamp',-float('inf'))<=.5 and observation.get('status') in ('OBSERVED','NO_HAND_OBSERVED'):
            hand_known=True;points=[np.asarray(p) for p in observation.get('landmarks',())]
        for tr in worker.tracks:
            candidates=[d for d in dets if self._iou(tr.box,d.box)>.5]
            d=candidates[0] if len(candidates)==1 else None
            fresh=d is not None and 0<=t-tr.det_seen<=.5
            near=False
            if d is not None:
                x1,y1,x2,y2=d.box;pad=.2*max(x2-x1,y2-y1)
                near=any(np.any((p[:,0]>=x1-pad)&(p[:,0]<=x2+pad)&(p[:,1]>=y1-pad)&(p[:,1]<=y2+pad)) for p in points)
            appearance=None
            if d is not None and frame is not None:
                box=np.asarray(d.box,int);h,w=frame.shape[:2]
                x1,y1=max(0,box[0]),max(0,box[1]);x2,y2=min(w,box[2]),min(h,box[3])
                if x2>x1 and y2>y1:appearance=cv2.resize(frame[y1:y2,x1:x2],(24,24),interpolation=cv2.INTER_AREA).astype(np.float32)
            old=self.previous.get(tr.id)
            stationary=(old is not None and appearance is not None and old['appearance'] is not None and
                float(np.abs(appearance-old['appearance']).mean())<=3 and
                float((np.abs(appearance-old['appearance']).max(axis=2)>12).mean())<=.05 and
                d is not None and np.linalg.norm(d.c-old['centre'])<=4)
            verdict=getattr(d,'idres',None) if d is not None else None
            contested=d is not None and sum(self._iou(other.box,d.box)>.5 for other in worker.tracks)>1
            uncertain=(tr.state!='OK' or getattr(tr,'in_hand',False) or not fresh or len(candidates)!=1
                       or contested or not getattr(worker.id_model,'ready',False)
                       or verdict is not None and verdict[0] is None)
            resting=stationary and not near and not uncertain and hand_known
            new[tr.id]=dict(state='RESTING' if resting else 'ACTIVE',reason=(
                'UNCERTAIN' if uncertain or not hand_known else 'HAND_INTERACTION' if near else
                'UNCHANGED' if stationary else 'MOVEMENT_OR_APPEARANCE_CHANGE'),source_timestamp=float(tr.det_seen))
            if d is not None:
                self.priorities[id(d)]=(0 if uncertain else 1 if not resting else 2,tr.id)
                self.previous[tr.id]=dict(appearance=appearance,centre=d.c.copy())
                if self.dynamic and not resting and (uncertain or near):d.idres=None
        self.states=new

    @staticmethod
    def _iou(a,b):
        low=np.maximum(a[:2],b[:2]);high=np.minimum(a[2:],b[2:])
        intersection=float(np.prod(np.maximum(0,high-low)))
        return intersection/max(1.,float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2]))-intersection)

    def ordered(self,dets):
        return sorted(dets,key=lambda d:self.priorities.get(id(d),(0,0))[0]) if self.dynamic else dets

    def context(self,d):self.current_jewel=self.priorities.get(id(d),(0,None))[1]

    def gate(self,tr,d,t,calculate):
        if not self.targeted:return calculate(tr,d,t)
        key=(id(tr),id(d),t)
        if key not in self.gates:self.gates[key]=calculate(tr,d,t)
        return self.gates[key]


def make_strategy(config):
    if config.tracking_mode in ('Current Logic','Compare Mode') and not config.profiling:return None
    return TrackingStrategy(config)


def original_matcher(matcher):
    if isinstance(matcher,StrategyMatcher):return matcher.original
    if isinstance(matcher,ProfiledLegacyMatcher):return matcher.base
    return matcher


def diagnostics_text(data):
    if data.get('error'):return 'Tracking optimization failed; Current Logic restored: '+data['error']
    if not data.get('enabled'):return 'Performance profiling disabled'
    def number(value):return 'unavailable' if value is None else f'{value:.1f}'
    latency=data.get('processing_latency_ms',{})
    return '\n'.join((
        f"Jewellery inference: {number(data['jewellery_inference_fps'])} FPS | Tracking: {number(data['tracking_update_fps'])} FPS | Recording: {number(data.get('camera_recording_fps'))} FPS",
        f"Jewels: {data['jewellery_count']} | Active: {data['active_jewel_count']} | Resting: {data['resting_jewel_count']}",
        f"SLIC: {number(data['slic_calls_per_second'])}/s | Identity: {number(data['identity_recognition_calls_per_second'])}/s | Cache hits: {data['cache_hit_rate']:.1%}",
        f"Inference latency: {number(latency.get('gold'))} ms | Tracking latency: {number(latency.get('tracking'))} ms | Frame age: {number(data.get('frame_age_ms'))} ms",
        'Individual identity latency (ms): '+str(data.get('individual_processing_latency_ms',{})),
        f"CPU: {number(data.get('cpu_percent'))}% | Memory: {number(data.get('memory_mb'))} MB | Missed: {data['missed_observations']} | Rejected: {data['rejected_observations']}"))
