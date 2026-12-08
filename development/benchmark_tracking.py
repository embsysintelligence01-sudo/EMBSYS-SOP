#!/usr/bin/env python3
"""Sequential recorded tracking benchmark; never opens a live camera.

Uses the original gold detector, identity gallery and update_tracks method.
Throughput excludes gallery training and shared hand-observation preparation.
Unannotated identity/recording/SOP accuracy is unavailable, never inferred from
agreement with Current Logic. Higher-count cases without footage stay missing.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'engines/Jeweltracker'),
              str(ROOT/'engines/Jeweltracker/pickup_trigger_box_standalone/jewel_tracker')]
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from engines.purity.tracking_optimization import ExperimentalConfiguration, TRACKING_MODES

COUNTS=(1,3,5,8,11,15)
EXECUTION_MODES=TRACKING_MODES[:4]


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def inventory(root):
    cases={}
    for path in sorted(Path(root).glob('*/session.json'),reverse=True):
        try:document=json.loads(path.read_text())
        except (OSError,ValueError):continue
        count=len(document.get('jewels',[]))
        if count in COUNTS and count not in cases:
            cases[count]=path.parent
    return cases


def clips_for_session(source):
    document=json.loads((source/'session.json').read_text());seen=set();clips=[]
    # Use the earliest test's rub AND acid clips to retain both operation phases.
    for record in sorted(document.get('tests',[]),key=lambda r:r.get('started',0)):
        for name in ('rubbing_clip','acid_clip'):
            clip=record.get(name) or {};raw=clip.get('path')
            if not raw:continue
            path=Path(raw);path=path if path.is_absolute() else source/path
            if not path.is_file():
                candidates=[p for p in source.rglob(path.name) if 'pending_review' not in p.parts]
                if not candidates:continue
                path=candidates[0]
            if path.resolve() in seen:continue
            seen.add(path.resolve());clips.append(dict(path=path,metadata=clip))
        if clips:break
    return document,clips


def iou(a,b):
    low=np.maximum(a[:2],b[:2]);high=np.minimum(a[2:],b[2:])
    inter=float(np.prod(np.maximum(0,high-low)))
    return inter/max(1.,float(np.prod(np.asarray(a)[2:]-a[:2])+np.prod(np.asarray(b)[2:]-b[:2]))-inter)


def identity_metrics(outputs,annotations):
    if not annotations:return dict(status='UNAVAILABLE',reason='No independent frame-level identity annotations')
    lookup={(f['clip'],f['frame']):f['jewels'] for f in annotations.get('frames',[])}
    total=correct=missed=switches=0;previous={};evaluated=0
    for row in outputs:
        truth=lookup.get((row['clip'],row['frame']))
        if truth is None:continue
        evaluated+=1;truth=[j for j in truth if j.get('visible',True)];total+=len(truth)
        predictions=[p for p in row['tracks'] if p['fresh']]
        if not truth or not predictions:missed+=len(truth);continue
        cost=np.asarray([[1-iou(j['bbox'],p['bbox']) for p in predictions] for j in truth])
        rows,cols=linear_sum_assignment(cost);matched=0
        for r,c in zip(rows,cols):
            if cost[r,c]>.5:continue
            matched+=1;tid=truth[r]['id'];pid=predictions[c]['id'];correct+=pid==tid
            if tid in previous and previous[tid]!=pid:switches+=1
            previous[tid]=pid
        missed+=len(truth)-matched
    return dict(status='MEASURED' if evaluated else 'UNAVAILABLE',annotated_frames=evaluated,
                identity_accuracy=correct/total if total else None,id_switches=switches,missed_visible_jewels=missed)


def agreement(reference,outputs):
    correct=total=0
    for left,right in zip(reference,outputs):
        a={p['id']:p for p in left['tracks'] if p['fresh']}
        b={p['id']:p for p in right['tracks'] if p['fresh']}
        for jid in set(a)|set(b):
            total+=1
            if jid in a and jid in b and iou(a[jid]['bbox'],b[jid]['bbox'])>=.5:correct+=1
    return correct/total if total else None


def prepare_hands(clips,checks,stride,max_frames):
    observations={};processed=0
    for number,clip in enumerate(clips):
        cap=cv2.VideoCapture(str(clip['path']));index=0
        try:
            while True:
                ok,frame=cap.read()
                if not ok:break
                if index%stride==0:
                    h,w=frame.shape[:2];quad=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
                    observation=checks._observe(frame,quad,0)
                    observations[(number,index)]={k:observation.get(k) for k in ('status','landmarks')}
                    processed+=1
                    if max_frames and processed>=max_frames:return observations
                index+=1
        finally:cap.release()
    return observations


def run_mode(tracker,source,clips,mode,model,extractor,hands,stride,max_frames,annotations):
    worker=tracker.Worker(0,None,continuous=True,visualization=False)
    worker.configure_experiments(ExperimentalConfiguration(mode,'Current Logic',True))
    strategy=worker.tracking_strategy
    # This benchmark measures the original tracking path only. It does not
    # manufacture trigger/SOP results from the tracking output.
    for name in ('update_rubbing','update_acid','check_done','evaluate','learn_ids'):
        setattr(worker,name,lambda *args,**kwargs:None)
    worker.mode='LOCKED';outputs=[];training_seconds=0;elapsed=0;decoded=0;latencies=[];base_offset=0
    for clip_number,clip in enumerate(clips):
        cap=cv2.VideoCapture(str(clip['path']));fps=cap.get(cv2.CAP_PROP_FPS) or 15
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));index=0
        timestamps=clip['metadata'].get('timestamps',[])
        use_original_times=len(timestamps)==count
        clip_start=clip['metadata'].get('actual_start',base_offset)
        try:
            while True:
                decoded_at=time.monotonic();ok,frame=cap.read()
                if not ok:break
                if index%stride:
                    index+=1;continue
                if max_frames and len(outputs)>=max_frames:break
                ts=timestamps[index] if use_original_times else clip_start+index/fps
                if outputs and ts<=outputs[-1]['timestamp']:
                    index+=1;continue
                observation=dict(hands.get((clip_number,index),dict(status='UNAVAILABLE',landmarks=[])),timestamp=ts)
                worker.optimization_hand_observation=observation
                worker.identity_observation_clock=lambda ts=ts:ts
                worker.frame_wh=(frame.shape[1],frame.shape[0]);worker.ensure_roi()
                started=time.perf_counter();dets,rejected=worker.detect(model,frame,worker.roi,captured_at=None)
                detection_seconds=time.perf_counter()-started
                if not worker.tracks:
                    if not dets:index+=1;continue
                    ordered=sorted(dets,key=lambda d:(int(d.box[1]),int(d.box[0])))
                    worker.tracks=[tracker.Track(i+1,d,ts) for i,d in enumerate(ordered)]
                    start_training=time.perf_counter()
                    gallery=tracker.IdentityMatcher(extractor)
                    gallery.train({i+1:tracker.crop_box(frame,d.box) for i,d in enumerate(ordered)},worker.negative_crops(frame),seed=0)
                    training_seconds+=time.perf_counter()-start_training
                    worker.id_model=worker.tracking_strategy.wrap(gallery) if worker.tracking_strategy else gallery
                    worker.tracks=[tracker.Track(i+1,d,ts) for i,d in enumerate(ordered)]
                    ids=(annotations or {}).get('initial_ids')
                    if ids and list(ids)!=list(range(1,len(ordered)+1)):
                        raise ValueError('Annotations must use initial reading-order IDs 1..N for this gallery')
                    started=time.perf_counter()
                else:
                    started=time.perf_counter()
                worker.update_tracks(dets,ts,frame)
                duration=detection_seconds+time.perf_counter()-started;elapsed+=duration;latencies.append(duration*1000)
                outputs.append(dict(clip=clip_number,frame=index,timestamp=ts,
                    tracks=[dict(id=tr.id,bbox=np.asarray(tr.box).tolist(),fresh=tr.det_seen==ts,det_seen=tr.det_seen)
                            for tr in worker.tracks]))
                decoded+=1;index+=1
        finally:cap.release()
        base_offset=clip_start+count/fps
        if max_frames and len(outputs)>=max_frames:break
    profile=strategy.profile.snapshot(worker.tracks,strategy.states)
    totals=profile['totals']
    profile['cache_hit_rate_over_run']=totals.get('cache_hits',0)/max(1,totals.get('cache_requests',0))
    return dict(mode=mode,frames=len(outputs),processing_fps=len(outputs)/elapsed if elapsed else 0,
        elapsed_seconds=elapsed,gallery_training_seconds=training_seconds,latency_ms_mean=float(np.mean(latencies)) if latencies else None,
        latency_ms_p95=float(np.percentile(latencies,95)) if latencies else None,profile=profile,
        identity=identity_metrics(outputs,annotations),initial_jewellery_count=len(outputs[0]['tracks']) if outputs else 0,outputs=outputs,
        optimizer_failure=strategy.failure,
        recording_reliability=dict(status='NOT_MEASURED',reason='Tracking replay does not execute live recording/trigger ownership'),
        sop_verification_accuracy=dict(status='NOT_MEASURED',reason='Requires annotated end-to-end SOP replay or a live validation trial'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,action='append',help='Completed session; repeat for multiple cases')
    parser.add_argument('--inventory',type=Path,help='Find 1/3/5/8/11/15-jewel sessions under this directory')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--annotations',type=Path,help='JSON keyed by session folder name with independent identity labels')
    parser.add_argument('--stride',type=int,default=3)
    parser.add_argument('--max-frames',type=int,default=0)
    args=parser.parse_args()
    if args.stride<1 or args.max_frames<0:parser.error('Invalid frame sampling configuration')
    sources=list(args.session or [])
    if args.inventory:sources+=list(inventory(args.inventory).values())
    sources=list(dict.fromkeys(p.resolve() for p in sources))
    if not sources:parser.error('Specify a completed session or an inventory directory')
    output=args.output.resolve()
    if any(output==s or s in output.parents for s in sources):parser.error('Benchmark output must be outside original sessions')
    output.mkdir(parents=True,exist_ok=True)
    annotations=json.loads(args.annotations.read_text()) if args.annotations else {}
    import jewel_tracker_5 as tracker
    from engines.purity.baseline_hands import BaselineHandChecks
    model=tracker.SharedGoldModel(tracker.MODEL_PATH);extractor=tracker.JewelIdModel();checks=BaselineHandChecks()
    report=dict(schema='tracking_benchmark_v1',execution='SEQUENTIAL_OFFLINE',stride=args.stride,
                max_frames=args.max_frames,requested_counts=list(COUNTS),cases=[],missing_counts=[],
                source_sha256={name:file_hash(ROOT/name) for name in (
                    'development/benchmark_tracking.py','engines/purity/tracker.py',
                    'engines/purity/tracking_optimization.py','engines/purity/jewel_identity.py')},
                timing_limitations='Single sequential trial per mode; thermal, model warmup and scheduling variance are not controlled')
    try:
        for source in sources:
            document,clips=clips_for_session(source);expected=len(document.get('jewels',[]))
            if not clips:
                report['cases'].append(dict(session=str(source),jewels=expected,status='MISSING_VIDEO'));continue
            case=dict(session=str(source),jewels=expected,status='MEASURED',
                      inputs=[dict(path=str(c['path']),sha256=file_hash(c['path'])) for c in clips],modes=[])
            hand_start=time.perf_counter();hands=prepare_hands(clips,checks,args.stride,args.max_frames)
            case['shared_hand_preparation_seconds']=time.perf_counter()-hand_start
            reference=None
            for mode in EXECUTION_MODES:
                result=run_mode(tracker,source,clips,mode,model,extractor,hands,args.stride,args.max_frames,annotations.get(source.name))
                trajectories=result.pop('outputs')
                if reference is None:reference=trajectories
                result['agreement_with_current_logic']=agreement(reference,trajectories)
                result['expected_count_matches_initial']=result['initial_jewellery_count']==expected
                result['speedup_vs_current']=result['processing_fps']/case['modes'][0]['processing_fps'] if case['modes'] and case['modes'][0]['processing_fps'] else 1.
                stem=mode.lower().replace(' ','_').replace('/','_')
                (output/(source.name+'_'+stem+'_tracks.json')).write_text(json.dumps(trajectories))
                case['modes'].append(result)
                print(json.dumps(dict(jewels=expected,mode=mode,fps=result['processing_fps'],identity=result['identity'])),flush=True)
            case['compare_mode']=dict(live_tracking_mode='Current Logic',execution='the four sequential runs above')
            report['cases'].append(case)
            (output/'benchmark.json').write_text(json.dumps(report,indent=2))
    finally:checks.close();model.close()
    covered={c['jewels'] for c in report['cases'] if c['status']=='MEASURED' and
             all(m['expected_count_matches_initial'] and not m['optimizer_failure'] for m in c['modes'])}
    report['missing_counts']=[n for n in COUNTS if n not in covered]
    report['validation_status']='INCOMPLETE' if report['missing_counts'] or not args.annotations else 'REQUIRES_RECORDING_AND_SOP_VALIDATION'
    (output/'benchmark.json').write_text(json.dumps(report,indent=2))
    rows=['| Jewels | Mode | Processing FPS | Speedup | Agreement with Current | Identity accuracy |',
          '|---|---|---:|---:|---:|---|']
    for case in report['cases']:
        for mode in case.get('modes',[]):
            agreement_value=mode['agreement_with_current_logic']
            rows.append(f"| {case['jewels']} | {mode['mode']} | {mode['processing_fps']:.2f} | {mode['speedup_vs_current']:.2f}x | {agreement_value if agreement_value is not None else 'unavailable'} | {mode['identity'].get('identity_accuracy','unavailable')} |")
    rows+=['','Missing recorded jewel counts: '+str(report['missing_counts']),
           'Agreement with Current Logic is not ground-truth accuracy. Recording/SOP accuracy was not measured.',
           report['timing_limitations']+'.',
           'Shared models were loaded once; each tracking mode ran sequentially with the same files and frame sampling.']
    (output/'benchmark.md').write_text('\n'.join(rows)+'\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
