#!/usr/bin/env python3
"""Replay saved activity clips through shared purity models, outside original evidence.

Uses the cycle's saved initial stone corners. It validates patch tracking and
classification inputs on stationary-stone footage; it is not a live-camera or
stone-motion validation. Observation caches contain numeric arrays, never pickle.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import threading
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'engines/Jeweltracker'),
              str(ROOT/'engines/Jeweltracker/pickup_trigger_box_standalone/jewel_tracker')]
import cv2
import numpy as np
from engines.purity.multi_region import MultiRegionSession
from engines.purity.acid_freshness import DEST


class VideoJournal:
    """Read original AVI frames using the authoritative timestamp sidecar."""
    def __init__(self, clip):
        self.capture=cv2.VideoCapture(clip['path'])
        if not self.capture.isOpened(): raise OSError('Cannot read activity clip: '+clip['path'])
        if int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))!=len(clip['timestamps']):
            self.capture.release()
            raise ValueError('Video frame count differs from its original timestamps; use an original activity clip')
        self.entries=[dict(timestamp=ts,index=i) for i,ts in enumerate(clip['timestamps'])]

    def between(self,start,end,fps=None):
        result=[];last=-float('inf')
        for entry in self.entries:
            ts=entry['timestamp']
            if start<=ts<=end and (fps is None or ts-last>=1/fps-.001):
                result.append(entry);last=ts
        return result

    def read(self,entry):
        index=entry['index']
        current=int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        if current<=index and index-current<=60:
            for _ in range(index-current):
                if not self.capture.grab():raise OSError('Cannot advance to the original video frame')
        elif current!=index:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,frame=self.capture.read()
        if not ok: raise OSError(f'Cannot read activity frame {index}')
        return frame

    def close(self): self.capture.release()


def picture(directory,name,frame):
    path=Path(directory)/(name+'.jpg');path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),frame):raise OSError('Cannot save replay evidence')
    return str(path)


def fingerprint(record):
    clip=record['rubbing_clip'];stat=Path(clip['path']).stat()
    source=dict(cycle_id=record['cycle_id'],path=clip['path'],bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
                timestamps=clip['timestamps'],geometry=record['stone_initialization']['initial'],
                detector_input='ContinuousMonitor._detect / saved initial stone bbox / v1')
    return hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()


def collect(record, cache, detector, checks, models):
    from engines.purity.workflow import ContinuousMonitor
    quad=np.asarray(record['stone_initialization']['initial']['quad'],np.float32)
    clip=record['rubbing_clip'];journal=VideoJournal(clip)
    rows=[];hand_masks=[];mark_masks=[];lastmark=-float('inf')
    runtime=SimpleNamespace(detector=detector,detector_lock=threading.Lock(),acid_cancellations={})
    stone=tuple(record['stone_initialization']['initial']['bbox'])
    try:
        for entry in journal.between(record['started'],record['finished'],fps=5):
            ts=entry['timestamp'];frame=journal.read(entry)
            _,_,found=ContinuousMonitor._detect(runtime,frame,ts,stone,record['cycle_id'])
            found=[d for d in found if cv2.pointPolygonTest(quad,
                ((d['bbox'][0]+d['bbox'][2])/2,(d['bbox'][1]+d['bbox'][3])/2),False)>=0]
            hands=checks._observe(frame,quad,ts)
            marks=None
            if ts-lastmark>=.45:
                lastmark=ts
                mask,_=models.mark_observation(frame)
                marks=cv2.warpPerspective(mask,cv2.getPerspectiveTransform(quad,DEST),(256,256),flags=cv2.INTER_NEAREST)>0
            rows.append(dict(timestamp=ts,index=entry['index'],found=found,hand_status=hands['status'],marks=marks is not None))
            hand_masks.append(hands.get('mask',np.zeros((256,256),bool)))
            mark_masks.append(marks if marks is not None else np.zeros((256,256),bool))
    finally:journal.close()
    np.savez_compressed(cache.with_suffix('.npz'),quad=quad,hands=np.asarray(hand_masks),marks=np.asarray(mark_masks))
    cache.with_suffix('.json').write_text(json.dumps(dict(rows=rows,detector_sha256=detector.model_sha256,
                                                         source_fingerprint=fingerprint(record))))


def replay(record, cache, previous, output, classifier=None):
    metadata=json.loads(cache.with_suffix('.json').read_text())
    if metadata.get('source_fingerprint')!=fingerprint(record):
        raise ValueError('Observation cache does not match the original clip, timestamps and geometry')
    with np.load(cache.with_suffix('.npz'),allow_pickle=False) as arrays:
        quad=arrays['quad'];hand_masks=arrays['hands'];mark_masks=arrays['marks']
        journal=VideoJournal(record['rubbing_clip']);session=MultiRegionSession('Multi-Region Logic',previous)
        try:
            for i,row in enumerate(metadata['rows']):
                if record['rubbing_clip']['timestamps'][row['index']]!=row['timestamp']:
                    raise ValueError('Observation timestamp does not match the original video frame')
                frame=journal.read(row)
                session.observe(frame,quad,row['found'],row['timestamp'],dict(status=row['hand_status'],mask=hand_masks[i]))
                if row['marks']:session.observe_marks(mark_masks[i],row['timestamp'])
            session.close(record['finished'])
            if classifier is not None:
                session.classify(journal,classifier,picture,output)
        finally:journal.close()
    result=session.snapshot(record['finished'])
    output.mkdir(parents=True,exist_ok=True)
    (output/'result.json').write_text(json.dumps(result,indent=2))
    for patch in session.patches:
        if patch['active']:previous |= patch['mask'].astype(np.uint8)*255
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--cached-only',action='store_true',help='Use existing numeric observation caches')
    parser.add_argument('--classify',action='store_true',help='Run the existing temporal classifier for eligible reactions')
    parser.add_argument('--refresh',action='store_true',help='Recompute cached model observations')
    parser.add_argument('--expect-applications',type=int,help='Assert an annotated application count per cycle')
    args=parser.parse_args()
    source=args.session.resolve();output=args.output.resolve()
    if output==source or source in output.parents:parser.error('Output must be outside the original session')
    if args.refresh and args.cached_only:parser.error('--refresh cannot be combined with --cached-only')
    raw=(source/'session.json').read_bytes();document=json.loads(raw)
    output.mkdir(parents=True,exist_ok=True);cache=output/'observations';cache.mkdir(exist_ok=True)
    detector=classifier=checks=models=None
    if not args.cached_only or args.classify:
        from engines.purity.acid.integration import AcidModelCache
        detector,classifier=AcidModelCache().get()
    if not args.cached_only:
        from engines.purity.baseline_hands import BaselineHandChecks
        from engines.purity.rubbing import RubPhotoModels
        checks=BaselineHandChecks();models=RubPhotoModels()
    previous=np.zeros((256,256),np.uint8);summary=[]
    try:
        for record in sorted(document['tests'],key=lambda r:r['started']):
            stem=cache/record['cycle_id']
            if not args.cached_only:
                reusable=False
                if not args.refresh and stem.with_suffix('.json').exists() and stem.with_suffix('.npz').exists():
                    existing=json.loads(stem.with_suffix('.json').read_text())
                    reusable=(existing.get('source_fingerprint')==fingerprint(record)
                              and existing.get('detector_sha256')==detector.model_sha256)
                if not reusable:collect(record,stem,detector,checks,models)
            result=replay(record,stem,previous,output/record['cycle_id'],classifier if args.classify else None)
            row=dict(jewel_id=record.get('jewel_id'),candidate_id=record.get('recording_candidate_id'),cycle_id=record['cycle_id'],
                old_count=(record.get('multi_region') or {}).get('acid_application_count'),
                new_count=result['acid_application_count'],rub_regions=result['rubbed_region_count'],
                classifications=[t['classification_status'] for t in result['acid_tests']],
                predictions=[t.get('prediction') for t in result['acid_tests']])
            summary.append(row);print(json.dumps(row),flush=True)
    finally:
        if checks is not None:checks.close()
        if models is not None:models.close()
    report=dict(source=str(source),source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
        alignment='SAVED_INITIAL_STONE_CORNERS_PER_CYCLE',
        limitation='Offline stationary-stone replay. Live scheduling and stone movement require separate validation.',tests=summary)
    passed=args.expect_applications is None or all(r['new_count']==args.expect_applications for r in summary)
    report['validation']=dict(expected_applications_per_cycle=args.expect_applications,passed=passed)
    (output/'summary.json').write_text(json.dumps(report,indent=2))
    return 0 if passed else 1


if __name__=='__main__':raise SystemExit(main())
