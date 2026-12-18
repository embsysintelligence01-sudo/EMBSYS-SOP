"""Paired, read-only replay of purity recovery and clip preparation on saved frames."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import resource
import sys
import tempfile
import threading
import time
from types import MethodType, SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'engines/Jeweltracker')]

import cv2
import numpy as np

from acid_freshness import FreshAcidGate, normalized
from acid_test.onnx_detector import OnnxAcidDetector
from acid_test.runtime import DETECTOR_PATH
from evidence_archive import RetentionPolicy, encoder_available
from engines.purity.selective_recovery import ObservationCache, RecoveryBudget
from engines.purity.workflow import ContinuousMonitor, box_of
from session_evidence import FrameJournal
from simple_session import encode_budgeted, intel_encoder


def cpu_seconds():
    children=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+children.ru_utime+children.ru_stime


def timed(work):
    started,cpu=time.monotonic(),cpu_seconds()
    value=work()
    elapsed=time.monotonic()-started
    return value,dict(wall_seconds=elapsed,cpu_seconds=cpu_seconds()-cpu)


def benchmark(detector, root, record, entries, workdir):
    t0,t1=record.get('baseline_at'),record.get('finished')
    geometry=(record.get('stone_initialization') or {}).get('initial') or {}
    if t0 is None or t1 is None or geometry.get('quad') is None:
        return None
    entries=[item for item in entries if t0<=item['timestamp']<=t1 and (root/item['file']).is_file()]
    if len(entries)<12:
        return None
    quad=np.float32(geometry['quad'])
    stone=box_of(quad)
    t0=entries[0]['timestamp']
    cycle=record['cycle_id']
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        reader=FrameJournal(tmp)
        reader.close()
        reader.directory=root
        reader.entries=entries
        calls=[]
        class CountedDetector:
            def predict(self,*args):
                calls.append(1)
                return detector.predict(*args)
        runtime=SimpleNamespace(journal=reader,detector=CountedDetector(),detector_lock=threading.Lock(),
            acid_cancellations={},baseline_hands=None,recovery_acid_frames=60,acid_observations=ObservationCache(),
            _quad_at=lambda a,ts: quad,_pose_known=lambda a,ts: True,
            _first_acid_candidate=lambda a: record.get('application_candidate_at'))
        for name in ('_detect','_search_recording','_replay_acid','_acid_cancelled','_recover_baseline_frames','_baseline_hand_check'):
            setattr(runtime,name,MethodType(getattr(ContinuousMonitor,name),runtime))
        baseline=reader.read(entries[0])
        gate=FreshAcidGate(np.zeros((256,256),np.uint8),baseline,quad)
        saved=record.get('baseline_start_image')
        if saved and Path(saved).is_file():
            source=cv2.imread(saved)
            if source is not None:
                gate.baseline=source if source.shape[:2]==(256,256) else normalized(source,quad)

        # Reconstruct the same sparse live stream from genuine inputs once.
        # This measures post-capture work, with identical observations for both modes.
        for item in reader.between(t0,t1,fps=3):
            runtime._detect(reader.read(item),item['timestamp'],stone,cycle)
        live_calls=len(calls)
        observations=runtime.acid_observations.snapshot()
        pairs={}
        for mode in ('Legacy Replay','Fast Selective Recovery'):
            before=len(calls)
            runtime.acid_observations=ObservationCache()
            for key,value in observations:runtime.acid_observations.put(key,value)
            runtime.recovery_mode=mode
            budget=RecoveryBudget(mode)
            attempt=dict(id=cycle,started=t0,baseline_at=t0,stop_search=threading.Event(),
                         fresh_gate=gate.fork(),_recovery_budget=budget,post_rub_at=record.get('post_rub_at'))
            (found,details,_,_),metrics=timed(lambda:runtime._search_recording(attempt,t0,t1))
            pairs[mode]=dict(metrics,detector_calls=len(calls)-before,**budget.summary(),
                             supported_offset_seconds=found-t0 if found is not None else None,
                             application_verified=bool(details))

        archive={}
        exe=encoder_available()
        if exe:
            for copy_packets in (False,True):
                reader.copy_jpeg_packets=copy_packets
                filename=Path(tmp)/f'{copy_packets}.avi'
                clip,prep=timed(lambda:reader.clip(t0,t1,filename))
                codec,compression=timed(lambda:encode_budgeted(filename,Path(tmp)/'archive.avi',
                    8_000_000,RetentionPolicy(),exe,prefer_hardware=copy_packets))
                archive['packet_copy' if copy_packets else 'legacy']=dict(clip=prep,compression=compression,
                    codec=codec,input_frames=clip['frames'],source_codec_path=clip['source_codec_path'])
        return dict(session=root.name,cycle=cycle,source_frames=len(entries),live_observations=live_calls,
                    replay=pairs,archive=archive)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    detector=OnnxAcidDetector(DETECTOR_PATH)
    detector.predict(np.zeros((320,320,3),np.uint8),.30)
    results=[]
    for root in args.session:
        root=root.resolve()
        entries=[json.loads(row) for row in (root/'frames.jsonl').read_text().splitlines()]
        for record in json.loads((root/'session.json').read_text())['tests']:
            if record.get('acid_onset') is None:continue
            case=benchmark(detector,root,record,entries,args.output.parent)
            if case is not None:results.append(case)
    ffmpeg=encoder_available()
    report=dict(measured_at=datetime.now().astimezone().isoformat(),
                model_sha256=detector.model_sha256,hardware_encoder=intel_encoder(ffmpeg) if ffmpeg else None,
                scope='Paired recorded-frame recovery and CPU/archive component benchmark. Fixed saved stone geometry; live observations reconstructed at 3 fps.',
                cases=results)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(args.output)


if __name__=='__main__':
    main()
