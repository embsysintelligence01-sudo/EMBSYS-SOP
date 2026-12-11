"""Paired component benchmark on archived five-jewel camera clips."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'engines/Jeweltracker')]

import cv2
import numpy as np
from engines.purity import tracker
from engines.purity.classification_crop import extract_crop
from engines.purity.workflow import ContinuousMonitor
from shared.camera.resolution import REFERENCE_SIZE, RESOLUTIONS, project_points
from shared.camera.metrics import read_counters


def clip_frames(root, record, field, first, last, count):
    clip = record[field]
    name = Path(clip['path']).name
    compact_name = 'rubbing.avi' if field == 'rubbing_clip' else 'acid.avi'
    candidates = [root/record['cycle_id']/name, *root.glob(f"J*/{record['cycle_id']}/{compact_name}")]
    file = next((p for p in candidates if p.is_file()), None)
    if file is None:
        return {}
    capture = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG)
    timestamps = clip['timestamps']
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    archived_fps = capture.get(cv2.CAP_PROP_FPS)
    if frames > 0 and frames != len(timestamps) and archived_fps > 0:
        # Compact exports can change FPS and dimensions. Match playback time
        # to the source clip index. These timestamps are approximate.
        ratio = clip['playback_fps']/archived_fps
        timestamps = [timestamps[min(len(timestamps)-1, round(i*ratio))] for i in range(frames)]
    available = [i for i, ts in enumerate(timestamps) if first <= ts <= last]
    if not available:
        capture.release()
        return {}
    indices = set(available[i] for i in np.linspace(0, len(available)-1, min(count, len(available)), dtype=int))
    result = {}
    try:
        for i in range(max(indices)+1):
            if not capture.grab():
                break
            if i in indices:
                ok, image = capture.retrieve()
                if ok:
                    result[timestamps[i]] = image
    finally:
        capture.release()
    return result


def scaled_image(frame, size):
    return frame if frame.shape[1::-1] == size else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def mean(values):
    return round(float(np.mean(values)), 3) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--resolution', choices=RESOLUTIONS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    size = RESOLUTIONS[args.resolution]
    root = args.session.resolve()
    session = json.loads((root/'session.json').read_text())
    records = {}
    for record in session['tests']:
        owner = record.get('jewel_id') or record.get('recording_candidate_id')
        if (owner is not None and record.get('acid_onset') is not None
                and record.get('classification_baseline_window')
                and record.get('reaction_bbox')):
            records.setdefault(owner, record)
    if len(records) != 5:
        parser.error('The paired benchmark requires five separately assigned acid activities')

    worker = tracker.Worker(0, None, continuous=True, visualization=False)
    models = tracker.RubPhotoModels()
    gold = tracker.SharedGoldModel(tracker.MODEL_PATH)
    stone = tracker.StoneWatcher(None, tracker.StoneOnnxModel(tracker.STONE_MODEL_PATH), lambda: None)
    cache = tracker.AcidModelCache()
    detector, classifier = cache.get()
    acid = SimpleNamespace(detector=detector, detector_lock=Lock(), acid_cancellations={})
    zones = json.loads(Path(tracker.ZONES_FILE).read_text())
    roi = tracker.to_poly(project_points(zones['roi'], REFERENCE_SIZE, size).tolist())
    cv2.setNumThreads(2)
    blank = np.zeros((size[1], size[0], 3), np.uint8)
    worker.detect(gold, blank, roi)
    stone.model_box(blank, roi)
    models.marks(blank)
    del blank
    times = {name: [] for name in ('gold', 'stone', 'rub', 'acid', 'reaction_classifier', 'jpeg')}
    usage_keys = {'VmRSS', 'VmHWM', 'VmSwap'}
    swap_keys = {'pswpin', 'pswpout'}
    swaps_before = read_counters('/proc/vmstat', swap_keys)
    process_start = read_counters('/proc/self/status', usage_keys)
    cpu, start = time.process_time(), time.perf_counter()
    cases = {}
    raw_index = []
    if (root/'frames.jsonl').is_file():
        raw_index = [entry for line in (root/'frames.jsonl').read_text().splitlines()
                     if (root/(entry := json.loads(line))['file']).is_file()]

    def sources(record, field, first, last, count):
        raw = [row for row in raw_index if first <= row['timestamp'] <= last]
        if len(raw) >= count:
            chosen = [raw[i] for i in np.linspace(0,len(raw)-1,count,dtype=int)]
            return {row['timestamp']: cv2.imread(str(root/row['file'])) for row in chosen}, '2K originals'
        return clip_frames(root, record, field, first, last, count), 'archive clip'

    def timed(name, call):
        begin = time.perf_counter()
        output = call()
        times[name].append(time.perf_counter()-begin)
        return output

    try:
        for owner, record in records.items():
            onset = record['acid_onset']
            baseline_start, baseline_end = record['classification_baseline_window']
            geometry = record['stone_initialization']['initial']
            source_quad = project_points(geometry['quad'], REFERENCE_SIZE, size).astype(np.float32)
            (x1,y1),(x2,y2) = project_points(np.reshape(geometry['bbox'], (2,2)), REFERENCE_SIZE, size)
            stone_box = tuple(map(int, (x1,y1,x2,y2)))
            padded_box = project_points(np.reshape(record['reaction_bbox'], (2,2)), REFERENCE_SIZE, size).flatten()
            rub_frames, bench_source = sources(record, 'rubbing_clip', record['started']-3, record['started']-.1, 2)
            baseline, baseline_source = sources(record, 'rubbing_clip', baseline_start, baseline_end, 7)
            acid_frames, reaction_source = sources(record, 'acid_clip', onset, min(onset+5, record['finished']), 12)
            transition, transition_source = sources(record, 'acid_clip', baseline_end, onset, 7)
            case = dict(cycle_id=record['cycle_id'], archived_label=(record.get('prediction') or {}).get('prediction'),
                        sources=dict(bench=bench_source, baseline=baseline_source,
                                     transition=transition_source, reaction=reaction_source),
                        source_sizes={stage: sorted({image.shape[1::-1] for image in group.values()})
                                      for stage,group in [('bench',rub_frames),('baseline',baseline),
                                                          ('transition',transition),('reaction',acid_frames)]},
                        bench=[], rubbed=[], acid=[], stone=[], jpeg=[], component_classification=None)
            for ts, source in rub_frames.items():
                frame = scaled_image(source, size)
                detections, _ = timed('gold', lambda: worker.detect(gold, frame, roi))
                case['bench'].append(dict(timestamp=ts, boxes=[(d.box/[*size,*size]).tolist() for d in detections]))
                box = timed('stone', lambda: stone.model_box(frame, roi))
                case['stone'].append(dict(timestamp=ts, bbox=(np.asarray(box)/[*size,*size]).tolist() if box else None))
                encoded = timed('jpeg', lambda: cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,95])[1])
                decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if decoded.shape != source.shape:
                    decoded = cv2.resize(decoded, source.shape[1::-1],interpolation=cv2.INTER_LINEAR)
                case['jpeg'].append(dict(timestamp=ts, bytes=encoded.nbytes, psnr_db=cv2.PSNR(source, decoded)))
            for ts, source in list(baseline.items())[-2:]:
                frame = scaled_image(source, size)
                mask = timed('rub', lambda: models.marks(frame))
                case['rubbed'].append(dict(timestamp=ts, boxes=[
                    [x/size[0],y/size[1],(x+w)/size[0],(y+h)/size[1]]
                    for x,y,w,h in (cv2.boundingRect(c) for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0])]))
            for ts, source in list(acid_frames.items())[::4]:
                frame = scaled_image(source, size)
                found = timed('acid', lambda: ContinuousMonitor._detect(acid, frame, ts, stone_box, None)[2])
                case['acid'].append(dict(timestamp=ts, boxes=[(np.asarray(d['bbox'])/[*size,*size]).tolist() for d in found]))
            windows = [baseline, transition, acid_frames]
            stages = [[extract_crop(scaled_image(image,size),padded_box,source_quad,source_quad)
                       for image in window.values()] for window in windows]
            if all(stage and all(crop.size for crop in stage) for stage in stages):
                prediction = timed('reaction_classifier', lambda: classifier.predict(*stages))
                case['component_classification'] = dict(label=prediction['prediction'],
                    confidence=prediction['confidence'], frames=[len(stage) for stage in stages])
            cases[owner] = case
            print(f"{args.resolution} J{owner} sampled", flush=True)
    finally:
        gold.close()
        cache.close()

    swaps_after = read_counters('/proc/vmstat', swap_keys)
    elapsed = time.perf_counter()-start
    report = dict(scope='Offline component replay using the same archived camera samples and mapped saved geometry',
                  session=root.name, calibration_size=REFERENCE_SIZE, tested_size=size, native_camera=False,
                  gold_inference_and_filter_fps=round(len(times['gold'])/sum(times['gold']),2) if times['gold'] else None,
                  latency_ms={name: mean([1000*x for x in values]) for name,values in times.items()},
                  sample_counts={name: len(values) for name,values in times.items()},
                  replay_cpu_percent_one_core=round(100*(time.process_time()-cpu)/elapsed,2),
                  cpu_wall_seconds=round(elapsed,2), rss_start_kib=process_start,
                  rss_end_kib=read_counters('/proc/self/status', usage_keys),
                  process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  system_swap_page_delta={key: swaps_after[key]-swaps_before[key]
                                          for key in swaps_before.keys() & swaps_after.keys()},
                  cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
