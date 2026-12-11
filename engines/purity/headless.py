"""Run the production purity worker without widgets or preview rendering."""
import argparse
from collections import deque
import json
from pathlib import Path
import signal
import sys
import time

from shared.camera.metrics import read_counters
from shared.camera.resolution import REFERENCE_SIZE, RESOLUTIONS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, help='USB camera index; defaults to the saved connection')
    parser.add_argument('--resolution', choices=RESOLUTIONS, help='Requested native USB resolution')
    parser.add_argument('--zones', type=Path, help='Calibration file, defaults to the purity zones')
    parser.add_argument('--output', type=Path, help='Evidence root, defaults to the purity captures directory')
    parser.add_argument('--duration', type=float, help='Stop and finalize after this many seconds')
    options = parser.parse_args(argv)
    if options.duration is not None and options.duration <= 0:
        parser.error('--duration must be positive')

    from engines.purity import tracker
    from PyQt5 import QtCore

    saved = tracker.load_camera_settings()
    mode = saved['mode']
    camera = saved.get(mode, {})
    if options.camera is not None or mode == 'usb':
        source = options.camera if options.camera is not None else int(camera.get('index', 0))
    elif mode == 'custom':
        value = str(camera.get('url', '0'))
        source = int(value) if value.isdigit() else value
    else:
        source = tracker.dahua_url(camera)
    if isinstance(source, int):
        camera = dict(saved['usb'])
        if options.resolution:
            camera['resolution'] = options.resolution
    elif options.resolution:
        parser.error('Configure an RTSP stream resolution at the camera; --resolution applies to USB sources')

    zones_path = options.zones or Path(tracker.ZONES_FILE)
    try:
        zones = json.loads(zones_path.read_text()) if zones_path.is_file() else {}
    except (OSError, ValueError) as exc:
        parser.error(f'Cannot load camera calibration: {exc}')
    if options.output:
        tracker.CAPTURE_DIR = str(options.output.resolve())
    app = QtCore.QCoreApplication(sys.argv[:1])
    app.setApplicationName('EMBSYS purity')
    rub_models = tracker.RubPhotoModels()
    acid_models = tracker.AcidModelCache()
    worker = tracker.Worker(
        source, zones.get('roi'), zones.get('stone'), camera=camera, continuous=True,
        test_pts=zones.get('test'), rub_models=rub_models, acid_models=acid_models,
        visualization=False, calibration_size=REFERENCE_SIZE,
    )
    worker.camera_inference_samples = deque(maxlen=512)
    worker.set_recording_settings(dict(
        margin_percent=zones.get('stone_grip_margin_percent', 25),
        hand=zones.get('pinch_hand', 'Any'),
        pinch_px=zones.get('pinch_px', 460),
        gold_fallback=zones.get('box_gold_fallback', False),
    ))
    worker.event.connect(lambda message, level: print(message, file=sys.stderr, flush=True))

    def evidence_event(payload):
        if payload['kind'] == 'camera_format':
            print(json.dumps(dict(camera=payload['data'])), flush=True)
        elif payload['kind'] == 'result':
            result = payload['record']
            print(json.dumps(dict(jewel=result.get('jewel_id'), manifest=result.get('record_path'))), flush=True)

    worker.workflow.connect(evidence_event)
    worker.finished.connect(app.quit)
    signal.signal(signal.SIGINT, lambda *_: worker.stop())
    signal.signal(signal.SIGTERM, lambda *_: worker.stop())
    # Let Python dispatch signals even on idle benches with no Qt events.
    wake = QtCore.QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(200)
    measured_at, previous_cpu, previous_frames = time.monotonic(), time.process_time(), 0
    previous_swap = read_counters('/proc/vmstat', {'pswpin', 'pswpout'})

    def write_metrics():
        nonlocal measured_at, previous_cpu, previous_frames, previous_swap
        monitor = worker.continuous_monitor
        if monitor is None or worker.source_geometry is None:
            return
        now, cpu = time.monotonic(), time.process_time()
        interval = now-measured_at
        if interval <= 0:
            return
        gold = [latency for observed,latency in worker.camera_inference_samples.copy()
                if observed >= measured_at]
        with monitor.performance_lock:
            acid = [latency for source,latency in monitor.live_inference if time.time()-source <= interval]
        frames = monitor.journal.total_written
        swap = read_counters('/proc/vmstat', {'pswpin', 'pswpout'})
        metrics = dict(timestamp=time.time(), actual_size=worker.source_geometry,
            interval_seconds=interval, gold_inference_fps=len(gold)/interval,
            gold_model_ms=1000*sum(gold)/len(gold) if gold else None,
            acid_model_ms=1000*sum(acid)/len(acid) if acid else None,
            recording_fps=(frames-previous_frames)/interval,
            recorder_backlog=monitor.journal.queue.qsize(),
            cpu_percent_one_core=100*(cpu-previous_cpu)/interval,
            process_memory_kib=read_counters('/proc/self/status', {'VmRSS', 'VmHWM', 'VmSwap'}),
            system_swap_pages={key: swap[key]-previous_swap[key] for key in swap.keys() & previous_swap.keys()})
        try:
            with (monitor.directory/'camera_performance.jsonl').open('a') as output:
                output.write(json.dumps(metrics)+'\n')
        except OSError as exc:
            print(f'Camera metrics could not be saved: {exc}', file=sys.stderr)
        measured_at, previous_cpu, previous_frames, previous_swap = now, cpu, frames, swap

    metrics_timer = QtCore.QTimer()
    metrics_timer.timeout.connect(write_metrics)
    metrics_timer.start(5000)
    if options.duration is not None:
        QtCore.QTimer.singleShot(round(options.duration*1000), worker.stop)
    worker.start()
    result = app.exec_()
    worker.stop()
    worker.wait()
    acid_models.close()
    monitor = worker.continuous_monitor
    if monitor is not None:
        print(json.dumps(dict(session=str(monitor.directory), tests=len(monitor.tests),
                              finalization_errors=monitor.finalization_errors)), flush=True)
    return 1 if monitor is None or monitor.finalization_errors or worker.source_geometry is None else result
