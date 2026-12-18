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
from shared.inference.resources import RESOURCE_MODES, configure_cpu_libraries
from engines.purity.tracking_optimization import EVIDENCE_MODES
from engines.purity.hand_entry import TRIGGER_MODES
from engines.purity.deferred_classification import CURRENT, DEFERRED_MODES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, help='USB camera index; defaults to the saved connection')
    parser.add_argument('--replay', type=Path, help='Use recorded footage instead of opening a camera')
    parser.add_argument('--replay-gold-model', choices=('shared.gold', 'purity.small_jewel_int8'),
                        help='Select the old or new gold model for an offline replay')
    parser.add_argument('--replay-observations', type=Path,
                        help='Save raw detections, registration and temporary tracking matches to JSONL')
    parser.add_argument('--trigger-mode', choices=TRIGGER_MODES, default=TRIGGER_MODES[0])
    parser.add_argument('--evidence-mode', choices=EVIDENCE_MODES[:-1], default=EVIDENCE_MODES[0])
    parser.add_argument('--classification-mode', choices=(CURRENT, *DEFERRED_MODES), default=CURRENT)
    parser.add_argument('--resource-mode', choices=RESOURCE_MODES[:-1], default=RESOURCE_MODES[0])
    parser.add_argument('--resolution', choices=RESOLUTIONS, help='Requested native USB resolution')
    parser.add_argument('--zones', type=Path, help='Calibration file, defaults to the purity zones')
    parser.add_argument('--output', type=Path, help='Evidence root, defaults to the purity captures directory')
    parser.add_argument('--duration', type=float, help='Stop and finalize after this many seconds')
    parser.add_argument('--preview', action='store_true', help='Show a lightweight operator preview during a diagnostic test')
    options = parser.parse_args(argv)
    if options.duration is not None and options.duration <= 0:
        parser.error('--duration must be positive')
    if (options.replay_gold_model or options.replay_observations) and not options.replay:
        parser.error('--replay-gold-model and --replay-observations require recorded footage')

    from engines.purity import tracker
    from engines.purity.tracking_optimization import ExperimentalConfiguration
    from PyQt5 import QtCore
    import cv2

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
    grabber_factory = None
    if options.replay:
        if options.camera is not None or options.resolution or not options.replay.is_file():
            parser.error('--replay requires a video file and excludes USB camera options')
        from engines.sealing.camera import VideoFileGrabber
        source, camera, grabber_factory = str(options.replay.resolve()), {}, VideoFileGrabber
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
    if options.preview:
        from PyQt5 import QtWidgets, QtGui
        app = QtWidgets.QApplication(sys.argv[:1])
    else:
        app = QtCore.QCoreApplication(sys.argv[:1])
    app.setApplicationName('EMBSYS purity')
    rub_models = tracker.RubPhotoModels()
    acid_models = tracker.AcidModelCache()
    worker = tracker.Worker(
        source, zones.get('roi'), zones.get('stone'), camera=camera, continuous=True,
        test_pts=zones.get('test'), rub_models=rub_models, acid_models=acid_models,
        visualization=options.preview, calibration_size=REFERENCE_SIZE,
        grabber_factory=grabber_factory,
    )
    if options.replay_gold_model:
        worker.gold_model_path = str(tracker.model_path(options.replay_gold_model))
    worker.configure_experiments(ExperimentalConfiguration(profiling=True, resource_mode=options.resource_mode,
                                                          classification_mode=options.classification_mode, evidence_mode=options.evidence_mode,
                                                          trigger_mode=options.trigger_mode))
    configure_cpu_libraries(worker.resources.mode, tracker.TORCH_THREADS, cv2.getNumThreads())
    worker.require_pickup_ownership = True
    worker.camera_inference_samples = deque(maxlen=512)
    worker.set_recording_settings(dict(
        margin_percent=zones.get('stone_grip_margin_percent', 25),
        hand=zones.get('pinch_hand', 'Any'),
        pinch_px=zones.get('pinch_px', 460),
        gold_fallback=zones.get('box_gold_fallback', False),
    ))
    worker.event.connect(lambda message, level: print(message, file=sys.stderr, flush=True))

    stop_at = released_at = None

    def request_stop():
        nonlocal stop_at
        if stop_at is None:
            stop_at = time.monotonic()
            print(json.dumps(dict(live_resources_at_stop=worker.resources.snapshot())), flush=True)
        worker.stop()

    def measure_release():
        nonlocal released_at
        if released_at is None and worker.packet_capture_stopped.is_set():
            released_at = time.monotonic()

    def evidence_event(payload):
        if payload['kind'] == 'camera_format':
            print(json.dumps(dict(camera=payload['data'])), flush=True)
            if options.replay and options.duration is not None:
                stop_timer.start(round(options.duration * 1000))
        elif payload['kind'] == 'result':
            result = payload['record']
            print(json.dumps(dict(jewel=result.get('jewel_id'), manifest=result.get('record_path'))), flush=True)

    worker.workflow.connect(evidence_event)
    worker.initialization.connect(
        lambda state: print(json.dumps({'initialization': state}), flush=True)
    )
    worker.finished.connect(app.quit)
    signal.signal(signal.SIGINT, lambda *_: request_stop())
    signal.signal(signal.SIGTERM, lambda *_: request_stop())
    if options.preview:
        window = QtWidgets.QWidget()
        window.setWindowTitle('EMBSYS — Live verification diagnostic')
        layout = QtWidgets.QVBoxLayout(window)
        label = QtWidgets.QLabel(options.evidence_mode)
        video = QtWidgets.QLabel('Waiting for Full HD camera…')
        video.setMinimumSize(960, 540)
        layout.addWidget(label)
        layout.addWidget(video)
        stop_button = QtWidgets.QPushButton('STOP and finalize evidence')
        stop_button.clicked.connect(request_stop)
        layout.addWidget(stop_button)
        worker.initialization.connect(lambda state: label.setText(
            f"{options.evidence_mode} | {state['mode']} | Registered: {state['jewel_ids']} | "
            f"Identity ready: {state['gallery_ready']}"))
        def render_preview():
            if worker.grabber is None:
                return
            frame, timestamp = worker.grabber.latest(copy_frame=False)
            if frame is None:
                return
            with worker.resources.measure('preview_ui'):
                image = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
                if worker.simplified_trigger:
                    image = worker.gold_preview.render(image, timestamp, source_shape=frame.shape)
                image = worker.preview.render(image, timestamp, source_shape=frame.shape)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                qimage = QtGui.QImage(image.data, 960, 540, image.strides[0], QtGui.QImage.Format_RGB888)
                video.setPixmap(QtGui.QPixmap.fromImage(qimage))
        preview_timer = QtCore.QTimer()
        preview_timer.timeout.connect(render_preview)
        preview_timer.start(200)
        window.show()
        app.lastWindowClosed.connect(request_stop)
    # Let Python dispatch signals even on idle benches with no Qt events.
    wake = QtCore.QTimer()
    wake.timeout.connect(measure_release)
    wake.start(50)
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
    stop_timer = QtCore.QTimer()
    stop_timer.setSingleShot(True)
    stop_timer.timeout.connect(request_stop)
    if options.duration is not None and not options.replay:
        stop_timer.start(round(options.duration * 1000))
    observations = None
    if options.replay_observations:
        try:
            observations = options.replay_observations.open('x', encoding='utf-8')
        except OSError as exc:
            parser.error(f'Cannot create replay observations file: {exc}')

        def trace(stage, timestamp, **data):
            try:
                observations.write(json.dumps(dict(stage=stage, source_timestamp=timestamp,
                                                   completed_at=time.time(), **data),
                                              default=lambda value: value.tolist()) + '\n')
            except OSError as exc:
                worker.replay_trace = None
                print(f'Replay observation logging stopped: {exc}', file=sys.stderr)

        worker.replay_trace = trace
    worker.start()
    result = app.exec_()
    worker.stop()
    worker.wait()
    if observations is not None:
        try:
            observations.close()
        except OSError as exc:
            print(f'Replay observations could not be flushed: {exc}', file=sys.stderr)
    acid_models.close()
    monitor = worker.continuous_monitor
    if monitor is not None:
        fields = ('cycle_id', 'jewel_id', 'recording_assignment', 'rubbing_verified',
                  'mask_evidence_status', 'baseline_validation_status', 'acid_status',
                  'fresh_application_status', 'sop_review_status', 'prediction', 'performance_timings',
                  'multi_region', 'baseline_rejections', 'baseline_rejection_reason', 'recovery_metrics')
        print(json.dumps(dict(session=str(monitor.directory), tests=len(monitor.tests),
                              outcomes=[{key: record.get(key) for key in fields} for record in monitor.tests],
                              registered_ids=sorted(monitor.jewels),
                              recording_problems=[p.get('reason') for p in monitor.journal.problems],
                              stop_to_release_seconds=(released_at - stop_at
                                                       if released_at and stop_at and released_at >= stop_at else None),
                              stop_to_finalization_seconds=(time.monotonic() - stop_at if stop_at else None),
                              finalization_errors=monitor.finalization_errors)), flush=True)
    return 1 if monitor is None or monitor.finalization_errors or worker.source_geometry is None else result


if __name__ == '__main__':
    raise SystemExit(main())
