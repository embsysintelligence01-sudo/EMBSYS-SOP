"""Run each purity scheduling mode on the same native Full HD recording."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.inference.resources import RESOURCE_MODES
from engines.purity.tracking_optimization import EVIDENCE_MODES
from engines.purity.deferred_classification import CURRENT, DEFERRED_MODES


def rows(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def benchmark(replay, output, duration, modes, repeats, family='resource'):
    report = {
        'source': str(replay), 'resolution': [1920, 1080],
        'duration_seconds': duration, 'runs': [], 'comparison': family,
        'identity_accuracy': 'Requires independently labelled physical identities',
        'missed_pickups': 'Unassigned grip episodes logged separately. Ground-truth misses require annotations.',
    }
    digest = hashlib.sha256()
    with replay.open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            digest.update(block)
    report['source_sha256'] = digest.hexdigest()
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    env['PYTHONPATH'] = os.pathsep.join(str(ROOT / path) for path in ('', 'engines/Jeweltracker', 'engines/Packetsealing_001'))
    for trial in range(repeats):
        # Reverse alternate rounds to reduce systematic warm/thermal bias.
        for mode in modes if trial % 2 == 0 else reversed(modes):
            slug = mode.lower().replace(' ', '-')
            directory = output / f'{trial + 1}-{slug}'
            directory.mkdir(exist_ok=False, parents=True)
            command = [sys.executable, '-m', 'engines.purity.headless', '--replay', str(replay),
                       f'--{family}-mode', mode, '--duration', str(duration), '--output', str(directory)]
            with (directory / 'stderr.log').open('w') as errors:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=errors,
                                        text=True, timeout=duration + 150, check=False)
            (directory / 'stdout.jsonl').write_text(result.stdout)
            events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
            summary = next((event for event in reversed(events) if 'session' in event), {})
            run = {'mode': mode, 'trial': trial + 1, 'exit_code': result.returncode, **summary}
            if summary:
                session = Path(summary['session'])
                camera = next((event['camera'] for event in events if 'camera' in event), {})
                if camera.get('actual_size') != [1920, 1080]:
                    raise RuntimeError(f'Replay did not deliver native Full HD: {camera}')
                live = [row for row in rows(session / 'pipeline_performance.jsonl') if row['event'] == 'live_sample']
                profile = session / 'inference_resources.json'
                run.update(camera=camera, live_samples=live,
                           live_resources_at_stop=next((event['live_resources_at_stop'] for event in events
                                                       if 'live_resources_at_stop' in event), None),
                           live_evidence=[row for row in rows(session / 'pipeline_performance.jsonl')
                                          if row['event']=='live_evidence_closed'],
                           median_live_fps=median(sample['gold_inference_fps'] for sample in live) if live else None,
                           median_cpu_percent_one_core=median(sample['application_cpu_percent_one_core']
                                                              for sample in live) if live else None,
                           max_recorder_queue=max((sample['recorder_pending_frames'] for sample in live), default=None),
                           resources=json.loads(profile.read_text()) if profile.is_file() else None,
                           camera_samples=rows(session / 'camera_performance.jsonl'),
                           compression=rows(session / 'compression_performance.jsonl'),
                           classifier_events=[row for row in rows(session / 'pipeline_performance.jsonl')
                                              if row['event'].startswith('reaction_')],
                           report_seconds_total=sum(row['wall_seconds'] for row in rows(session / 'pipeline_performance.jsonl')
                                                    if row['event']=='report'))
            report['runs'].append(run)
            (output / 'benchmark.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({key: run.get(key) for key in (
                'mode', 'trial', 'exit_code', 'median_live_fps', 'registered_ids', 'tests',
                'stop_to_release_seconds', 'stop_to_finalization_seconds')}), flush=True)
    return int(any(run['exit_code'] or not run.get('resources') for run in report['runs']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--mode', choices=RESOURCE_MODES[:-1], action='append')
    parser.add_argument('--compare-classification', action='store_true')
    parser.add_argument('--compare-evidence', action='store_true')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    replay = args.replay.resolve()
    capture = cv2.VideoCapture(str(replay))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame.shape[:2] != (1080, 1920) or fps <= 0 or frames / fps < 8:
        parser.error('Use a decodable 1920 × 1080 recording of at least eight seconds')
    if args.compare_evidence:
        return benchmark(replay, args.output.resolve(), frames / fps - .4, EVIDENCE_MODES[:-1], args.repeat, family='evidence')
    if args.compare_classification and args.mode:
        parser.error('--mode is for resource scheduling comparisons')
    return benchmark(replay, args.output.resolve(), frames / fps - .4,
                     (CURRENT, *DEFERRED_MODES) if args.compare_classification else args.mode or RESOURCE_MODES[:-1],
                     args.repeat, family='classification' if args.compare_classification else 'resource')


if __name__ == '__main__':
    raise SystemExit(main())
