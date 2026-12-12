"""Persist qualified reaction inputs before scheduling material inference."""
from pathlib import Path
import copy
import hashlib
import json
import os
import threading

import numpy as np

from shared.inference.resources import resource_slot

CURRENT, IDLE, AFTER_STOP, OFFLINE = (
    'Current Logic', 'Idle-Time Classification', 'Classification After STOP', 'Offline Compare',
)
DEFERRED_MODES = (IDLE, AFTER_STOP)


class DeferredClassification:
    """One consumer and a bounded on-disk queue per camera session."""

    LIMIT = 64

    def __init__(self, directory, mode, classify, publish, idle=None, model=None):
        self.directory = Path(directory) / 'classification-queue'
        self.directory.mkdir(exist_ok=True)
        self.classify, self.publish, self.idle = classify, publish, idle
        self.model = model
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.wake = threading.Event()
        self.error = None
        self.worker = None
        if mode == IDLE and idle is not None:
            self.worker = threading.Thread(target=self._idle_loop, name='idle-reaction-classifier')
            self.worker.start()

    def submit(self, record, jobs):
        from evidence_archive import durable_json, sync_directory

        cycle = record['cycle_id']
        with self.lock:
            path = self.directory / (cycle + '.json')
            if path.exists():
                return
            queued = sum(len(json.loads(item.read_text())['jobs'])
                         for item in self.directory.glob('*.json'))
            if queued + len(jobs) > self.LIMIT:
                raise OSError('Deferred classification queue is full')
            entries = []
            # Each file is an exact RGB median triplet, not a new observation.
            for index, (test_id, triplet, summary_ms) in enumerate(jobs):
                name = f'{cycle}-{index}.npy'
                scratch = self.directory / (name + '.tmp')
                with scratch.open('wb') as handle:
                    np.save(handle, triplet, allow_pickle=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                scratch.replace(self.directory / name)
                entries.append(dict(test_id=test_id, file=name, summary_ms=summary_ms,
                                    input_sha256=hashlib.sha256(triplet.tobytes()).hexdigest()))
            sync_directory(self.directory)
            durable_json(path, dict(record=record, jobs=entries, model=self.model))
        self.wake.set()

    def _next(self, *, idle_only=False):
        from evidence_archive import durable_json, sync_directory

        with self.lock:
            path = next(iter(sorted(self.directory.glob('*.json'))), None)
        if path is None:
            return False
        document = json.loads(path.read_text())
        record = copy.deepcopy(document['record'])
        inferred = {job['input_sha256']: job['result'] for job in document['jobs']
                    if job.get('result') and job['result'].get('inference_calls') == 1}
        for job in document['jobs']:
            if 'result' not in job and 'error' not in job:
                if idle_only and (self.closed.is_set() or not self.idle()):
                    return False
                try:
                    triplet = np.load(self.directory / job['file'], allow_pickle=False)
                    fingerprint = hashlib.sha256(triplet.tobytes()).hexdigest()
                    if fingerprint != job['input_sha256'] or triplet.shape != (3, 224, 224, 3) or triplet.dtype != np.uint8:
                        raise ValueError('Saved classifier input failed validation')
                    if fingerprint in inferred:
                        job['result'] = dict(inferred[fingerprint], inference_calls=0, inference_ms=0,
                                             inference_caller_cpu_ms=0, preprocessing_ms=job['summary_ms'],
                                             classification_reused=True)
                    else:
                        if idle_only and (self.closed.is_set() or not self.idle()):
                            return False
                        job['result'] = self.classify(triplet, job['summary_ms'], document.get('model'))
                        inferred[fingerprint] = job['result']
                except Exception as exc:
                    job['error'] = str(exc)
                # Retain a successfully inferred result across publication retries.
                durable_json(path, document)
            apply_classification(record, job)
        self.publish(record)
        path.unlink()
        sync_directory(self.directory)
        for job in document['jobs']:
            (self.directory / job['file']).unlink(missing_ok=True)
        return True

    def _idle_loop(self):
        while not self.closed.is_set():
            self.wake.wait(.1)
            self.wake.clear()
            try:
                if self.idle() and self._next(idle_only=True):
                    self.wake.set()
            except Exception as exc:
                self.error = exc
                return

    def finish(self):
        self.closed.set()
        self.wake.set()
        if self.worker is not None:
            self.worker.join()
        while self._next():
            pass


def apply_classification(record, job):
    result = job.get('result')
    if job['test_id'] is None:
        record['prediction'] = result
        record['classification_status'] = 'GENERATED' if result else 'ERROR'
    else:
        regional = record['multi_region']
        test = next(row for row in regional['acid_tests'] if row['acid_test_id'] == job['test_id'])
        test['prediction'] = result
        test['classification_status'] = 'COMPLETE' if result else 'ERROR'
        if result:
            test['state'] = 'DONE'
        from engines.purity.multi_region import aggregate
        status = aggregate(regional['acid_tests'])
        if regional['untested_rub_ids'] and status == 'CONSISTENT_PREDICTIONS':
            status = 'PARTIAL_APPLICATION_COVERAGE'
        regional['result_status'] = status
        if record.get('schema') == 'jewel_multi_region_prediction_v1':
            record['classification_status'] = status
            record['capture_complete'] = bool(regional['acid_tests']) and not regional['untested_rub_ids'] and all(
                row['classification_status'] == 'COMPLETE' for row in regional['acid_tests'] if not row.get('merged_into'))
    if not result:
        record.setdefault('issues', []).append('Deferred material classification failed: ' + job.get('error', 'No prediction'))
    else:
        timings = record.setdefault('performance_timings', {})
        timings['classification_seconds'] = timings.get('classification_seconds', 0) + (
            result.get('preprocessing_ms', 0) + result.get('inference_ms', 0)) / 1000


def predict_prepared(owner, classifier, triplet, summary_ms):
    resources = getattr(owner, 'resources', None)
    with resource_slot(owner, 'classification'):
        stop = getattr(owner, 'stop_event', None)
        stopped = stop.is_set() if stop is not None else None
        result = classifier.predict_prepared(triplet, summary_ms=summary_ms, resources=resources)
        return dict(result, capture_stop_requested=stopped)


def resume_session(directory):
    """Publish interrupted jobs from immutable inputs under the session lock."""
    from evidence_archive import SessionGuard, durable_json
    from session_evidence import write_report
    from engines.purity.acid.runtime import TemporalMobileNet

    directory = Path(directory).resolve()
    with SessionGuard(directory):
        pending = directory / 'classification-queue'
        if not any(pending.glob('*.json')):
            return
        session_file = directory / 'session.json'
        if session_file.is_file():
            session = json.loads(session_file.read_text())
        else:
            session = dict(
                jewels=[dict(id=int(path.stem[1:]), image=str(path), visibility=[])
                        for path in sorted(directory.glob('J*.jpg')) if path.stem[1:].isdigit()],
                tests=[], recording_problems=[],
            )
        models = {}
        for path in pending.glob('*.json'):
            document = json.loads(path.read_text())
            if any('result' not in job and 'error' not in job for job in document['jobs']):
                expected = document['model']
                model_path = Path(expected['path'])
                if model_path not in models:
                    models[model_path] = TemporalMobileNet(model_path)
                if models[model_path].sha256 != expected['sha256']:
                    raise ValueError('The original temporal classifier version is unavailable')

        def publish(record):
            path = Path(record['record_path']).resolve()
            if not path.is_relative_to(directory):
                raise ValueError('Pending record escapes the session directory')
            from engines.purity.workflow import set_record_review_status
            set_record_review_status(record)
            durable_json(path, record)
            if record.get('temporal_training_capture'):
                from acid_review_queue import preserve_review_sample
                record['review_capture_path'] = preserve_review_sample(path)
            session['tests'] = [r for r in session['tests'] if r['cycle_id'] != record['cycle_id']] + [record]
            session['tests'].sort(key=lambda r: r.get('started', 0))
            write_report(directory, session['jewels'], session['tests'], session.get('recording_problems', []))

        def infer(triplet, summary_ms, expected):
            path = Path(expected['path'])
            if path not in models:
                models[path] = TemporalMobileNet(path)
            model = models[path]
            if model.sha256 != expected['sha256']:
                raise ValueError('The original temporal classifier version is unavailable')
            return model.predict_prepared(triplet, summary_ms=summary_ms)

        DeferredClassification(directory, AFTER_STOP, infer, publish).finish()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Finish a stopped session’s durable reaction classification queue.')
    parser.add_argument('session', type=Path)
    resume_session(parser.parse_args().session)
