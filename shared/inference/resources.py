"""Process-wide admission for native inference work and per-session profiling."""
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import os
from pathlib import Path
import threading
import time

RESOURCE_MODES = (
    'Current Logic', 'CPU Budget Optimization', 'Priority-Based Inference Scheduling',
    'Complete Resource Optimization', 'Offline Compare',
)
_native_threads = ContextVar('purity_native_threads', default=None)
_verification_deadline = ContextVar('purity_verification_deadline', default=None)
_recovering = ContextVar('purity_recovering', default=False)
_training = ContextVar('purity_identity_training', default=False)
_blas_limit = None

# The six-core bench limits scheduled inference to its CPU capacity and keeps
# two slots available to live gold and grip work in priority modes.
_PRIORITIES = {'gold': 0, 'grip_hand': 0, 'baseline_hand': 1, 'acid': 1, 'idle_acid': 2,
               'identity': 1, 'stone': 2, 'rubbed_mark': 2, 'identity_embedding': 1,
               'recovery_gold': 3, 'recovery_acid': 3, 'recovery_hand': 3,
               'recovery_stone': 3, 'recovery_mark': 3,
               'recovery_identity': 3,
               'identity_training': 3, 'classification': 3}
_RECOVERY_TASKS = {'stone': 'recovery_stone', 'rubbed_mark': 'recovery_mark',
                   'baseline_hand': 'recovery_hand', 'identity_embedding': 'recovery_identity',
                   'identity': 'recovery_identity', 'identity_training': 'recovery_identity'}


@contextmanager
def verification_deadline(source_timestamp):
    token = _verification_deadline.set(time.monotonic() + max(0., source_timestamp + .5 - time.time()))
    try:
        yield
    finally:
        _verification_deadline.reset(token)


def recorded_inference_disabled(owner):
    resources = getattr(owner, 'resources', None)
    return (_recovering.get() and resources is not None
            and getattr(resources, 'evidence_mode', '') == 'Live Only — No Recorded Inference')


def resource_slot(owner, task):
    resources = getattr(owner, 'resources', None)
    return resources.slot(task) if resources is not None else nullcontext()


@contextmanager
def recovery_context():
    token = _recovering.set(True)
    try:
        yield
    finally:
        _recovering.reset(token)


@contextmanager
def identity_training_context():
    token = _training.set(True)
    try:
        yield
    finally:
        _training.reset(token)


def native_threads(default):
    return _native_threads.get() or default


def openvino_cpu_config():
    return {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_NUM_THREADS': native_threads(2),
            'NUM_STREAMS': 1, 'ENABLE_CPU_PINNING': False}


@contextmanager
def native_budget(mode):
    token = _native_threads.set(1 if mode in (RESOURCE_MODES[1], RESOURCE_MODES[3]) else None)
    try:
        yield
    finally:
        _native_threads.reset(token)


def configure_cpu_libraries(mode, torch_default, cv_default):
    """Set process-library defaults before starting a selected camera session."""
    import cv2
    import torch
    from ultralytics.utils import torch_utils
    from threadpoolctl import threadpool_limits

    global _blas_limit
    limited = mode in (RESOURCE_MODES[1], RESOURCE_MODES[3])
    if _blas_limit is not None:
        _blas_limit.restore_original_limits()
        _blas_limit = None
    if limited:
        _blas_limit = threadpool_limits(limits=1, user_api='blas')
    torch.set_num_threads(1 if limited else torch_default)
    torch_utils.NUM_THREADS = 1 if limited else torch_default
    cv2.setNumThreads(1 if limited else cv_default)


class _Admission:
    def __init__(self, capacity=None):
        self.condition = threading.Condition()
        self.waiting = []
        self.deadlines = {}
        self.active = 0
        count = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                 else os.cpu_count() or 1)
        self.capacity = capacity if capacity is not None else min(6, count)
        self.noncritical_limit = max(1, self.capacity - 2)
        self.noncritical = 0
        self.background = False

    @contextmanager
    def claim(self, priority, weight, reorder):
        background = priority == 3
        weight = min(weight, self.capacity if priority == 0 or not reorder else self.noncritical_limit)
        ticket = (time.monotonic(), priority, weight, reorder)
        deadline = _verification_deadline.get()
        with self.condition:
            self.deadlines[id(ticket)] = deadline
            self.waiting.append(ticket)

            def fits(item):
                _, rank, slots, prioritized = item
                return (self.active + slots <= self.capacity
                        and (rank == 0 or not prioritized or self.noncritical + slots <= self.noncritical_limit)
                        and not (rank == 3 and self.background))

            def eligible():
                if not fits(ticket):
                    return False
                now = time.monotonic()
                # An aged observation gets its turn; priority does not drop
                # or indefinitely postpone an acid/geometry/hand observation.
                def order(item):
                    age = now - item[0]
                    return (
                        max(1, item[1] - int(age / .075)) if item[3] and item[1] else 0,
                        self.deadlines.get(id(item)) or item[0] + .5,
                        item[0],
                    )

                return not any(fits(other) and order(other) < order(ticket) for other in self.waiting)

            self.condition.wait_for(eligible)
            self.waiting.remove(ticket)
            self.deadlines.pop(id(ticket), None)
            self.active += weight
            if priority:
                self.noncritical += weight
            self.background |= background
            self.condition.notify_all()
        try:
            yield
        finally:
            with self.condition:
                self.active -= weight
                if priority:
                    self.noncritical -= weight
                if background:
                    self.background = False
                self.condition.notify_all()


_admission = _Admission()


class InferenceResources:
    """Never substitutes a stale frame or drops an accepted model request."""

    def __init__(self, mode=RESOURCE_MODES[0]):
        self.mode = RESOURCE_MODES[0] if mode == RESOURCE_MODES[-1] else mode
        self.budgeted = self.mode in (RESOURCE_MODES[1], RESOURCE_MODES[3])
        self.prioritized = self.mode in (RESOURCE_MODES[2], RESOURCE_MODES[3])
        self.deduplicate = self.mode == RESOURCE_MODES[3]
        self.local = threading.local()
        self.lock = threading.Lock()
        self.samples = defaultdict(lambda: deque(maxlen=2048))
        self.total = defaultdict(int)
        self.active = defaultdict(int)
        self.overlap = defaultdict(lambda: deque(maxlen=2048))
        self.frame_ages = deque(maxlen=4096)
        self.baseline_hand_queue_waits = deque(maxlen=4096)
        self.events = defaultdict(int)
        self.cpu_sample = None
        self.system_busy = None

    def note_frame(self, age_seconds):
        with self.lock:
            self.frame_ages.append(age_seconds)

    def note_baseline_hand_queue(self, seconds):
        with self.lock:
            self.baseline_hand_queue_waits.append(seconds)

    def count(self, event):
        with self.lock:
            self.events[event] += 1

    def classification_headroom(self, process_cpu_percent):
        """Reserve two CPU cores of measured headroom and avoid a live model burst."""
        cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        if process_cpu_percent > 100 * max(0, min(6, cores) - 2):
            return False
        with self.lock:
            if any(self.active[name] for name in (
                'baseline_hand', 'grip_hand', 'acid', 'rubbed_mark',
                'recovery', 'compression', 'identity_training_total', 'identity')):
                return False
            try:
                # Check host headroom as well as the application's average.
                with Path('/proc/stat').open() as handle:
                    ticks = [int(value) for value in handle.readline().split()[1:9]]
                if len(ticks) != 8:
                    return False
            except (OSError, ValueError):
                return False
            now = time.monotonic()
            previous = self.cpu_sample
            if previous is None or now - previous[0] >= .25:
                self.cpu_sample = (now, sum(ticks), ticks[3])
                if previous is not None and sum(ticks) > previous[1]:
                    self.system_busy = 1 - (ticks[3] - previous[2]) / (sum(ticks) - previous[1])
            return self.system_busy is not None and self.system_busy <= max(0, cores - 2) / cores

    def snapshot(self):
        def p95(values):
            ordered = sorted(values)
            return ordered[int(.95 * (len(ordered) - 1))] if ordered else None

        with self.lock:
            return {
                'mode': self.mode,
                'evidence_mode': getattr(self, 'evidence_mode', 'Current Logic'),
                'p95_frame_age_ms': (1000 * p95(self.frame_ages)) if self.frame_ages else None,
                'counters': dict(self.events),
                'baseline_hand_pool_queue_p95_ms': (1000 * p95(self.baseline_hand_queue_waits)
                                                    if self.baseline_hand_queue_waits else None),
                'tasks': {
                    name: {'calls': self.total[name], 'sampled': len(rows),
                           'mean_ms': 1000 * sum(r[0] for r in rows) / len(rows),
                           'p95_ms': 1000 * p95([r[0] for r in rows]),
                           'mean_queue_ms': 1000 * sum(r[1] for r in rows) / len(rows),
                           'caller_cpu_seconds': sum(r[2] for r in rows),
                           'child_cpu_seconds': sum(r[3] for r in rows)}
                    for name, rows in self.samples.items() if rows},
                'gold_overlap': {
                    key: {'samples': len(rows), 'mean_ms': 1000 * sum(rows) / len(rows)}
                    for key, rows in self.overlap.items() if rows},
            }

    @contextmanager
    def measure(self, task):
        """Profile outer pipeline or I/O work without occupying a model slot."""
        yield_from = self._observe(task, time.monotonic())
        with yield_from:
            yield

    @contextmanager
    def _observe(self, task, requested):
        started, cpu = time.monotonic(), time.thread_time()
        usage = None
        if task == 'compression':
            try:
                import resource
            except ImportError:
                pass
            else:
                usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        with self.lock:
            overlap = tuple(sorted(name for name, count in self.active.items() if count)) if task == 'gold' else ()
            if task == 'gold' and self.active['reaction_model_inference']:
                self.events['gold_starts_during_reaction_model'] += 1
            if task == 'reaction_model_inference' and self.active['gold']:
                self.events['reaction_model_starts_during_gold'] += 1
            self.active[task] += 1
        try:
            yield
        finally:
            duration = time.monotonic() - started
            child_cpu = 0.
            if usage is not None:
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
                child_cpu = after.ru_utime + after.ru_stime - usage.ru_utime - usage.ru_stime
            with self.lock:
                self.active[task] -= 1
                self.total[task] += 1
                self.samples[task].append((duration, started-requested, time.thread_time()-cpu, child_cpu))
                if task == 'gold':
                    self.overlap[' + '.join(overlap) if overlap else 'none'].append(duration)

    @contextmanager
    def slot(self, task):
        if _training.get() and task == 'identity_embedding':
            task = 'identity_training'
        elif _recovering.get():
            task = _RECOVERY_TASKS.get(task, task)
        requested = time.monotonic()
        nested = getattr(self.local, 'held', False)
        evidence_priority = getattr(self, 'evidence_mode', 'Current Logic') not in ('Current Logic', 'Offline Compare')
        scheduled = (self.budgeted or self.prioritized or evidence_priority) and not nested
        priority = _PRIORITIES[task]
        if task == 'baseline_hand' and getattr(self, 'evidence_mode', 'Current Logic') != 'Current Logic':
            priority = 0
        if task.startswith('recovery_') and getattr(self, 'evidence_mode', '') == 'Live Only — No Recorded Inference':
            self.count('recorded_inference_blocked')
            raise RuntimeError('Recorded inference disabled by the selected evidence mode')
        weight = 2 if not self.budgeted or 'hand' in task else 1
        if priority == 3:
            weight = max(2, weight)
        if scheduled:
            with _admission.claim(priority, weight, self.prioritized or evidence_priority):
                self.local.held = True
                try:
                    if self.budgeted and task.startswith('identity'):
                        import sys
                        faiss = sys.modules.get('faiss')
                        if faiss is not None:
                            faiss.omp_set_num_threads(1)
                    with native_budget(self.mode), self._observe(task, requested):
                        yield
                finally:
                    self.local.held = False
        else:
            with native_budget(self.mode), self._observe(task, requested):
                yield
