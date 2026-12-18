"""Timestamped observations and bounded work for production replay."""
from collections import OrderedDict
from contextlib import contextmanager
import threading
import time

import numpy as np


RECOVERY_MODES = ('Fast Selective Recovery', 'Legacy Replay', 'Live Observations Only')
COMPRESSION_ON_CLOSE = 'On Session Close'
COMPRESSION_MODES = ('Background (Auto)', 'Background (CPU)', COMPRESSION_ON_CLOSE)


class ObservationCache:
    """Per model/session cache. An empty detection is a completed observation."""
    def __init__(self, limit=512):
        self.limit = limit
        self.lock = threading.Lock()
        self.rows = OrderedDict()

    def put(self, key, value):
        with self.lock:
            self.rows[key] = value
            self.rows.move_to_end(key)
            while len(self.rows) > self.limit:
                self.rows.popitem(last=False)

    def get(self, key):
        with self.lock:
            return self.rows.get(key)

    def snapshot(self):
        with self.lock:
            return list(self.rows.items())


class LivePriority:
    """Share one detector across draining sessions and favor live callers."""
    def __init__(self):
        self.condition = threading.Condition()
        self.busy = False
        self.live_waiters = 0

    @contextmanager
    def slot(self, live=True):
        with self.condition:
            if live:
                self.live_waiters += 1
            try:
                self.condition.wait_for(lambda: not self.busy and (live or not self.live_waiters))
                self.busy = True
            finally:
                if live:
                    self.live_waiters -= 1
        try:
            yield
        finally:
            with self.condition:
                self.busy = False
                self.condition.notify_all()


ACID_PRIORITY = LivePriority()
RECOVERY_SLOT = threading.Lock()


def sample_indices(entries, limit, anchors=()):
    """Prefer missing frames around real candidates, then cover the interval."""
    if not entries or limit <= 0:
        return []
    if len(entries) <= limit:
        return list(range(len(entries)))
    times = np.asarray([entry['timestamp'] for entry in entries])
    chosen = set()
    for anchor in anchors:
        if anchor is None or anchor < times[0]-.65 or anchor > times[-1]+.65:
            continue
        nearest = np.argsort(np.abs(times-anchor),kind='stable')[:2]
        chosen.update(int(i) for i in nearest[:max(0,limit-len(chosen))])
        if len(chosen) >= limit:
            break
    remaining = [i for i in range(len(times)) if i not in chosen]
    for index in np.linspace(0,len(remaining)-1,limit-len(chosen),dtype=int):
        chosen.add(remaining[index])
    return sorted(chosen)


class RecoveryBudget:
    """One shared inference budget across all finalization passes for a cycle."""
    def __init__(self, mode, max_calls=10, seconds=8.):
        self.mode = mode
        self.max_calls = max_calls
        self.deadline = time.monotonic()+seconds
        self.calls = {}
        self.reused = {}
        self.skipped = 0

    def allow(self, kind):
        if self.mode == 'Live Observations Only' or (
                self.mode != 'Legacy Replay' and
                (sum(self.calls.values()) >= self.max_calls or time.monotonic() >= self.deadline)):
            self.skipped += 1
            return False
        self.calls[kind] = self.calls.get(kind,0)+1
        return True

    def reuse(self, kind):
        self.reused[kind] = self.reused.get(kind,0)+1

    def summary(self):
        return dict(mode=self.mode,model_calls=dict(self.calls),reused=dict(self.reused),
                    skipped_budget=self.skipped)
