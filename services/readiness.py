"""Operational readiness only. Does not verify SOP evidence or initialize identities."""

import time, math

QUEUED = {
    "purity": "PLACE JEWELS ON BED — PRESS START",
    "packet": "PREPARE PACKET SEALING — PRESS START",
    "releasing": "PREPARE PACKET RELEASING — PRESS START",
}
INITIALIZING = {
    "purity": "INITIALIZING JEWELS — DO NOT MOVE JEWELS",
    "packet": "INITIALIZING SEALING — DO NOT MOVE JEWELS",
    "releasing": "INITIALIZING RELEASING — PLEASE WAIT",
}


class ReadinessGate:
    def __init__(self, timeout=45.0, clock=time.monotonic):
        self.clock, self.timeout = clock, timeout
        self.started = clock()
        self.last = None
        self.ever_ready = False

    def update(self, operational, monitoring, reasons=(), degraded_operational=False):
        if operational:
            status = "READY"
        elif monitoring and (
            degraded_operational
            or self.ever_ready
            or self.clock() - self.started >= self.timeout
        ):
            status = "DEGRADED"
        elif self.last and self.last["status"] in ("READY", "DEGRADED"):
            status = "INITIALIZING" if monitoring else "UNAVAILABLE"
        else:
            status = "INITIALIZING"
        value = dict(
            status=status,
            ready=status == "READY",
            degraded=status == "DEGRADED",
            reasons=list(reasons),
            elapsed_seconds=round(self.clock() - self.started, 3),
        )
        # Record transitions; elapsed time alone never creates readiness.
        if status == "DEGRADED":
            value["reasons"].append(
                "operational_readiness_lost"
                if self.ever_ready
                else (
                    "recording_operational_visual_setup_pending"
                    if degraded_operational
                    else "initialization_timeout"
                )
            )
        if operational:
            self.ever_ready = True
        key = (status, tuple(value["reasons"]))
        previous = (
            (self.last["status"], tuple(self.last["reasons"])) if self.last else None
        )
        self.last = value
        return value if key != previous else None


def pledge_facts(worker, engine, fresh_age, now=None):
    from contextlib import nullcontext

    tracker = worker if engine == "purity" else getattr(worker, "tracker", None)
    with getattr(tracker, "lock", None) or nullcontext():
        return _pledge_facts(worker, engine, fresh_age, now)


def surveillance_operational(worker, fresh_age, now=None):
    """Actual acquired, processed and written frames; never just a camera connection."""
    now = time.time() if now is None else now
    monitor = getattr(worker, "continuous_monitor", None)
    journal = getattr(monitor, "journal", None)
    grabber = getattr(worker, "grabber", None)
    timestamps = (
        getattr(grabber, "ts", None),
        getattr(worker, "last_processed_at", None),
        getattr(monitor, "last_ts", None),
        getattr(journal, "last_persisted_at", None),
    )
    return bool(
        getattr(monitor, "geometry_manager", None) is not None
        and getattr(grabber, "connected", False)
        and getattr(grabber, "frame", None) is not None
        and not getattr(journal, "closed", True)
        and getattr(worker, "model", None) is not None
        and all(ts is not None and 0 <= now - ts <= fresh_age for ts in timestamps)
    )


def _pledge_facts(worker, engine, fresh_age, now=None):
    now = time.time() if now is None else now
    grabber = getattr(worker, "grabber", None)
    fresh = bool(
        getattr(grabber, "connected", False)
        and getattr(grabber, "frame", None) is not None
        and 0 <= now - getattr(grabber, "ts", 0) <= fresh_age
    )
    tracker = worker if engine == "purity" else getattr(worker, "tracker", None)
    model_ok = getattr(tracker, "model", None) is not None
    processed = 0 <= now - getattr(worker, "last_processed_at", 0) <= fresh_age
    tracks = list(getattr(tracker, "tracks", []))
    ids = [getattr(t, "id", None) for t in tracks]
    positions = bool(tracks) and all(
        getattr(t, "pos", None) is not None
        and len(t.pos) == 2
        and all(math.isfinite(float(v)) for v in t.pos)
        for t in tracks
    )
    locked = (
        getattr(tracker, "mode", None) == "LOCKED"
        and bool(tracks)
        and None not in ids
        and len(set(ids)) == len(ids)
    )
    gallery = getattr(tracker, "id_model", None)
    gallery_ready = bool(getattr(gallery, "ready", False))
    labelled = set(getattr(gallery, "labels", []) or [])
    identities = locked and gallery_ready and positions and set(ids).issubset(labelled)
    uncertain = bool(getattr(tracker, "uncertain_ids", set()))
    reasons = []
    for condition, reason in (
        (fresh, "fresh_camera_frames_missing"),
        (model_ok, "tracking_model_unavailable"),
        (processed, "fresh_processing_pending"),
        (locked, "jewel_batch_pending"),
        (gallery_ready, "identity_gallery_pending"),
        (identities, "identity_initialization_incomplete"),
    ):
        if not condition:
            reasons.append(reason)
    if uncertain:
        reasons.append("historical_identity_uncertain")
    if engine == "purity":
        monitor = getattr(worker, "continuous_monitor", None)
        monitoring = fresh and monitor is not None
        stone_ok = getattr(getattr(worker, "stone", None), "model", None) is not None
        tests_ok = bool(
            getattr(monitor, "detector", None) is not None
            and getattr(monitor, "classifier", None) is not None
            and not getattr(monitor, "model_error", None)
        )
        hand = getattr(monitor, "box_trigger", None)
        hand_ok = (
            getattr(hand, "hands", None) is not None
            and getattr(hand, "hand_error", None) is None
        )
        for condition, reason in (
            (stone_ok, "stone_runtime_unavailable"),
            (tests_ok, "test_models_initializing"),
            (hand_ok, "hand_runtime_initializing"),
        ):
            if not condition:
                reasons.append(reason)
        components = stone_ok and tests_ok and hand_ok
        if monitor is not None and hasattr(monitor, "journal"):
            recording_ok = surveillance_operational(worker, fresh_age, now)
            monitoring = recording_ok
            components = components and recording_ok
            if not recording_ok:
                reasons.append("recorder_or_processing_not_operational")
    else:
        monitoring = fresh and getattr(worker, "flow", None) is not None
        components = True
    return (
        monitoring
        and model_ok
        and processed
        and identities
        and components
        and not uncertain,
        monitoring,
        reasons,
    )
