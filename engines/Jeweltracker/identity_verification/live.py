"""Listen to a running purity session and compare identity without changing its records."""
from collections import deque
from dataclasses import asdict
from pathlib import Path
from queue import SimpleQueue
from threading import BoundedSemaphore, Thread

import cv2
import numpy as np

from .core import Detection, Verification


def detection(frame, det, key, tracker_id=None, crop=None):
    if det.mask is None or not det.mask.any():
        return None
    x, y = map(int, det.origin)
    h, w = det.mask.shape
    if crop is None or crop.shape[:2] != (h, w):
        crop = frame[y:y+h, x:x+w]
    if crop.shape[:2] != (h, w):
        return None
    return Detection(key, crop, det.mask, (x, y), tracker_id)


def live_observation(frame, dets, tracks, at, stone, contact):
    ids = {id(tr.det_mask): f"J{tr.id}" for tr in tracks if tr.det_seen == at}
    observed = [d for i, raw in enumerate(dets)
                if (d := detection(frame, raw, f"d{i}", ids.get(id(raw.mask)))) is not None]
    shape = frame.shape[:2]
    stone_mask = np.zeros(shape, dtype=bool)
    if stone is not None:
        x1, y1, x2, y2 = np.clip(stone, (0, 0, 0, 0), (shape[1], shape[0], shape[1], shape[0])).astype(int)
        stone_mask[y1:y2, x1:x2] = True
    if contact is None:
        return observed, stone_mask, None
    contact_mask = np.zeros(shape, dtype=bool)
    x, y = map(int, contact["origin"])
    h, w = contact["mask"].shape
    contact_mask[y:y+h, x:x+w] = contact["mask"] > 0
    for d in tuple(observed):
        x, y = d.origin
        h, w = d.mask.shape
        local_stone = stone_mask[y:y+h, x:x+w]
        hit = d.mask & local_stone & contact_mask[y:y+h, x:x+w]
        if hit.sum() < 12 or (d.mask & local_stone).sum() >= .6 * d.mask.sum():
            continue
        # Link an on-stone fragment to its visible remainder only if they
        # belong to the same connected segmentation in this source frame.
        _, components = cv2.connectedComponents(d.mask.astype(np.uint8))
        remaining = d.mask & ~local_stone
        linked = np.intersect1d(components[remaining], components[hit]).size > 0
        observed.remove(d)
        if linked:
            observed.append(Detection(d.key, d.image, remaining, d.origin, d.tracker_id))
        observed.append(Detection(d.key + "-stone", d.image, hit, d.origin, d.tracker_id,
                                  whole=False, component_of=d.key if linked else None))
    return observed, stone_mask, contact_mask


def load_encoders():
    from engines.Jeweltracker.siglip_vision import SiglipVisionONNX
    from shared.inference.model_registry import model_path
    from .__main__ import existing_encoder
    siglip = SiglipVisionONNX(model_path("purity.siglip"))
    return {"siglip2": lambda crops: [siglip.embed(crop) for crop in crops],
            "resnet18": existing_encoder()}


class LiveVerification:
    def __init__(self, path, notify, encoders=None):
        self.path = Path(path)
        self.notify = notify
        self.encoders = encoders
        self.events = SimpleQueue()
        self.inventory_slots = BoundedSemaphore(2)
        self.contact_slots = BoundedSemaphore(4)
        self.last_sample = {}
        self.batches = {}
        self.worker = Thread(target=self._run, name="live-identity-verification")
        self.worker.start()

    def register(self, revision, at, references):
        self.events.put(("register", revision, at, references))

    def begin(self, revision, activity, at, status, original):
        self.events.put(("begin", revision, activity, at, status, original))

    def finish(self, revision, activity, at):
        self.events.put(("finish", revision, activity, at))

    def sample(self, revision, at, frame, dets, tracks, stone, contact):
        token = contact.get("cycle_token") if contact else None
        key = (revision, token)
        if at - self.last_sample.get(key, float("-inf")) < (.30 if token else .75):
            return
        slots = self.contact_slots if token else self.inventory_slots
        if not slots.acquire(blocking=False):
            return
        try:
            observation = live_observation(frame, dets, tracks, at, stone, contact)
            self.events.put(("sample", revision, at, token, observation, slots))
            self.last_sample[key] = at
        except Exception:
            slots.release()
            raise

    def stop(self):
        self.events.put(("stop",))
        self.worker.join()

    def _register(self, revision, at, references):
        if not references:
            self.notify("Live identity experiment requires segmented registration crops.", "warn")
            return
        if self.encoders is None:
            self.encoders = load_encoders()
        path = self.path / f"batch-{revision}"
        labs = {name: Verification(encode, path / name) for name, encode in self.encoders.items()}
        for lab in labs.values():
            lab.register(at, references)
        history = {name: deque([lab.latest], maxlen=12) for name, lab in labs.items()}
        self.batches[revision] = dict(path=path, labs=labs, history=history, activity=None,
                                      returns=deque(maxlen=4), direct=set(), snapshots={},
                                      bench_signature=None, bench_checked_at=at)
        self.notify(f"Live identity verification ready for {len(references)} jewel(s).", "info")

    def _begin(self, revision, activity, at, status, original):
        batch = self.batches.get(revision)
        if batch is None:
            return
        if batch["activity"] is not None:
            self._finish(revision, batch["activity"], at)
        selected = {}
        for name, lab in batch["labs"].items():
            snapshots = [view for view in batch["history"][name] if view[0] < at]
            selected[name] = lab.latest if lab.latest[0] < at else (snapshots[-1] if snapshots else None)
            if selected[name] is None:
                return
        for name, lab in batch["labs"].items():
            lab.latest = selected[name]
            snapshot = lab.begin(activity, at, status, original)
            batch["snapshots"][name, activity] = snapshot
        batch.update(activity=activity, last_contact=None, returns=deque(maxlen=4), direct=set())

    def _finish(self, revision, activity, at):
        batch = self.batches.get(revision)
        if batch is None or batch["activity"] != activity:
            return
        for lab in batch["labs"].values():
            active = lab.active
            # A production handoff may name a boundary in the recent past.
            if active.last_during_at is not None and active.last_during_at >= at:
                active.during = [row for row in active.during if row[0] < at]
                active.last_during_at = active.during[-1][0] if active.during else None
                if active.direct_at is not None and active.direct_at >= at:
                    active.direct_at = active.direct_id = None
                active.arrival_matches = [row for row in active.arrival_matches if row[0] < at]
            end = max(active.start, active.last_during_at or active.start)
            lab.end(end)
            for timestamp, observed in batch["returns"]:
                if end < timestamp < at:
                    lab.after(timestamp, observed)
            lab.close()
        batch["activity"] = None

    def _sample(self, revision, at, token, observation):
        batch = self.batches.get(revision)
        if batch is None:
            return
        observed, stone, contact = observation
        activity = batch["activity"]
        bench = stone.any() and bool(observed) and all(d.whole and d.overlap(stone) < 12 for d in observed)
        if activity is None:
            if not bench:
                return
            signature = np.asarray(sorted((*d.center, int(d.mask.sum())) for d in observed))
            previous_signature = batch["bench_signature"]
            if (previous_signature is not None and previous_signature.shape == signature.shape
                    and at - batch["bench_checked_at"] < 2.
                    and np.all(np.linalg.norm(signature[:, :2] - previous_signature[:, :2], axis=1) < 12)
                    and np.all(np.abs(signature[:, 2] / previous_signature[:, 2] - 1) < .30)):
                return
            batch.update(bench_signature=signature, bench_checked_at=at)
            for name, lab in batch["labs"].items():
                if len(observed) < len(lab.references) or at <= lab.latest[0]:
                    continue
                previous = next(reversed(lab.activities.values()), None)
                if previous is not None and at <= previous.end:
                    continue
                old = lab.latest
                lab.inventory(at, observed)
                if lab.latest is not old:
                    batch["history"][name].append(lab.latest)
            return
        if contact is not None and token != activity:
            return
        if contact is None and batch["last_contact"] is not None:
            if bench and at - batch["last_contact"] >= .45:
                batch["returns"].append((at, observed))
            if batch["returns"] or bench:
                return
        if contact is not None:
            batch["last_contact"] = at
            batch["returns"].clear()
        for name, lab in batch["labs"].items():
            if at < lab.active.start or (lab.active.last_during_at is not None and at <= lab.active.last_during_at):
                continue
            previous_candidate, previous_confirmed = lab.active.recording_identity()
            owner = lab.during(at, observed, stone, contact)
            candidate, confirmed = lab.active.recording_identity()
            if confirmed and confirmed != previous_confirmed:
                self.notify(f"Identity experiment · {name} · {activity} recording identity confirmed as {confirmed} on second appearance.", "info")
            elif candidate and candidate != previous_candidate:
                self.notify(f"Identity experiment · {name} · {activity} first appearance assigned to {candidate}; waiting for second match.", "info")
            if owner is not None and name not in batch["direct"]:
                batch["direct"].add(name)
                self.notify(f"Identity experiment · {name} · {activity} assigned to {owner} from verified rubbing.", "info")

    def _write(self):
        from shared.evidence.recording import atomic_json
        for revision, batch in self.batches.items():
            if batch["activity"] is not None:
                self._finish(revision, batch["activity"], float("inf"))
            comparison = {}
            for name, lab in batch["labs"].items():
                images, seconds = lab.images_encoded, lab.encoding_seconds
                activities = lab.stop()
                for row in activities:
                    row["before_snapshot"] = str(Path(name) / batch["snapshots"][name, row["activity_id"]])
                comparison[name] = dict(policy=asdict(lab.policy), activities=activities,
                                        images_encoded_live=images, seconds_encoding_live=seconds,
                                        images_encoded_after_stop=lab.images_encoded - images,
                                        seconds_encoding_after_stop=lab.encoding_seconds - seconds)
            report = batch["path"] / "comparison.json"
            atomic_json(report, comparison)
            self.notify(f"Identity experiment report: {report}", "info")

    def _run(self):
        handlers = {"register": self._register, "begin": self._begin,
                    "finish": self._finish, "sample": self._sample}
        while True:
            kind, *args = self.events.get()
            try:
                if kind == "stop":
                    self._write()
                    return
                handlers[kind](*(args[:-1] if kind == "sample" else args))
            except Exception as exc:
                self.notify(f"Live identity experiment {kind}: {exc}", "warn")
                if kind == "stop":
                    return
            finally:
                if kind == "sample":
                    args[-1].release()
