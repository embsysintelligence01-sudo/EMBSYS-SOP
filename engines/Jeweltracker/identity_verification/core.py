from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Detection:
    key: str
    image: np.ndarray
    mask: np.ndarray
    origin: tuple[int, int]
    tracker_id: str | None = None
    whole: bool = True
    component_of: str | None = None

    def __post_init__(self):
        image = np.array(self.image, copy=True)
        mask = np.asarray(self.mask) > 0
        if image.shape != (*mask.shape, 3) or mask.ndim != 2 or not mask.any():
            raise ValueError("Detection requires a BGR crop and a nonempty matching mask")
        if self.whole and self.component_of is not None:
            raise ValueError("Only a fragment can have a parent detection")
        image.setflags(write=False)
        mask.setflags(write=False)
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "mask", mask)

    @property
    def center(self):
        y, x = np.nonzero(self.mask)
        return np.array([x.mean(), y.mean()]) + self.origin

    def overlap(self, frame_mask):
        x, y = self.origin
        h, w = self.mask.shape
        if x < 0 or y < 0 or x+w > frame_mask.shape[1] or y+h > frame_mask.shape[0]:
            raise ValueError("Detection lies outside the evidence frame")
        return int(np.count_nonzero(self.mask & frame_mask[y:y+h, x:x+w]))

    def crop(self):
        y, x = np.nonzero(self.mask)
        region = np.s_[y.min():y.max()+1, x.min():x.max()+1]
        return np.where(self.mask[region][..., None], self.image[region], 127)


@dataclass(frozen=True)
class Policy:
    similarity: float = .80
    margin: float = .04
    movement_px: float = 16.
    area_change: float = .30
    contact_pixels: int = 12
    snapshot_max_age: float = 3.
    during_limit: int = 12
    after_limit: int = 4


@dataclass
class Reference:
    detection: Detection
    embedding: np.ndarray


@dataclass
class Activity:
    activity_id: str
    start: float
    status: str
    before: dict[str, Reference]
    before_at: float
    original_id: str | None
    during: list = field(default_factory=list)
    after: list = field(default_factory=list)
    after_embeddings: dict = field(default_factory=dict)
    arrival_matches: list = field(default_factory=list)
    direct_id: str | None = None
    direct_at: float | None = None
    last_during_at: float | None = None
    last_after_at: float | None = None
    omitted_during: int = 0
    competing_contact: bool = False
    end: float | None = None

    def recording_identity(self):
        if not self.arrival_matches:
            return None, None
        at, candidate = self.arrival_matches[-1]
        if candidate is not None and len(self.arrival_matches) >= 2:
            earlier, previous = self.arrival_matches[-2]
            if previous == candidate and at-earlier <= 1.:
                return candidate, candidate
        return candidate, None


def assignment(scores, threshold, margin):
    """Maximum score with an unmatched option and a global ambiguity check."""
    rows, cols = scores.shape
    if not rows or not cols:
        return {}
    # Dummy columns let every detection abstain. Measure the loss when a
    # proposed edge is forbidden, including any competing multi-jewel swap.
    utility = np.concatenate((np.where(scores >= threshold, scores-threshold, -1.),
                              np.zeros((rows, rows))), axis=1)
    rr, cc = linear_sum_assignment(utility, maximize=True)
    total = utility[rr, cc].sum()
    result = {}
    for row, col in zip(rr, cc):
        if col >= cols or scores[row, col] < threshold:
            continue
        value = utility[row, col]
        utility[row, col] = -1
        ar, ac = linear_sum_assignment(utility, maximize=True)
        alternative = utility[ar, ac].sum()
        utility[row, col] = value
        if total - alternative >= margin:
            result[int(row)] = int(col)
    return result


class Verification:
    """One encoder running against the same observations and policy as its comparator."""

    def __init__(self, encode, directory, policy=None):
        self.encode = encode
        self.policy = policy or Policy()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.references = {}
        self.latest = (float("-inf"), {})
        self.activities = {}
        self.active = None
        self.stopped = False
        self.images_encoded = 0
        self.encoding_seconds = 0.

    def _embed(self, detections):
        if not detections:
            return []
        start = perf_counter()
        vectors = np.asarray(self.encode([d.crop() for d in detections]), dtype=np.float32)
        self.encoding_seconds += perf_counter() - start
        self.images_encoded += len(detections)
        if vectors.ndim == 2:
            vectors = vectors[:, None, :]
        if vectors.ndim != 3 or len(vectors) != len(detections):
            raise ValueError("Expected one embedding or a gallery per detection")
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms <= 1e-8):
            raise ValueError("Encoder returned an invalid embedding")
        return [Reference(d, v) for d, v in zip(detections, vectors/norms)]

    @staticmethod
    def _save(path, references, timestamp):
        arrays = {"timestamp": timestamp, "jewel_ids": np.asarray(list(references), dtype=str)}
        for i, ref in enumerate(references.values()):
            det = ref.detection
            arrays.update({f"image_{i}": det.image, f"mask_{i}": det.mask,
                           f"origin_{i}": det.origin, f"home_{i}": det.center,
                           f"embedding_{i}": ref.embedding})
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **arrays)
        temp.replace(path)

    def register(self, timestamp, detections_by_id):
        if self.references or self.stopped or not detections_by_id:
            raise ValueError("Register a nonempty permanent inventory once")
        if any(not det.whole for det in detections_by_id.values()):
            raise ValueError("Register whole jewellery detections")
        refs = dict(zip(detections_by_id, self._embed(list(detections_by_id.values()))))
        self._save(self.directory / "registration.npz", refs, timestamp)
        self.references = refs
        self.latest = timestamp, refs

    def _gallery(self, *inventories):
        return {jid: [inventory[jid].embedding for inventory in (self.references, *inventories)
                      if jid in inventory] for jid in self.references}

    @staticmethod
    def _scores(queries, gallery):
        return np.asarray([[max(float(np.max(ref.embedding @ view.T)) for view in views)
                            for views in gallery.values()] for ref in queries]
                          ).reshape(len(queries), len(gallery))

    def _match(self, queries, gallery):
        return self._match_scores(queries, gallery, self._scores(queries, gallery))

    def _match_scores(self, queries, gallery, scores):
        ids = list(gallery)
        matches = assignment(scores, self.policy.similarity, self.policy.margin)
        return {ids[col]: queries[row] for row, col in matches.items()}

    def inventory(self, timestamp, detections):
        """Use a selectively sampled, reliable bench view between activities."""
        self._check_idle()
        if timestamp <= self.latest[0] or (self.activities and
                timestamp <= list(self.activities.values())[-1].end):
            raise ValueError("Inventory timestamps must advance")
        matched = self._match(self._embed([d for d in detections if d.whole]), self._gallery())
        if matched.keys() == self.references.keys():
            self.latest = timestamp, matched
        return self._identities(matched)

    def _check_idle(self):
        if self.active is not None or self.stopped or not self.references:
            raise ValueError("Expected a registered, idle experiment")

    def begin(self, activity_id, timestamp, status, original_id=None):
        self._check_idle()
        if activity_id in self.activities or status not in {"CONFIRMED", "PROVISIONAL", "UNASSIGNED"}:
            raise ValueError("Duplicate activity or invalid recording status")
        if self.activities:
            previous = list(self.activities.values())[-1]
            if timestamp <= (previous.last_after_at or previous.end):
                raise ValueError("Activities must be in time order")
            self._refresh_from_return(previous)
        before_at, before = self.latest
        if before_at >= timestamp:
            raise ValueError("The inventory must precede rubbing")
        # Persist immediately, including an older snapshot for later review.
        path = self.directory / (uuid4().hex + ".before.npz")
        self._save(path, before, before_at)
        self.active = activity = Activity(activity_id, timestamp, status, before, before_at, original_id)
        self.activities[activity_id] = activity
        return path.name

    @staticmethod
    def _identities(matches):
        return {ref.detection.key: dict(jewel_id=jid, tracker_id=ref.detection.tracker_id,
                    tracker_disagrees=(ref.detection.tracker_id is not None and ref.detection.tracker_id != jid))
                for jid, ref in matches.items()}

    def during(self, timestamp, detections, stone_mask, verified_contact=None):
        """Call on selected frames. Contact is the verified rubbing region at this timestamp."""
        a = self.active
        if a is None or a.end is not None or timestamp < a.start or (
                a.last_during_at is not None and timestamp <= a.last_during_at):
            raise ValueError("During observations must be ordered within the rubbing activity")
        a.last_during_at = timestamp
        detections = tuple(detections)
        stone_mask = np.asarray(stone_mask, dtype=bool)
        touching = []
        if verified_contact is not None:
            contact = np.asarray(verified_contact, dtype=bool)
            if contact.shape != stone_mask.shape:
                raise ValueError("Stone and verified contact masks must share frame coordinates")
            region = contact & stone_mask
            touching = [d for d in detections if d.overlap(region) >= self.policy.contact_pixels]
            a.competing_contact |= len({d.component_of or d.key for d in touching}) > 1
        # Preserve room for contact frames when the sample window fills.
        queries = None
        on_stone = [d for d in detections if d.whole and d.overlap(stone_mask) >=
                    max(self.policy.contact_pixels, .35*np.count_nonzero(d.mask))]
        _, confirmed = a.recording_identity()
        check_arrival = confirmed is None and len(on_stone) == 1
        check_contact = a.direct_id is None and not a.competing_contact and len(touching) == 1 and touching[0].whole
        if check_arrival or check_contact:
            queries = self._embed([d for d in detections if d.whole])
            matches = self._match(queries, self._gallery(a.before))
            if check_arrival:
                candidate = next((jid for jid, ref in matches.items() if ref.detection is on_stone[0]), None)
                if candidate is not None:
                    a.arrival_matches.append((timestamp, candidate))
            if check_contact:
                a.direct_id = next((jid for jid, ref in matches.items() if ref.detection is touching[0]), None)
                if a.direct_id is not None:
                    a.direct_at = timestamp
        elif confirmed is None and len(on_stone) > 1:
            a.arrival_matches.append((timestamp, None))
        if len(a.during) >= self.policy.during_limit:
            a.omitted_during += 1
            replace = next((i for i, sample in enumerate(a.during) if not sample[2]), None)
            if replace is None and a.direct_at == timestamp:
                replace = 0
            if replace is None or not touching:
                return a.direct_id
            a.during.pop(replace)
        a.during.append((timestamp, detections, tuple(touching), queries))
        return a.direct_id

    def end(self, timestamp):
        a = self.active
        if a is None or a.end is not None or timestamp < a.start or (
                a.last_during_at is not None and timestamp < a.last_during_at):
            raise ValueError("Invalid rubbing end timestamp")
        a.end = timestamp

    def after(self, timestamp, detections):
        """Buffer a return inventory for STOP; optional for direct assignment."""
        a = self.active
        if a is None or a.end is None or timestamp <= a.end or (
                a.last_after_at is not None and timestamp <= a.last_after_at):
            raise ValueError("Return observations must follow the rubbing activity")
        a.last_after_at = timestamp
        if len(a.after) >= self.policy.after_limit:
            a.after.pop(0)
        a.after.append((timestamp, tuple(detections)))

    def close(self):
        if self.active is None or self.active.end is None:
            raise ValueError("End rubbing before closing the activity")
        self.active = None

    def _changes(self, before, current):
        common = before.keys() & current.keys()
        result = {}
        for jid in sorted(common):
            old = before[jid].detection
            new = current[jid].detection
            displacement = new.center - old.center
            peers = sorted(common - {jid})
            relative = [float(np.linalg.norm(displacement - (current[peer].detection.center -
                       before[peer].detection.center))) for peer in peers]
            result[jid] = dict(displacement_px=float(np.linalg.norm(displacement)),
                               relative_change_px=float(np.median(relative)) if relative else None,
                               area_change=abs(1 - np.count_nonzero(new.mask)/np.count_nonzero(old.mask)))
        return result

    def _part_gallery(self, gallery, *inventories):
        """Use overlapping reference subviews for fragmented or reshaped chains."""
        parts, owners = [], []
        for inventory in inventories:
            for jid, ref in inventory.items():
                d = ref.detection
                h, w = d.mask.shape
                for axis, size in enumerate((h, w)):
                    for fraction in (0., .25, .5):
                        axes = [slice(None), slice(None)]
                        axes[axis] = slice(int(size*fraction), int(size*(fraction+.5)))
                        view = tuple(axes)
                        if np.count_nonzero(d.mask[view]) >= self.policy.contact_pixels:
                            parts.append(Detection(d.key, d.image[view], d.mask[view], d.origin))
                            owners.append(jid)
        expanded = {jid: list(views) for jid, views in gallery.items()}
        for jid, ref in zip(owners, self._embed(parts)):
            expanded[jid].append(ref.embedding)
        return expanded

    def _return_queries(self, activity, timestamp, detections):
        if timestamp not in activity.after_embeddings:
            activity.after_embeddings[timestamp] = self._embed([d for d in detections if d.whole])
        return activity.after_embeddings[timestamp]

    def _refresh_from_return(self, activity):
        # A returned inventory can become the next activity's before view.
        # Only examine return views newer than an already reliable inventory.
        gallery = self._gallery(activity.before)
        for timestamp, detections in reversed(activity.after):
            if timestamp <= self.latest[0]:
                break
            matches = self._match(self._return_queries(activity, timestamp, detections), gallery)
            if matches.keys() == self.references.keys():
                self.latest = timestamp, matches
                break

    def _evaluate(self, a):
        base = self._gallery(a.before)
        after_rows, returned = [], {}
        for timestamp, detections in a.after:
            matches = self._match(self._return_queries(a, timestamp, detections), base)
            returned.update(matches)
            after_rows.append(dict(timestamp=timestamp, identities=self._identities(matches),
                                   changes=self._changes(a.before, matches)))
        recent = a.start - a.before_at <= self.policy.snapshot_max_age
        gallery = self._gallery(a.before, returned)
        during_rows, claims, disputed = [], set(), a.competing_contact
        part_gallery = None
        for timestamp, detections, touching, cached in a.during:
            queries = cached if cached is not None else self._embed([d for d in detections if d.whole])
            scores = self._scores(queries, gallery)
            matches = self._match_scores(queries, gallery, scores)
            changes = self._changes(a.before, matches)
            contact_id = None
            contact_scores = {}
            # A segmentation or independently verified physical link may tie
            # several visible components to one whole jewel in this frame.
            objects = {d.component_of or d.key for d in touching}
            if len(objects) == 1:
                observed = touching[0]
                if observed.whole or observed.component_of is not None:
                    key = next(iter(objects))
                    index = next((i for i, ref in enumerate(queries) if ref.detection.key == key), None)
                    if index is not None:
                        contact_scores = dict(zip(gallery, scores[index].tolist()))
                    contact_id = next((jid for jid, ref in matches.items()
                                       if ref.detection.key == key), None)
                    if timestamp == a.direct_at and a.direct_id in matches:
                        disputed |= matches[a.direct_id].detection is not observed
                elif a.direct_id is None and recent and returned:
                    if part_gallery is None:
                        part_gallery = self._part_gallery(gallery, self.references, a.before, returned)
                    query = self._embed([observed])
                    fragment_scores = self._scores(query, part_gallery)
                    contact_scores = dict(zip(part_gallery, fragment_scores[0].tolist()))
                    fragments = self._match_scores(query, part_gallery, fragment_scores)
                    candidate = next(iter(fragments), None)
                    change = changes.get(candidate, {})
                    remaining = set(a.before) - set(matches)
                    changed = ((change.get("relative_change_px") or 0) >= self.policy.movement_px or
                               change.get("area_change", 0) >= self.policy.area_change)
                    if candidate in returned and (remaining == {candidate} or changed):
                        contact_id = candidate
            if contact_id is not None:
                claims.add(contact_id)
            during_rows.append(dict(timestamp=timestamp, identities=self._identities(matches),
                                   changes=changes, verified_contact=[d.key for d in touching],
                                   contact_similarity=contact_scores,
                                    contact_jewel_id=contact_id))
        winner, method = a.direct_id, "DIRECT" if a.direct_id else None
        if disputed or len(claims | ({winner} if winner is not None else set())) > 1:
            winner, method = None, "CONFLICTING_CONTACT"
        elif winner is None and a.status in {"PROVISIONAL", "UNASSIGNED"} and len(claims) == 1:
            winner, method = next(iter(claims)), "RECOVERED"
        candidate, confirmed = a.recording_identity()
        return dict(activity_id=a.activity_id, original_status=a.status, original_jewel_id=a.original_id,
                    arrival_candidate_id=candidate, arrival_confirmed_id=confirmed,
                    arrival_matches=a.arrival_matches,
                    before_at=a.before_at, before_recent=recent, predicted_jewel_id=winner,
                    assignment="CONFIRMED" if winner is not None else (
                        "UNASSIGNED" if method == "CONFLICTING_CONTACT" else a.status if a.status != "CONFIRMED" else "UNASSIGNED"),
                    method=method, direct_at=a.direct_at, omitted_during=a.omitted_during,
                    during=during_rows, after=after_rows)

    def stop(self):
        if self.active is not None:
            if self.active.end is None:
                self.end(self.active.last_during_at or self.active.start)
            self.close()
        self._check_idle()
        results = [self._evaluate(a) for a in self.activities.values()]
        self.stopped = True
        return results
