"""Hand ROI edges and live jewellery evidence for the experimental trigger."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from engines.purity.box_trigger import (HAND_CROP_MIN_PX, HOME_GOLD_FULL, HOLD_S, Home,
    MAX_SAMPLE_GAP, home_gold_fraction, pickup_home_candidates, refresh_gallery_homes,
    recognized_gold_arrivals)
from engines.purity.jewel_transfer import GoldMask, JewelTransferEvidence
from engines.purity.rub_completion import outside_stone
from engines.purity.stone_geometry import box_iou, rectangle
from shared.camera.resolution import pixel_scale
from shared.inference.resources import resource_slot

SIMPLIFIED = 'Simplified Hand Entry Trigger'
WITHOUT_GRIP = 'Old Logic Without Grip'
TRIGGER_MODES = ('Current Logic', SIMPLIFIED, WITHOUT_GRIP)
HAND_EXIT_SECONDS = .65
GOLD_MAX_AGE = .5
IDENTITY_MATCH_GAP_SECONDS = 1.
DEPARTURE_CONFIRM_SECONDS = .12
MASK_PREVIEW_SECONDS = .60
IDENTITY_WINDOW = 3.
APPEARANCE_CONFIDENCE = .6
RETURN_APPEARANCE_CONFIDENCE = .72
ARRIVAL_MATCH_COUNT = 3
ARRIVAL_MATCH_WINDOW = 2.5
STONE_APPEARANCE_MIN_FRACTION = .35
RETURN_WINDOW = 8.
RETURN_ABSENCE_SECONDS = .35


def stone_region(snap, pose, stone):
    """Prefer the stone outline and use calibrated coordinates during occlusion."""
    points = pose.quad
    if points is None:
        points = snap.get('stone')
    if points is None:
        points = snap.get('stone_working_zone')
    if points is None:
        points = stone
    if points is None:
        return None
    points = np.asarray(points, np.float32)
    if points.shape == (4,):
        x1, y1, x2, y2 = points
        points = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    hull = cv2.convexHull(points.reshape(-1, 2))
    return hull if cv2.contourArea(hull) > 0 else None


def sample_hands(trigger, frame, timestamp, region, home_boxes=()):
    """One pass through the existing landmark model, independent of gold."""
    x, y, w, h = cv2.boundingRect(region)
    minimum = round(HAND_CROP_MIN_PX * pixel_scale(frame.shape))
    dx, dy = max(w, (minimum-w)//2), max(h, (minimum-h)//2)
    left, top, right, bottom = x-dx, y-dy, x+w+dx, y+h+dy
    for x1, y1, x2, y2 in home_boxes:
        left, top = min(left, x1-w//2), min(top, y1-h//2)
        right, bottom = max(right, x2+w//2), max(bottom, y2+h//2)
    left, top = max(0, left), max(0, top)
    crop = frame[top:max(0, bottom), left:max(0, right)]
    if not crop.size:
        return None
    with resource_slot(trigger, 'grip_hand'):
        observed = trigger.hands.detect(crop, timestamp_ms=round(timestamp*1000))
    hands = []
    for hand in observed:
        points = np.asarray(hand.points, np.float32) + np.float32([left, top])
        hull = cv2.convexHull(points)
        overlap = cv2.intersectConvexConvex(region, hull)[0] if cv2.contourArea(hull) else 0
        hands.append(dict(points=points, handedness=hand.handedness, in_area=overlap > 0))
    return hands


class HandEntries:
    def __init__(self):
        self.present = set()
        self.outside_since = {}
        self.last_timestamp = -float('inf')

    def observe(self, timestamp, hands):
        if hands is None or timestamp <= self.last_timestamp:
            return ()
        # An inference gap is unknown. Require a new run of exit observations.
        if timestamp-self.last_timestamp > HAND_EXIT_SECONDS:
            self.outside_since.clear()
        self.last_timestamp = timestamp
        inside = {hand['handedness'] for hand in hands
                  if hand['in_area'] and hand['handedness'] in ('Left', 'Right')}
        entries = tuple(sorted(inside-self.present))
        self.present.update(inside)
        for side in tuple(self.present):
            if side in inside:
                self.outside_since.pop(side, None)
            elif any(hand['handedness'] not in ('Left', 'Right', side) for hand in hands):
                # An uncertain label cannot establish a previously known hand's exit.
                self.outside_since.pop(side, None)
            elif timestamp-self.outside_since.setdefault(side, timestamp) >= HAND_EXIT_SECONDS:
                self.present.remove(side)
                self.outside_since.pop(side)
        return entries


def fresh_track(track, timestamp):
    return bool(track and track.get('fresh_gold') and
                0 <= timestamp-track['det_seen'] <= GOLD_MAX_AGE)


@dataclass(frozen=True)
class RegisteredHome:
    box: tuple
    mask: np.ndarray


@dataclass
class HomeVisit:
    entered_at: float
    seen_at: float
    left_at: float | None = None
    cancelled: bool = False

    def observe_occupancy(self, source):
        if self.left_at is not None and source >= self.left_at:
            self.cancelled = True


def registered_home(det):
    """Fix the original observation in bench coordinates for this registration."""
    x, y = det.origin
    height, width = det.mask.shape
    mask = det.mask > 0
    if not np.any(mask):
        return None
    mask.setflags(write=False)
    return RegisteredHome((x, y, x+width, y+height), mask)


class LiveJewelEvidence:
    """Associate hand entries with verified changes at registered bench locations."""

    def __init__(self):
        self.homes = {}
        self.pickup_homes = {}
        self.pickup_resting = {}
        self.pickup_home_updated_at = {}
        self.pickup_sample = None
        self.pickup_history = deque()
        self.raw_pickup_transfers = JewelTransferEvidence()
        self.pickup_arrivals = deque()
        self.home_seen_at = {}
        self.home_visits = {}
        self.departure_probes = {}
        self.pending_departures = {}
        self.arrivals = deque()
        self.recognized_arrivals = deque()
        self.stone_appearances = deque()
        self.return_observations = deque()
        self.transfers = JewelTransferEvidence()
        self.last_timestamp = -float('inf')

    def register(self, homes):
        for jewel_id, home in homes:
            self.homes.setdefault(jewel_id, home)
            self.pickup_homes.setdefault(jewel_id, Home(home.box, home.mask))

    def observe_current_pickup(self, sample, timestamp, stone, hands_present, margin_percent=25):
        """Share the Current Logic pickup evidence without requiring a grip."""
        if sample is None or len(sample) < 7 or stone is None:
            return
        frame, source = sample[:2]
        previous = self.pickup_sample
        if not 0 <= timestamp-source <= GOLD_MAX_AGE or (previous and source <= previous['timestamp']):
            return
        if previous is not None and source-previous['timestamp'] > MAX_SAMPLE_GAP:
            for home in self.pickup_homes.values():
                if not home.confirmed_left:
                    home.empty_since = None
            self.pickup_resting.clear()
        accepted = sample[5][0]
        tracks = [track for track in sample[6] if track['id'] in self.homes]
        x1, y1, x2, y2 = stone

        def inside(point):
            x, y = point
            return x1 <= x <= x2 and y1 <= y <= y2

        candidates, confirmed, views, _ = pickup_home_candidates(
            self.pickup_homes, tracks, accepted, frame, source, inside, pixel_scale(frame.shape),
            resting_dets=sample[3])
        # Keep a second mask trace with the high-confidence raw segmentations
        # that the bench filter may reject. Anchor IDs only at a unique home
        # overlap, then follow the masks without relying on tracker labels.
        raw = tuple(det for det in sample[3] if getattr(det, 'conf', 0.) >= .45 and det.mask is not None)
        anchors = []
        for det in raw:
            hits = [jid for jid, home in self.pickup_homes.items() if box_iou(det.box, home.box) >= .5]
            if len(hits) == 1:
                anchors.append((id(det.mask), hits[0]))
        self.raw_pickup_transfers.observe(source, frame.shape, stone, self.pickup_homes,
                                          raw, anchors, (), GOLD_MAX_AGE, IDENTITY_WINDOW)
        dx, dy = (x2-x1)*margin_percent/100, (y2-y1)*margin_percent/100
        arrivals = recognized_gold_arrivals(
            accepted, self.homes, views,
            lambda point: x1-dx <= point[0] <= x2+dx and y1-dy <= point[1] <= y2+dy)
        if arrivals:
            self.pickup_arrivals.append((source, arrivals))
        while self.pickup_arrivals and source-self.pickup_arrivals[0][0] > ARRIVAL_MATCH_WINDOW:
            self.pickup_arrivals.popleft()
        contacts = []
        minimum = max(4, round(80*pixel_scale(frame.shape)**2))
        for det in accepted:
            if det.mask is None:
                continue
            gold = GoldMask(tuple(map(int, det.box)), det.mask > 0)
            part = gold.clip(stone)
            if part is None or np.count_nonzero(part.mask) < minimum:
                continue
            ys, xs = np.nonzero(part.mask)
            contacts.append((tuple(np.array([xs.mean(), ys.mean()]) + part.origin), gold.box))
        self.pickup_sample = dict(timestamp=source, candidates={track['id'] for track in candidates},
                                  confirmed=set(confirmed), views=views,
                                  departures={jid: self.pickup_homes[jid].departure_at for jid in confirmed},
                                  contacts=contacts, movement=max(2., 4*pixel_scale(frame.shape)))
        self.pickup_history.append(self.pickup_sample)
        while self.pickup_history and source-self.pickup_history[0]['timestamp'] > IDENTITY_WINDOW + RETURN_WINDOW:
            self.pickup_history.popleft()
        if hands_present:
            self.pickup_resting.clear()
        else:
            previous_homes = dict(self.pickup_homes)
            refresh_gallery_homes(self.pickup_homes, self.pickup_resting, source, tracks, accepted,
                                  inside, pixel_scale(frame.shape))
            for jid, home in self.pickup_homes.items():
                old = previous_homes.get(jid)
                if old is not None and box_iou(old.box, home.box) < .5:
                    self.pickup_home_updated_at[jid] = source

    def current_pickup(self, episode, timestamp, excluded=()):
        """Retain pickup evidence across occlusion within this hand-entry episode."""
        start = episode['timestamp']
        eligible = self.homes.keys() - set(excluded)
        if ('current_pickup' not in episode
                or episode['current_pickup']['last_source'] > timestamp):
            preceding = max((sample['timestamp'] for sample in self.pickup_history
                             if start-GOLD_MAX_AGE <= sample['timestamp'] < start),
                            default=start-GOLD_MAX_AGE)
            episode['current_pickup'] = dict(candidates=set(), departures={}, probe=None,
                                             last_source=preceding-1e-6)
        memory = episode['current_pickup']
        memory['candidates'].intersection_update(eligible)
        for jid in set(memory['departures']) - eligible:
            del memory['departures'][jid]
        for sample in self.pickup_history:
            source = sample['timestamp']
            if not memory['last_source'] < source <= timestamp:
                continue
            if source-memory['last_source'] > MAX_SAMPLE_GAP:
                memory['probe'] = None
            memory['last_source'] = source
            departures = memory['departures']
            current_homes = {jid for jid in eligible if source > self.pickup_home_updated_at.get(jid, -float('inf'))}
            for jid in sample['confirmed'] & current_homes:
                departed = sample['departures'][jid]
                if departed is not None and start-IDENTITY_WINDOW <= departed <= source:
                    departures.setdefault(jid, departed)
            # A temporarily covered or missing jewel remains a candidate;
            # a visible, unchanged rival can be eliminated from the episode.
            candidates = memory['candidates']
            candidates.update(sample['candidates'] & current_homes)
            candidates.difference_update(jid for jid in tuple(candidates)
                                         if sample['views'].get(jid) == 'gold' and jid not in departures)
            candidates.update(departures)
            unique = (next(iter(candidates)) if len(candidates) == 1 else None)
            probe = memory['probe']
            if unique is None:
                memory['probe'] = None
            elif probe is None or probe['jewel_id'] != unique:
                memory['probe'] = dict(jewel_id=unique, first=source, last=source)
            else:
                probe['last'] = source
                if (unique in departures and sample['views'].get(unique) != 'gold'
                        and source-probe['first']+1e-9 >= HOLD_S):
                    probe['confirmed_while_away'] = True
            # An identified resting inventory plus a unique moving gold
            # detection on the stone can resolve a covered pickup without
            # requiring a fully exposed home or a successful gallery crop.
            contact_probe = memory.get('contact_probe')
            contact = sample.get('contacts', ())
            visited = {jid for jid, visit in episode.get('home_visits', ()) if not visit.cancelled}
            if (unique is not None and sample['views'].get(unique) != 'gold'
                    and (unique in departures or unique in visited)
                    and all(sample['views'].get(other) == 'gold' for other in eligible if other != unique)
                    and len(contact) == 1 and source >= start):
                center, box = contact[0]
                if (contact_probe is not None and contact_probe['jewel_id'] == unique
                        and 0 < source-contact_probe['timestamp'] <= IDENTITY_MATCH_GAP_SECONDS
                        and box_iou(box, contact_probe['box']) >= .1
                        and np.linalg.norm(np.asarray(center)-contact_probe['center']) >= sample['movement']):
                    memory['contact_proof'] = dict(jewel_id=unique, confirmed_at=source,
                        source='CURRENT_LOGIC_PICKUP_AND_MOVING_GOLD_ARRIVAL',
                        ownership_reason='unique_inventory_and_gold_arrival', ownership_at=source,
                        source_timestamps=[contact_probe['timestamp'], source])
                memory['contact_probe'] = dict(jewel_id=unique, timestamp=source, center=center, box=box)
            elif len(candidates) > 1 or contact:
                memory.pop('contact_probe', None)
                memory.pop('contact_proof', None)
        observed = next((sample for sample in reversed(self.pickup_history)
                         if sample['timestamp'] <= timestamp), None)
        candidates = set(memory['candidates'])
        if observed is None or not 0 <= timestamp-observed['timestamp'] <= GOLD_MAX_AGE:
            return candidates, None
        confirmed = set(memory['departures'])
        arrivals = [(source, ids) for source, ids in self.pickup_arrivals
                    if start <= source <= timestamp and timestamp-source <= IDENTITY_MATCH_GAP_SECONDS]
        if arrivals and len(arrivals[-1][1]) > 1:
            return candidates | (arrivals[-1][1] & eligible), None
        if arrivals and len(arrivals[-1][1]) == 1:
            source, ids = arrivals[-1]
            jid = next(iter(ids))
            if jid in eligible and confirmed - {jid}:
                return candidates | {jid}, None
            if jid in eligible and (not confirmed or confirmed == {jid}) and (
                    jid in candidates or not confirmed and all(observed['views'].get(other) == 'gold'
                                                               for other in candidates)):
                if len(arrivals) >= 2 and arrivals[-2][1] == ids:
                    return {jid}, dict(jewel_id=jid, confirmed_at=source,
                                       source='CURRENT_LOGIC_RECOGNIZED_ARRIVAL',
                                       ownership_reason='recognized_gold_arrival', ownership_at=source,
                                       source_timestamps=[arrivals[-2][0], source])
                if not confirmed:
                    return {jid}, None
        raw_proof = self.raw_pickup_transfers.resolve(start-GOLD_MAX_AGE, excluded,
                                                     before=timestamp+1e-6, require_movement=True)
        if raw_proof is not None:
            jid = raw_proof['jewel_id']
            if (jid in eligible and timestamp-raw_proof['confirmed_at'] <= GOLD_MAX_AGE
                    and not confirmed - {jid}
                    and all(observed['views'].get(other) == 'gold' for other in eligible if other != jid)):
                raw_proof.update(source='CURRENT_LOGIC_RAW_MASK_TRANSFER',
                                 ownership_at=raw_proof['source_timestamps'][0])
                return {jid}, raw_proof
        contact_proof = memory.get('contact_proof')
        if (contact_proof is not None and candidates == {contact_proof['jewel_id']}
                and timestamp-contact_proof['confirmed_at'] <= IDENTITY_MATCH_GAP_SECONDS):
            return candidates, contact_proof
        if len(confirmed) != 1 or len(episode.get('trigger_hands', ())) != 1:
            return candidates, None
        jid = next(iter(confirmed))
        if not (candidates == {jid} or all(observed['views'].get(other) == 'gold'
                                           for other in eligible if other != jid)):
            return candidates, None
        probe = memory['probe']
        if probe is None or probe['jewel_id'] != jid or probe['last']-probe['first']+1e-9 < HOLD_S:
            return {jid}, None
        # Once a jewel has returned, its departure alone cannot newly assign
        # a recording. Require a stable ownership window while it was away,
        # or corroboration from a separate arrival/contact/return method.
        if observed['views'].get(jid) == 'gold' and not probe.get('confirmed_while_away'):
            return {jid}, None
        return {jid}, dict(jewel_id=jid, confirmed_at=max(start, observed['timestamp']),
                           source='CURRENT_LOGIC_UNIQUE_PICKUP',
                           ownership_reason='unique_home_departure',
                           ownership_at=memory['departures'][jid],
                           ownership_evidence=dict(home_views=dict(observed['views']),
                                                   departed=sorted(confirmed),
                                                   stable_since=probe['first'],
                                                   stable_through=probe['last']))

    def observe_hands(self, source, hands):
        for side in ('Left', 'Right'):
            matches = [hand for hand in hands if hand['handedness'] == side]
            if len(matches) != 1:
                continue
            hull = cv2.convexHull(matches[0]['points'])
            if not cv2.contourArea(hull):
                continue
            for jewel_id, home in self.homes.items():
                key = jewel_id, side
                visit = self.home_visits.get(key)
                overlap, _ = cv2.intersectConvexConvex(hull, rectangle(home.box))
                if overlap > 0:
                    if visit is None or visit.left_at is not None or source-visit.seen_at > IDENTITY_WINDOW:
                        self.home_visits[key] = HomeVisit(source, source)
                    else:
                        visit.seen_at = source
                elif visit is not None and visit.left_at is None:
                    visit.left_at = source
                    # Gold inference can deliver an occupied view before the exit landmarks arrive.
                    visit.observe_occupancy(self.home_seen_at.get(jewel_id, -float('inf')))

    def observe(self, sample, timestamp, stone):
        if sample is None:
            return ()
        frame, source, visible_tracks, detections, appearances = sample[:5]
        if source <= self.last_timestamp or not 0 <= timestamp-source <= GOLD_MAX_AGE:
            return ()
        self.last_timestamp = source
        departures = []
        visible = set(visible_tracks)
        if len(sample) > 5:
            accepted, track_ids = sample[5]
            self.transfers.observe(source, frame.shape, stone, self.homes, accepted, track_ids,
                                   appearances, GOLD_MAX_AGE, IDENTITY_WINDOW)
        occupied = set()
        for jewel_id, home in self.homes.items():
            if home_gold_fraction(home, detections, frame.shape) >= HOME_GOLD_FULL:
                occupied.add(jewel_id)
                visible.add(jewel_id)
                self.home_seen_at[jewel_id] = source
                for side in ('Left', 'Right'):
                    visit = self.home_visits.get((jewel_id, side))
                    if visit is not None:
                        visit.observe_occupancy(source)
                returned = self.pending_departures.pop(jewel_id, None)
                if returned is not None:
                    returned['returned_at'] = source
            seen = self.home_seen_at.get(jewel_id, -float('inf'))
            trace = self.transfers.previous.get(jewel_id)
            if not (0 < source-seen <= IDENTITY_WINDOW and trace is not None and trace.observed_at == source
                    and stone is not None and self._moved_toward_stone(trace.gold, home, stone, frame.shape)):
                self.departure_probes.pop(jewel_id, None)
                continue
            first, last = self.departure_probes.get(jewel_id, (source, source))
            if source-last > GOLD_MAX_AGE:
                first = source
            self.departure_probes[jewel_id] = first, source
            if source-first >= DEPARTURE_CONFIRM_SECONDS and jewel_id not in self.pending_departures:
                proof = dict(jewel_id=jewel_id, occupied_at=seen, first_source=first,
                             last_source=source, evidence='TRACKED_JEWEL_LEFT_HOME')
                self.pending_departures[jewel_id] = proof
                departures.append(proof)

        while self.arrivals and source-self.arrivals[0][0] > IDENTITY_WINDOW:
            self.arrivals.popleft()
        arrivals, on_bench, recognized, stone_matches = set(), [], [], []
        accepted = sample[5][0] if len(sample) > 5 else detections
        detected_masks = {tuple(det.box): det.mask for det in accepted if det.mask is not None}
        for box, (jewel_id, confidence) in appearances:
            if jewel_id not in self.homes or confidence < APPEARANCE_CONFIDENCE:
                continue
            visible.add(jewel_id)
            if outside_stone(box, stone):
                if confidence >= RETURN_APPEARANCE_CONFIDENCE:
                    on_bench.append((jewel_id, tuple(int(v) for v in box), float(confidence)))
            elif stone is not None:
                arrivals.add(jewel_id)
                box = tuple(int(v) for v in box)
                mask = detected_masks.get(box)
                if mask is not None:
                    gold = GoldMask(box, mask)
                    on_stone = gold.clip(stone)
                    if on_stone is not None and np.any(on_stone.mask):
                        pixels = np.count_nonzero(on_stone.mask)
                        if pixels >= max(4, round(80*pixel_scale(frame.shape)**2)) and (
                                pixels >= STONE_APPEARANCE_MIN_FRACTION*np.count_nonzero(mask)):
                            stone_matches.append((jewel_id, box, float(confidence)))
                        if jewel_id not in occupied:
                            recognized.append((jewel_id, on_stone, float(confidence)))
        if arrivals:
            self.arrivals.append((source, arrivals))
        if recognized:
            self.recognized_arrivals.append((source, recognized))
        while self.recognized_arrivals and source-self.recognized_arrivals[0][0] > RETURN_WINDOW:
            self.recognized_arrivals.popleft()
        if stone_matches:
            self.stone_appearances.append((source, stone_matches))
        while self.stone_appearances and source-self.stone_appearances[0][0] > ARRIVAL_MATCH_WINDOW:
            self.stone_appearances.popleft()
        while self.return_observations and source-self.return_observations[0][0] > 2*RETURN_WINDOW:
            self.return_observations.popleft()
        self.return_observations.append((source, visible, arrivals, on_bench))
        return departures

    def stone_appearance(self, entry_at, timestamp, excluded=()):
        """First distinct on-stone appearance is a candidate; the second confirms identity."""
        recent = [(source, matches) for source, matches in self.stone_appearances
                  if entry_at <= source <= timestamp and timestamp-source <= IDENTITY_MATCH_GAP_SECONDS]
        if not recent:
            return None, None
        source, matches = recent[-1]
        if len(matches) != 1 or matches[0][0] in excluded:
            return None, None
        jid, box, confidence = matches[0]
        candidate = dict(jewel_id=jid, timestamp=source, box=box, confidence=confidence)
        if len(recent) < 2:
            return candidate, None
        prior_at, prior = recent[-2]
        if len(prior) != 1 or prior[0][0] != jid or source-prior_at > IDENTITY_MATCH_GAP_SECONDS:
            return candidate, None
        return candidate, dict(jewel_id=jid, confirmed_at=source,
                               source='TWO_ON_STONE_APPEARANCE_MATCHES',
                               source_timestamps=[prior_at, source],
                               appearance_confidences=[prior[0][2], confidence])

    def resolve_recognized_arrival(self, entry_at, contact, excluded=(), *, before=float('inf')):
        """Use repeated gallery matches at the actual rubbing location."""
        if (not contact or not contact.get('confirmed') or contact.get('box') is None
                or not entry_at <= contact['timestamp'] < before):
            return None
        contact_at = contact['timestamp']
        matches = {}
        for source, arrivals in self.recognized_arrivals:
            if not max(entry_at, contact_at-ARRIVAL_MATCH_WINDOW) <= source < before:
                continue
            if source > contact_at+GOLD_MAX_AGE:
                break
            for jid, gold, confidence in arrivals:
                clipped = gold.clip(contact['box'])
                if (clipped is None or np.count_nonzero(clipped.mask) < .35*np.count_nonzero(gold.mask)
                        or source <= self.home_seen_at.get(jid, -float('inf')) <= contact_at):
                    continue
                matches.setdefault(jid, []).append((source, confidence))
        if len(matches) != 1:
            return None
        jid, observations = next(iter(matches.items()))
        if jid in excluded or len(observations) < ARRIVAL_MATCH_COUNT:
            return None
        times = sorted({source for source, _ in observations})[-ARRIVAL_MATCH_COUNT:]
        if (len(times) != ARRIVAL_MATCH_COUNT or times[-1]-times[0] > ARRIVAL_MATCH_WINDOW
                or contact_at-times[-1] > IDENTITY_MATCH_GAP_SECONDS):
            return None
        return dict(jewel_id=jid, confirmed_at=max(contact_at, times[-1]),
                    source='RECOGNIZED_GOLD_ARRIVAL_AND_RUB_CONTACT', source_timestamps=times,
                    rubbing_contact_at=contact_at)

    @staticmethod
    def _moved_toward_stone(gold, home, stone, frame_shape):
        """A smaller visible fragment inside the resting footprint is still at home."""
        if box_iou(gold.box, home.box) > .1 or np.count_nonzero(gold.mask) < .45*np.count_nonzero(home.mask):
            return False
        x1, y1, x2, y2 = gold.box
        hx1, hy1, hx2, hy2 = home.box
        sx1, sy1, sx2, sy2 = stone
        distance = np.hypot(x1+x2-sx1-sx2, y1+y2-sy1-sy2)
        home_distance = np.hypot(hx1+hx2-sx1-sx2, hy1+hy2-sy1-sy2)
        return home_distance-distance >= max(4., 8*pixel_scale(frame_shape))

    def departures_at(self, entry_at):
        """Find verified departures near the stone entry's source time."""
        return {jewel_id: proof for jewel_id, proof in self.pending_departures.items()
                if entry_at-IDENTITY_WINDOW <= proof['first_source'] <= entry_at+GOLD_MAX_AGE}

    def entry_episode(self, entry_at, sides):
        visits = [(jewel_id, visit) for (jewel_id, side), visit in self.home_visits.items()
                  if side in sides and not visit.cancelled
                  and visit.entered_at < entry_at and 0 <= entry_at-visit.seen_at <= IDENTITY_WINDOW]
        return dict(timestamp=entry_at, trigger_hands=tuple(sides), home_visits=visits, departures={})

    def candidates(self, episode, excluded=()):
        entry_at = episode['timestamp']
        departures = episode.setdefault('departures', {})
        for jewel_id, proof in self.departures_at(entry_at).items():
            if jewel_id not in excluded:
                departures.setdefault(jewel_id, proof)
        visits = {jewel_id for jewel_id, visit in episode.get('home_visits', ()) if not visit.cancelled}
        return (departures.keys() | visits) - set(excluded)

    def resolve(self, episode, contact, excluded=(), *, activity_confirmed=False):
        entry_at = episode['timestamp']

        def pending(reason, candidates=()):
            episode['rejection'] = dict(reason=reason, candidate_ids=sorted(candidates))

        candidates = self.candidates(episode, excluded)
        if not candidates:
            return pending('NO_VERIFIED_HOME_DEPARTURE')
        if len(candidates) > 1:
            ambiguous = 'AMBIGUOUS_DEPARTURE' if candidates <= episode['departures'].keys() else 'AMBIGUOUS_HOME_CANDIDATES'
            return pending(ambiguous, candidates)
        jewel_id = next(iter(candidates))
        departure = episode['departures'].get(jewel_id)
        if departure is None:
            return pending('WAITING_FOR_VERIFIED_HOME_DEPARTURE', candidates)
        matches = [(source, ids) for source, ids in self.arrivals
                   if source >= max(entry_at, departure['first_source'])
                   and source-entry_at <= IDENTITY_WINDOW
                   and source < departure.get('returned_at', float('inf'))]
        if any(ids - {jewel_id} for _, ids in matches):
            # Retain the disagreement after the observation buffer expires.
            episode['conflicting_arrival'] = True
        if episode.get('conflicting_arrival'):
            return pending('DEPARTURE_CONFLICTS_WITH_STONE_ID', candidates)
        if len(matches) >= 2 and matches[-1][0]-matches[-2][0] <= IDENTITY_MATCH_GAP_SECONDS:
            times = [source for source, _ in matches[-2:]]
            source = 'REGISTERED_DEPARTURE_AND_STONE_APPEARANCE'
        elif (activity_confirmed and contact is not None
              and 0 <= contact['timestamp']-max(entry_at, departure['first_source']) <= IDENTITY_WINDOW
              and contact['timestamp'] < departure.get('returned_at', float('inf'))):
            times = [departure['first_source'], contact['timestamp']]
            source = 'LIVE_DEPARTURE_AND_CONFIRMED_ACTIVITY'
        else:
            return pending('WAITING_FOR_DEPARTURE_ACTIVITY_EVIDENCE', candidates)
        episode.pop('rejection', None)
        return dict(jewel_id=jewel_id, confirmed_at=times[-1], source=source,
                    home_departure=dict(departure), source_timestamps=times)

    def resolve_return(self, episode, contact_at, mark_at, excluded=(), *, before=float('inf')):
        """Link a fresh reappearance to an identified disappearance during this rub."""
        entry_at = episode['timestamp']
        if not entry_at <= contact_at <= mark_at < before:
            return None
        absent = {}
        last_seen = {}
        previous = -float('inf')
        registered = self.homes.keys() - set(excluded)
        stone_ids = set()
        for source, visible, arrivals, _ in self.return_observations:
            if source < entry_at-IDENTITY_WINDOW:
                continue
            if source > contact_at:
                break
            if source-previous > GOLD_MAX_AGE:
                absent.clear()
            previous = source
            if source >= entry_at:
                stone_ids.update(arrivals)
            for jewel_id in registered:
                if jewel_id in visible:
                    last_seen[jewel_id] = source
                    absent.pop(jewel_id, None)
                elif jewel_id in last_seen:
                    absent.setdefault(jewel_id, source)
        missing = {jid for jid, since in absent.items() if previous-since >= RETURN_ABSENCE_SECONDS}
        if contact_at-previous > GOLD_MAX_AGE or len(missing) != 1:
            return None
        jewel_id = next(iter(missing))
        rival_candidates = self.candidates(episode, excluded) - {jewel_id}
        if rival_candidates or stone_ids - {jewel_id} or episode.get('conflicting_arrival'):
            return None
        matches, rivals = [], []
        for source, _, arrivals, appearances in self.return_observations:
            if not contact_at < source <= contact_at+RETURN_WINDOW or source >= before:
                continue
            if arrivals - {jewel_id}:
                if source <= mark_at:
                    return None
                break
            current = [(box, confidence) for jid, box, confidence in appearances if jid == jewel_id]
            if len(current) > 1:
                return None
            rivals.extend(box for jid, box, _ in appearances if jid != jewel_id)
            if current:
                box, confidence = current[0]
                matches.append((source, box, confidence))
        for first, second in zip(matches, matches[1:]):
            # A covered but stationary home can briefly disappear from both
            # the tracker and gold model. Its reappearance in the same place
            # alone cannot link that jewel to the rub.
            same_home = box_iou(second[1], self.homes[jewel_id].box) >= .5
            departure = episode['departures'].get(jewel_id)
            if same_home and (departure is None or departure['first_source'] > contact_at):
                continue
            x1, y1, x2, y2 = second[1]
            area = (x2-x1)*(y2-y1)
            rivals_at_rest = (home.box for jid, home in self.homes.items() if jid != jewel_id)
            if any(max(0, min(x2, bx2)-max(x1, bx1))*max(0, min(y2, by2)-max(y1, by1)) >= .5*area
                   for bx1, by1, bx2, by2 in rivals_at_rest):
                continue
            if (second[0]-first[0] <= IDENTITY_MATCH_GAP_SECONDS and box_iou(first[1], second[1]) >= .5
                    and not any(box_iou(second[1], box) >= .5 for box in rivals)):
                times = [first[0], second[0]]
                return dict(jewel_id=jewel_id, confirmed_at=max(mark_at, second[0]),
                            source='VERIFIED_RUB_AND_RETURN_APPEARANCE', source_timestamps=times,
                            return_evidence=dict(last_seen_at=last_seen[jewel_id], absent_since=absent[jewel_id],
                                                 rub_contact_at=contact_at, mark_verified_at=mark_at,
                                                 box=second[1], confidences=[first[2], second[2]]))
        return None
