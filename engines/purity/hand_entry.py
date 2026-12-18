"""Hand ROI edges and live jewellery evidence for the experimental trigger."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from engines.purity.box_trigger import BG_WHITE_S_MAX, HAND_CROP_MIN_PX, home_view
from engines.purity.rub_completion import outside_stone
from engines.purity.stone_geometry import rectangle
from shared.camera.resolution import pixel_scale
from shared.inference.resources import resource_slot

SIMPLIFIED = 'Simplified Hand Entry Trigger'
TRIGGER_MODES = ('Current Logic', SIMPLIFIED)
HAND_EXIT_SECONDS = .65
GOLD_MAX_AGE = .5
IDENTITY_MATCH_GAP_SECONDS = 1.
HOME_CLEAR_SECONDS = .12
MASK_PREVIEW_SECONDS = .60
IDENTITY_WINDOW = 3.
APPEARANCE_CONFIDENCE = .6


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


def registered_home(frame, det):
    """Fix the original observation in bench coordinates for this registration."""
    x, y = det.origin
    height, width = det.mask.shape
    pixels = frame[y:y+height, x:x+width]
    saturation = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)[:, :, 1]
    mask = (det.mask > 0) & (saturation >= BG_WHITE_S_MAX)
    if not np.any(mask):
        return None
    mask.setflags(write=False)
    return RegisteredHome((x, y, x+width, y+height), mask)


class LiveJewelEvidence:
    """Associate hand entries with verified changes at registered bench locations."""

    def __init__(self):
        self.homes = {}
        self.home_seen_at = {}
        self.home_visits = {}
        self.departure_probes = {}
        self.pending_departures = {}
        self.arrivals = deque()
        self.last_timestamp = -float('inf')

    def register(self, homes):
        for jewel_id, home in homes:
            self.homes.setdefault(jewel_id, home)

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
        frame, source, _, detections, appearances = sample
        if source <= self.last_timestamp or not 0 <= timestamp-source <= GOLD_MAX_AGE:
            return ()
        self.last_timestamp = source
        departures = []
        for jewel_id, home in self.homes.items():
            view = home_view(home, detections, frame)
            if view == 'gold':
                self.home_seen_at[jewel_id] = source
                for side in ('Left', 'Right'):
                    visit = self.home_visits.get((jewel_id, side))
                    if visit is not None:
                        visit.observe_occupancy(source)
                returned = self.pending_departures.pop(jewel_id, None)
                if returned is not None:
                    returned['returned_at'] = source
            seen = self.home_seen_at.get(jewel_id, -float('inf'))
            if view != 'empty' or not 0 < source-seen <= IDENTITY_WINDOW:
                self.departure_probes.pop(jewel_id, None)
                continue
            first, last = self.departure_probes.get(jewel_id, (source, source))
            if source-last > GOLD_MAX_AGE:
                first = source
            self.departure_probes[jewel_id] = first, source
            if source-first >= HOME_CLEAR_SECONDS and jewel_id not in self.pending_departures:
                proof = dict(jewel_id=jewel_id, occupied_at=seen, first_source=first,
                             last_source=source, evidence='HOME_EXPOSED_AFTER_OCCUPANCY')
                self.pending_departures[jewel_id] = proof
                departures.append(proof)

        while self.arrivals and source-self.arrivals[0][0] > IDENTITY_WINDOW:
            self.arrivals.popleft()
        if stone is None:
            return departures
        matches = set()
        for box, (jewel_id, confidence) in appearances:
            if (jewel_id in self.homes and confidence >= APPEARANCE_CONFIDENCE
                    and not outside_stone(box, stone)):
                matches.add(jewel_id)
        if matches:
            self.arrivals.append((source, matches))
        return departures

    def departures_at(self, entry_at):
        """Find verified departures near the stone entry's source time."""
        return {jewel_id: proof for jewel_id, proof in self.pending_departures.items()
                if entry_at-IDENTITY_WINDOW <= proof['first_source'] <= entry_at+GOLD_MAX_AGE}

    def entry_episode(self, entry_at, sides):
        visits = [(jewel_id, visit) for (jewel_id, side), visit in self.home_visits.items()
                  if side in sides and not visit.cancelled
                  and visit.entered_at < entry_at and 0 <= entry_at-visit.seen_at <= IDENTITY_WINDOW]
        return dict(timestamp=entry_at, home_visits=visits, departures={})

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
              and contact['timestamp'] >= max(entry_at, departure['first_source'])
              and contact['timestamp'] < departure.get('returned_at', float('inf'))):
            times = [departure['first_source'], contact['timestamp']]
            source = 'LIVE_DEPARTURE_AND_CONFIRMED_ACTIVITY'
        else:
            return pending('WAITING_FOR_DEPARTURE_ACTIVITY_EVIDENCE', candidates)
        episode.pop('rejection', None)
        return dict(jewel_id=jewel_id, confirmed_at=times[-1], source=source,
                    home_departure=dict(departure), source_timestamps=times)
