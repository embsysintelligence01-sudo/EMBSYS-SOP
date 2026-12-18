"""Optional pickup/transfer evidence from existing gold, gallery and hand observations.

The purity trigger is not changed or instantiated (which would run another hand
model). Its home-pixel test and shared pinch hysteresis are reused directly.
Packet entry here is a body-boundary observation, never a physical-mouth claim.
"""
from dataclasses import dataclass, field
from collections import deque
import math

import cv2
import numpy as np

from engines.purity.box_trigger import Home, home_view
from .hand_tracking import pinch_measurement
from .strip_verification import INSIDE, PICKED, AT_PACKET, INTERACTING
from .trigger_modes import MODES


def angle(a, b, c):
    u, v = np.asarray(a)-b, np.asarray(c)-b
    length = np.linalg.norm(u)*np.linalg.norm(v)
    return math.degrees(math.acos(float(np.clip(u@v/length, -1, 1)))) if length > 1e-6 else 180.


def grip(hand, was_closed=False):
    """Purity pinch hysteresis plus curved-finger support for wide bangles."""
    pinch = pinch_measurement(hand, was_closed)
    if not pinch['valid']:
        return None
    p = np.asarray(hand.points, float)
    palm = max(8., np.linalg.norm(p[0]-p[9]), np.linalg.norm(p[5]-p[17]))
    angles = [angle(p[a], p[b], p[c]) for a, b, c in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))]
    curled = sum(value < (160 if was_closed else 145) for value in angles)
    wide = curled >= 2 and np.linalg.norm(p[4]-p[8])/palm < 1.8
    return dict(closed=bool(pinch['closed'] or wide), kind='pinch' if pinch['closed'] else 'wide_grip' if wide else 'open',
                point=np.asarray(pinch['point'], float), palm=float(palm), angles=angles,
                ratio=pinch['distance_ratio'], points=p)


def near_box(point, box, margin):
    x, y = point
    return box[0]-margin <= x <= box[2]+margin and box[1]-margin <= y <= box[3]+margin


def supports_gold(g, detection):
    # Finger geometry, not the broad clearance guard mask. Wide rings may have
    # no gold pixels at their centre, so check both finger-side box proximity.
    p, pad = g['points'], g['palm']*.35
    return (near_box(g['point'], detection.box, pad)
            or near_box(p[4], detection.box, pad)
            and any(near_box(p[i], detection.box, pad) for i in (8, 12, 16, 20)))


def has_gold_pixels(detection):
    mask = getattr(detection, 'mask', None)
    return mask is not None and np.count_nonzero(mask) >= 25


@dataclass
class JewelSample:
    id: int
    point: tuple
    box: tuple
    mask: object = None
    origin: tuple = (0, 0)
    visible: bool = False
    identity_known: bool = False


def samples_from_tracker(tracker, t):
    """Consume upstream identities; never assign IDs or train another gallery."""
    result = []
    for tr in tracker.tracks:
        if getattr(tr, 'id', None) is None:
            continue
        fresh = abs(getattr(tr, 'det_seen', -1e9)-t) < .0001 and tr.state == 'OK'
        known = tr.id not in getattr(tracker, 'uncertain_ids', set()) and bool(
            getattr(tracker, 'continuous_identity', {}).get(tr.id, False))
        result.append(JewelSample(tr.id, tuple(map(float, tr.pos)), tuple(map(float, tr.box)),
            getattr(tr, 'det_mask', None), tuple(getattr(tr, 'det_origin', (0, 0))), fresh, known))
    return result


class HandAssociator:
    """Mutual, unambiguous spatial matching; handedness is not an identity."""
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, hands, t):
        self.tracks = {key: value for key, value in self.tracks.items() if 0 <= t-value['t'] <= 1.2}
        measured = []
        for hand in hands:
            g = grip(hand)
            if g is None:
                continue
            center = g['points'][[0, 5, 9, 13, 17]].mean(axis=0)
            distances = sorted((float(np.linalg.norm(center-old['center'])), key)
                               for key, old in self.tracks.items())
            eligible = [(d, key) for d, key in distances
                        if d <= max(g['palm']*2., self.tracks[key]['palm']*2.)]
            ambiguous = len(eligible) > 1 and eligible[1][0]-eligible[0][0] < g['palm']*.35
            key = eligible[0][1] if eligible and not ambiguous else None
            measured.append(dict(hand=hand, grip=g, center=center, key=key, ambiguous=ambiguous))
        counts = {}
        for item in measured:
            if item['key'] is not None:
                counts[item['key']] = counts.get(item['key'], 0)+1
        result = {}
        for item in measured:
            key = item['key']
            if key is not None and counts[key] > 1:
                item['ambiguous'], key = True, None
            if key is None:
                key, self.next_id = self.next_id, self.next_id+1
                old = None
            else:
                old = self.tracks[key]
            g = grip(item['hand'], bool(old and old['closed']))
            self.tracks[key] = dict(t=t, center=item['center'], palm=g['palm'], closed=g['closed'])
            result[key] = dict(item, id=key, grip=g, gap=t-old['t'] if old else 0.)
        return result


@dataclass
class TransferEpisode:
    event_id: int
    started_at: float
    hand_id: int
    candidate_ids: list
    jewel_id: int | None = None
    identity: str = 'PENDING'
    pickup: str = 'PENDING'
    transfer: str = 'PENDING'
    interaction: str = 'PENDING'
    entry: str = 'PENDING'
    release: str = 'PENDING'
    placement: str = 'PENDING'
    pickup_observed_at: float | None = None
    pickup_confirmed_at: float | None = None
    interaction_at: float | None = None
    entry_at: float | None = None
    release_at: float | None = None
    withdrawal_at: float | None = None
    placement_at: float | None = None
    recording_ended_at: float | None = None
    pickup_evidence: dict = field(default_factory=lambda: dict(status='not_observed'))
    packet_mouth_verified: bool = False
    reason: str = 'Grip candidate recorded; departure not yet verified.'
    measurements: list = field(default_factory=list)
    # Internal geometry never gets serialized into evidence.json.
    origin: object = None
    grip_origin: object = None
    last_hand: float | None = None
    last_gold: object = None
    last_gold_at: float | None = None
    movement_hits: int = 0
    initial_gold_area: int = 0
    empty_hits: int = 0
    empty_since: float | None = None
    recovery_id: int | None = None
    recovery_hits: int = 0
    outside: object = None
    outside_packet: object = None
    outside_at: float | None = None
    outside_last: float | None = None
    outside_hits: int = 0
    entry_hits: int = 0
    entry_probe_at: float | None = None
    release_hits: int = 0
    release_probe_at: float | None = None
    withdrawal_hits: int = 0
    withdrawal_probe_at: float | None = None
    was_closed: bool = True
    continuity_broken: bool = False
    detached: bool = False
    entry_point: object = None
    entry_relative: object = None
    entry_wrist: object = None
    release_wrist: object = None
    carried_gold_at_entry: bool = False
    approach_gold_at: float | None = None

    def snapshot(self):
        keys = ('event_id', 'started_at', 'hand_id', 'candidate_ids', 'jewel_id', 'identity', 'pickup', 'transfer',
                'interaction', 'entry', 'release', 'placement', 'pickup_observed_at', 'pickup_confirmed_at',
                'interaction_at', 'entry_at', 'release_at', 'withdrawal_at', 'placement_at', 'recording_ended_at', 'pickup_evidence',
                'packet_mouth_verified', 'reason', 'measurements', 'continuity_broken', 'detached')
        return {key: getattr(self, key) for key in keys}


class LandmarkTransfer:
    def __init__(self, mode='Enhanced Landmark Transfer Logic'):
        if mode not in MODES:
            raise ValueError('Unknown packet trigger mode')
        self.mode = mode
        self.hands = HandAssociator()
        self.homes = {}
        self.resting = {}
        self.last_gold_seen = {}
        self.known_homes = set()
        self.episodes = []
        self.last_t = None
        self.roles = {}
        self.support_history = {}
        self.preview = {}
        self.events = []

    @property
    def shadow(self):
        return self.mode == 'Compare Only'

    def emit(self, episode, t, kind):
        self.events.append(dict(timestamp=t, kind=kind, episode=episode.snapshot()))

    def _geometry(self, bag):
        if bag is None or not np.any(bag.mask):
            return None
        contours, _ = cv2.findContours(bag.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(np.concatenate(contours))
        x, y, w, h = cv2.boundingRect(hull)
        return hull, np.array([x+w*.5, y+h*.5]), max(1., float(max(w, h)))

    def update(self, t, frame, hands, jewels, detections, bag=None, roi=None, recover_identity=None,
               *, gold_observation_valid=True):
        """One call per shared source frame. No inference or camera acquisition."""
        if self.last_t is not None and t <= self.last_t:
            return self.preview
        self.last_t = t
        self.events = []
        geometry = self._geometry(bag)
        tracked = self.hands.update(hands, t)
        self.roles = {}
        views = {sample.id: sample for sample in jewels}
        detections = list(detections)
        # Learn/relearn resting homes throughout the ROI, not only initial anchors.
        for sample in jewels:
            if sample.visible:
                self.last_gold_seen[sample.id] = t
            occupied = any(sample.id in e.candidate_ids and not e.detached for e in self.episodes)
            near_hand = any(supports_gold(item['grip'], sample) for item in tracked.values())
            in_packet = geometry is not None and cv2.pointPolygonTest(geometry[0], sample.point, True) >= 0
            if sample.visible and sample.identity_known and not occupied and not near_hand and not in_packet:
                if roi is not None and cv2.pointPolygonTest(np.asarray(roi, np.float32), sample.point, False) < 0:
                    continue
                old = self.resting.get(sample.id)
                if old is None or np.linalg.norm(np.asarray(sample.point)-old[1]) > 12:
                    self.resting[sample.id] = (t, np.asarray(sample.point))
                if sample.id not in self.homes or t-self.resting[sample.id][0] >= .5:
                    if sample.mask is not None and np.any(sample.mask):
                        x, y = map(int, sample.origin)
                        h, w = sample.mask.shape[:2]
                        self.homes[sample.id] = Home((x, y, x+w, y+h), np.asarray(sample.mask)>0)
                        self.known_homes.add(sample.id)
        home_states = {jid: home_view(home, detections, frame) if gold_observation_valid else 'unknown'
                       for jid, home in self.homes.items()}
        # Roles follow activity and packet-relative motion; they are not fixed Left/Right labels.
        for hand_id, item in tracked.items():
            g = item['grip']
            relative = (g['point']-geometry[1])/geometry[2] if geometry else None
            history = self.support_history.setdefault(hand_id, deque(maxlen=4))
            if geometry and cv2.pointPolygonTest(geometry[0], tuple(g['point']), True) >= -g['palm']*.4:
                history.append((t, relative))
            else:
                history.clear()
            stable = (len(history) >= 3 and t-history[0][0] >= .3
                      and max(np.linalg.norm(p-history[-1][1]) for _, p in history) < .10)
            owned = any(e.hand_id == hand_id and e.pickup == 'VERIFIED' and not e.detached for e in self.episodes)
            self.roles[hand_id] = 'jewel_transfer' if owned else 'packet_support' if stable else 'unassigned'
        self.support_history = {key: value for key, value in self.support_history.items() if key in self.hands.tracks}
        # Gold-to-hand ownership is unique. Crossed hands or multiple equally near
        # detections cannot be resolved by iteration order.
        gold_for_hand = {}
        for hand_id, item in tracked.items():
            if item['ambiguous']:
                continue
            candidates = [d for d in detections if has_gold_pixels(d) and supports_gold(item['grip'], d)]
            if len(candidates) == 1:
                gold_for_hand[hand_id] = candidates[0]
        for hand_id, gold in tuple(gold_for_hand.items()):
            if sum(other is gold for other in gold_for_hand.values()) > 1:
                gold_for_hand.pop(hand_id, None)
        # Update existing trips before offering the same hand to the next jewel.
        for episode in self.episodes:
            if episode.detached:
                continue
            item = tracked.get(episode.hand_id)
            if item is None or item['ambiguous']:
                if episode.last_hand is not None and t-episode.last_hand > 1.2:
                    episode.continuity_broken = True
                    episode.transfer = 'LOST'
                    episode.reason = 'Carrying hand continuity lost; insertion remains unverified.'
                continue
            self._update_episode(episode, item, gold_for_hand.get(episode.hand_id), t,
                                 home_states, views, geometry, recover_identity, gold_observation_valid)
        for hand_id, item in tracked.items():
            g = item['grip']
            if item['ambiguous'] or not g['closed']:
                continue
            candidates = [sample for sample in jewels if (sample.visible and has_gold_pixels(sample) or
                sample.id in self.known_homes and home_states.get(sample.id) == 'covered'
                and t-self.last_gold_seen.get(sample.id, -1e9) <= 1.2) and supports_gold(g, sample)
                          and (geometry is None or cv2.pointPolygonTest(geometry[0], sample.point, True) < -3)]
            if roi is not None:
                candidates = [sample for sample in candidates if cv2.pointPolygonTest(
                    np.asarray(roi, np.float32), sample.point, False) >= 0]
            if not candidates:
                continue  # Empty-hand packet entry cannot create a trip.
            ids = sorted({sample.id for sample in candidates if sample.id > 0})
            active = next((e for e in reversed(self.episodes) if e.hand_id == hand_id and not e.detached), None)
            if active is not None:
                if not ids or set(ids) & set(active.candidate_ids):
                    continue  # Grip latch: same trip cannot trigger twice.
                if active.pickup != 'VERIFIED':
                    active.pickup = 'UNVERIFIED'
                if active.placement != 'INFERRED':
                    active.placement = 'UNVERIFIED'
                active.detached = True
                active.recording_ended_at = t
                active.reason = 'New bed-jewel grip rearms recording; previous placement remains unverified.'
                self.emit(active, t, 'next_jewel_rearmed')
            # A second hand simultaneously touching the same jewel is ambiguous.
            if any(set(ids) & set(e.candidate_ids) and not e.detached for e in self.episodes):
                continue
            sample = candidates[0]
            if sample.id not in self.homes and sample.mask is not None and np.any(sample.mask):
                # Fresh upstream ID and actual pixels permit a provisional home;
                # this is not yet positive departure evidence.
                x, y = map(int, sample.origin)
                h, w = sample.mask.shape[:2]
                self.homes[sample.id] = Home((x, y, x+w, y+h), np.asarray(sample.mask)>0)
            contended = any(other_id != hand_id and other['grip']['closed'] and
                any(supports_gold(other['grip'], s) for s in candidates) for other_id, other in tracked.items())
            known = (len(candidates) == 1 and (sample.identity_known or sample.id in self.known_homes)
                     and sample.id > 0 and not contended)
            episode = TransferEpisode(len(self.episodes)+1, t, hand_id, ids,
                jewel_id=sample.id if known else None, identity='CONFIRMED' if known else 'PENDING',
                origin=np.asarray(sample.point, float), grip_origin=g['point'].copy(), last_hand=t,
                last_gold=np.asarray(sample.point, float), last_gold_at=t)
            episode.initial_gold_area = int(np.count_nonzero(sample.mask)) if sample.mask is not None else 0
            self.episodes.append(episode)
            self.emit(episode, t, 'provisional_recording_started')
        self.preview = dict(mode=self.mode, timestamp=t, roles=dict(self.roles),
            episodes=[e.snapshot() for e in self.episodes],
            hands=[dict(hand_id=key, points=item['grip']['points'].tolist(),
                        grip=item['grip']['kind'], role=self.roles.get(key, 'unassigned'), ambiguous=item['ambiguous'])
                   for key, item in tracked.items()],
            shared_hand_count=len(tracked), model_passes=0)
        return self.preview

    def _update_episode(self, e, item, gold, t, homes, views, packet, recover_identity, gold_observation_valid):
        g, point = item['grip'], item['grip']['point']
        elapsed = t-e.last_hand if e.last_hand is not None else 0.
        if elapsed > 1.2 or item['gap'] > 1.2:
            e.continuity_broken = True
            e.transfer = 'LOST'
            if e.pickup == 'PENDING':
                e.pickup = 'UNVERIFIED'
        if elapsed > .75:
            e.outside, e.outside_hits = None, 0
            if e.interaction == 'OBSERVED':
                e.continuity_broken = True
        e.last_hand = t
        before = (e.pickup, e.transfer, e.entry, e.release, e.placement)
        jid = e.jewel_id
        # Recovery uses the existing gallery only for a unique, currently observed
        # carried detection. Two consistent matches are required to name a trip.
        if e.identity != 'CONFIRMED' and gold is not None and recover_identity is not None:
            recovered = recover_identity(gold)
            if recovered is not None and (recovered in e.candidate_ids or not e.candidate_ids and recovered in views):
                e.recovery_hits = e.recovery_hits+1 if recovered == e.recovery_id else 1
                e.recovery_id = recovered
                if e.recovery_hits >= 2:
                    e.jewel_id, e.identity = jid = recovered, 'CONFIRMED'
                    if not e.candidate_ids:
                        e.candidate_ids.append(jid)
                    home = self.homes.get(jid)
                    if home is not None:
                        e.origin = np.array([(home.box[0]+home.box[2])/2, (home.box[1]+home.box[3])/2])
                    self.emit(e, t, 'identity_recovered')
            else:
                e.recovery_id, e.recovery_hits = None, 0
        view = homes.get(jid) if jid is not None else None
        if view == 'empty':
            e.empty_since = t if e.empty_since is None else e.empty_since
            e.empty_hits += 1
        else:
            e.empty_hits, e.empty_since = 0, None
        hand_moved = float(np.linalg.norm(point-e.grip_origin))
        gold_moved = 0.
        gold_supported = False
        if gold is not None:
            gold_point = np.asarray(gold.c, float)
            gold_moved = float(np.linalg.norm(gold_point-e.origin))
            # Reject another named jewel, stationary packet contents, and a jump
            # to a distant detection under a different part of the hand.
            idres = getattr(gold, 'idres', None)
            wrong_id = idres is not None and idres[0] is not None and idres[0] != jid
            area = int(np.count_nonzero(gold.mask))
            plausible_area = .45 <= area/max(1, e.initial_gold_area) <= 2.2
            gold_supported = not wrong_id and plausible_area and (e.last_gold is None or
                np.linalg.norm(gold_point-e.last_gold) <= max(g['palm']*2., 30.))
            if gold_supported:
                if gold_moved >= max(12., g['palm']*.25) and hand_moved >= max(10., g['palm']*.20) and g['closed']:
                    e.movement_hits += 1
                    outside_packet = packet is None or cv2.pointPolygonTest(packet[0], tuple(map(float, point)), True) < -max(4., g['palm']*.12)
                    if e.pickup_observed_at is None and outside_packet and gold_moved <= g['palm']*1.5:
                        e.pickup_observed_at = t
                e.last_gold, e.last_gold_at = gold_point, t
                if (e.pickup == 'PENDING' and packet is not None and g['closed']
                        and gold_moved >= max(12., g['palm']*.25)
                        and cv2.pointPolygonTest(packet[0], tuple(map(float, point)), True) < -max(4., g['palm']*.12)):
                    if e.outside is None:
                        e.outside, e.outside_packet, e.outside_at = point.copy(), packet[1].copy(), t
                    e.outside_hits += 1
                    e.outside_last = t
        clear_departure = e.empty_hits >= 2 and e.empty_since is not None and t-e.empty_since >= .2
        if (e.pickup == 'PENDING' and e.identity == 'CONFIRMED' and g['closed']
                and hand_moved >= max(15., g['palm']*.35)
                and (view != 'gold' and e.movement_hits >= 2 or clear_departure)):
            e.pickup, e.transfer = 'VERIFIED', 'TRACKING'
            e.pickup_confirmed_at = t
            # A clear empty home can support departure without an observed lift.
            # Do not invent a pickup photograph from that absence or later contact.
            e.reason = 'Grip, jewel departure and same-hand movement support pickup.'
            self.roles[e.hand_id] = 'jewel_transfer'
        if e.pickup != 'VERIFIED':
            if not g['closed'] and view == 'gold':
                e.pickup, e.placement, e.detached = 'CANCELLED', 'UNVERIFIED', True
                e.recording_ended_at = t
                e.reason = 'Grip ended with jewel still at home; no pickup confirmed.'
            elif not g['closed']:
                e.release_hits += 1
                if e.release_hits >= 2:
                    e.pickup, e.placement, e.detached = 'UNVERIFIED', 'UNVERIFIED', True
                    e.recording_ended_at = t
                    e.reason = 'Provisional grip ended; next grip armed without inventing pickup or placement.'
            else:
                e.release_hits = 0
            if before != (e.pickup, e.transfer, e.entry, e.release, e.placement):
                self.emit(e, t, 'pickup_state_changed')
            return
        if packet is None or e.continuity_broken:
            if packet is None:
                e.outside, e.outside_hits = None, 0
            return
        hull, center, scale = packet
        signed = cv2.pointPolygonTest(hull, tuple(map(float, point)), True)
        relative = (point-center)/scale
        margin = max(4., g['palm']*.12)
        if signed < -margin and e.entry == 'PENDING':
            if e.outside is None:
                e.outside, e.outside_packet, e.outside_at = point.copy(), center.copy(), t
            if e.outside_last != t:
                e.outside_hits += 1
                e.outside_last = t
        near = signed >= -margin
        if (gold_supported and gold is not None and g['closed'] and -g['palm']*1.5 <= signed < 0
                and cv2.pointPolygonTest(hull, tuple(map(float, gold.c)), True) < 0):
            e.approach_gold_at = t
        if e.entry == 'PENDING' and not near and not g['closed']:
            e.release_hits += 1
            if e.release_hits >= 2:
                e.release, e.placement, e.detached = 'OUTSIDE_PACKET', 'UNVERIFIED', True
                e.release_at = e.recording_ended_at = t
                e.reason = 'Grip released outside packet; subsequent empty-hand entry cannot verify placement.'
                self.emit(e, t, 'release_outside_packet')
                return
        elif e.entry == 'PENDING':
            e.release_hits = 0
        if near and e.interaction_at is None:
            e.interaction, e.interaction_at = 'OBSERVED', t
        if near and e.entry == 'PENDING' and e.outside is not None and e.outside_hits >= 2:
            axis = e.outside_packet-e.outside
            axis /= max(1., np.linalg.norm(axis))
            absolute = float((point-e.outside)@axis)
            relative_progress = float(((point-e.outside)-(center-e.outside_packet))@axis)
            moving_packet = max(0., -float((center-e.outside_packet)@axis))
            if (g['closed'] and elapsed <= .75 and absolute >= max(10., g['palm']*.25)
                    and relative_progress >= max(10., g['palm']*.25)
                    and absolute > moving_packet*1.5+5):
                e.entry_hits += 1
                if e.entry_probe_at is None:
                    e.entry_probe_at = t
                # Actual carried gold near the entry boundary is mandatory for
                # an eventual inferred placement; an empty hand is insufficient.
                e.carried_gold_at_entry |= bool(e.approach_gold_at is not None and t-e.approach_gold_at <= .75)
                if e.entry_hits >= 2 and t-e.entry_probe_at >= .12:
                    e.entry, e.entry_at = 'BOUNDARY_SUPPORTED', t
                    e.entry_point, e.entry_relative = point.copy(), relative.copy()
                    e.entry_wrist = g['points'][0].copy()
        if e.entry == 'BOUNDARY_SUPPORTED' and near and e.was_closed and not g['closed']:
            e.release_hits += 1
            if e.release_probe_at is None:
                e.release_probe_at = t
            if e.release_hits >= 2 and t-e.release_probe_at >= .12:
                e.release, e.release_at = 'SUPPORTED', t
                e.release_wrist = g['points'][0].copy()
        if g['closed']:
            e.release_hits = 0
            e.release_probe_at = None
        if e.release == 'SUPPORTED':
            withdrawal = float(np.linalg.norm(relative-e.entry_relative))*scale
            outside_gold = gold is not None and cv2.pointPolygonTest(hull, tuple(map(float, gold.c)), True) < -margin
            if outside_gold:
                e.placement = 'UNVERIFIED'
                e.detached = True
                e.recording_ended_at = t
                e.reason = 'Gold observed with withdrawing hand outside packet; placement unverified.'
            elif (gold_observation_valid and signed < -margin and withdrawal >= g['palm']*.6 and not g['closed']
                  and e.release_wrist is not None
                  and np.linalg.norm(g['points'][0]-e.release_wrist) >= g['palm']*.5):
                e.withdrawal_hits += 1
                if e.withdrawal_probe_at is None:
                    e.withdrawal_probe_at = t
                if e.withdrawal_hits >= 2 and t-e.withdrawal_probe_at >= .12:
                    e.withdrawal_at = t
                    if e.carried_gold_at_entry and self.mode != 'Purity-style Trigger':
                        e.placement, e.placement_at = 'INFERRED', t
                        e.reason = 'Owned pickup, packet-relative boundary entry, release and hand withdrawal support placement; physical mouth unverified.'
                    else:
                        e.placement = 'UNVERIFIED'
                        e.reason = 'Withdrawal observed; complete carried-gold entry evidence unavailable or enhanced verification disabled.'
                    e.detached = True
                    e.recording_ended_at = t
            else:
                e.withdrawal_hits = 0
                e.withdrawal_probe_at = None
        # Preserve closed history until release is supported across two observations.
        if e.release == 'SUPPORTED':
            e.was_closed = False
        elif g['closed']:
            e.was_closed = True
        e.measurements.append(dict(timestamp=t, grip=g['kind'], finger_angles=list(map(float, g['angles'])),
            packet_signed_distance=float(signed), packet_relative=relative.tolist(), hand_movement=hand_moved,
            jewel_movement=gold_moved, gold_observed=bool(gold_supported), continuity_gap=elapsed))
        del e.measurements[:-96]
        if before != (e.pickup, e.transfer, e.entry, e.release, e.placement):
            self.emit(e, t, 'transfer_state_changed')

    def apply(self, flow):
        """Apply only opted-in outcomes; shadow comparison never calls this."""
        if self.shadow:
            return
        flow.trigger_mode = self.mode
        flow.trigger_episodes = [e.snapshot() for e in self.episodes]
        for e in self.episodes:
            if e.jewel_id not in flow.jewels:
                continue
            j = flow.jewels[e.jewel_id]
            j.trigger_state = e.snapshot()
            j.pickup_observed_at = e.pickup_observed_at
            j.pickup_confirmed_at = e.pickup_confirmed_at
            j.pickup_evidence = dict(e.pickup_evidence)
            j.clip_ended = e.recording_ended_at
            j.interaction_at = e.interaction_at
            if e.placement != 'INFERRED':
                j.entry = j.ended = None
                j.placement_method, j.placement_evidence = None, {}
            if j.started is None:
                j.started = e.started_at
            flow.packet_started = flow.recording_required = True
            if e.pickup != 'VERIFIED':
                j.status = 'Pickup provisional' if e.pickup == 'PENDING' else 'Pickup unverified'
                j.note = e.reason
                continue
            j.status = INSIDE if e.placement == 'INFERRED' else AT_PACKET if e.interaction == 'OBSERVED' else PICKED
            j.note = e.reason
            j.interaction_at = e.interaction_at
            if e.placement == 'INFERRED':
                j.entry, j.ended = e.entry_at, e.placement_at
                j.placement_method = 'landmark_owned_entry_release_withdrawal'
                j.placement_evidence = dict(e.snapshot(), opening_verified=False)
            elif e.detached:
                j.status = INTERACTING
        flow.provisional_transfers = [e.snapshot() for e in self.episodes if e.identity != 'CONFIRMED']
        confirmed = [e for e in self.episodes if e.pickup == 'VERIFIED' and e.jewel_id in flow.jewels]
        if confirmed:
            flow.active_jewel_id = confirmed[-1].jewel_id
        for jid, jewel in flow.jewels.items():
            attempts = [e for e in self.episodes if e.jewel_id == jid]
            if attempts:
                jewel.attempts = [dict(event_id=e.event_id, start=e.started_at, end=e.recording_ended_at,
                    pickup=e.pickup, placement=e.placement) for e in attempts]

    def finish(self, t):
        for e in self.episodes:
            if e.placement == 'INFERRED' or e.detached and e.recording_ended_at is not None:
                continue
            if e.pickup == 'PENDING':
                e.pickup = 'UNVERIFIED'
            e.placement = 'UNVERIFIED'
            e.reason += ' Session ended before full placement verification.'
            e.detached = True
            if e.recording_ended_at is None:
                e.recording_ended_at = t
            self.emit(e, t, 'session_finished_unverified')

    def recover_pickup_frames(self, recorder, work, save_image):
        """Recover the observed onset from the same camera pre-roll, never contact."""
        for e in self.episodes:
            if e.jewel_id is None or e.pickup_observed_at is None:
                continue
            if e.pickup_evidence['status'] == 'observed':
                if e.interaction_at is None or e.pickup_evidence['timestamp'] < e.interaction_at:
                    continue
                e.pickup_evidence = dict(status='not_observed', reason='No distinct recorded onset before packet contact')
            found = recorder.frame_at(e.pickup_observed_at)
            if found is None:
                e.pickup_evidence = dict(status='not_observed', reason='Observed onset unavailable in recorded pre-roll')
                continue
            timestamp, frame = found
            if e.interaction_at is not None and timestamp >= e.interaction_at:
                e.pickup_evidence = dict(status='not_observed', reason='No distinct recorded onset before packet contact')
                continue
            name = f'J{e.jewel_id}_pickup_E{e.event_id}.jpg'
            save_image(work/name, frame)
            e.pickup_evidence = dict(status='observed', source='recorded_camera_pre_roll',
                timestamp=timestamp, observed_at=e.pickup_observed_at, frame=name, event_id=e.event_id)
