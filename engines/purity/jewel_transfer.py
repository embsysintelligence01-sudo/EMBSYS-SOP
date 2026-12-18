"""Trace existing gold segmentation masks from a registered jewel into the stone."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from shared.camera.resolution import pixel_scale
from engines.purity.stone_geometry import box_iou

TRANSFER_HISTORY_SECONDS = 45.


def overlap_pixels(first, second):
    """Intersect two local masks in camera coordinates."""
    x1, y1 = map(int, np.maximum(first.origin, second.origin))
    x2, y2 = map(int, np.minimum(first.box[2:], second.box[2:]))
    if x2 <= x1 or y2 <= y1:
        return 0
    ax, ay = first.origin
    bx, by = second.origin
    return int(np.count_nonzero(first.mask[y1-ay:y2-ay, x1-ax:x2-ax]
                                & second.mask[y1-by:y2-by, x1-bx:x2-bx]))


@dataclass(frozen=True)
class GoldMask:
    box: tuple
    mask: np.ndarray

    @property
    def origin(self):
        return self.box[:2]

    def clip(self, box):
        x1, y1 = map(int, np.maximum(self.box[:2], box[:2]))
        x2, y2 = map(int, np.minimum(self.box[2:], box[2:]))
        if x2 <= x1 or y2 <= y1:
            return None
        x, y = self.origin
        return GoldMask((x1, y1, x2, y2), self.mask[y1-y:y2-y, x1-x:x2-x])


@dataclass(frozen=True)
class TracedMask:
    gold: GoldMask
    observed_at: float
    anchor_at: float
    contact_kind: str | None
    contact_at: float | None


class JewelTransferEvidence:
    """Confirm a unique, moving gold mask with a trace back to registered jewellery."""

    def __init__(self):
        self.previous = {}
        self.rested_at = {}
        self.contacts = deque()
        self.last_source = -float('inf')
        self.stone = None

    def observe(self, source, frame_shape, stone, homes, detections, track_ids, appearances, max_gap, window):
        if source <= self.last_source:
            return
        self.last_source = source
        if stone is None:
            self.previous.clear()
            self.contacts.clear()
            self.stone = None
            return
        self.previous = {jid: trace for jid, trace in self.previous.items()
                         if source-trace.observed_at <= max_gap}
        scale = pixel_scale(frame_shape)
        if self.stone is not None and box_iou(stone, self.stone) < .7:
            self.previous.clear()
            self.contacts.clear()
        self.stone = stone
        while self.contacts and source-self.contacts[0][0] > TRANSFER_HISTORY_SECONDS:
            self.contacts.popleft()

        margin = max(2, round(3*scale))
        x1, y1, x2, y2 = stone
        interior = x1+margin, y1+margin, x2-margin, y2-margin
        minimum = max(4, round(80*scale**2))
        movement = max(2., 4*scale)
        home_masks = {jid: GoldMask(home.box, home.mask) for jid, home in homes.items()}
        tracked = dict(track_ids)
        features = {tuple(box): (jid, score) for box, (jid, score) in appearances if score >= .72}
        detections = [(GoldMask(tuple(map(int, det.box)), det.mask > 0), tracked.get(id(det.mask)))
                      for det in detections if det.mask is not None]
        home_minimums = {jid: max(minimum, .25*np.count_nonzero(home.mask)) for jid, home in home_masks.items()}
        home_hits = [{jid for jid, home in home_masks.items()
                      if overlap_pixels(gold, home) >= home_minimums[jid]}
                     for gold, _ in detections]
        traced, contacts = {}, {}
        for index, (gold, track_id) in enumerate(detections):
            hits = home_hits[index]
            if len(hits) > 1:
                continue
            match_id, _ = features.get(gold.box, (None, None))
            contact = gold.clip(interior)
            contact_pixels = np.count_nonzero(contact.mask) if contact is not None else 0
            size = np.count_nonzero(gold.mask)
            if size < minimum:
                continue
            links = {jid for jid, trace in self.previous.items()
                     if overlap_pixels(gold, trace.gold) >= max(minimum, (.12 if track_id == jid else .25)*min(
                         size, np.count_nonzero(trace.gold.mask)))}
            identities = hits | links
            if match_id in homes:
                identities.add(match_id)
            if len(identities) != 1:
                continue
            jid = next(iter(identities))
            if track_id in homes and track_id != jid and match_id != jid:
                continue
            previous = self.previous.get(jid)
            separate_home = any(jid in other for k, other in enumerate(home_hits) if k != index)
            if contact_pixels < minimum:
                if jid in hits and (track_id == jid or match_id == jid):
                    self.rested_at[jid] = source
                    traced.setdefault(jid, []).append(TracedMask(gold, source, source, None, None))
                elif jid in links and previous.contact_at is None:
                    traced.setdefault(jid, []).append(TracedMask(gold, source, previous.anchor_at, None, None))
                elif match_id == jid and not separate_home and 0 < source-self.rested_at.get(jid, -float('inf')) <= window:
                    traced.setdefault(jid, []).append(TracedMask(gold, source, self.rested_at[jid], None, None))
                continue

            if separate_home:
                # A stationary detection and a different contacting mask cannot
                # share an owner unless the contacting fragment follows a bridge.
                if jid not in links or previous.contact_kind != 'PARTIAL_TRANSFER':
                    continue
            anchor_at = previous.anchor_at if jid in links else self.rested_at.get(jid, -float('inf'))
            is_bridge = jid in hits and not separate_home and self._connected(gold, home_masks[jid], interior, minimum)
            if not (jid in links or match_id == jid or is_bridge and track_id == jid):
                continue
            if not 0 <= source-anchor_at <= 2*window:
                continue
            partial = (is_bridge or separate_home or jid in links
                       and previous.contact_kind != 'FULL_TRANSFER' and 2*contact_pixels < size)
            if not partial and match_id != jid:
                home_width = home_masks[jid].mask.shape[1]
                home_height = home_masks[jid].mask.shape[0]
                width, height = gold.mask.shape[::-1]
                # A much larger mask can share a few pixels when jewellery
                # overlaps. The old track label cannot establish its identity.
                if max(width, height) > 2*max(home_width, home_height):
                    continue
            kind = 'PARTIAL_TRANSFER' if partial else 'FULL_TRANSFER'
            # Full transfers need a continuous mask or fresh appearance. A home
            # mask that simply lost pixels cannot become a stone contact.
            if jid in hits and not is_bridge:
                continue
            start = previous.contact_at if jid in links and previous.contact_at is not None else source
            traced.setdefault(jid, []).append(TracedMask(gold, source, anchor_at, kind, start))
            center = cv2.moments(contact.mask.astype(np.uint8), binaryImage=True)
            point = (center['m10']/contact_pixels + contact.origin[0] - x1,
                     center['m01']/contact_pixels + contact.origin[1] - y1)
            contacts.setdefault(jid, []).append((kind, anchor_at, start, point, contact.box, movement))
        for jid, masks in traced.items():
            if len(masks) == 1:
                self.previous[jid] = masks[0]
            else:
                self.previous.pop(jid, None)
        if contacts:
            self.contacts.append((source, contacts))

    @staticmethod
    def _connected(gold, home, stone, minimum):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(gold.mask.astype(np.uint8), connectivity=8)
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_AREA] < 2*minimum:
                continue
            component = GoldMask(gold.box, labels == index)
            contact = component.clip(stone)
            if (contact is not None and np.count_nonzero(contact.mask) >= minimum
                    and overlap_pixels(component, home) >= minimum):
                return True
        return False

    def resolve(self, entry_at, excluded, *, before=float('inf'), after=None, max_gap=.5, mark=None,
                contact=None, require_movement=False):
        """Find a unique transfer, optionally corroborated by rubbing evidence."""
        return self.resolve_contacts(self.contacts, entry_at, excluded, before=before, after=after,
                                     max_gap=max_gap, mark=mark, contact=contact, require_movement=require_movement)

    @staticmethod
    def resolve_contacts(history, entry_at, excluded, *, before=float('inf'), after=None, max_gap=.5,
                         mark=None, contact=None, require_movement=False):
        earlier_contacts = {}
        eligible = set()
        proof = None
        if mark is not None:
            region = mark.get('roi_mask')
            if region is None or not (mark_area := np.count_nonzero(region)):
                return None
            contact_end = mark.get('return_contact_at') or mark['photo_timestamp']
        # The landmark worker can sample the hand just after gold first
        # crosses the stone. Both are timed against the same buffered clip.
        first_source = entry_at-max_gap if mark is not None else entry_at
        for source, contacts in history:
            if source < max(first_source, after or first_source) or source >= before:
                continue
            for jid, samples in contacts.items():
                if len(samples) != 1:
                    if mark is None:
                        eligible.add(jid)
                    continue
                kind, anchor, start, point, box, movement = samples[0]
                if anchor >= start or start < first_source or after is not None and start <= after:
                    continue
                corroborates = mark is None and contact is None
                if mark is not None:
                    if (source > min(contact_end+max_gap, mark['photo_timestamp'])
                            or source < contact_end-3):
                        continue
                    x1, y1, x2, y2 = box
                    corroborates = np.count_nonzero(region[y1:y2, x1:x2]) >= .35*mark_area
                elif contact is not None:
                    # A partial necklace can brush the edge while a different
                    # piece is being rubbed. It still requires the verified mark.
                    if kind != 'FULL_TRANSFER' or abs(source-contact['timestamp']) > max_gap:
                        continue
                    x1, y1, x2, y2 = box
                    cx1, cy1, cx2, cy2 = contact['box']
                    area = max(0, min(x2, cx2)-max(x1, cx1))*max(0, min(y2, cy2)-max(y1, cy1))
                    corroborates = area >= .35*(cx2-cx1)*(cy2-cy1)
                recent = earlier_contacts.setdefault(jid, deque())
                while recent and source-recent[0][0] > max_gap:
                    recent.popleft()
                earlier = next((old for old in recent if old[2] == kind
                    and (corroborates or old[3]) and (
                    kind == 'PARTIAL_TRANSFER' and not require_movement or
                    np.hypot(point[0]-old[1][0], point[1]-old[1][1]) >= movement)), None)
                recent.append((source, point, kind, box if corroborates else None))
                if corroborates:
                    eligible.add(jid)
                if earlier is None or jid in excluded:
                    continue
                confirmed_at = max(source, mark['photo_timestamp']) if mark is not None else source
                evidence = dict(anchor_at=anchor, stone_box=list(box))
                if mark is not None:
                    evidence.update(mark_verified_at=mark['photo_timestamp'],
                                    mark_contact_box=list(box if corroborates else earlier[3]))
                elif contact is not None:
                    confirmed_at = max(confirmed_at, contact['timestamp'])
                    evidence['rubbing_contact_at'] = contact['timestamp']
                proof = dict(jewel_id=jid, confirmed_at=confirmed_at, source='MASK_CONTINUITY_AND_STONE_CONTACT',
                             transfer_kind=kind, source_timestamps=[earlier[0], source],
                             transfer_evidence=evidence)
        if proof is not None and eligible == {proof['jewel_id']}:
            return proof
        return None
