"""Positive jewel departure evidence, independent of rubbing verification."""

import numpy as np


def outside_stone(box, stone):
    if box is None or stone is None:return False
    box=np.asarray(box,float)
    if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):return False
    overlap=np.prod(np.maximum(0,np.minimum(box[2:],stone[2:])-np.maximum(box[:2],stone[:2])))
    return bool(overlap/np.prod(box[2:]-box[:2])<.05)


def observe_departure(attempt, snap, stone, candidate_id=None, max_source_age=2.5, observation_window=5., activity_object=None):
    if attempt.get('post_rub_at') is not None or stone is None:
        return None
    contact = attempt.get('post_rub_contact_at')
    if contact is None:
        return None
    identity = attempt.get('jewel_id') or candidate_id
    track=next((t for t in snap['tracks'] if t['id']==identity),None) if identity is not None else None
    current=(track is not None and track.get('box') is not None and
             contact<track.get('det_seen',-float('inf'))<=snap['timestamp'] and
             snap['timestamp']-track['det_seen']<=max_source_age)
    local=not current and activity_object is not None and activity_object.get('observations',0)>=2
    if identity is None and not local:return None
    if local:track=dict(id=attempt['id'],box=activity_object['box'],det_seen=activity_object['source'],in_hand=False)
    if local:identity=attempt['id']  # Recording ID only; never a confirmed jewel ID.
    if track is None or track.get('box') is None:
        return None
    seen = track.get('det_seen', -float('inf'))
    if not contact < seen <= snap['timestamp'] or snap['timestamp']-seen > max_source_age:
        return None
    if not outside_stone(track['box'],stone):
        attempt.pop('departure_probe', None)
        return None
    probe = attempt.get('departure_probe')
    if probe is None or probe['track_id'] != identity or seen-probe['first_source'] > observation_window:
        attempt['departure_probe'] = dict(track_id=identity, first_source=seen,
                                          last_source=seen, observations=1)
        return None
    if seen <= probe['last_source']:
        return None
    probe.update(last_source=seen, observations=probe['observations']+1)
    return dict(first_observed_at=probe['first_source'], confirmed_at=seen,
                track_id=identity, observations=probe['observations'],
                association='UNASSIGNED_ACTIVITY_OBJECT' if local else 'CONFIRMED_ID' if attempt.get('jewel_id') is not None else 'PROVISIONAL_PICKUP_CANDIDATE',
                in_hand=bool(track.get('in_hand')), evidence='FRESH_JEWEL_DETECTIONS_OUTSIDE_STONE')
