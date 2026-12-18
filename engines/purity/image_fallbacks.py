"""Capture supported stone views without asserting identity or rubbing."""
import numpy as np
from engines.purity.stone_clearance import obstruction_reason, observe_clearance
from engines.purity.baseline_policy import timing_rejection, resolved_candidate_times


def capture_clear_stone(monitor, attempt, frame, quad, timestamp, tracks, allow_request=True):
    cutoff = monitor._first_acid_candidate(attempt)
    if attempt.get('acid_onset') is not None:
        cutoff = min(cutoff, attempt['acid_onset']) if cutoff is not None else attempt['acid_onset']
    invalid_geometry = attempt.get('geometry_invalidated_at') is not None
    if (attempt.get('clear_stone_image') and (invalid_geometry or
            cutoff is not None and attempt['clear_stone_timestamp'] >= cutoff)):
        attempt.pop('clear_stone_image', None)
        attempt.pop('clear_stone_timestamp', None)
        monitor.emit('rub_photo', jewel_id=attempt['jewel_id'], token=attempt['id'], photo=None,
                     path=None, timestamp=timestamp, confirmed=False, source=None, label='Rub mark not confirmed')
    if (attempt.get('hand_clear_at') is not None and attempt.get('baseline_at') is not None
            and (attempt.get('mask') is not None or attempt.get('clear_stone_image'))):
        return
    job = attempt.pop('_clear_stone_job', None)
    if job is not None:
        future, image, source, source_quad = job
        if not future.done():
            attempt['_clear_stone_job'] = job
            return
        try:
            observation = future.result()
        except Exception:
            observation = {}
        mask = (attempt.get('mask') or {}).get('new_mask')
        support = monitor._comparison_support(attempt) if mask is not None and np.any(mask) else None
        reason = obstruction_reason(image, source_quad, observation, support)
        if invalid_geometry:
            reason = 'GEOMETRY_INVALIDATED'
        if observation.get('timestamp', source) != source or source > timestamp:
            reason = 'STALE_HAND_CHECK'
        settled = observe_clearance(attempt, source, source_quad, reason)
        probe = attempt.get('_stone_clear_probe')
        if probe is not None:
            # Include delayed pre-baseline detections. A callback arriving after
            # the hand check cannot make already-wet source pixels eligible.
            candidates = [e['timestamp'] for e in attempt.get('possible_acid_events', ())
                          if e.get('baseline_cutoff_eligible', True) and e['timestamp'] >= probe['first']]
            candidates += [e['candidate_at'] for e in attempt.get('acid_candidate_events', ())
                           if e.get('candidate_at') is not None and e['candidate_at'] >= probe['first']]
            resolved = resolved_candidate_times(attempt)
            candidates = [t for t in candidates if t not in resolved]
            if candidates:
                cutoff = min(candidates + ([cutoff] if cutoff is not None else []))
        if settled and (cutoff is None or source < cutoff):
            attempt['hand_clear_at'] = source
            attempt['hand_clear_since'] = probe['first']
            attempt['hand_clear_evidence'] = dict(first=probe['first'], confirmed_at=source,
                observations=probe['count'], method='LANDMARKS_AND_PARTIAL_HAND_CHECK_OVER_TIME',
                scope='RUBBED_REGION' if support is not None else 'STONE',
                rubbing_verified=False, identity_verified=False)
            if attempt.get('baseline_at') is None:
                monitor._baseline(attempt, image, source, source_quad, source='SUSTAINED_HAND_CLEARANCE')
            elif timing_rejection(attempt, attempt['baseline_at'], cutoff) is not None:
                monitor._install_validated_comparison(attempt, image, source_quad, source,
                                                     'SUSTAINED_HAND_CLEARANCE')
            if attempt.get('baseline_at') == source:
                attempt.setdefault('baseline_hand_samples', {})[source] = future
            if attempt.get('mask') is None and not attempt.get('clear_stone_image'):
                photo = monitor._stone_picture(image, source_quad)
                attempt['clear_stone_image'] = monitor._picture(attempt['directory'], 'clear_stone_unconfirmed_rub', photo)
                attempt['clear_stone_timestamp'] = source
                monitor.emit('rub_photo', jewel_id=attempt['jewel_id'], token=attempt['id'],
                             photo=photo, path=attempt['clear_stone_image'], timestamp=source,
                             confirmed=False, source='CLEAR_STONE_FALLBACK', label='Rub mark not confirmed')
            return
    if (not allow_request or quad is None or monitor.baseline_hands is None or cutoff is not None
            or timestamp <= attempt['started'] or attempt.get('geometry_invalidated_at')):
        return
    if timestamp-attempt.get('_clear_stone_requested_at', -float('inf')) < .2-1e-6:
        return
    owner = attempt.get('jewel_id')
    if owner is None:
        candidates = (attempt.get('recording_trigger') or {}).get('candidate_ids', [])
        owner = candidates[0] if len(candidates) == 1 else None
    bounds = (*np.min(quad, axis=0), *np.max(quad, axis=0))
    for track in tracks:
        box = track.get('box')
        if box is None or not 0 <= timestamp-track.get('det_seen', -1e9) <= .5:
            continue
        if track['id'] != owner and track.get('state') != 'OK':
            continue
        if min(box[2], bounds[2]) > max(box[0], bounds[0]) and min(box[3], bounds[3]) > max(box[1], bounds[1]):
            observe_clearance(attempt, timestamp, quad, 'JEWEL_OVER_STONE')
            return
    future = monitor.baseline_hands.request(frame, quad, timestamp)
    attempt['_clear_stone_requested_at'] = timestamp
    if future is not None:
        attempt['_clear_stone_job'] = (future, frame.copy(), timestamp, quad.copy())
