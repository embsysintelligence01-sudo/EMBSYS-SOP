"""Observed stone clearance, independent of rubbing and jewel identity."""
import cv2
import numpy as np
from engines.purity.acid_freshness import normalized

CLEAR_SECONDS = .4
MAX_CLEAR_GAP = .65


def obstruction_reason(frame, quad, observation, support=None):
    return comparison_obstruction(normalized(frame, quad), observation, support)


def comparison_obstruction(image, observation, support=None):
    if observation.get('status') not in ('OBSERVED', 'NO_HAND_OBSERVED') or observation.get('mask') is None:
        return 'HAND_CHECK_UNAVAILABLE'
    if support is None:
        support = np.ones(image.shape[:2], bool)
    if np.any(observation['mask'] & support):
        return 'HAND_OVER_STONE'
    # Partial fingers can evade a whole-hand landmark model. Check broad skin
    # components on the stone as additional obstruction evidence. Thin rubbed
    # streaks are excluded by component width/height, not image-quality gates.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    skin = ((hsv[:,:,0] <= 20) & (hsv[:,:,1] >= 45) & (hsv[:,:,2] >= 60)
            & (ycc[:,:,1] >= 135) & (ycc[:,:,2] >= 75) & (ycc[:,:,2] <= 135))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(skin.astype(np.uint8), 8)
    overlapping = set(labels[support])
    for index, (_, _, width, height, area) in enumerate(stats[1:], 1):
        if area >= image.shape[0]*image.shape[1]*.005 and min(width,height) >= 13:
            if index in overlapping:
                return 'PARTIAL_HAND_OVER_STONE'
    return None


def observe_clearance(attempt, source, quad, reason):
    """Require three distinct supported views over a real continuous interval."""
    probe = attempt.get('_stone_clear_probe')
    if probe is not None and source <= probe['last']:
        return False
    if reason:
        attempt.pop('_stone_clear_probe', None)
        attempt['_stone_clear_blocked_at'] = source
        attempt['stone_clearance_status'] = reason
        return False
    latest_contact = max(attempt['started'], attempt.get('last_contact_ts') or attempt['started'],
                         attempt.get('post_rub_contact_at') or attempt['started'],
                         attempt.get('geometry_epoch_start') or attempt['started'])
    if source <= latest_contact:
        attempt.pop('_stone_clear_probe', None)
        return False
    if (probe is None or probe['first'] <= latest_contact or source-probe['last'] > MAX_CLEAR_GAP
            or np.max(np.abs(np.asarray(quad)-np.asarray(probe['quad']))) > 6):
        probe = dict(first=source, last=source, count=1, quad=np.asarray(quad).tolist())
        attempt['_stone_clear_probe'] = probe
    else:
        probe.update(last=source, count=probe['count']+1)
    attempt['stone_clearance_status'] = 'CHECKING'
    if probe['count'] < 3 or source-probe['first'] < CLEAR_SECONDS-1e-6:
        return False
    attempt['stone_clearance_status'] = 'SUSTAINED_CLEARANCE'
    return True
