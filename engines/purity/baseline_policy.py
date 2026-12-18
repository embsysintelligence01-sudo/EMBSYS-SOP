"""Timing rules shared by live and recorded baseline adoption."""


def baseline_ready_at(attempt):
    """A clear comparison need not assert jewellery departure or rubbing."""
    times = [attempt.get('post_rub_at'),
             attempt.get('hand_clear_since') if attempt.get('hand_clear_at') is not None else None,
             attempt.get('hand_clear_at')]
    valid = [t for t in times if t is not None]
    return min(valid) if valid else None

def resolved_candidate_times(attempt):
    confirmed={e.get('candidate_at') for e in (attempt.get('acid_candidate_events') or ())
               if e.get('status')=='APPLICATION_VERIFIED'}
    return {e['candidate_at'] for e in (attempt.get('acid_candidate_resolutions') or ())
            if e.get('status')=='RESOLVED_NO_VISIBLE_PATCH'}-confirmed


def timing_rejection(attempt, timestamp, cutoff, *, require_clearance=True):
    if timestamp is None:return 'BASELINE_TIMESTAMP_UNAVAILABLE'
    if timestamp<attempt.get('baseline_window_start',attempt['started']):return 'BASELINE_BEFORE_ACTIVITY'
    if attempt.get('geometry_invalidated_at'):return 'BASELINE_GEOMETRY_INVALIDATED'
    if require_clearance and attempt.get('departure_required'):
        departure=baseline_ready_at(attempt)
        if departure is None:return 'BASELINE_RUBBING_END_UNCONFIRMED'
        if timestamp<max(departure,attempt.get('geometry_epoch_start') or departure):
            return 'BASELINE_BEFORE_RUBBING_END'
    contact=attempt.get('baseline_contact_at',attempt.get('post_rub_contact_at'))
    if contact is not None and timestamp<=contact:return 'BASELINE_DURING_JEWELLERY_CONTACT'
    if cutoff is not None and timestamp>=cutoff:return 'AT_OR_AFTER_ACID_CANDIDATE'
    if attempt.get('acid_onset') is not None and timestamp>=attempt['acid_onset']:
        return 'BASELINE_AT_OR_AFTER_APPLICATION'
    return None
