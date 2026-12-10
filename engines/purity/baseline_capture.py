"""Select real baseline observations without manufacturing capture duration."""


def lock_baseline(frames, timestamps, requested_seconds=2.0, cutoff=None, window_start=None):
    """Freeze the earliest eligible anchor when real continuous capture is short.

    Callers validate obstruction, rubbing stage and alignment before selection.
    Timestamps are source times, never detector callback arrival times.
    """
    observations = {}
    for frame, timestamp in zip(frames, timestamps):
        if frame is not None and frame.size and (cutoff is None or timestamp < cutoff):
            observations.setdefault(float(timestamp), frame)
    times = sorted(observations)
    span = times[-1] - times[0] if times else 0.0
    gaps = [b-a for a, b in zip(times, times[1:])]
    # At 5 fps the first and last retained samples need not fall exactly on
    # the window edges. Allow one normal source interval plus scheduling jitter.
    edge_tolerance = .30
    window_complete = (window_start is None or cutoff is None
                       or cutoff-window_start >= requested_seconds-1e-6)
    complete = (window_complete and len(times) >= 2 and span >= max(0., requested_seconds-edge_tolerance)
                and (window_start is None or times[0]-window_start <= edge_tolerance)
                and max(gaps, default=0.) <= .65)
    status = 'COMPLETE' if complete else 'FROZEN_FALLBACK' if times else 'UNAVAILABLE'
    selected = times if complete else times[:1]
    metadata = dict(
        baseline_capture_status=status,
        baseline_capture_requested_seconds=requested_seconds,
        baseline_capture_available_seconds=sum(gap for gap in gaps if gap <= .65),
        baseline_capture_observed_span_seconds=span,
        baseline_capture_real_frame_count=len(times),
        baseline_capture_used_frame_count=len(selected),
        baseline_capture_timestamps=selected,
        baseline_capture_fallback_reason=(None if complete else
            'NO_VALID_PRE_ACID_FRAME' if not times else
            'INTERRUPTED_CAPTURE' if max(gaps, default=0.) > .65 else 'SHORT_CAPTURE'),
        baseline_capture_duplicated_frames=0,
        baseline_capture_cutoff_timestamp=cutoff,
    )
    return [observations[t] for t in selected], selected, metadata
