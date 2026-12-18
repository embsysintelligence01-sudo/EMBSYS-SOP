"""Unverified acid pictures from the recorder, independent of classification."""
import cv2
import numpy as np
from engines.purity.stone_geometry import box_iou
from engines.purity.baseline_policy import resolved_candidate_times
from acid_test.flow import pad_bbox


def retain_candidate(attempt,timestamp,detections):
    if timestamp<attempt['started'] or not detections:return
    detection=max(detections,key=lambda d:d.get('confidence',0))
    box=np.asarray(detection.get('bbox',()),float)
    if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):return
    first = attempt.get('possible_acid_first_at')
    if first is None or timestamp < first:
        attempt['possible_acid_first_at'] = float(timestamp)
    candidates=attempt.setdefault('acid_visual_candidates',[])
    boundary=attempt.get('acid_monitoring_started_at') or attempt.get('post_rub_at') or attempt['started']
    match=next((c for c in candidates if box_iou(c['bbox'],box)>=.2),None)
    if match is not None and not (match['timestamp']<boundary<=timestamp):return
    if match is not None:candidates.remove(match)
    candidates.append(dict(timestamp=float(timestamp),bbox=box.tolist(),
                           confidence=float(detection.get('confidence',0)),verification='UNVERIFIED'))
    if len(candidates)>4:candidates[:]=candidates[:2]+candidates[-2:]
    # One window per new region/phase, not per repeated detector hit.
    windows=attempt.get('visual_windows_started',0)
    if windows<4:
        attempt['visual_reaction_until']=max(attempt.get('visual_reaction_until',0),timestamp+5)
        attempt['visual_windows_started']=windows+1
    return candidates[-1]


def save_visual_evidence(monitor,attempt,record):
    if ((record.get('acid_rub_comparison_image') or record.get('acid_detection_image'))
            and record.get('reaction_first_image') and record.get('acid_image')):return
    candidates=list(attempt.get('acid_visual_candidates') or ())
    if attempt.get('acid_onset') is not None and attempt.get('detector_bbox') is not None:
        candidates=[dict(timestamp=attempt['acid_onset'],bbox=attempt['detector_bbox'],
                         confidence=attempt.get('detector_confidence',0))]
    else:
        for event in list(attempt.get('possible_acid_events') or ())+list(attempt.get('prebaseline_acid_checks') or ()):
            if event.get('detections'):
                best=max(event['detections'],key=lambda d:d.get('confidence',0))
                candidates.append(dict(timestamp=event['timestamp'],bbox=best['bbox'],confidence=best.get('confidence',0)))
    sources={c['timestamp']:c.get('source_image') for c in (attempt.get('acid_visual_candidates') or ()) if c.get('source_image')}
    for candidate in candidates:
        if candidate['timestamp'] in sources:candidate['source_image']=sources[candidate['timestamp']]
    resolved=resolved_candidate_times(attempt)
    end = attempt.get('activity_finished', attempt['finished'])
    handoff = attempt.get('close_reason') in ('NEXT_JEWEL_PICKUP', 'WIPE_AND_RERUB')
    candidates = [c for c in candidates if attempt['started'] <= c['timestamp'] <= end
                  and not (handoff and c['timestamp'] == end)]
    if not candidates:return
    boundary=attempt.get('acid_monitoring_started_at') or attempt.get('post_rub_at') or attempt.get('post_rub_contact_at') or attempt['started']
    candidate=min(candidates,key=lambda c:(not bool(c.get('source_image')),c['timestamp'] in resolved,
                                           c['timestamp']<boundary,c['timestamp']))
    start=candidate['timestamp'];target=start+5;end=min(target,attempt['finished'])
    data=dict(verification='UNVERIFIED',source='EXISTING_ACID_DETECTOR_AND_RECORDER',
              detector_timestamp=start,detector_bbox=list(candidate['bbox']),
              detector_confidence=candidate.get('confidence',0),requested_seconds=5.,
              crop_alignment='FIXED_SOURCE_CAMERA_ROI_UNVERIFIED',fallback_fields=[])
    data['candidate_resolution']=('ACCEPTED_APPLICATION_SOURCE' if attempt.get('acid_onset') is not None else
        'RESOLVED_NO_VISIBLE_PATCH' if start in resolved else 'UNVERIFIED_CANDIDATE')
    record['acid_visual_evidence']=data
    entries=monitor.journal.between(start,end)
    source_image=candidate.get('source_image')
    first=cv2.imread(source_image) if source_image else None
    sampled_source=bool(entries and abs(entries[0]['timestamp']-start)<=.001)
    if first is None and not sampled_source:
        data['error']='EXACT_DETECTOR_SOURCE_FRAME_UNAVAILABLE';return
    if first is None:first=monitor.journal.read(entries[0])
    last=monitor.journal.read(entries[-1]) if entries else first
    last_timestamp=entries[-1]['timestamp'] if entries else start
    data['source_frame_origin']='PRESERVED_DETECTOR_INPUT' if source_image else 'SAMPLED_RECORDER'
    height,width=first.shape[:2]
    bounds=np.asarray(candidate['bbox'],float)
    if bounds.shape!=(4,) or not np.isfinite(bounds).all():
        data['error']='INVALID_DETECTOR_BOX';return
    x1,y1,x2,y2=map(int,bounds)
    x1,x2=max(0,x1),min(width,x2);y1,y2=max(0,y1),min(height,y2)
    if x2<=x1 or y2<=y1:
        data['error']='DETECTOR_BOX_OUTSIDE_SOURCE';return
    crop=pad_bbox((x1,y1,x2,y2),.45,width,height)
    cx1,cy1,cx2,cy2=map(int,crop)
    annotated=first.copy()
    cv2.rectangle(annotated,(x1,y1),(x2,y2),(0,215,255),3)
    cv2.putText(annotated,'Acid candidate - unverified',(x1,max(25,y1-10)),
                cv2.FONT_HERSHEY_SIMPLEX,.65,(0,215,255),2)
    def fill(key,value):
        if not record.get(key):
            record[key]=value;data['fallback_fields'].append(key)
    fill('acid_detection_image',monitor._picture(attempt['directory'],'acid_candidate_location',annotated))
    fill('acid_placement_timestamp',start)
    fill('reaction_first_image',monitor._picture(attempt['directory'],'acid_candidate_initial',first[cy1:cy2,cx1:cx2]))
    fill('reaction_first_timestamp',start)
    if last.shape[:2]==first.shape[:2]:
        fill('acid_image',monitor._picture(attempt['directory'],'acid_candidate_after',last[cy1:cy2,cx1:cx2]))
        fill('reaction_last_timestamp',last_timestamp)
    else:data['error']='REACTION_CAMERA_SHAPE_CHANGED'
    # Keep the raw source separate from the explicitly annotated display.
    data['raw_source_image']=monitor._picture(attempt['directory'],'acid_candidate_raw_source',first)
    data.update(first_timestamp=start,last_timestamp=last_timestamp,
                observed_seconds=last_timestamp-start,frames=len(entries)+(not sampled_source),
                window_status='TARGET_TIME_REACHED' if attempt['finished']>=target and
                target-last_timestamp<=.35 else 'PARTIAL_WINDOW')
    clip=monitor.journal.clip(max(attempt['started'],start-2),end,
                              attempt['directory']/'acid_candidate_observation.avi')
    record['acid_candidate_clip']=clip
    if attempt.get('acid_onset') is None:record['acid_clip']=clip
