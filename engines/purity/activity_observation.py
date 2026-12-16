"""Bounded geometric observations for one recording, never a jewellery identity."""
import numpy as np
from engines.purity.stone_geometry import box_iou


def observe_activity(attempt, snap, stone, preview=None, max_age=2.5):
    sample=snap.get('box_sample')
    if sample is None or stone is None:return None
    _,source,_,detections=sample
    now=snap['timestamp']
    state=attempt.setdefault('activity_object',{})
    if not 0<=now-source<=max_age or source<attempt['started']:return None
    contact=snap.get('contact') or attempt.get('contact')
    if state.get('source') is not None and source-state['source']>max_age:
        # Reacquire only at a new observed contact; a long gap alone cannot
        # bridge an inside object to an unrelated object outside the stone.
        if (contact is None or not state['source']<contact.get('timestamp',-float('inf'))<=source
                or now-contact['timestamp']>max_age):return None
        state.clear()
    if source<=state.get('source',-float('inf')):
        return dict(state) if state.get('box') is not None and now-state['source']<=max_age else None
    if not state.get('box') and contact is None:return None
    scale=max(1.,float(np.linalg.norm(np.asarray(stone[2:])-stone[:2])))
    grips=[]
    if preview and 0<=now-preview.get('timestamp',-1e9)<=max_age:
        for hand in preview.get('hands',[]):
            points=np.asarray(hand.get('points',[]))
            if hand.get('selected') and hand.get('pinched') and points.shape==(21,2):
                grips.append((points[4]+points[8])/2)
    choices=[]
    for det in detections:
        box=np.asarray(getattr(det,'box',[]),float)
        mask=getattr(det,'mask',None)
        if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]) or mask is None or not np.any(mask):continue
        centre=(box[:2]+box[2:])/2
        if not state.get('box'):
            if not (stone[0]<=centre[0]<=stone[2] and stone[1]<=centre[1]<=stone[3]):continue
            anchor=np.asarray(contact['box'],float)
        else:anchor=np.asarray(state['box'],float)
        distance=float(np.linalg.norm(centre-(anchor[:2]+anchor[2:])/2)/scale)
        overlap=box_iou(box,anchor)
        if overlap<.1 and distance>.5:continue
        score=overlap-distance
        if len(grips)==1:
            hand_distance=float(np.linalg.norm(centre-grips[0])/scale)
            if hand_distance>.6:continue
            score+=3*(1-hand_distance)
        choices.append((score,box))
    choices.sort(key=lambda item:item[0],reverse=True)
    if not choices or len(choices)>1 and choices[0][0]-choices[1][0]<.15:
        return None  # Ambiguous/missed observations do not establish departure.
    box=choices[0][1]
    state.update(box=box.tolist(),source=float(source),observations=state.get('observations',0)+1,
                 evidence='PROVISIONAL_ACTIVITY_GOLD_MASK',activity_id=attempt['id'])
    return dict(state)


def status_text(data):
    state=data['state'];token=data.get('activity_id')
    if data.get('jewel_id') is not None:
        owner = f"J{data['jewel_id']}"
    elif data.get('candidate_ids') is not None:
        ids = data['candidate_ids']
        names = ', '.join(f"J{jid}" for jid in ids)
        owner = f"Possible {names}" if len(ids) == 1 else f"UNASSIGNED · candidates {names}" if ids else 'JEWEL ID UNRESOLVED'
    elif data.get('candidate_id') is not None:
        owner = f"candidate J{data['candidate_id']} — identity unconfirmed"
    else:
        owner = 'JEWEL ID UNRESOLVED'
    if token:return f"{state} — {owner}\nActivity: {token}"
    return f"{state} — waiting for pickup"
