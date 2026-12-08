"""Display-only movement estimates from existing confirmed stone contacts.

One directional pass is a stroke; back-and-forth is two. An episode ends on
existing positive departure evidence, not a dropped camera frame. These
estimates never participate in pickup, rubbing verification or purity decisions.
"""
import numpy as np


class RubbingActivity:
    def __init__(self):
        self.episodes=[];self.current=None;self.last_ts=-float('inf')
        self.minimum_travel=6. # normalized 256px stone coordinates; movement display only
        self.maximum_gap=.65

    def contact(self,mask,timestamp):
        if timestamp<=self.last_ts or not np.any(mask):return
        ys,xs=np.where(mask);position=np.array([xs.mean(),ys.mean()],float)
        area=int(mask.sum())
        if self.current is None:
            self.current=dict(episode_id=f'E{len(self.episodes)+1}',started=timestamp,last_seen=timestamp,
                ended=None,end_reason=None,stroke_count=0,stroke_events=[],uncertainties=[],rub_ids=[],
                _mask=mask.copy(),_anchor=position,_previous=position,_axis=None,_direction=1,
                _extreme=0.,_area=area,_count_initial=True,_anchor_at=timestamp)
            self.episodes.append(self.current)
        episode=self.current
        dt=timestamp-episode['last_seen'];jump=float(np.linalg.norm(position-episode['_previous']))
        changed=max(area,episode['_area'])/max(1,min(area,episode['_area']))>1.8
        if dt>self.maximum_gap or jump>45 or changed:
            reason='CONTACT_OBSERVATION_GAP' if dt>self.maximum_gap else 'CONTACT_SHAPE_OR_POSITION_CHANGED'
            if reason not in episode['uncertainties']:episode['uncertainties'].append(reason)
            episode.update(_anchor=position,_axis=None,_count_initial=False,_anchor_at=timestamp)
        axis=episode['_axis']
        if axis is None:
            delta=position-episode['_anchor'];distance=float(np.linalg.norm(delta))
            if distance>=self.minimum_travel:
                episode.update(_axis=delta/distance,_direction=1,_extreme=distance)
                if episode['_count_initial']:self._stroke(episode,episode['_anchor_at'],timestamp)
        else:
            projection=float(np.dot(position-episode['_anchor'],axis));direction=episode['_direction']
            if direction*(projection-episode['_extreme'])>0:episode['_extreme']=projection
            elif direction*(episode['_extreme']-projection)>=self.minimum_travel:
                self._stroke(episode,episode['last_seen'],timestamp)
                episode['_direction']=-direction;episode['_extreme']=projection
        episode['_mask'] |= mask
        episode.update(last_seen=timestamp,_previous=position,_area=area)
        self.last_ts=timestamp

    def _stroke(self,episode,start,end):
        episode['stroke_count']+=1
        episode['stroke_events'].append(dict(stroke_id=f"{episode['episode_id']}-S{episode['stroke_count']}",
            start=start,confirmed_at=end))

    def departure(self,timestamp,reason='OBSERVED_DEPARTURE'):
        if self.current is None or timestamp<self.current['last_seen']:return
        self.current.update(ended=timestamp,end_reason=reason)
        self.current=None

    def close(self,timestamp):
        if self.current is not None:
            self.current['uncertainties'].append('LIFT_NOT_OBSERVED_BEFORE_ACTIVITY_END')
            self.departure(max(timestamp,self.current['last_seen']),'ACTIVITY_BOUNDARY')

    def snapshot(self,regions):
        episodes=[]
        for episode in self.episodes:
            row={k:v for k,v in episode.items() if not k.startswith('_')}
            row['rub_ids']=[r['rub_id'] for r in regions if np.count_nonzero(r['mask'] & episode['_mask'])>=5]
            row['uncertainties']=list(row['uncertainties']);row['stroke_events']=list(row['stroke_events'])
            episodes.append(row)
        return dict(episode_count=len(episodes),estimated_stroke_count=sum(e['stroke_count'] for e in episodes),
            source='EXISTING_CONFIRMED_STONE_CONTACT_CENTROIDS',
            status='PARTIAL_OBSERVATION' if any(e['uncertainties'] for e in episodes) else
                   'OBSERVED_MOTION_ESTIMATE' if episodes else 'NO_CONFIRMED_CONTACT',
            episodes=episodes,definition='One directional pass is one estimated stroke; back-and-forth is two. '
                'Episodes require positive departure evidence to separate; these are not SOP verification counts.',
            minimum_travel_normalized_px=self.minimum_travel,maximum_observation_gap_seconds=self.maximum_gap)
