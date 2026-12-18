"""Opt-in region state over shared detector, hand and recording observations.

No camera, writer, model, identity or pickup ownership lives in this module.
Ambiguous spreading/residue is evidence, never proof of another dose.
"""
from collections import deque
import time
import cv2
import numpy as np
from engines.purity.baseline_capture import lock_baseline

from engines.purity.acid_freshness import normalized, footprint, changed_pixels
from engines.purity.acid_application import (AcidApplicationVerifier, acid_roi_support,
    acid_roi_interference, baseline_roi_interference)

MODES = ('Current Logic', 'Multi-Region Logic', 'Compare Only')


def mask256(mask):
    return cv2.resize(np.asarray(mask, np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0


def overlap(a, b):
    return float(np.count_nonzero(a & b) / max(1, min(a.sum(), b.sum())))


def same_patch(a, b):
    if overlap(a,b)>=.2: return True
    ax,ay,aw,ah=cv2.boundingRect(a.astype(np.uint8))
    bx,by,bw,bh=cv2.boundingRect(b.astype(np.uint8))
    intersection=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    if intersection/max(1,min(aw*ah,bw*bh))<.15: return False
    distance=cv2.distanceTransform((~a).astype(np.uint8),cv2.DIST_L2,3)
    return bool(np.any(b) and distance[b].min()<=max(2,.25*min(aw,ah,bw,bh)))


def hand_reason(observation, support):
    if observation is None or observation.get('status') not in ('OBSERVED', 'NO_HAND_OBSERVED'):
        return 'HAND_LANDMARKS_UNAVAILABLE'
    if np.mean(observation['mask'][support]) > .2:
        return 'HAND_OVER_REGION'
    return None


def aggregate(tests):
    tests=[t for t in tests if not t.get('merged_into')]
    predictions = [t['prediction'] for t in tests if t.get('prediction')]
    labels = {p.get('label', p.get('class', p.get('prediction'))) for p in predictions}
    labels.discard(None)
    if len(labels) > 1:
        return 'CONTRADICTORY_PREDICTIONS'
    if any(t.get('uncertainties') or t.get('classification_status') != 'COMPLETE' for t in tests):
        return 'REVIEW_REQUIRED'
    return 'CONSISTENT_PREDICTIONS' if predictions else 'NO_ELIGIBLE_REACTION'


class MultiRegionSession:
    def __init__(self, mode, previous_acid=None):
        if mode not in MODES:
            raise ValueError('Unknown multi-region mode: '+str(mode))
        self.mode = mode
        self.regions = []
        self.tests = []
        self.patches = []
        self.samples = []
        self.events = []
        self.last_ts = -float('inf')
        self.finished = None
        self.geometry_uncertain = False
        self.previous = mask256(previous_acid) if previous_acid is not None else np.zeros((256,256), bool)
        self.history = deque(maxlen=80)
        self.mark_candidates = []
        self.contacts = deque(maxlen=32)
        self.detector_checks = deque(maxlen=80)
        self.first_contact_at=None
        from engines.purity.rubbing_activity import RubbingActivity
        self.rubbing_activity=RubbingActivity()

    def add_marks(self, mask, timestamp, verification="VERIFIED", first_observed_at=None):
        """Split distinct locations, merging repeated observations by overlap."""
        if self.geometry_uncertain: return
        count, components = cv2.connectedComponents(mask256(mask).astype(np.uint8))
        for label in range(1, count):
            region = components == label
            if region.sum() < 5:
                continue
            matches = [r for r in self.regions if overlap(r['mask'], region) >= .35]
            if matches:
                # Do not merge identities when one detector box bridges two marks.
                for target in matches:
                    if len(matches)==1: target['mask'] |= region
                    target['last_seen'] = timestamp
                    target['observations'] += 1
                    if verification=='VERIFIED':target['verification']='VERIFIED'
            else:
                self.regions.append(dict(rub_id=f'R{len(self.regions)+1}', mask=region,
                    created_at=timestamp if first_observed_at is None else first_observed_at,
                    last_seen=timestamp, observations=1,verification=verification,
                    baselines=deque(maxlen=16), baseline_status='WAITING_FOR_DRY_BASELINE'))

    @property
    def rubbing_activity(self):
        if not hasattr(self,'_rubbing_activity'):
            from engines.purity.rubbing_activity import RubbingActivity
            self._rubbing_activity=RubbingActivity()
        return self._rubbing_activity

    @rubbing_activity.setter
    def rubbing_activity(self,value):self._rubbing_activity=value

    def note_contact(self, mask, timestamp, *, count_activity=True):
        if mask is None: return
        region=mask256(mask)
        if not np.any(region):return
        if count_activity:
            self.rubbing_activity.contact(region,timestamp)
            if getattr(self,'first_contact_at',None) is None:self.first_contact_at=timestamp
        self.contacts.append((timestamp,region))
        for rub in self.regions:
            if overlap(region,rub['mask'])>=.1:
                rub['baselines'].clear()
                rub['last_contact_at']=timestamp
                rub['baseline_status']='RUBBING_RESUMED'
        for test in self.tests:
            if test['state'] in ('CANDIDATE','REACTION') and overlap(region,test['mask'])>=.1:
                self._uncertain(test['acid_test_id'],'RUBBING_OVER_ACID_OBSERVATION')

    def retain_rub_evidence(self,mask,frame,quad,timestamp,reference=None,verification='MODEL_OBSERVED'):
        """Keep small source images per location; no inference or live disk writer.

        A missing/late reference stays missing. Never use an acid reaction
        picture as a substitute for a before-rubbing image.
        """
        if frame is None or quad is None or self.geometry_uncertain:return
        observed=mask256(mask)
        image=None;before=None
        for rub in self.regions:
            if overlap(rub['mask'],observed)<.1:continue
            saved=rub.get('_evidence')
            if saved and (saved['verification']=='VERIFIED' or verification!='VERIFIED'):continue
            if image is None:image=normalized(frame,np.asarray(quad,np.float32))
            first_contact=getattr(self,'first_contact_at',None)
            before_cutoff=min(rub['created_at'],first_contact if first_contact is not None else rub['created_at'])
            if (reference is not None and reference.timestamp<before_cutoff
                    and reference.frame is not None and reference.quad is not None):
                if before is None:before=normalized(reference.frame,reference.quad)
                before_at=reference.timestamp
            elif saved and saved.get('before') is not None:
                before=saved['before'];before_at=saved['before_at']
            else:before_at=None
            candidate_at=min((t['candidate_at'] for t in self.tests
                if overlap(t['mask'],rub['mask'])>=.1),default=float('inf'))
            rub['_evidence']=dict(before=None if before_at is None else before.copy(),after=image.copy(),
                mask=(rub['mask'] & observed).copy(),before_at=before_at,after_at=timestamp,
                quad=np.asarray(quad).tolist(),verification=verification,
                after_acid_candidate=timestamp>=candidate_at)

    def export_rub_evidence(self,picture,directory):
        """Persist evidence even with zero acid tests; missing stages are explicit."""
        from pathlib import Path
        directory=Path(directory)
        for rub in self.regions:
            source=rub.get('_evidence')
            evidence=dict(status='SOURCE_IMAGES_UNAVAILABLE',verification=rub['verification'],
                missing=['BEFORE_RUB_IMAGE_UNAVAILABLE','AFTER_RUB_IMAGE_UNAVAILABLE'])
            if source is not None:
                evidence.update(status='CAPTURED',source='RUB_MODEL_STONE_NORMALIZED_SOURCE',
                    before_at=source['before_at'],after_at=source['after_at'],quad=source['quad'],
                    after_acid_candidate=source['after_acid_candidate'],missing=[])
                for stage in ('before','after'):
                    image=source.get(stage)
                    if image is None:
                        evidence['missing'].append(stage.upper()+'_RUB_IMAGE_UNAVAILABLE');continue
                    try:evidence[stage+'_image']=picture(directory,rub['rub_id']+'_'+stage+'_rub',image)
                    except (OSError,cv2.error) as exc:evidence.setdefault('errors',[]).append(str(exc))
                if source['after_acid_candidate']:evidence['missing'].append('PRE_ACID_AFTER_RUB_FRAME_UNAVAILABLE')
                mask=source['mask'].astype(np.uint8)*255
                try:
                    path=directory/(rub['rub_id']+'_region_support.png')
                    if not cv2.imwrite(str(path),mask):raise OSError('Rub support image write failed')
                    evidence['mask_image']=str(path)
                    display=source['after'].copy()
                    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(display,contours,-1,(255,0,255),2)
                    cv2.putText(display,rub['rub_id']+' supported region',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,0,255),1)
                    evidence['location_image']=picture(directory,rub['rub_id']+'_location',display)
                except (OSError,cv2.error) as exc:evidence.setdefault('errors',[]).append(str(exc))
                evidence['status']='EXPORT_FAILED' if evidence.get('errors') else 'PARTIAL' if evidence['missing'] else 'CAPTURED'
            rub['evidence']=evidence

    def _reference(self, region, timestamp):
        """Local pre-application pixels do not depend on a verified rub ID."""
        support=acid_roi_support(region)
        after=max((ts+.3 for ts,contact in self.contacts if overlap(contact,region)>=.1),default=-float('inf'))
        choices=[b for b in self.history if timestamp-16<=b['timestamp']<timestamp-.25
            and b['timestamp']>after
            and b['hands'] is not None and not np.any(b['occupied'] & region)
            and b['hands'][support].mean()<=.2
            and baseline_roi_interference(b['image'],support) is None]
        if not choices: return None
        # Prefer an observed dry (brighter) surface, rather than a delayed
        # detector's already-wet preceding frame. Uniform exposure is removed
        # again when measuring the local change.
        scores=[float(cv2.cvtColor(b['image'],cv2.COLOR_BGR2GRAY)[region].mean()) for b in choices]
        best=max(scores)
        choices=[b for b,score in zip(choices,scores) if score>=best-3]
        complete=[b for b in choices if b['timestamp']<=timestamp-2]
        return max(complete,key=lambda b:b['timestamp']) if complete else min(choices,key=lambda b:b['timestamp'])

    @staticmethod
    def _wet_components(image, found, quad):
        """A connected visible streak owns one application, not each YOLO box."""
        gray=cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(3,3),0)
        background=cv2.medianBlur(gray,51)
        hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        wet=(gray.astype(float)<background.astype(float)-8) | (hsv[:,:,1]>90)
        wet[:5]=False;wet[-5:]=False;wet[:,:5]=False;wet[:,-5:]=False
        wet=cv2.morphologyEx(wet.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,labels,stats,_=cv2.connectedComponentsWithStats(wet)
        pieces={label:labels==label for label in range(1,n)
                if 40<=stats[label,cv2.CC_STAT_AREA]<=.12*256*256}
        groups=[]
        for detection in found:
            roi=footprint(detection['bbox'],quad)>0
            selected={label for label,part in pieces.items()
                      if np.count_nonzero(part & roi)>=max(5,.10*roi.sum())}
            if not selected: continue
            matches=[g for g in groups if g['labels'] & selected]
            group=dict(labels=set(selected),boxes=[detection])
            for previous in matches:
                group['labels'] |= previous['labels'];group['boxes'] += previous['boxes']
                groups.remove(previous)
            groups.append(group)
        result=[]
        for group in groups:
            region=np.zeros((256,256),bool)
            for label in group['labels']:region |= pieces[label]
            ys,xs=np.where(region)
            corners=np.float32([[[xs.min(),ys.min()],[xs.max()+1,ys.min()],
                                  [xs.max()+1,ys.max()+1],[xs.min(),ys.max()+1]]])
            camera=cv2.perspectiveTransform(corners,cv2.getPerspectiveTransform(
                np.float32([[0,0],[255,0],[255,255],[0,255]]),quad))[0]
            lo=np.floor(camera.min(0)).astype(int);hi=np.ceil(camera.max(0)).astype(int)
            detection=dict(bbox=tuple(map(int,[*lo,*hi])),confidence=max(d['confidence'] for d in group['boxes']),
                           support_boxes=[d['bbox'] for d in group['boxes']])
            result.append((detection,region))
        return result

    def observe_marks(self, mask, timestamp):
        """Retain model locations early; contact verification is a separate field."""
        if self.geometry_uncertain: return
        region=mask256(mask)
        sample=min(self.history,key=lambda b:abs(b['timestamp']-timestamp),default=None)
        if sample is None or abs(sample['timestamp']-timestamp)>.65 or sample['hands'] is None: return
        region &= ~sample['hands']
        count,labels=cv2.connectedComponents(region.astype(np.uint8))
        for label in range(1,count):
            part=labels==label
            if not 5<=part.sum()<=.12*256*256: continue
            old=next((p for p in self.mark_candidates if overlap(p['mask'],part)>=.35 and
                      0<timestamp-p['timestamp']<=1.5),None)
            if old is not None:
                self.add_marks(part,timestamp,verification='MODEL_OBSERVED',first_observed_at=old['timestamp'])
            self.mark_candidates.append(dict(mask=part,timestamp=timestamp))
        self.mark_candidates=[p for p in self.mark_candidates if timestamp-p['timestamp']<=1.5][-32:]

    def observe(self, frame, quad, found, timestamp, hands, geometry_known=True):
        if timestamp<=self.last_ts or self.finished is not None: return
        self.last_ts=timestamp
        if self.geometry_uncertain or quad is None or not geometry_known:
            self.samples.append(dict(timestamp=timestamp,quad=None,hands=None,geometry_known=False))
            return
        quad=np.asarray(quad,np.float32)
        image=normalized(frame,quad)
        hand_mask=hands['mask'] if hands and hands.get('status') in ('OBSERVED','NO_HAND_OBSERVED') else None
        self.samples.append(dict(timestamp=timestamp,quad=quad.copy(),geometry_known=True,
            hands=np.packbits(hand_mask).tobytes() if hand_mask is not None else None))
        detections=self._wet_components(image,found,quad)
        self.detector_checks.append(dict(timestamp=timestamp,detections=len(found),
            supported_wet_regions=len(detections),boxes=[list(d['bbox']) for d in found]))
        occupied=np.zeros((256,256),bool)
        for _,region in detections: occupied |= region
        # Historical masks are advisory. Their dry reference may be unknown,
        # and an old box must never exclude a newly observed local application.
        for patch in self.patches:
            if not patch['active']: continue
            support=acid_roi_support(patch['mask'])
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            ring=(cv2.dilate(support.astype(np.uint8),np.ones((15,15),np.uint8))>0)&~support
            neutral=(np.any(ring) and abs(float(np.median(gray[patch['mask']]))-float(np.median(gray[ring])))<5
                     and float(np.median(hsv[:,:,1][patch['mask']]))<45)
            matched_dry=(patch['dry'] is not None and changed_pixels(patch['dry'],image)[patch['mask']].mean()<.15)
            cleared=(not np.any(occupied & patch['mask']) and (matched_dry or neutral)
                and hand_reason(hands,support) is None
                and acid_roi_interference(image,support) is None)
            patch['clear_since']=(patch['clear_since'] if patch['clear_since'] is not None else timestamp) if cleared else None
            if patch['clear_since'] is not None and timestamp-patch['clear_since']>=1:
                patch['active']=False
                self.events.append(dict(timestamp=timestamp,status='VISUALLY_CLEARED',acid_test_id=patch['test_id']))

        for detection,region in detections:
            existing=[p for p in self.patches if p['active'] and same_patch(p['mask'],region)]
            if existing:
                for patch in existing:
                    expansion=np.count_nonzero(region & ~patch['mask'])/max(1,region.sum())
                    if expansion>.15:
                        self._uncertain(patch['test_id'],'SPREAD_OR_REAPPLICATION_UNDISTINGUISHABLE')
                        for test in self.tests:
                            if test['acid_test_id']==patch['test_id']:
                                test['rub_ids']=sorted(set(test['rub_ids']+self._rub_ids(region,timestamp)))
                    # Do not grow a box into unrelated marks or swallow a
                    # separate nearby streak through detector-box expansion.
                    patch['mask'] |= region
                continue
            bridging=[p for p in self.patches if p['active'] and any(
                overlap(p['mask'],footprint(box,quad)>0)>=.2 for box in detection.get('support_boxes',()))]
            if bridging:
                for patch in bridging:
                    self._uncertain(patch['test_id'],'SPREAD_OR_REAPPLICATION_UNDISTINGUISHABLE')
                    for test in self.tests:
                        if test['acid_test_id']==patch['test_id']:
                            test['rub_ids']=sorted(set(test['rub_ids']+self._rub_ids(region,timestamp)))
                continue
            pending=[t for t in self.tests if t['state']=='CANDIDATE' and same_patch(t['mask'],region)]
            if pending:
                # Two provisional fragments may become connected only after
                # the applicator leaves. Coalesce BEFORE either is confirmed.
                # Confirmed independent applications are never merged this way.
                test=min(pending,key=lambda t:t['candidate_at'])
                test['mask'] |= region
                for other in pending:
                    if other is test:continue
                    test['mask'] |= other['mask']
                    other.update(state='MERGED',classification_status='MERGED_DETECTOR_FRAGMENT',
                                 merged_into=test['acid_test_id'],verifier=None)
                verifier=test['verifier']
                if verifier is not None and verifier.pending:
                    from engines.purity.acid_area import region_box
                    candidate=verifier.pending[0]
                    candidate['seed']=test['mask'].copy()
                    candidate['detection']['bbox']=region_box(test['mask'],candidate['source_quad'],frame.shape)
                continue
            base=self._reference(region,timestamp)
            if base is not None:
                gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(float)
                before=cv2.cvtColor(base['image'],cv2.COLOR_BGR2GRAY).astype(float)
                delta=gray-before
                delta-=np.median(delta[16:-16,16:-16])
                hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV).astype(float)
                old=cv2.cvtColor(base['image'],cv2.COLOR_BGR2HSV).astype(float)
                fresh=region & ((delta < -8) | ((hsv[:,:,1]-old[:,:,1]>35)&(hsv[:,:,1]>45)))
                if fresh.sum()/max(1,region.sum())<.2:
                    if np.any(region & self.previous):self._event_once('PREVIOUS_RESIDUE_OR_NEW_APPLICATION_UNCERTAIN',timestamp)
                    continue
            elif np.any(region & self.previous):
                self._event_once('PREVIOUS_RESIDUE_OR_NEW_APPLICATION_UNCERTAIN',timestamp)
                continue
            ids=self._rub_ids(region,timestamp)
            test=dict(acid_test_id=f'A{len(self.tests)+1}',rub_ids=ids,mask=region.copy(),
                candidate_at=timestamp,application_at=None,baseline_at=base['timestamp'] if base else None,
                baseline_status='VALIDATED_LOCAL_BASELINE' if base else 'MISSING_LOCAL_BASELINE',
                baseline=base['image'] if base else None,source_quad=quad.copy(),
                detector_bbox=tuple(detection['bbox']),state='CANDIDATE',classification_status='PENDING_APPLICATION',
                prediction=None,uncertainties=[],reaction_end=None,obstructions=[],verifier=None,
                verification_checks=[],classification_roi_source='DETECTOR_SUPPORTED_CONNECTED_PATCH')
            if len(ids)!=1:test['uncertainties'].append('ACID_SPANS_MULTIPLE_MARKS' if ids else 'NO_ASSOCIATED_RUB')
            if base is None:test['uncertainties'].append('MISSING_LOCAL_BASELINE')
            verifier=AcidApplicationVerifier(base['image'] if base else image,
                np.zeros((256,256),np.uint8),baseline_timestamp=base['timestamp'] if base else None)
            verifier.offer(frame,quad,detection,timestamp)
            test['verifier']=verifier
            self.tests.append(test)

        for test in self.tests:
            support=acid_roi_support(test['mask'])
            reason=hand_reason(hands,support) or acid_roi_interference(image,support,baseline=test['baseline'])
            if test['state']=='CANDIDATE':
                verifier=test['verifier']
                result=verifier.observe(frame,quad,timestamp) if reason is None and verifier is not None else None
                if verifier is not None and verifier.pending and reason is None:
                    reason=verifier.pending[0]['reason']
                if verifier is not None:
                    test['application_verification_events']=list(verifier.events)
                test['verification_checks'].append(dict(timestamp=timestamp,reason=reason or 'VISIBLE_PATCH_CHECK'))
                test['verification_checks']=test['verification_checks'][-40:]
                if result is not None:
                    onset,best=result
                    test.update(application_at=onset,reaction_end=onset+5,state='REACTION',
                        classification_status='COLLECTING_REACTION',source_quad=best['quad'].copy(),
                        detector_bbox=tuple(best['bbox']),application_timing_status=best.get('application_timing_status'),
                        clear_patch_frames=best.get('clear_patch_frames'),application_verified_at=timestamp)
                    from engines.purity.classification_crop import extract_crop
                    from acid_test.flow import pad_bbox
                    source=best['source_frame'];h,w=source.shape[:2]
                    test['application_crop']=extract_crop(source,pad_bbox(best['bbox'],.45,w,h),best['quad'],best['quad'])
                    self.patches.append(dict(mask=test['mask'].copy(),test_id=test['acid_test_id'],dry=test['baseline'],clear_since=None,active=True))
                    test['verifier']=None
                elif timestamp-test['candidate_at']>5 or verifier is not None and not verifier.pending:
                    # A failed candidate is NOT residue. A later genuine dose
                    # remains eligible at this very same location.
                    test.update(state='REJECTED',classification_status='APPLICATION_UNVERIFIED',verifier=None)
            if test['application_at'] is not None and test['application_at']<=timestamp<=test['reaction_end'] and reason:
                test['obstructions'].append(dict(timestamp=timestamp,reason=reason))
            if test['state']=='REACTION' and timestamp>=test['reaction_end']:
                test.update(state='READY',classification_status='PENDING_CLASSIFICATION')
            # Late model/contact validation can resolve association, but never
            # replaces the pre-application pixels or restarts a reaction timer.
            if not test['rub_ids']:
                ids=self._rub_ids(test['mask'],timestamp)
                if ids:
                    test['rub_ids']=ids
                    test['uncertainties']=[u for u in test['uncertainties'] if u!='NO_ASSOCIATED_RUB']
                    if len(ids)>1:self._uncertain(test['acid_test_id'],'ACID_SPANS_MULTIPLE_MARKS')
            if test['rub_ids']:
                test['uncertainties']=[u for u in test['uncertainties'] if u!='NO_ASSOCIATED_RUB']

        # Keep one shared rolling image history even when rub validation is late.
        wet=np.zeros((256,256),bool)
        for patch in self.patches:
            if patch['active']:wet |= patch['mask']
        sample=dict(timestamp=timestamp,image=image,hands=hand_mask,occupied=wet | occupied)
        self.history.append(sample)
        for rub in self.regions:
            support=acid_roi_support(rub['mask'])
            reason=hand_reason(hands,support) or baseline_roi_interference(image,support)
            blocked=np.any(wet & rub['mask'])
            rub['baseline_status']='WET_OR_PENDING' if blocked else reason or 'DRY_BASELINE_AVAILABLE'
            if not blocked and reason is None and timestamp>rub.get('last_contact_at',-1e9)+.3:
                rub['baselines'].append(sample)

    def observe_reaction(self,quad,timestamp,hands,geometry_known=True):
        """A previous jewel's tail only adds evidence, never new applications."""
        if self.finished is not None or timestamp<=self.last_ts:return
        self.last_ts=timestamp
        valid=geometry_known and quad is not None and not self.geometry_uncertain
        mask=hands.get('mask') if hands and hands.get('status') in ('OBSERVED','NO_HAND_OBSERVED') else None
        self.samples.append(dict(timestamp=timestamp,quad=np.asarray(quad).copy() if valid else None,
            geometry_known=valid,hands=np.packbits(mask).tobytes() if valid and mask is not None else None))
        for test in self.tests:
            if test['state']=='REACTION' and timestamp>=test['reaction_end']:
                test.update(state='READY',classification_status='PENDING_CLASSIFICATION')

    def _rub_ids(self, region, timestamp):
        return [r['rub_id'] for r in self.regions if r['created_at']<=timestamp and overlap(r['mask'],region)>=.1]

    def _uncertain(self, test_id, reason):
        for test in self.tests:
            if test['acid_test_id']==test_id and reason not in test['uncertainties']:
                test['uncertainties'].append(reason)

    def _event_once(self, status, timestamp):
        if not any(e['status']==status for e in self.events):
            self.events.append(dict(timestamp=timestamp,status=status))

    def close(self, timestamp):
        self.finished = timestamp
        self.rubbing_activity.close(timestamp)
        self.tests = [t for t in self.tests if t['candidate_at']<=timestamp]
        self.samples = [s for s in self.samples if s['timestamp']<=timestamp]
        self.events = [e for e in self.events if e['timestamp']<=timestamp]
        for test in self.tests:
            test['verifier'] = None  # No live camera frames retained in deferred state.
            if (test.get('classification_evidence_end') or timestamp) > timestamp:
                for key in list(test):
                    if (key in ('prediction', 'background_classification_done', 'frame_counts',
                                'rejected_frames', 'recovered_observations', 'observation_recovery_errors')
                            or key.startswith(('classification_', 'baseline_capture_'))
                            or key.endswith(('_image', '_image_timestamp'))):
                        test.pop(key)
            if (test.get('application_verified_at') or timestamp) > timestamp:
                test.update(application_outside_activity_at=test['application_at'],
                            application_at=None, application_verified_at=None, reaction_end=None,
                            application_crop=None)
            if test['application_at'] is None and test['state'] not in ('REJECTED','MERGED'):
                test.update(state='INCOMPLETE',classification_status='APPLICATION_UNVERIFIED')
            elif test['reaction_end'] is not None and timestamp < test['reaction_end']:
                test.update(state='INCOMPLETE',classification_status='REACTION_INCOMPLETE',prediction=None)

    def invalidate_geometry(self, timestamp):
        self.geometry_uncertain = True
        for test in self.tests:
            if test['state'] in ('CANDIDATE','REACTION'):
                self._uncertain(test['acid_test_id'],'GEOMETRY_ALIGNMENT_UNCERTAIN')
        for rub in self.regions:
            rub['baselines'].clear()
        self._event_once('GEOMETRY_ALIGNMENT_UNCERTAIN',timestamp)

    def snapshot(self, timestamp=None):
        now = self.last_ts if timestamp is None else timestamp
        tests = []
        for test in self.tests:
            item = {k:v for k,v in test.items() if k not in ('mask','baseline','source_quad','verifier','application_crop')}
            item['remaining'] = max(0.,test['reaction_end']-now) if test['reaction_end'] else None
            tests.append(item)
        covered={rub for t in tests if t['application_at'] is not None for rub in t['rub_ids']}
        untested=[r['rub_id'] for r in self.regions if r['rub_id'] not in covered]
        status=aggregate(tests)
        if untested and status=='CONSISTENT_PREDICTIONS': status='PARTIAL_APPLICATION_COVERAGE'
        return dict(mode=self.mode,rubbed_region_count=len(self.regions),acid_application_count=sum(
            t['application_at'] is not None for t in self.tests),acid_candidate_count=len(self.tests),
            unverified_candidate_count=sum(t['application_at'] is None and not t.get('merged_into') for t in self.tests),
            merged_candidate_count=sum(bool(t.get('merged_into')) for t in self.tests),
            uncertain_repeat_patch_count=sum(t['application_at'] is not None and not t.get('merged_into') and
                'SPREAD_OR_REAPPLICATION_UNDISTINGUISHABLE' in t['uncertainties'] for t in self.tests),
            rubbed_regions=[dict(rub_id=r['rub_id'],created_at=r['created_at'],last_seen=r['last_seen'],
                observations=r['observations'],baseline_status=r['baseline_status'],verification=r['verification'],
                evidence=r.get('evidence',{})) for r in self.regions],
            acid_tests=tests,events=list(self.events),detector_checks=list(self.detector_checks),
            rubbing_activity=self.rubbing_activity.snapshot(self.regions),
            untested_rub_ids=untested,result_status=status)

    def classify(self, journal, classifier, picture, directory, *, defer=None, infer=None, resources=None):
        """Use original aligned camera crops and the existing temporal runtime."""
        from engines.purity.classification_crop import extract_crop
        from acid_test.flow import pad_bbox
        for test in self.tests:
            if test.get('merged_into'):continue
            if test['classification_status']=='COMPLETE':
                continue
            onset = test['application_at']
            # Save available original-camera evidence even for incomplete tests.
            for stage,ts in (('baseline',test['baseline_at']),('application',onset or test['candidate_at']),
                             ('reaction',min(test['reaction_end'],self.finished) if test['reaction_end'] and self.finished else None)):
                if ts is None: continue
                entries=journal.between(ts-.25,min(ts+.25,self.finished if self.finished is not None else ts+.25))
                if not entries: continue
                entry=min(entries,key=lambda e:abs(e['timestamp']-ts))
                sample=min(self.samples,key=lambda s:abs(s['timestamp']-entry['timestamp']),default=None)
                if sample is None or sample['quad'] is None or abs(sample['timestamp']-entry['timestamp'])>.3: continue
                try:
                    frame=journal.read(entry)
                    if frame is None: continue
                    h,w=frame.shape[:2]
                    box=pad_bbox(test['detector_bbox'],.45,w,h)
                    crop=extract_crop(frame,box,test['source_quad'],sample['quad'])
                    if crop.size:
                        test[stage+'_image']=picture(directory,test['acid_test_id']+'_'+stage,crop)
                        test[stage+'_image_timestamp']=entry['timestamp']
                except (OSError,cv2.error) as exc:
                    test.setdefault('evidence_errors',[]).append(str(exc))
            blockers = [u for u in test['uncertainties'] if u in (
                'MISSING_LOCAL_BASELINE','GEOMETRY_ALIGNMENT_UNCERTAIN','RUBBING_OVER_ACID_OBSERVATION','NEW_APPLICATION_UNCERTAIN')]
            if onset is None: blockers.append('APPLICATION_UNVERIFIED')
            if onset is not None and (self.finished is None or self.finished<onset+5): blockers.append('REACTION_INCOMPLETE')
            if classifier is None: blockers.append('CLASSIFIER_UNAVAILABLE')
            if blockers:
                test['classification_blockers']=blockers
                if test['state']!='INCOMPLETE':
                    test['classification_status']='UNCERTAIN' if test['uncertainties'] else 'UNAVAILABLE'
                continue
            detector_box = test['detector_bbox']
            source_quad = test['source_quad']
            support = acid_roi_support(footprint(detector_box,source_quad))
            stages=[];times=[];rejected=[]
            decode_ms = decode_cpu_ms = 0.0
            baseline_end=min(test['baseline_at']+2,test['candidate_at'],onset)
            test['classification_baseline_window']=[test['baseline_at'],baseline_end]
            test['classification_application_window']=[baseline_end,onset]
            test['classification_reaction_window']=[onset,onset+5]
            for start,end,fps,limit in ((test['baseline_at'],baseline_end-.001,5,20),
                    (baseline_end,onset,15,225),(onset,onset+5,5,35)):
                crops=[];selected=[]
                for entry in journal.between(start,end,fps=fps)[:limit]:
                    ts=entry['timestamp']
                    sample=min(self.samples,key=lambda s:abs(s['timestamp']-ts),default=None)
                    if sample is None or abs(sample['timestamp']-ts)>.3 or sample['quad'] is None or sample['hands'] is None:
                        rejected.append(dict(timestamp=ts,reason='GEOMETRY_OR_HAND_OBSERVATION_UNAVAILABLE'));continue
                    hands=np.unpackbits(np.frombuffer(sample['hands'],np.uint8)).reshape(256,256)>0
                    if hands[support].mean()>.2:
                        rejected.append(dict(timestamp=ts,reason='HAND_OVER_REGION'));continue
                    read_started, read_cpu = time.perf_counter(), time.thread_time()
                    frame = journal.read(entry)
                    decode_ms += (time.perf_counter() - read_started) * 1000
                    decode_cpu_ms += (time.thread_time() - read_cpu) * 1000
                    if frame is None:
                        rejected.append(dict(timestamp=ts,reason='FRAME_UNAVAILABLE'));continue
                    image=normalized(frame,sample['quad'])
                    reason=acid_roi_interference(image,support,baseline=test['baseline'])
                    if reason:
                        rejected.append(dict(timestamp=ts,reason=reason));continue
                    h,w=frame.shape[:2]
                    box=pad_bbox(detector_box,.45,w,h)
                    crop=extract_crop(frame,box,source_quad,sample['quad'])
                    if crop.size: crops.append(crop);selected.append(ts)
                stages.append(crops);times.append(selected)
            baseline,application,reaction=stages
            baseline,times[0],capture=lock_baseline(baseline,times[0],cutoff=baseline_end,window_start=test['baseline_at'])
            stages[0]=baseline
            test.update(capture)
            if not application and test.get('application_crop') is not None and test['application_crop'].size:
                # A source camera frame need not coincide with a journal tick.
                application.append(test['application_crop'].copy())
                times[1].append(onset)
            test['frame_counts']=dict(baseline=len(baseline),application=len(application),reaction=len(reaction))
            test.update(classification_decode_ms=decode_ms, classification_decode_caller_cpu_ms=decode_cpu_ms)
            test['rejected_frames']=rejected
            rt=times[2];gaps=np.diff(rt)
            if not rt or len(rt)<10 or rt[0]-onset>.35 or onset+5-rt[-1]>.35 or max(gaps,default=0)>.6:
                blockers.append('REACTION_COVERAGE_INCOMPLETE')
            if any(onset<=r['timestamp']<=onset+5 for r in rejected): blockers.append('REACTION_OBSTRUCTED')
            if not baseline: blockers.append('BASELINE_FRAMES_UNAVAILABLE')
            if not application: blockers.append('APPLICATION_FRAMES_UNAVAILABLE')
            test['classification_blockers']=blockers
            if blockers:
                test['classification_status']='UNAVAILABLE';continue
            try:
                if callable(getattr(type(classifier), 'predict_prepared', None)):
                    started = time.perf_counter()
                    triplet = classifier.prepare(*stages)
                    summary_ms = (time.perf_counter() - started) * 1000
                    if defer is not None:
                        defer.append((test['acid_test_id'], triplet, summary_ms))
                    elif infer is not None:
                        test['prediction'] = infer(triplet, summary_ms)
                    else:
                        test['prediction'] = classifier.predict_prepared(triplet, summary_ms=summary_ms, resources=resources)
                else:
                    test['prediction'] = classifier.predict(*stages)
                if defer is not None:
                    test['classification_status'] = 'PENDING_CLASSIFICATION'
                else:
                    test['classification_status'] = 'COMPLETE'
                    test['state'] = 'DONE'
                for name,frames in zip(('baseline','application','reaction'),stages):
                    test[name+'_image']=picture(directory,test['acid_test_id']+'_'+name,frames[-1])
            except Exception as exc:
                test.update(classification_status='ERROR',classification_error=str(exc))
        return self.snapshot(self.finished)


def diagnostic_text(snapshot):
    lines=[f"{snapshot['mode']} | Rubbed regions: {snapshot['rubbed_region_count']} | Verified acid tests: {snapshot['acid_application_count']}",
           'Regions count distinct locations, not rubbing strokes. Tests count distinguishable verified acid patches.']
    activity=snapshot.get('rubbing_activity')
    if activity:
        lines.append(f"Observed rubbing episodes: {activity['episode_count']} | Estimated directional strokes: {activity['estimated_stroke_count']} | {activity['status']}")
    if snapshot.get('unverified_candidate_count'):
        lines.append(f"Unverified candidates: {snapshot['unverified_candidate_count']} (not confirmed applications)")
    if snapshot.get('merged_candidate_count'):
        lines.append(f"Merged detector fragments: {snapshot['merged_candidate_count']} (not additional applications)")
    if snapshot.get('uncertain_repeat_patch_count'):
        lines.append(f"Uncertain spread/reapplication: {snapshot['uncertain_repeat_patch_count']} patches; additional dose count unknown")
    for test in snapshot['acid_tests']:
        remaining=test.get('remaining')
        timer=f' | {remaining:.1f} s left' if remaining is not None and remaining>0 else ''
        lines.append(f"{test['acid_test_id']} ({', '.join(test['rub_ids']) or 'unassigned'}): {test['classification_status']}{timer}")
    return '\n'.join(lines)
