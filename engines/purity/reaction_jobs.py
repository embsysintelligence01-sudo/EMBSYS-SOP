"""Opt-in per-reaction work over the shared recorder and already loaded models."""
import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from shared.inference.resources import resource_slot
import cv2
import numpy as np
from engines.purity.selective_recovery import RECOVERY_MODES, RecoveryBudget, sample_indices

from engines.purity.deferred_classification import CURRENT, IDLE, AFTER_STOP, OFFLINE
CLASSIFICATION_MODES = (CURRENT, IDLE, AFTER_STOP, OFFLINE, 'Independent Background Classification')


def classification_phase(tests, now):
    if any(t.get('reaction_end') is not None and now<t['reaction_end'] for t in tests):return 'REACTION'
    if any(t.get('classification_status')=='PROCESSING' for t in tests):return 'PROCESSING'
    if any(t.get('classification_status') in ('PENDING_CLASSIFICATION','CLASSIFICATION_PENDING') for t in tests):return 'CLASSIFICATION_PENDING'
    if any(t.get('application_at') is not None for t in tests):return 'REACTION_RESULTS'
    return 'ACID_CANDIDATE' if any(t['state']=='CANDIDATE' for t in tests) else 'WAIT_FOR_ACID'


class ReactionJobs:
    """One classifier owner; live state is only merged by poll/wait callers.

    Jobs contain immutable single-test copies. Keys include the cycle, so A1
    from two successive jewels cannot overwrite each other. Journal pins keep
    queued evidence alive without another recorder or video writer.
    """
    def __init__(self, monitor):
        self.monitor=monitor
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='regional-classification')
        self.lock=threading.RLock()
        self.jobs={}
        self.completed={}

    def submit(self,a,now,force=False):
        session=a['multi_region']
        if a.get('finished') is not None:
            now = min(now, a['finished'])
        with self.lock:
            for test in session.tests:
                key=(a['id'],test['acid_test_id'])
                prior = self.completed.get(key)
                if prior is not None and (a.get('finished') is None or prior[0] <= a['finished']):
                    test.update(copy.deepcopy(prior[1]));continue
                if key in self.jobs or test.get('background_classification_done') or test.get('merged_into'):continue
                end=test.get('reaction_end')
                if not force and (end is None or now<end):continue
                if end is not None and now>=end and test['state']=='REACTION':test['state']='READY'
                frozen=copy.copy(session)
                frozen.tests=[copy.deepcopy({k:v for k,v in test.items() if k!='verifier'})]
                frozen.tests[0]['verifier']=None
                frozen.samples=[dict(s) for s in session.samples]
                frozen.regions=[]
                frozen.rubbing_activity=copy.deepcopy(session.rubbing_activity)
                frozen.finished=min(now,end) if end is not None else now
                token='reaction:'+a['id']+':'+test['acid_test_id']
                start=test['baseline_at'] if test.get('baseline_at') is not None else test['candidate_at']
                self.monitor.journal.pin_interval(token,start-.3,frozen.finished+.3)
                test['classification_status']='CLASSIFICATION_PENDING'
                self.monitor.emit('reaction_classification',token=a['id'],jewel_id=a['jewel_id'],
                    acid_test_id=test['acid_test_id'],status='CLASSIFICATION_PENDING')
                future=self.pool.submit(self._run,a,frozen,token)
                self.jobs[key]=(future,a,test['acid_test_id'],token,frozen.finished)

    def _run(self,a,session,token):
        self.monitor.emit('reaction_classification',token=a['id'],jewel_id=a['jewel_id'],
            acid_test_id=session.tests[0]['acid_test_id'],status='PROCESSING')
        self.monitor.journal.flush_through(session.finished,timeout=5.)
        reaction_end = session.tests[0].get('reaction_end')
        if reaction_end is not None and reaction_end <= session.finished:
            self._recover(session)
        with resource_slot(self.monitor, 'classification'):
            session.classify(self.monitor.journal, self.monitor.classifier, self.monitor._picture, a['directory'],
                             resources=getattr(self.monitor, 'resources', None))
        from session_evidence import atomic_json
        atomic_json(a['directory']/(session.tests[0]['acid_test_id']+'_classification.json'),
            dict(cycle_id=a['id'],jewel_id=a['jewel_id'],acid_test_id=session.tests[0]['acid_test_id'],
                 reaction=session.snapshot(session.finished)))
        return session.tests[0]

    def _recover(self,session):
        """Repair missing observations from the actual recorded frame, never interpolate hands."""
        test=session.tests[0];onset=test.get('application_at')
        if onset is None or test.get('baseline_at') is None:return
        baseline_end=min(test['baseline_at']+2,test['candidate_at'],onset)
        entries={}
        for start,end,fps,limit in ((test['baseline_at'],baseline_end-.001,5,20),
                (baseline_end,onset,15,225),(onset,min(onset+5,session.finished),5,35)):
            for entry in self.monitor.journal.between(start,end,fps=fps)[:limit]:entries[entry['timestamp']]=entry
        mode=getattr(self.monitor,'recovery_mode',RECOVERY_MODES[0])
        budget=RecoveryBudget(mode,max_calls=12)
        missing=[]
        for ts,entry in sorted(entries.items()):
            sample=min(session.samples,key=lambda s:abs(s['timestamp']-ts),default=None)
            near=sample is not None and abs(sample['timestamp']-ts)<=.3
            if near and sample.get('quad') is not None and sample.get('hands') is not None:continue
            missing.append((ts,entry,sample if near else None))
        selected=sample_indices([row[1] for row in missing],
                                len(missing) if mode==RECOVERY_MODES[1] else 10,
                                (test['baseline_at'],test['candidate_at'],onset,onset+4.8))
        for i in selected:
            ts,entry,sample=missing[i]
            try:
                frame=self.monitor.journal.read(entry)
                quad=sample['quad'] if sample is not None else None
                if quad is None:
                    models=self.monitor.models
                    # Do not instantiate a second stone model for recovery.
                    if getattr(models,'stone_model',None) is None or not budget.allow('geometry'):continue
                    _,quad=models.surface(frame)
                    quad=np.asarray(quad,np.float32)
                    from engines.purity.stone_geometry import box_iou
                    def bounds(q):return (*np.min(q,axis=0),*np.max(q,axis=0))
                    if quad.shape!=(4,2) or not np.isfinite(quad).all() or not cv2.isContourConvex(quad):continue
                    if box_iou(bounds(quad),bounds(test['source_quad']))<.65:continue
                checks=self.monitor.baseline_hands
                if checks is None or not budget.allow('hand'):continue
                future=checks.request(frame,quad,ts)
                if future is None:continue
                observation=future.result(timeout=10)
                if observation.get('status') not in ('OBSERVED','NO_HAND_OBSERVED'):continue
                session.samples.append(dict(timestamp=ts,quad=np.asarray(quad).copy(),
                    geometry_known=True,hands=np.packbits(observation['mask']).tobytes(),
                    source='RECORDED_FRAME_MODEL_RECOVERY'))
                # Prefer the exact recovered observation over a missing live one.
                session.samples.sort(key=lambda s:(s['timestamp'],s.get('hands') is None))
                test.setdefault('recovered_observations',[]).append(ts)
            except Exception as exc:
                test.setdefault('observation_recovery_errors',[]).append(dict(timestamp=ts,error=str(exc)))
        test['observation_recovery_metrics']=budget.summary()

    def poll(self,cycle=None,wait=False):
        with self.lock:items=list(self.jobs.items())
        for key,(future,a,tid,token,evidence_end) in items:
            if cycle is not None and key[0]!=cycle:continue
            within_boundary = a.get('finished') is None or evidence_end <= a['finished']
            if not wait and not future.done():
                if future.running() and within_boundary:
                    with self.lock:
                        test=next((t for t in a['multi_region'].tests if t['acid_test_id']==tid),None)
                        if test is not None:test['classification_status']='PROCESSING'
                continue
            try:result=future.result()
            except Exception as exc:result=dict(classification_status='ERROR',classification_error=str(exc))
            with self.lock:
                if key not in self.jobs:continue
                test=next((t for t in a['multi_region'].tests if t['acid_test_id']==tid),None)
                if (test is not None and not test.get('merged_into')
                        and (a.get('finished') is None or evidence_end <= a['finished'])):
                    # Association/residue and source evidence belong to the live
                    # observer. A delayed classifier must never replace them.
                    for name,value in result.items():
                        if name in ('prediction','state','frame_counts','rejected_frames','recovered_observations',
                                    'observation_recovery_errors','evidence_errors') or name.startswith(('classification_','baseline_capture_')) or name.endswith(('_image','_image_timestamp')):
                            test[name]=value
                    critical={'GEOMETRY_ALIGNMENT_UNCERTAIN','RUBBING_OVER_ACID_OBSERVATION','NEW_APPLICATION_UNCERTAIN'}
                    if critical.intersection(test['uncertainties']):
                        test.pop('prediction',None);test['classification_status']='UNCERTAIN'
                        test['classification_blockers']=sorted(critical.intersection(test['uncertainties']))
                    test['background_classification_done']=True
                    test['classification_evidence_end'] = evidence_end
                    self.completed[key]=(evidence_end,{k:copy.deepcopy(v) for k,v in test.items()
                        if k in ('prediction','state','frame_counts','rejected_frames','recovered_observations',
                                 'observation_recovery_errors','evidence_errors','background_classification_done')
                        or k.startswith(('classification_','baseline_capture_')) or k.endswith(('_image','_image_timestamp'))})
                    self.monitor.emit('reaction_classification',token=a['id'],jewel_id=a['jewel_id'],
                        acid_test_id=tid,status=test['classification_status'],data=a['multi_region'].snapshot())
                self.monitor.journal.release_interval(token)
                del self.jobs[key]

    def finish(self,a):
        self.submit(a,a['finished'],force=True)
        self.poll(a['id'],wait=True)
        # An earlier job may have finished after a debounced pickup shortened
        # the activity. Export the bounded evidence if that result was discarded.
        self.submit(a,a['finished'],force=True)
        self.poll(a['id'],wait=True)
        with self.lock:
            for test in a['multi_region'].tests:
                result=self.completed.get((a['id'],test['acid_test_id']))
                if result is not None and result[0] <= a['finished']:
                    test.update(copy.deepcopy(result[1]))
        return a['multi_region'].snapshot(a['finished'])

    def close(self):
        self.pool.shutdown(wait=True)
        self.poll(wait=True)


def result_text(payload):
    owner=f"J{payload['jewel_id']}" if payload.get('jewel_id') is not None else 'Provisional / unassigned jewel'
    tid=payload['acid_test_id'];status=payload['status']
    test=next((t for t in payload.get('data',{}).get('acid_tests',[]) if t['acid_test_id']==tid),{})
    if status=='COMPLETE':
        prediction=test.get('prediction') or {}
        status=str(prediction.get('prediction','COMPLETE')).upper()
        if prediction.get('invalid_reason'):status+=': '+prediction['invalid_reason']
    remaining=test.get('remaining',payload.get('remaining'))
    timer=f' | {remaining:.1f} s left' if remaining is not None and remaining>0 else ''
    return f"{owner} | {tid} | {status.replace('_',' ')}"+timer
