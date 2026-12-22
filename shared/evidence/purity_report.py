"""Visual audit PDF. All evidence and outcomes come from the saved manifest."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from io import BytesIO
import textwrap
from xml.sax.saxutils import escape
from reportlab.platypus import Table, TableStyle, Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
import cv2
from PIL import Image
from engines.purity.result_status import material_result_text
from shared.evidence.rubbing_display import rubbing_contact, rubbed_mark

NAVY=HexColor('#0c1c2b');TEAL=HexColor('#008b8b');INK=HexColor('#243546')
PALE=HexColor('#f3f6f9');BORDER=HexColor('#d9e2ea');AMBER=HexColor('#a7600a')
GREEN=HexColor('#16803c')
W,H=A4
REPORT_TIMEZONE=ZoneInfo('Asia/Kolkata')


def audit_outcome(r):
    if r.get('recording_assignment')=='PROVISIONAL':return 'REVIEW REQUIRED'
    if r.get('sop_review_status')=='PENDING':return 'PENDING'
    if r.get('sop_review_status')=='REVIEW_REQUIRED':return 'REVIEW REQUIRED'
    if not r.get('capture_complete') or not r.get('prediction'):return 'INCOMPLETE'
    mask_verified=r.get('mask_evidence_status')=='VERIFIED'
    if (r.get('rubbing_verified') and mask_verified and r.get('acid_target_status')=='ACID_OVERLAPS_NEW_RUB'
            and not r.get('rub_previous_acid_overlap',0) and not r.get('issues')
            and r['prediction']['prediction']!='invalid'):
        return 'EVIDENCE VERIFIED'
    return 'REVIEW REQUIRED'


def recording_label(r):
    if r.get('jewel_id') is not None:
        return f"J{r['jewel_id']}"
    candidate=r.get('recording_candidate_id')
    if r.get('recording_assignment')=='PROVISIONAL' and candidate is not None:
        return f'J{candidate} (provisional recording)'
    return 'Unassigned'


def recording_photo(r, by_id):
    """A candidate photo illustrates the provisional link, without asserting its ID."""
    jid=r.get('jewel_id')
    if jid is None and r.get('recording_assignment')=='PROVISIONAL':
        jid=r.get('recording_candidate_id')
    return by_id.get(jid,{}).get('image') or r.get('recording_jewel_image') or r.get('pickup_image')


def when(value):
    return datetime.fromtimestamp(value,REPORT_TIMEZONE).strftime('%H:%M:%S.%f')[:-3] if value is not None else 'Not captured'


def session_period(tests):
    starts=[r['started'] for r in tests if r.get('started') is not None]
    ends=[r['finished'] for r in tests if r.get('finished') is not None]
    def stamp(value):
        return datetime.fromtimestamp(value,REPORT_TIMEZONE).strftime('%d %b %Y %H:%M:%S')
    return ('All jewels | Start: '+(stamp(min(starts)) if starts else 'Not captured')
            +' | End: '+(stamp(max(ends)) if ends else 'Not captured')+' | IST')


def acid_detector_timestamp(record):
    visual = record.get('acid_visual_evidence') or {}
    for timestamp in (visual.get('detector_timestamp'), record.get('possible_acid_first_at'),
                      record.get('first_acid_candidate_at'), record.get('application_candidate_at')):
        if timestamp is not None:
            return timestamp
    return None


def acid_detected(record):
    return (record.get('acid_onset') is not None or record.get('acid_status') == 'DETECTED_UNVERIFIED'
            or acid_detector_timestamp(record) is not None)


def attempt_evidence_rank(record):
    """Compare evidence within one identity status without combining attempts."""
    onset = record.get('acid_onset')
    regional = (record.get('multi_region') or {}).get('acid_tests', ())
    confirmed = onset is not None or any(test.get('application_at') is not None for test in regional)
    observation_end = record.get('reaction_observation_end')
    timer_complete = (record.get('reaction_coverage_status') == 'COMPLETE'
                      or (onset is not None and observation_end is not None and observation_end - onset >= 4.9)
                      or (onset is not None and observation_end is None and not record.get('reaction_interrupted_at')
                          and record.get('reaction_end') is None and record.get('capture_complete')))
    return (bool(confirmed and timer_complete), confirmed, acid_detected(record),
            record.get('mask_evidence_status') == 'VERIFIED',
            record.get('baseline_validation_status') == 'VALIDATED',
            bool(record.get('rubbing_verified')), record.get('started') or 0)


def jewel_summary_groups(tests):
    """Select one primary per jewel or pickup episode and keep its other attempts."""
    def pickup_id(record):
        return (record.get('recording_trigger') or {}).get('pickup_id')

    resolved = {pickup_id(record): record['jewel_id'] for record in tests
                if pickup_id(record) and record.get('jewel_id') is not None}
    groups = {}
    for index, record in enumerate(tests):
        jid = record.get('jewel_id')
        episode = pickup_id(record)
        if jid is None:
            if episode:
                jid = resolved.get(episode)
            elif record.get('recording_assignment') == 'PROVISIONAL':
                jid = record.get('recording_candidate_id')
        key = ('jewel', jid) if jid is not None else (
            ('pickup', episode) if episode else ('unassigned', index))
        groups.setdefault(key, []).append(record)
    result = []
    for attempts in groups.values():
        confirmed = [r for r in attempts if r.get('jewel_id') is not None]
        primary = max(confirmed or attempts, key=attempt_evidence_rank)
        result.append((primary, [r for r in attempts if r is not primary]))
    return result


def reportable_attempt(record):
    """Keep test evidence and legacy records while omitting empty hand-entry clips."""
    if (acid_detected(record) or record.get('multi_region') or record.get('rubbing_verified')
            or record.get('rubbing_status') in ('CONFIRMED_LIVE', 'RUBBING_RECOVERED_FROM_CLIP')
            or record.get('mask_evidence_status') == 'VERIFIED'
            or record.get('mask_status') in ('CONFIRMED_LIVE', 'RECOVERED_FROM_CLIP')
            or record.get('candidate_mask_image') or record.get('rubbing_contact_mask_image')
            or record.get('acid_status') == 'NOT_DETECTED'):
        return True
    return ((record.get('recording_trigger') or {}).get('source') != 'HAND_ENTRY'
            and (record.get('jewel_id') is not None or record.get('recording_assignment') == 'PROVISIONAL'))


def acid_confirmation_summary(record):
    """Report detector evidence separately from the confirmation outcome."""
    if (record.get('multi_region') or {}).get('mode') == 'Multi-Region Logic':
        return 'See individual acid tests'
    if record.get('acid_onset') is not None:
        return ('Acid confirmed | Baseline unverified' if record.get('baseline_validation_status') == 'BASELINE_UNVERIFIED'
                else 'Acid confirmed')
    status = record.get('acid_status')
    detected = acid_detected(record)
    reason = record.get('baseline_rejection_reason')
    baseline = record.get('baseline_validation_status')
    if detected and baseline == 'BASELINE_UNVERIFIED':
        return 'Acid detected, unverified. Baseline unverified' + (
            ' (' + reason.replace('_', ' ').lower() + ')' if reason else '')
    if detected:
        return 'Acid detected, unverified'
    if status == 'NOT_DETECTED' and record.get('close_reason') == 'INACTIVITY_TIMEOUT' and record.get('last_live_acid_scan_at') is not None:
        return 'No acid detected'
    if record.get('close_reason') in ('NEXT_JEWEL_PICKUP', 'WIPE_AND_RERUB'):
        return 'Acid check incomplete. Recording handed off early'
    return 'Acid check incomplete'


def report_material_result(record, prediction_text):
    if acid_detected(record) and record.get('baseline_validation_status') == 'BASELINE_UNVERIFIED':
        return 'Gold/non-gold classification pending'
    return material_result_text(record, prediction_text)


def event_rows(r):
    """Per-cycle audit events; hand visibility is never a missing interval."""
    rows=[]
    confirmation=r.get('identity_confirmation')
    if confirmation:
        rows.append(['Recording identity confirmed',when(confirmation.get('confirmed_at')),'-',
                     recording_label(r),'Original provisional pickup retained; same recording continued'])
    for continuation in r.get('pickup_continuity') or ():
        rows.append(['Verified regrip',when(continuation.get('ownership_at')),
                     when(continuation.get('confirmed_at')),'Same test',
                     f"Grip {continuation['previous_pickup_id']} to {continuation['pickup_id']} shares an observed home departure"])
    if r.get('recording_assignment')=='PROVISIONAL':
        rows.append(['Recording association','-','-','Provisional',
                     recording_label(r)+'; confirmed jewel identity remains unassigned'])
    for v in r.get('visibility',[]):
        if v.get('jewel_id')==r.get('jewel_id') and v.get('status')=='MISSED':
            rows.append(['Jewel genuinely missed',when(v['start']),when(v['end']),
                         f"{max(0.,v['end']-v['start']):.2f} s",'Tracking lost; no hand association'])
    if not rows:
        rows.append(['Jewel tracking','-','-','0.00 s missed','No genuine missing interval recorded'])
    baseline=r.get('classification_baseline_window')
    start=r.get('baseline_at')
    stop=(baseline[1] if baseline else r.get('application_candidate_at') or r.get('acid_onset'))
    if start is not None:
        stop=min(start+2,stop) if stop is not None else min(start+2,r.get('finished') or start)
        duration=max(0.,stop-start)
        status=('Complete' if duration>=1.9 else 'Incomplete; early application' if r.get('acid_onset') is not None else 'Incomplete; application not confirmed / session ended')
        if r.get('frame_counts',{}).get('baseline')==0:
            status='No usable baseline frames captured'
        if r.get('baseline_validation_status') == 'BASELINE_UNVERIFIED':
            status = 'Unverified'
            reason = r.get('baseline_rejection_reason')
            if reason:
                status += ' | ' + reason.replace('_', ' ').lower()
        rows.append(['Baseline',when(start),when(stop),f'{duration:.2f} / 2.00 s',status])
    onset=r.get('acid_onset')
    if onset is not None:
        end=r.get('reaction_observation_end')
        if end is None:end=min(onset+5,r.get('finished') or onset,r.get('reaction_end') if r.get('reaction_end') is not None else float('inf'))
        usable=r.get('usable_reaction_seconds',max(0.,end-onset))
        rows.append(['Reaction observation',when(onset),when(end),f'{usable:.2f} / 5.00 s usable',
                     r.get('reaction_coverage_status') or ('Complete' if end>=onset+4.9 else 'Incomplete')])
        coverage=r.get('reaction_interrupted_at') or r.get('coverage_since')
        if r.get('reaction_end') is not None:
            rows.append(['Possible cleaning / coverage',when(coverage if coverage is not None else r['reaction_end']),
                         when(min(onset+5,r.get('finished') or onset+5)),'Interrupted',
                         'Hand/cloth/glare observed; cleaning not confirmed'])
        elif coverage is not None:
            rows.append(['Acid ROI interference',when(coverage),'-','Recording continued',
                         'Five-second clock continued; obstructed frames checked separately'])
        for event in r.get('reaction_rejected_frames',[]):
            rows.append(['Reaction frame excluded',when(event.get('timestamp')),'-','-',str(event.get('reason','Visibility uncertain'))])
    elif (r.get('multi_region') or {}).get('mode')=='Multi-Region Logic':
        regional=r['multi_region'].get('acid_tests',[])
        for test in regional:
            if test.get('merged_into'):continue
            at=test.get('application_at');end=test.get('reaction_end')
            rows.append(['Acid test '+test['acid_test_id'],when(at),when(end),
                         'Verified application' if at is not None else 'Unverified candidate',
                         test['classification_status']+'; '+'; '.join(test.get('classification_blockers',[]))])
        if not regional:rows.append(['Acid detection','-','-','No verified tests','Rubbing evidence is reported independently'])
    else:
        candidate_at = acid_detector_timestamp(r)
        rows.append(['Acid application',when(candidate_at) if candidate_at is not None else '-',
                     '-','-',acid_confirmation_summary(r)])
    for event in r.get('acid_candidate_events',[]):
        rows.append(['Application check',when(event.get('candidate_at')),when(event.get('timestamp')),'-',
                     str(event.get('status',''))+(' | '+str(event['reason']) if event.get('reason') else '')])
    for note in r.get('issues',[]):rows.append(['Evidence note','-','-','-',note])
    for error in r.get('rubbing_recovery_errors',[]):rows.append(['Recovery error','-','-','-',str(error)])
    return rows


def render_report(path,directory,jewels,tests,recording_problems,prediction_text,asset_resolver=None,simple_output=False):
    period = session_period(tests)
    tests = [r for r in tests if reportable_attempt(r)]
    recording_problems = [p for p in recording_problems
                          if p.get('recording_assignment') != 'UNASSIGNED' and not p.get('provisional_clip')]
    directory=Path(directory).resolve()
    resolve=asset_resolver or (lambda p:Path(p) if Path(p).is_absolute() else directory/Path(p))
    c=canvas.Canvas(str(path),pagesize=A4)
    c.setTitle('JewelTracker | Continuous SOP Audit')
    c.setAuthor('EMBSYS / JEWELTRACKER')
    page=0
    def text(x,y,value,size=9,color=INK,bold=False):
        c.setFillColor(color);c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
        c.drawString(x,H-y,str(value))
    def lines(x,y,value,width=80,size=8,limit=None):
        rows=[]
        for paragraph in str(value).splitlines() or ['']:
            rows.extend(textwrap.wrap(paragraph,width=width) or [''])
        for row in rows[:limit] if limit else rows:
            text(x,y,row,size);y+=size+3
        return y
    def header(title,subtitle):
        nonlocal page
        page+=1
        c.setFillColor(NAVY);c.rect(0,H-103,W,103,fill=1,stroke=0)
        text(28,25,'EMBSYS / JEWELTRACKER',9,white,True)
        text(28,57,title,21,white,True)
        text(28,80,subtitle,9,white)
        text(28,95,period,7,white)
        c.setFillColor(TEAL);c.rect(0,H-106,W,3,fill=1,stroke=0)
    def footer():
        text(28,H-20,'Session '+directory.name,7)
        text(W-120,H-20,f'VISUAL AUDIT | {page:02d}',7)
        c.showPage()
    def box(x,y,w,h,fill=white):
        c.setFillColor(fill);c.setStrokeColor(BORDER)
        c.roundRect(x,H-y-h,w,h,8,fill=1,stroke=1)
    def audit_table(headings, rows, widths, y, title):
        style=ParagraphStyle('audit_cell',fontName='Helvetica',fontSize=7,leading=10,textColor=INK,
                             splitLongWords=True)
        cells=[[value if isinstance(value, Paragraph) else Paragraph(escape(str(value)).replace('\n','<br/>'),style) for value in row]
               for row in [headings]+rows]
        table=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT',splitInRow=1)
        table.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),BORDER),('ROWBACKGROUNDS',(0,1),(-1,-1),[white,PALE]),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,BORDER),
            ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
            ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        while table is not None:
            available=H-65-y
            _,height=table.wrap(W-56,available)
            if height<=available:
                table.drawOn(c,28,H-y-height)
                return y+height+18
            pieces=table.split(W-56,available)
            if pieces:
                first=pieces[0];_,height=first.wrap(W-56,available)
                first.drawOn(c,28,H-y-height)
                table=pieces[1] if len(pieces)>1 else None
            elif y==130:
                raise ValueError('Audit table row exceeds a report page')
            footer();header(title+' | Continued','Per-jewel audit tables');y=130
        return y
    def picture(p,x,y,w,h,missing='Evidence not captured'):
        if p and resolve(p).is_file():
            # Decode explicitly: Ultralytics patches PIL.Image.open with a HEIF
            # dependency fallback even for corrupt JPEGs. A missing photograph
            # must remain an evidence gap, never abort the remaining report.
            image=cv2.imread(str(resolve(p)),cv2.IMREAD_COLOR)
            if image is not None:
                image=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                image.thumbnail((max(1,round(w*2)),max(1,round(h*2))))
                # Embed display-sized JPEGs rather than full-resolution RGB
                # streams; originals and classifier crops stay untouched.
                payload=BytesIO();image.save(payload,format='JPEG',quality=95)
                payload.seek(0)
                reader=ImageReader(payload);iw,ih=reader.getSize();scale=min(w/iw,h/ih)
                rw,rh=iw*scale,ih*scale
                c.drawImage(reader,x+(w-rw)/2,H-y-h+(h-rh)/2,width=rw,height=rh,mask='auto')
                return
            missing='Evidence image unreadable; original retained'
        c.setFillColor(PALE);c.rect(x,H-y-h,w,h,fill=1,stroke=0)
        lines(x+9,y+h/2,missing,width=max(20,int(w/4.5)),size=9,limit=4)
    def panel(x,y,w,h,title,p,caption,second=None,status=None,verified=False):
        box(x,y,w,h)
        text(x+11,y+20,title,11,INK,True)
        image_top=34
        if status is not None:
            text(x+11,y+39,status,10,GREEN if verified else AMBER,True)
            image_top=50
        if second:
            picture(p,x+10,y+image_top,(w-25)/2,h-image_top-52)
            picture(second,x+15+(w-25)/2,y+image_top,(w-25)/2,h-image_top-52)
        else:picture(p,x+10,y+image_top,w-20,h-image_top-52)
        lines(x+11,y+h-40,caption,width=int((w-20)/4.1),size=7,limit=3)
    def file_url(path):
        if path and resolve(path).is_file():
            target=Path(path) if Path(path).is_absolute() else directory/Path(path)
            if simple_output:
                from urllib.parse import quote
                return quote(target.relative_to(directory).as_posix())
            return target.absolute().as_uri()
    def link(label,path,x,y,width=170):
        text(x,y,label,8,TEAL)
        url=file_url(path)
        if url:
            c.linkURL(url,(x,H-y-3,x+width,H-y+10),relative=0,thickness=0)
    def clip_button(label,clip,x,y):
        path=(clip or {}).get('path')
        available=bool(path and resolve(path).is_file())
        box(x,y,120,25,white)
        if available:
            link('Open '+label+' clip',path,x+8,y+16,width=104)
        else:
            text(x+8,y+16,label+' unavailable',7,AMBER)
    header('Gold Loan SOP | Session Audit','Actual session evidence | Material prediction and process verification are separate')
    confirmed_tests=[r for r in tests if r.get('jewel_id') is not None]
    acid_captures=sum(acid_detected(r) for r in tests)
    has_multi=any((r.get('multi_region') or {}).get('mode')=='Multi-Region Logic' for r in tests)
    applications=sum((r['multi_region']['acid_application_count']
                      if (r.get('multi_region') or {}).get('mode')=='Multi-Region Logic'
                      else int(r.get('acid_onset') is not None)) for r in tests)
    summary=[('JEWELS',len(jewels)),('CONFIRMED TEST CYCLES',len(confirmed_tests)),
             ('VERIFIED ACID TESTS',applications) if has_multi else ('ACID CAPTURES',acid_captures)]
    card_width=(W-56-20)/3
    for i,(label,value) in enumerate(summary):
        x=28+i*(card_width+10);box(x,124,card_width,61,PALE);text(x+10,143,label,8);text(x+10,171,value,22,TEAL,True)
    by_id={j['id']:j for j in jewels}
    text(28,200,'Gold overlay: jewellery contact. Magenta outline: rubbed-mark detection. Check the verification status.',8)
    text(28,217,'JEWEL-LEVEL OUTCOMES',10,INK,True)
    y=224
    history = [r for r in tests if r.get('jewel_id') is None]
    confirmed_by_id = {r['jewel_id']: (r, others) for r, others in jewel_summary_groups(confirmed_tests)}
    provisional_by_id = {}
    for r in history:
        if r.get('recording_assignment') == 'PROVISIONAL' and r.get('recording_candidate_id') is not None:
            provisional_by_id.setdefault(r['recording_candidate_id'], []).append(r)
    for jewel_id in sorted(by_id.keys() | confirmed_by_id.keys() | provisional_by_id.keys()):
        confirmed, other_attempts = confirmed_by_id.get(jewel_id, (None, []))
        provisional = provisional_by_id.get(jewel_id, [])
        history.extend(other_attempts)
        r = confirmed or max(provisional, default=None, key=attempt_evidence_rank)
        has_history = bool(other_attempts or provisional)
        card_height = (108 if has_history else 96) if r is not None else 60
        if y+card_height>H-50:
            footer();header('Session Audit | Continued','Jewel-level outcomes');y=132
        box(28,y,W-56,card_height,PALE)
        text(40,y+19,f'J{jewel_id}',12,TEAL,True)
        photo = recording_photo(r,by_id) if r is not None else by_id[jewel_id].get('image')
        picture(photo,76,y+7,48,47,'No photo')
        if r is None:
            text(135,y+19,'NO TEST EVIDENCE SAVED',10,INK,True)
            y+=card_height+6
            continue
        outcome = audit_outcome(r) if confirmed is not None else 'PROVISIONAL RECORDING'
        text(135,y+19,outcome,10,INK if confirmed is not None else AMBER,True)
        lines(135,y+33,acid_confirmation_summary(r),width=58,size=8,limit=2)
        multi=r.get('multi_region')
        material=('Multi-region: '+multi['result_status'] if multi and multi['mode']=='Multi-Region Logic'
                  else report_material_result(r,prediction_text))
        lines(135,y+53,material,width=58,size=8,limit=2)
        lines(135,y+75,'Contact: '+r.get('rubbing_contact_status','Not observed')+' | Mask: '+r.get('mask_evidence_status','Not established'),width=82,size=7,limit=1)
        text(40,y+89,'Start: '+when(r.get('started'))+' | End: '+when(r.get('finished'))+' IST',8)
        clip_button('rubbing',r.get('rubbing_clip'),W-160,y+13)
        clip_button('acid',r.get('acid_clip') or r.get('acid_candidate_clip'),W-160,y+43)
        if r.get('compact_report'):
            link('Open full jewel report',r['compact_report'],W-152,y+83,width=115)
        if has_history:
            counts = []
            if other_attempts:
                counts.append(f'Other confirmed-ID attempts: {len(other_attempts)}')
            if provisional:
                with_acid = sum(attempt.get('acid_onset') is not None for attempt in provisional)
                counts.append(f'Provisional attempts: {len(provisional)} ({with_acid} with confirmed acid)')
            text(40,y+102,' | '.join(counts),7,AMBER)
        y+=card_height+6
    if not simple_output:link('Open session manifest',directory/'session.json',28,H-45)
    footer()
    if history:
        header('Evidence history','Unconfirmed identities and other attempts')
        rows=[]
        for r in sorted(history,key=lambda r:r.get('started') or 0):
            cycle=r.get('cycle_id','Not recorded')
            url=file_url(r.get('compact_report'))
            if url:
                cycle=Paragraph(f'<link href="{escape(url)}" color="#008b8b">{escape(cycle)}</link>',
                                ParagraphStyle('evidence_link',fontSize=7,leading=10))
            identity='Identity unconfirmed' if r.get('jewel_id') is None else 'Confirmed jewel ID'
            rows.append([recording_label(r),cycle,when(r.get('started')),identity+' / '+acid_confirmation_summary(r)])
        audit_table(['Recording','Attempt','Start','Identity / acid outcome'],rows,
                    [135,120,75,W-386],130,'Retained recordings')
        footer()
    for r in tests:
        if r.get('compact_report'):continue  # Full evidence is embedded in its immutable jewel PDF.
        if (r.get('multi_region') or {}).get('mode')=='Multi-Region Logic':continue
        jid=recording_label(r)
        header(jid+' | Rubbing and Acid Evidence','Start: '+when(r.get('started'))+' | End: '+when(r.get('finished'))+' IST | '+audit_outcome(r))
        picture(recording_photo(r,by_id),28,118,65,66,'No original image')
        photo_caption=('GRIP-TRIGGER IMAGE / SEGMENTATION UNAVAILABLE'
                       if r.get('recording_jewel_image_source')=='GRIP_TRIGGER_FALLBACK' else
                       'CANDIDATE JEWELLERY / UNCONFIRMED ID' if r.get('recording_assignment')=='PROVISIONAL' else
                       'RECORDING IMAGE / JEWEL ID UNASSIGNED' if r.get('jewel_id') is None else
                       'ORIGINAL JEWELLERY / CYCLE')
        text(105,133,photo_caption,8)
        text(105,151,jid+' | '+str(r.get('cycle_id','legacy record')),10,INK,True)
        lines(105,169,report_material_result(r,prediction_text),width=85,size=9,limit=2)
        contact_photo,contact_at,contact_note,verified_contact=rubbing_contact(r)
        target=r.get('acid_target_status')
        acid=('OVERLAPPING' if target=='ACID_OVERLAPS_NEW_RUB' else 'PARTIAL OVERLAP' if target=='ACID_PARTIALLY_OVERLAPS_NEW_RUB' else 'DIFFERENT LOCATION' if target=='ACID_AT_DIFFERENT_LOCATION' else 'COMPARISON UNAVAILABLE' if r.get('acid_onset') is not None else 'NOT CONFIRMED')
        visual=r.get('acid_visual_evidence') or {}
        detector_at = acid_detector_timestamp(r)
        unverified_detection = r.get('acid_onset') is None and acid_detected(r)
        if unverified_detection:
            acid='DETECTED - UNVERIFIED'
        elif r.get('acid_onset') is None:
            acid=acid_confirmation_summary(r).split('.')[0].upper()
        contact_caption=when(contact_at)+' | '+contact_note
        mask_photo,mask_at,mask_note,verified_mask=rubbed_mark(r)
        mask_caption=when(mask_at)+' | '+mask_note
        panel(28,196,264,235,'01 / Rubbing contact',contact_photo,contact_caption,
              status='VERIFIED' if verified_contact else 'UNVERIFIED',verified=verified_contact)
        panel(304,196,264,235,'02 / New rubbed-mark detection',mask_photo,mask_caption,
              status='VERIFIED' if verified_mask else 'NOT VERIFIED',verified=verified_mask)
        mask_caption+=' | '+str(r.get('rub_evidence_source',r.get('evidence_source','LIVE / RECORDED MODEL')))
        fresh=r.get('fresh_application_status') in ('VERIFIED','FRESH_APPLICATION_VERIFIED')
        acid_caption=when(r.get('acid_placement_timestamp',r.get('acid_onset')))+' | '+(
            'Fresh application verified' if fresh else 'Fresh application not established')
        if (r.get('previous_acid_state') or {}).get('status')=='PREVIOUS_ACID_VISIBLE':
            acid_caption+=' | Existing residue observed'
        if target:acid_caption+=' | '+target
        acid_caption+=' | '+str(r.get('acid_evidence_source',r.get('evidence_source','LIVE / RECORDED MODEL')))
        if visual.get('fallback_fields'):
            acid_caption+=' | Detector confidence '+format(visual.get('detector_confidence') or 0,'.1%')+'; visual capture unverified'
        acid_photo = r.get('acid_rub_comparison_image') or r.get('acid_detection_image')
        if unverified_detection:
            acid_photo = r.get('acid_detection_image') or visual.get('raw_source_image') or acid_photo
            acid_caption = 'Detector: '+when(detector_at)
            if visual.get('detector_confidence') is not None:
                acid_caption += ' | '+format(visual['detector_confidence'], '.1%')+' confidence'
            acid_caption += ' | '+acid_confirmation_summary(r)
        verified_acid=target=='ACID_OVERLAPS_NEW_RUB' and not unverified_detection
        panel(28,444,264,238,'03 / Acid detector' if unverified_detection else '03 / Acid placement',acid_photo,acid_caption,
              status='VERIFIED - OVERLAPPING' if verified_acid else acid,verified=verified_acid)
        reaction_caption=when(r.get('reaction_first_timestamp'))+' / '+when(r.get('reaction_last_timestamp'))+' | '+str(round(r.get('usable_reaction_seconds',0),2))+' s usable of 5.0 s requested'
        if visual.get('fallback_fields'):
            first=r.get('reaction_first_timestamp');last=r.get('reaction_last_timestamp')
            duration=max(0.,float(last-first)) if first is not None and last is not None else 0.
            reaction_caption=when(first)+' / '+when(last)+' | '+str(round(duration,2))+' s observed of 5.0 s requested | UNVERIFIED visual capture'
        panel(304,444,264,238,'04 / Reaction observation',r.get('reaction_first_image') or r.get('acid_image'),reaction_caption,second=r.get('acid_image'))
        missed=sum(max(0,v['end']-v['start']) for v in r.get('visibility',[]) if v.get('jewel_id')==r.get('jewel_id') and v['status']=='MISSED')
        box(28,696,540,103,PALE)
        text(39,713,'AUDIT OUTCOME: '+audit_outcome(r),10,INK,True)
        text(39,730,'Pickup '+when(r.get('started'))+' | Baseline '+when(r.get('baseline_at'))+' | End '+when(r.get('finished')),8)
        text(39,745,f'Tracking missed: {missed:.2f} s | Close reason: '+str(r.get('close_reason','Not recorded')),8)
        reason=(r.get('prediction') or {}).get('invalid_reason') or '; '.join(r.get('issues',[])) or r.get('rubbing_contact_reason','')
        lines(39,760,reason,width=113,size=7,limit=2)
        if not simple_output:link('Original clips / exact evidence in appendix',r.get('record_path'),39,790)
        footer()
    for r in tests:
        multi=r.get('multi_region')
        if not multi or r.get('compact_report'):continue
        jid=recording_label(r)
        header(jid+' | Multiple Acid Tests',multi['mode']+' | '+multi['result_status'])
        y=audit_table(['Rub ID','First observed','Last observed','Baseline / rub verification'],[
            [rub['rub_id'],when(rub['created_at']),when(rub['last_seen']),
             rub['baseline_status']+' / '+rub.get('verification','UNVERIFIED')]
            for rub in multi['rubbed_regions']], [65,110,110,W-341],130,jid+' | Rubbed Regions')
        y=audit_table(['Acid Test ID / Rub IDs','Application','Reaction end','Classification / uncertainty'],[
            [test['acid_test_id']+' / '+', '.join(test['rub_ids']),when(test['application_at']),
             when(test['reaction_end']),test['classification_status']+'; '+
             '; '.join(test.get('uncertainties',[])+test.get('classification_blockers',[]))]
            for test in multi['acid_tests']], [120,85,85,W-346],y,jid+' | Acid Tests')
        if multi.get('events'):
            audit_table(['Time','Observation'],[[when(e['timestamp']),e['status']] for e in multi['events']],
                        [100,W-156],y,jid+' | Uncertain Applications')
        footer()
        activity=multi.get('rubbing_activity')
        if activity:
            header(jid+' | Rubbing Activity','Observed contact episodes and estimated directional strokes')
            text(28,140,'Episodes: '+str(activity['episode_count'])+' | Estimated strokes: '+str(activity['estimated_stroke_count']),12,TEAL,True)
            y=audit_table(['Episode / Rub IDs','Observed interval','Estimated strokes','Evidence status'],[
                [e['episode_id']+' / '+', '.join(e['rub_ids']),when(e['started'])+' to '+when(e.get('ended') or e['last_seen']),
                 str(e['stroke_count']),'; '.join(e['uncertainties']) or 'Observed motion estimate'] for e in activity['episodes']],
                [100,160,85,W-401],175,jid+' | Rubbing Activity')
            if y>H-130:footer();header(jid+' | Rubbing Activity | Continued','Counting definitions');y=135
            lines(28,y,activity['definition']+' Movement hidden by hands or missing frames cannot be counted reliably.',105,size=9,limit=5)
            footer()
        # Rubbing photos do not depend on an acid candidate, classification,
        # or the presence of a complete before/after reference pair.
        context=r.get('rubbing_evidence') or {}
        observations=dict(r)
        if r.get('mask_evidence_status')=='VERIFIED' and not r.get('mask_image'):
            observations.update(mask_image=context.get('after_image'),mask_timestamp=context.get('after_at'))
        if r.get('rubbing_verified') and not r.get('rub_image'):
            observations.update(rub_image=context.get('contact_image'),rub_timestamp=context.get('contact_at'))
        header(jid+' | Rubbing Overview','Rubbing/contact evidence is independent of acid detection')
        panel(28,130,264,240,'Reference observation',context.get('reference_image'),
              when(context.get('reference_at'))+' | '+context.get('reference_status','REFERENCE_UNAVAILABLE'))
        mark,mark_at,mark_note,mark_verified=rubbed_mark(observations)
        contact,contact_at,contact_note,contact_verified=rubbing_contact(observations)
        panel(304,130,264,240,'After-rubbing observation',mark,
              when(mark_at)+' | '+mark_note, status='VERIFIED' if mark_verified else 'NOT VERIFIED',verified=mark_verified)
        panel(28,392,540,245,'Jewellery contact observation',contact,
              when(contact_at)+' | '+contact_note,status='VERIFIED' if contact_verified else 'UNVERIFIED',verified=contact_verified)
        lines(28,670,'Distinct rubbed locations: '+str(multi['rubbed_region_count'])+
              '. This is not the number of rubbing strokes. Acid tests: '+str(multi['acid_application_count'])+'.',105,size=9)
        lines(28,708,'Missing pictures are evidence gaps. Rubbing may be observed even when acid is not detected. '
              +'; '.join(context.get('missing',[])+context.get('errors',[])),105,size=8,limit=4)
        clip_button('rubbing',r.get('rubbing_clip'),28,775)
        footer()
        for rub in multi.get('rubbed_regions',[]):
            evidence=rub.get('evidence') or {}
            header(jid+' | '+rub['rub_id']+' | Rubbing Evidence',
                   'Distinct location | '+rub.get('verification','UNVERIFIED'))
            panel(28,130,264,238,'Before rubbing',evidence.get('before_image'),
                  when(evidence.get('before_at'))+' | Pre-contact reference only')
            mark_verified=rub.get('verification')=='VERIFIED' and not evidence.get('after_acid_candidate')
            panel(304,130,264,238,'Observed rubbing mark',evidence.get('after_image') if mark_verified else None,
                  when(evidence.get('after_at'))+' | '+evidence.get('source','SOURCE_UNAVAILABLE')
                  if mark_verified else 'Rubbed mark not confirmed')
            panel(28,390,264,238,'Location on the stone',evidence.get('location_image') if mark_verified else None,
                  'Magenta outline: detector-supported location' if mark_verified else 'Rubbed mark not confirmed')
            panel(304,390,264,238,'Region support mask',evidence.get('mask_image') if mark_verified else None,
                  'Region support for verified rubbed mark' if mark_verified else 'Rubbed mark not confirmed')
            lines(28,665,'First observed: '+when(rub['created_at'])+' | Last observed: '+when(rub['last_seen'])+
                  ' | Model observations: '+str(rub.get('observations','unavailable')),105,size=9)
            notes=list(evidence.get('missing',[]))+list(evidence.get('errors',[]))
            if evidence.get('after_acid_candidate'):notes.append('After-mark image includes or follows an acid candidate; fresh dry rubbing is not established by this photo.')
            lines(28,703,'; '.join(notes) or 'Available source observations retained independently of acid results. Observations count frames, not rubbing actions.',105,size=8,limit=4)
            clip_button('rubbing',r.get('rubbing_clip'),28,775)
            footer()
        for test in multi['acid_tests']:
            if test.get('merged_into'):continue
            header(jid+' | '+test['acid_test_id']+' | Reaction Evidence',
                   'Rub IDs: '+(', '.join(test['rub_ids']) or 'unassigned')+' | '+test['classification_status'])
            panel(28,130,264,260,'Baseline',test.get('baseline_image'),when(test['baseline_at']))
            panel(304,130,264,260,'Application',test.get('application_image'),when(test['application_at']))
            panel(28,410,540,260,'Five-second reaction',test.get('reaction_image'),
                  when(test['application_at'])+' to '+when(test['reaction_end']))
            result=prediction_text(test['prediction']) if test.get('prediction') else 'No eligible material prediction'
            text(28,700,result,12,TEAL,True)
            lines(28,725,'; '.join(test.get('uncertainties',[])+test.get('classification_blockers',[])) or
                  'Independent aligned baseline, application and reaction crops.',width=105,size=9)
            clip_button('activity',r.get('rubbing_clip'),28,775)
            footer()
    for r in tests:
        original=r.get('initial_reference') or {};comparison=r.get('validated_baseline') or {}
        if r.get('compact_report') or not original.get('image') or not comparison.get('image'):continue
        header(recording_label(r)+' | Reference Evidence','Original capture and independently validated classifier comparison')
        panel(28,130,264,280,'Original reference',original['image'],when(original.get('timestamp')),
              status='PROVISIONAL' if original.get('provisional') else 'ORIGINAL CAPTURE')
        panel(304,130,264,280,'Post-rubbing comparison',comparison['image'],when(comparison.get('timestamp')),
              status='VALIDATED COMPARISON',verified=True)
        lines(28,435,'Original reference retained for audit. Comparison validated after observed rubbing departure and before the acid event; this is not verification of fresh application or jewellery purity.',width=112,size=9,limit=4)
        footer()
    # Full reasons/timestamps are never silently truncated to fit a visual card.
    for r in tests:
        if r.get('compact_report'):continue
        jid=recording_label(r)
        header(jid+' | Audit Details','Exact timestamps, visibility intervals, confidence and failure reasons')
        y=130
        y=audit_table(['Event','Start','End','Duration','Status / reason'],event_rows(r),[105,65,65,80,W-371],y,jid+' | Event Log')
        if y>H-150:
            footer();header(jid+' | Evidence Details','Recorded evidence and verification');y=130
        details=[]
        if r.get('backup'):
            details.append('Backup verification: '+str(r['backup'].get('status'))+' | '+str(r['backup'].get('reason')))
        if r.get('acid_visual_evidence'):details.append('Unverified acid visual evidence: '+str(r['acid_visual_evidence']))
        if r.get('performance_timings'):details.append('Processing seconds and counts: '+str(r['performance_timings']))
        if r.get('sop_review_status'):details.append('SOP evidence status: '+r['sop_review_status'])
        if r.get('baseline_source'):details.append('Acid baseline source: '+r['baseline_source'])
        if r.get('reference_status'):details.append('Reference capture: '+r['reference_status']+'; classification validity is checked separately.')
        if r.get('baseline_history'):details.append('Baseline capture/recovery history: '+str(r['baseline_history']))
        if r.get('recording_assignment')=='PROVISIONAL':
            details.append('Recording association: '+recording_label(r)+'; confirmed jewel ID remains unassigned.')
        for key in ('cycle_id','revision','alignment_mode','rubbed_model','rubbed_region_kind','before_status','ph_status','close_reason','contact_close_reason','reaction_coverage_status','rubbing_status','rubbing_contact_status','rubbing_contact_reason','mask_evidence_status','mask_reason','acid_status','fresh_acid_status','acid_target_status','application_verification','application_timing_status','clear_patch_frames'):
            if r.get(key) is not None:details.append(key.replace('_',' ').capitalize()+': '+str(r[key]))
        for key in ('before_timestamp','started','rubbing_started_at','rubbing_trigger_confirmed_at','rub_timestamp','returned','contact_closed_at','mask_timestamp','candidate_mask_timestamp','mask_completed_at','mask_decision_at','baseline_at','first_acid_candidate_at','application_candidate_at','application_verified_at','acid_onset','acid_placement_timestamp','finished'):
            regional=(r.get('multi_region') or {}).get('mode')=='Multi-Region Logic'
            regional_time=regional and key in ('rub_timestamp','mask_timestamp','candidate_mask_timestamp',
                'first_acid_candidate_at','application_candidate_at','application_verified_at','acid_onset','acid_placement_timestamp')
            details.append(key.replace('_',' ').capitalize()+': '+
                ('See per-region / per-acid-test evidence pages' if regional_time else when(r.get(key))))
        details.append('Rub source frame: '+str(r.get('rub_source_frame','Not captured')))
        if r.get('rubbing_diagnostic_image'):
            details.append('Diagnostic stone frame at '+when(r.get('rubbing_diagnostic_timestamp'))
                           +' | No rubbing contact established by this frame')
        details.append('Acid source frame: '+str(r.get('acid_source_frame','Not captured')))
        if r.get('acid_area_status'):details.append('Acid area: '+r['acid_area_status']+'; model-supported visual estimate, not a chemical boundary.')
        if r.get('acid_detector_model'):
            details.append('Acid detector: '+r['acid_detector_model']+' | '+str(r.get('acid_detector_backend')))
        if r.get('rub_display_kind')=='EDGESAM_SEGMENTATION':
            details.append('Rubbed-mark display: EdgeSAM backup pixel segmentation with recorded persistence and contact support.')
        elif r.get('rub_display_kind'):
            details.append('Rubbed-mark display: detection rectangle, not pixel segmentation. Before/after and persistence checks are recorded separately.')
        if r.get('previous_acid_state'):
            state=r['previous_acid_state']
            details.append('Clear stone before pickup: '+state['status']+' | Checked '+when(state.get('checked_at')))
        if r.get('classification_roi_source'):
            details.append('Classifier input: '+r['classification_roi_source']+'; independent of the displayed acid area.')
            details.append('Classifier region verification: '+str(r.get('classification_roi_status','Not recorded')))
            if r.get('classification_advisory_status'):
                details.append('Additional detector checks (advisory): '+r['classification_advisory_status'])
            if r.get('confirmed_classification_region'):
                details.append('Confirmed classifier source: '+when(r['confirmed_classification_region']['timestamp'])+' | Box '+str(r['confirmed_classification_region']['bbox'])+'; original source pose retained.')
            details.append('Classifier detector input: '+str(r.get('classification_detector_input','Not recorded')))
            details.append('Classifier baseline window: '+str(r.get('classification_baseline_window'))+' | Pouring window: '+str(r.get('classification_transition_window')))
        if r.get('acid_search_stopped_at') is not None:details.append('Acid search stopped at next pickup: '+when(r['acid_search_stopped_at']))
        details.append('Acid area describes the visible patch after confirmed application; any prior-residue warning remains separate. It does not identify the chemical boundary of a fresh dose.')
        for reason,count in r.get('acid_area_rejections',{}).items():details.append(f'Acid-area check: {reason} ({count} checks).')
        if r.get('acid_new_mask_overlap') is not None:details.append(f"Estimated acid/new-rub overlap: {r['acid_new_mask_overlap']:.1%} of smaller region.")
        if r.get('acid_estimated_rub_coverage') is not None:details.append(f"Rubbed mask covered by estimated acid area: {r['acid_estimated_rub_coverage']:.1%} (80% for overlapping; any lower positive coverage is partial).")
        if r.get('rub_previous_acid_overlap',0)>0:details.append('New rubbing overlaps previous acid; contamination possible.')
        if (r.get('prediction') or {}).get('invalid_reason'):details.append('INVALID reason: '+r['prediction']['invalid_reason'])
        rows=[list(item.split(': ',1)) if ': ' in item else ['Evidence',item] for item in details]
        y=audit_table(['Evidence / field','Recorded value'],rows,[160,W-216],y,jid+' | Evidence Details')
        for key in (('rubbing_clip','acid_clip') if simple_output else ('rubbing_clip','acid_clip','acid_candidate_clip')):
            clip=r.get(key) or {}
            if y>H-75:footer();header(jid+' | Evidence Links','Original saved video');y=130
            link(key.replace('_',' ').title(),clip.get('path'),28,y);y+=20
        if not simple_output:link('Per-cycle JSON manifest',r.get('record_path'),28,min(y,H-55))
        footer()
    if recording_problems:
        header('Recording Exceptions','Capture failures remain separate from model predictions')
        y=135
        for p in recording_problems:
            if y>H-90:footer();header('Recording Exceptions | Continued','Capture audit');y=135
            y=lines(28,y,f"{p['reason']}: {p['end']-p['start']:.2f} s, {p['count']} observations.",104)+10
        footer()
    c.save()
