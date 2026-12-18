"""Fixed-page visual session audit matching Jewel Tracker's navy/teal report."""
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import Paragraph
from .packet_opening import opening_description

NAVY = colors.HexColor('#0c1c2b')
TEAL = colors.HexColor('#008b8b')
PALE = colors.HexColor('#f3f6f9')
BORDER = colors.HexColor('#d6e1eb')
INK = colors.HexColor('#25384b')


def write_session_report(path, directory, work, flow, result, finish_t, clock_text):
    """One overview and one page per jewel (three pages for two jewels)."""
    width, height = A4
    margin, usable = 28, width-56
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4, pageCompression=1)
    canvas.setTitle('Packet sealing | Session audit')
    canvas.setAuthor('EMBSYS / PACKET SEALING')
    number = result.get('packet_number', {})
    packet = number.get('text') if number.get('status') == 'confirmed' else 'Not confirmed'
    records = result['jewels']
    starts = [j.started for j in flow.jewels.values() if j.started is not None]
    start = min(starts) if starts else None
    page = 0

    def text(value, x, top, size=9, color=INK, bold=False, limit=usable):
        style = ParagraphStyle('audit', fontName='Helvetica-Bold' if bold else 'Helvetica',
                               fontSize=size, leading=size*1.35, textColor=color)
        p = Paragraph(escape(str(value).replace('—', '-')).replace('\n', '<br/>'), style)
        _, h = p.wrap(limit, 1000)
        p.drawOn(canvas, x, top-h)
        return h

    def card(x, top, w, h):
        canvas.setFillColor(PALE)
        canvas.setStrokeColor(BORDER)
        canvas.roundRect(x, top-h, w, h, 8, fill=1, stroke=1)

    def picture(source, x, top, w, h):
        source = Path(source)
        if not source.is_file():
            text('Evidence not captured', x+6, top-12, color=TEAL, limit=w-12)
            return
        image = ImageReader(str(source))
        iw, ih = image.getSize()
        scale = min(w/iw, h/ih)
        dw, dh = iw*scale, ih*scale
        canvas.drawImage(image, x+(w-dw)/2, top-h+(h-dh)/2, dw, dh, mask='auto')

    def button(name, label, x, top, w=135):
        canvas.setFillColor(colors.white)
        canvas.setStrokeColor(BORDER)
        canvas.roundRect(x, top-27, w, 27, 8, fill=1, stroke=1)
        text('Open '+label if name else label+': unavailable', x+8, top-7, 8, TEAL, limit=w-16)
        if name:
            canvas.linkURL(name, (x, top-27, x+w, top), relative=0, thickness=0)

    def timestamp(t):
        if t is None:
            return 'Not observed'
        return datetime.fromtimestamp(t, ZoneInfo('Asia/Kolkata')).strftime('%H:%M:%S.%f')[:-3]+' IST'

    def header(title, subtitle):
        nonlocal page
        page += 1
        canvas.setFillColor(NAVY)
        canvas.rect(0, height-108, width, 108, fill=1, stroke=0)
        text('EMBSYS / PACKET SEALING', margin, height-18, 9, colors.white, True)
        text(title, margin, height-40, 19, colors.white, True)
        text(subtitle, margin, height-70, 8, colors.white)
        text('Packet number: '+str(packet), margin, height-88, 9, colors.white, True)
        canvas.setFillColor(TEAL)
        canvas.rect(0, height-111, width, 3, fill=1, stroke=0)
        text('Session '+directory.name, margin, 25, 7)
        canvas.setFillColor(INK)
        canvas.setFont('Helvetica', 7)
        canvas.drawRightString(width-margin, 16, f'VISUAL AUDIT | {page:02d}')

    def sealing_label():
        if flow.sealed and flow.sealing_method == 'classifier_confirmed':
            return 'SEALED (CLASSIFIER)'
        return 'SEALED (INFERRED)' if flow.sealed else 'INCOMPLETE / REVIEW'

    sealing_explanation = ('Sealed classification was confirmed across multiple frames; hands may be on the packet. '
        'Adhesive strength is not measured.' if flow.sealed and flow.sealing_method == 'classifier_confirmed' else
        'Sealing is inferred from verified strip removal; adhesive closure and strength are not measured.'
        if flow.sealed else result.get('sealing_verification_note', 'Sealing not verified.'))

    # Up to three cards fit on each overview. Two-jewel sessions have one overview.
    chunks = [records[i:i+3] for i in range(0, len(records), 3)] or [[]]
    for batch_index, batch in enumerate(chunks):
        header('Packet sealing | Session audit',
               'All jewels | Start: '+clock_text(start)+' | End: '+timestamp(finish_t))
        top = height-130
        stat_width = (usable-16)/3
        placed = sum(j.status == 'Placed in packet — inferred' for j in flow.jewels.values())
        for i, (label, value) in enumerate([('JEWELS', len(flow.jewels)),
                                          ('PLACEMENTS INFERRED', placed), ('SEALING', sealing_label())]):
            x = margin+i*(stat_width+8)
            card(x, top, stat_width, 54)
            text(label, x+10, top-9, 8)
            text(value, x+10, top-28, 10 if i == 2 else 18, TEAL, True, stat_width-20)
        top -= 69
        statuses = result.get('evidence_statuses', {})
        text('Purity evidence: '+statuses.get('purity_testing', 'INCOMPLETE')+
             ' | Packet evidence: '+statuses.get('packet_sealing', 'REVIEW_REQUIRED'), margin, top, 8, TEAL, True)
        top -= 18
        if result.get('unassigned_identity') or any(v != 'ASSIGNED' for v in result.get('identity_statuses', {}).values()):
            text('UNKNOWN / UNASSIGNED OR UNCERTAIN IDENTITIES: recording retained without forced identity matches.', margin, top, 8, TEAL, True)
            top -= 24
        text('JEWEL PLACEMENT OUTCOMES', margin, top, 10, bold=True)
        top -= 24
        for record in batch:
            jid = record['id']
            j = flow.jewels[jid]
            card(margin, top, usable, 92)
            text(f'J{jid}', margin+11, top-12, 12, TEAL, True)
            picture(work / f'J{jid}_initial.jpg', margin+45, top-8, 56, 56)
            text(j.status, margin+115, top-12, 10, bold=True, limit=usable-275)
            text('Recording review: '+('; '.join(record['evidence_issues']) or 'No coverage issue found'),
                 margin+115, top-36, 8, limit=usable-275)
            button(record.get('video'), f'J{jid} transfer video', width-margin-143, top-16, 133)
            text('Taken: '+timestamp(j.started)+' | Placement: '+timestamp(j.ended),
                 margin+11, top-72, 8, limit=usable-22)
            top -= 101
        top -= 4
        card(margin, top, usable, 87)
        text('PACKET NUMBER / OCR', margin+11, top-9, 9, TEAL, True)
        text('Packet number: '+str(packet), margin+11, top-28, 12, bold=True, limit=usable-180)
        confidence = number.get('confidence')
        score = f'{confidence:.1%}' if confidence is not None else 'Not confirmed'
        text('Captured: '+timestamp(number.get('confirmed_at'))+' | Confidence: '+score,
             margin+11, top-53, 8, limit=usable-180)
        if number.get('status') == 'confirmed':
            picture(work / 'packet_number_crop.jpg', width-margin-158, top-21, 145, 45)
        top -= 101
        text('Sealing: '+sealing_label()+' | Strip removed: '+timestamp(flow.strip_removed_at),
             margin, top, 9, bold=True)
        button(result.get('sealing_video'), 'packet sealing video', margin, top-25, 160)
        text('Last updated: '+result['report_updated'], margin+173, top-31, 8, limit=usable-173)
        text('Status: '+result['status'], margin, top-64, 8)
        if result.get('placement_review_required'):
            ids=', '.join(f'J{jid}' for jid in result.get('unconfirmed_placements',[]))
            text('PLACEMENT REVIEW: '+ids+' unconfirmed. Sealing does not verify packet contents.', margin, 108, 7, TEAL, True)
        text('Placement follows the pickup-owned transfer. '+sealing_explanation,
             margin, 87, 8)
        model=result.get('packet_opening_model',{})
        accuracy=model.get('validation',{}).get('accuracy')
        model_text=f'held-out accuracy {accuracy:.1%}' if accuracy is not None else model.get('status','unavailable')
        text('Packet-view classifier: '+model_text+'. Advisory observations; no proof of insertion or sealing.',
             margin, 57, 7)
        canvas.showPage()

    for record in records:
        j = flow.jewels[record['id']]
        clip_end = j.clip_ended if j.clip_ended is not None else finish_t
        header(f'J{j.id} | Packing evidence',
               'Taken: '+timestamp(j.started)+' | Placement: '+timestamp(j.ended))
        top = height-127
        card(margin, top, usable, 86)
        picture(work / f'J{j.id}_initial.jpg', margin+10, top-8, 70, 70)
        text('ASSIGNED JEWEL / CROPPED PHOTO', margin+96, top-10, 9, TEAL, True)
        text(f'J{j.id} | '+j.status, margin+96, top-30, 10, bold=True, limit=usable-265)
        text('Pickup / recording started: '+timestamp(j.started), margin+96, top-54, 8, limit=usable-110)
        button(record.get('video'), f'J{j.id} transfer video', width-margin-149, top-14, 139)
        top -= 104
        gap = 14
        panel_w = (usable-gap)/2
        for index, (label, suffix, event_t) in enumerate([
                ('01 / Pickup', 'pickup', j.pickup_evidence.get('timestamp') if j.trigger_state else j.started),
                ('02 / Packet interaction', 'entry', j.interaction_at if j.trigger_state else j.entry if j.entry is not None else j.interaction_at)]):
            x = margin+index*(panel_w+gap)
            text(label, x, top, 10, TEAL, True, panel_w)
            source = work / f'J{j.id}_{suffix}.jpg'
            if suffix == 'pickup' and j.trigger_state:
                source = work / j.pickup_evidence.get('frame', '__pickup_not_observed__')
                if j.pickup_evidence.get('status') != 'observed':
                    text('Actual pickup not observed in available pre-roll.', x+6, top-38, 9, TEAL, limit=panel_w-12)
                else:
                    picture(source, x, top-24, panel_w, 140)
            else:
                picture(source, x, top-24, panel_w, 140)
            text(timestamp(event_t), x, top-171, 8, limit=panel_w)
        top -= 202
        text('03 / Placement frame' if record.get('placement_frame') else '03 / Placement result retained',
             margin, top, 10, TEAL, True)
        picture(directory / record['placement_frame'] if record.get('placement_frame') else work / f'J{j.id}_after.jpg',
                margin, top-24, usable, 125)
        text(timestamp(j.ended)+(' | Placement inferred from this transfer.' if j.status=='Placed in packet — inferred'
                                else ' | Placement not confirmed; review this transfer.'), margin, top-156, 8)
        top -= 183
        card(margin, top, usable, 79)
        text('RECORDING / PLACEMENT', margin+10, top-8, 9, TEAL, True)
        text('Recording handoff / finish: '+timestamp(clip_end), margin+10, top-26, 8)
        text('Recording review: '+('; '.join(record['evidence_issues']) or 'No coverage issue found'),
             margin+10, top-42, 8, limit=usable-20)
        text(j.note, margin+10, top-57, 7, limit=usable-20)
        top -= 88
        text('PLACEMENT FRAME / PACKET CLASSIFICATION', margin, top, 8, TEAL, True)
        description_height=text(opening_description(record), margin, top-15, 7, limit=usable)
        placement=record.get('packet_opening_at_placement')
        observations=record.get('packet_opening_observations',[])
        if placement:
            text('Placement-frame timestamp: '+timestamp(placement.get('timestamp')),margin,top-20-description_height,7)
        elif observations:
            text('Observed: '+timestamp(observations[0]['first_seen'])+' to '+timestamp(observations[-1]['last_seen']),
                 margin, top-20-description_height, 7)
        canvas.showPage()
    testing = result.get('testing_session')
    if testing:
        for test in testing['jewels']:
            if test.get('id') is None:
                continue  # Unlinked footage remains on disk, outside named-jewel results.
            label = f"J{test['id']}" if test.get('id') is not None else 'UNKNOWN / UNASSIGNED'
            header(label + ' | Jewel testing result', 'Evidence outcome independent of workflow progress; no physical approval is implied')
            top = height-135
            provisional = not test.get('prediction') and bool(test.get('recording_prediction'))
            prediction = test.get('prediction') or test.get('recording_prediction')
            text(str(prediction['prediction']).upper() if prediction else 'INCOMPLETE - NO ACID RESULT',
                 margin, top, 18, TEAL, True)
            text('Evidence: '+('REVIEW REQUIRED | Candidate recording; jewel identity unconfirmed' if provisional else test.get('evidence_status', test.get('test_status', 'REVIEW_REQUIRED')))+
                 ' | Identity: '+test.get('identity_status', 'UNCERTAIN'), margin, top-22, 8, TEAL, True)
            detail = (f"Model confidence: {prediction['confidence']:.1%}" if prediction else
                      'Reason: '+(test.get('close_reason') or 'No material prediction was generated.'))
            text(detail, margin, top-35, 10)
            if provisional:
                text('Candidate model prediction only; this is not a confirmed jewel test result.', margin, top-85, 8, TEAL, True)
            if not prediction:
                text('Packing/sealing does not complete or pass this jewel test.', margin, top-85, 9, TEAL, True)
            text('Rubbing observed: '+str(test['rubbed'])+' | Acid capture complete: '+str(test['acid_done']),
                 margin, top-65, 10)
            text('Original jewel photo', margin, top-105, 11, TEAL, True)
            original_photo=work / f"J{test['id']}_initial.jpg"
            if not original_photo.is_file():
                original_photo=Path(testing['directory']) / f"J{test['id']}.jpg"
            picture(original_photo, margin, top-130, usable, 190)
            text('Testing evidence directory: '+testing['directory'], margin, top-345, 9)
            button(testing.get('report'), 'full jewel testing report', margin, top-400, 220)
            text('Testing, packing, strip-removal inference and OCR are separate recorded outcomes.',
                 margin, 85, 9)
            canvas.showPage()
    sealing_start = result.get('sealing_started_at')
    sealing_end = result.get('sealing_ended_at')
    header('Sealed packet | Sealing evidence',
           'Sealing started: '+timestamp(sealing_start)+' | Ended: '+timestamp(sealing_end))
    top = height-130
    card(margin, top, usable, 96)
    text(sealing_label(), margin+12, top-12, 12, TEAL, True)
    text('Sealing started: '+clock_text(sealing_start), margin+12, top-37, 10)
    text('Sealing ended: '+clock_text(sealing_end), margin+12, top-57, 10)
    if sealing_start is not None and sealing_end is not None:
        text(f'Sealing duration: {max(0., sealing_end-sealing_start):.1f} seconds',
             margin+12, top-77, 9)
    top -= 117
    text('SEALED PACKET IMAGE', margin, top, 11, TEAL, True)
    # Use the actual sealing-time frame, never the later rotated/OCR frame.
    picture(work / 'sealed.jpg', margin, top-27, usable, 320)
    text('Sealing image captured: '+timestamp(sealing_end), margin, top-362, 9)
    text('Sealing starts with strip presence or a sealed-classifier candidate. '
         'Number capture and Finish / Save run independently of sealing verification.',
         margin, top-387, 9)
    if result.get('placement_review_required'):
        text('JEWEL PLACEMENTS UNCONFIRMED: '+', '.join(f'J{jid}' for jid in result.get('unconfirmed_placements',[])),
             margin, top-418, 8, TEAL, True)
    button(result.get('sealing_video'), 'packet sealing video', margin, top-431, 170)
    diagnostic = result.get('sealing_diagnostics', {}).get('last', {})
    if diagnostic:
        text('Last removal check: '+diagnostic.get('blocker', 'unavailable')+
             f" | {diagnostic.get('absent_hits', 0)}/5 clear observations; {diagnostic.get('clear_seconds', 0):.1f}/1.0 s", margin, 108, 8)
    hand_warning = result.get('sealing_diagnostics', {}).get('hand_warning', {})
    if hand_warning.get('observations', 0):
        text(f"Hand overlap observed in {hand_warning['observations']} sealing observations "
             f"({timestamp(hand_warning.get('first_at'))} to {timestamp(hand_warning.get('last_at'))}). "
             'Removal verification waits for landmark hand clearance at the packet.', margin, 94, 7, TEAL)
    text(sealing_explanation,
         margin, 64, 8)
    canvas.showPage()
    if result.get('packet_classifier_model'):
        header('Packet classification | Verification details', 'Five-class packet view and sealing observations')
        top = height-135
        text(result.get('sealing_verification_note', 'Sealing not verified.'), margin, top, 12, TEAL, True)
        top -= 55
        text('Verification method: '+str(result.get('sealing_method') or 'not verified'), margin, top, 10)
        state = result.get('packet_classification', {})
        confidence = state.get('confidence')
        score = f'{confidence:.1%}' if confidence is not None else 'unavailable'
        text('Current prediction: '+str(state.get('status', 'unavailable'))+' | Confidence: '+score,
             margin, top-25, 10)
        display_score = state.get('display_confidence')
        display_score = f'{display_score:.1%}' if display_score is not None else 'unavailable'
        text('Smoothed display: '+str(state.get('display_status', 'unavailable'))+' | '+display_score+
             (' | held (not fresh evidence)' if state.get('display_held') else ' | fresh'), margin, top-47, 9)
        top -= 85
        text('OBSERVED PACKET VIEWS', margin, top, 11, TEAL, True)
        for label, count in result.get('packet_visibility_observations', {}).items():
            top -= 25
            text(label.replace('_', ' ').title()+': '+str(count)+' observations', margin, top, 10)
        top -= 45
        confirmation = result.get('classifier_confirmation') or {}
        if confirmation:
            text('Sealed classifier evidence: '+str(confirmation.get('hits', 0))+' observations | '+
                 timestamp(confirmation.get('first_at'))+' to '+timestamp(confirmation.get('confirmed_at')),
                 margin, top, 9)
            text('Hands on packet at confirmation: '+str(not confirmation.get('hands_clear', True)),
                 margin, top-28, 9)
            top -= 65
        text('Backside and hidden strip views never count as strip absence. An open mouth or uncertain view '
             'does not confirm sealing. Strip-removal verification requires clear hands and a visible strip area.',
             margin, top, 10)
        text('Packet number: '+str(packet)+' | '+number.get('status', 'not captured'), margin, top-70, 10)
        text('Stopping ends capture without waiting for sealing or a packet number. Incomplete verification '
             'is retained in this report.', margin, top-105, 10)
        model = result['packet_classifier_model']
        text('Classifier: '+model.get('status', 'unavailable')+' | '+model.get('message', model.get('path', '')),
             margin, 100, 8)
        canvas.showPage()
    if result.get('trigger_mode', 'Current Logic') != 'Current Logic':
        mode = result['trigger_mode']
        episodes = (result.get('trigger_comparison', {}).get('episodes', []) if mode == 'Compare Only'
                    else result.get('trigger_episodes', []))
        groups = [episodes[i:i+2] for i in range(0, len(episodes), 2)] or [[]]
        for batch in groups:
            header('Jewellery transfer | Developer evidence', mode)
            top = height-135
            text('Current Logic remains authoritative; landmark results below are shadow observations.' if mode == 'Compare Only'
                 else 'Pickup, transfer, boundary entry, release and placement are independent observations.', margin, top, 9, TEAL, True)
            top -= 40
            if not batch:
                text('No qualifying jewellery grip was observed. No pickup or insertion was invented.', margin, top, 10)
            for episode in batch:
                card(margin, top, usable, 230)
                jid = episode.get('jewel_id')
                owner = 'J'+str(jid) if jid is not None else 'Identity pending; candidates '+str(episode.get('candidate_ids', []))
                text('Event '+str(episode.get('event_id'))+' | '+owner+' | Hand '+str(episode.get('hand_id')),
                     margin+10, top-10, 11, TEAL, True)
                for row, key in enumerate(('identity', 'pickup', 'transfer', 'interaction', 'entry', 'release', 'placement')):
                    text(key.title()+': '+str(episode.get(key, 'PENDING')), margin+10, top-36-row*15, 9)
                text('Grip / recording: '+timestamp(episode.get('started_at'))+' | Pickup confirmed: '+timestamp(episode.get('pickup_confirmed_at')),
                     margin+10, top-147, 8)
                onset = episode.get('pickup_evidence', {})
                text('Pickup image: '+onset.get('status', 'not_observed')+' | Source: '+onset.get('source', 'no substitute image'),
                     margin+10, top-164, 8)
                text(episode.get('reason', ''), margin+10, top-184, 8, limit=usable-20)
                top -= 247
            text('Packet-body boundary evidence does not locate the physical mouth or prove hidden contents. '
                 'Landmark hand observations are shared with sealing; no additional hand model is run.', margin, 93, 8)
            canvas.showPage()
    canvas.save()
