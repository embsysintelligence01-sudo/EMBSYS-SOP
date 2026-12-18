"""Shared evidence wording; acid observation and material prediction are separate."""

def material_result_text(record, prediction_formatter=None):
    multi=record.get('multi_region')
    if multi and multi.get('mode')=='Multi-Region Logic':
        return (f"{multi['acid_application_count']} acid applications across {multi['rubbed_region_count']} rub regions\n"
                +multi['result_status'].replace('_',' '))
    prediction=record.get('prediction')
    if prediction:
        if prediction_formatter:return prediction_formatter(prediction)
        label={'gold_22k':'22K GOLD','non_gold':'NON-GOLD','invalid':'INVALID (acid model)'}.get(prediction['prediction'],prediction['prediction'])
        return f"{label} ({prediction['confidence']:.1%})"
    detected=record.get('acid_onset') is not None
    possible=record.get('possible_acid_first_at') is not None
    status='Acid detected' if detected else 'Acid candidate detected (unverified)' if possible else 'Acid not confirmed'
    blockers=record.get('classification_blockers') or []
    baseline=record.get('baseline_hand_check') or {}
    if any('BASELINE' in str(b) for b in blockers) or baseline.get('status')=='UNAVAILABLE_OR_OBSTRUCTED':
        detail='Baseline not validated'
    elif 'REACTION_INCOMPLETE' in blockers:detail='Reaction evidence incomplete'
    elif 'CLASSIFIER_UNAVAILABLE' in blockers:detail='Classification model unavailable'
    elif blockers:detail='Required classification inputs unavailable'
    else:detail='Required inputs not validated'
    return status+'; gold/non-gold classification unavailable\n'+detail
