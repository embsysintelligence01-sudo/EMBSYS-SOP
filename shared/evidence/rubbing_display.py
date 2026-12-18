"""Select display evidence without promoting diagnostic photos."""
from pathlib import Path


def rubbing_contact(record):
    path = record.get('rub_image')
    if record.get('rubbing_verified'):
        if path and Path(path).stem == 'contact_not_visible':
            path = None
        return path, record.get('rub_source_timestamp', record.get('rub_timestamp')), (
            record.get('rubbing_contact_reason') or 'Rubbing motion verified'), True
    if record.get('pickup_image'):
        return (record['pickup_image'], record.get('pickup_image_timestamp'),
                'Grip trigger captured — Rubbing unverified', False)
    return None, None, 'Rubbing contact not captured', False


def rubbed_mark(record):
    if record.get('mask_evidence_status') == 'VERIFIED':
        return (record.get('mask_image'), record.get('mask_timestamp'),
                record.get('mask_reason') or 'New rubbed mark verified', True)
    if record.get('clear_stone_image'):
        return (record['clear_stone_image'], record.get('clear_stone_timestamp'),
                'Hand-clear stone fallback — Rubbed mark not confirmed', False)
    return None, None, 'Rubbed mark not confirmed', False
