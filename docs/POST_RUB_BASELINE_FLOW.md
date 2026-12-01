# Post-rubbing baseline capture — 1 December 2026

The purity flow now retains the first comparison after observed jewellery contact
ends, using the existing 0.3-second contact-gap/buffer policy. This is an observed
pause, not a claim that physical rubbing completion or chemical cleanliness has
been proved. A hand remaining over a corner or over the stone does not stop
acquisition, the frame journal, possible-activity recording or candidate capture.

The comparison is captured before waiting for whole-stone clearance, jewel-return
debounce or completion of new-mark segmentation. The existing rubbing evidence
still determines whether contact/rubbing is verified. Source timestamps for the
last observed contact, post-rub capture and first subsequent acid candidate are
retained in the manifest.

Raw acid-model hits during observed jewellery contact remain possible detections
in the audit. They cannot alone establish the first post-rub application cutoff.
Candidates already offered to the application verifier are never forgotten.
Once a source-frame candidate inside the stone occurs after contact, its timestamp
freezes the baseline boundary, including when detector results arrive late or
bounded event histories roll over. The existing detector threshold and stone
inclusion test are unchanged. Source detections outside the stone remain audited
but do not freeze stone comparisons.

Both an initial and a replacement baseline must precede the candidate cutoff.
Clearing a baseline after a geometry change no longer permits a later wet/cleaned
frame to be displayed as its replacement. Retained comparison candidates use the
existing twelve-image memory bound and early-anchor/recent-frame policy.

Hand landmarks assess the eventual acid region independently. An obstructed
comparison is a candidate, not a verified baseline. The application verifier can
select an earlier retained frame whose relevant patch is usable even when another
part of the stone is obstructed. Missing/failed hand observations do not prove
clearance. Current patch, tool, glare, persistence and reaction checks remain active.
Late placement/mask callbacks and whole-stone visibility updates cannot overwrite
that first comparison merely because a later frame appears clearer. Replacement
selection remains tied to the eventual acid patch and pre-candidate timestamps.

If no initial baseline was captured before the cutoff, background finalization can
now bootstrap comparison processing directly from real recorded post-rub frames.
The bounded existing recovery scan requires pre-candidate timestamps, recorded
source pixels, compatible geometry and the existing landmark checks. It then uses
the existing application verifier; it does not introduce a classifier fallback.
Recovery does not open a camera or block live acquisition of the next activity.
Recovered evidence may be published after application or STOP, but its baseline
timestamp remains the original recorded pre-acid source time, not publication time.

Confirmed incompatible stone/camera movement still invalidates alignment. This
change does not force a result for such a cycle or declare hand-covered pixels
usable. Missing pre-acid footage, an obscured acid patch and uncertain geometry
remain incomplete/review-required. Historical sessions are not rewritten.

Regression coverage includes capture with unknown whole-stone visibility,
rubbing-period model hits, post-rub candidates, late initial/replacement frames,
real frame-journal recovery and rejection of post-acid-only footage. The deployment
test report records the full purity, source-integrity, handoff and publication
reruns. No models, classifier preprocessing, classification thresholds, tracking,
report templates or session handoff rules are changed. Physical bench acceptance
for the revised timing remains pending.

Final software validation: **563 purity regression tests passed**; the focused
baseline/landmark/geometry run passed **44 tests**, and the final baseline rerun
passed **12 tests**. Source/model integrity, linked workflow replay, stone
initialization controls and the background publication suite passed. Python
compilation and whitespace checks passed. These are software results, not a
claim of a newly performed physical acid-application trial.

One historical regression expected an unconfirmed pre-placement model hit to be
discarded and a later frame accepted as the baseline. It now asserts that this
case stays unverified rather than assuming the earlier detection was false. A
separate observed-contact test verifies that hits actually recorded during rubbing
do not poison subsequent comparisons. This distinction is part of the requested
flow correction, not a detector confidence-threshold change.

Reopen an independent Jewel Guard application to load the change. Controller-managed
activities load it in their next engine process; do not interrupt an active recording
just to reload code. The developer comparison preview is provisional until its
local verification succeeds; LCD instructions remain operational only.
