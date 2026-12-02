# Post-rubbing baseline capture — 1 December 2026

Current production behavior is superseded by
[positive rubbing completion](POSITIVE_RUBBING_COMPLETION.md): elapsed contact gaps
no longer start a baseline. The earlier implementation and its regression results
below are retained as migration history.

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

Initial post-rubbing software validation: **563 purity regression tests passed**; the focused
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

## Follow-up: unconfirmed contact and baseline replacement loop

The next physical attempt exposed an uncovered path: observed gold contact was
available while live rubbing remained unconfirmed. That attempt entered the older
comparison path, and mask/visibility callbacks alternated between an earlier mask
frame and progressively later comparison frames 313 times. The final selected
comparison already contained the patch later detected as acid. The local hand check
passed, but the verifier correctly rejected the unchanged patch and no classifier
result was produced.

Provisional capture now needs observed contact followed by the existing contact
gap, without requiring confirmed rubbing or a confirmed mark mask. This does not
promote rubbing verification. Candidate buffering also begins with that observed
contact. Every production baseline path now acquires the same lock, including the
older post-rub, placement and mask-source paths. Neither earlier mask callbacks nor
later whole-stone visibility callbacks may reset it. Only a successful existing
application-verification result may adopt a recovered pre-candidate comparison.
Repeated adoption of the same pixels/timestamp is idempotent, while refreshed hand
observations from verified recovery are retained.

The regression reproduces 313 attempted mask/visibility replacements and retains
one baseline. It also tests unconfirmed-contact capture, unchanged rubbing status,
permitted verified recovery, duplicate recovery and rejection of post-candidate
recovery. A diagnostic on the actual retained video measured 55.3% changed patch
pixels against the early post-contact frame, versus 0% against the late selected
frame, using the same retained geometry and existing pixel-change calculation.
That supports the baseline-contamination diagnosis; it is not a full application,
hand-visibility, classifier or physical-acceptance test. Raw footage and diagnostic
outputs remain outside Git. Historical session evidence is not rewritten.

The follow-up full purity regression passed **566 tests**. The focused run passed
**76 tests**, with **24 baseline/landmark tests** rerun after the final recovery
metadata check. Compilation and whitespace checks passed. Physical testing of the
new lock behavior remains pending; replay/diagnostic checks do not replace it.
