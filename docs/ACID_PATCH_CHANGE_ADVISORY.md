# Acid patch change is advisory — 2 December 2026

Recoverable source baseline: `backup/pre-acid-change-advisory-20261202`.

## Scope

The hard rejection in `AcidApplicationVerifier.observe` for fewer than five
changed pixels or a changed-patch fraction below 0.50 has been removed. These
measurements are retained as `patch_changed_fraction`, `patch_changed_pixels` and
`visible_patch_pixels`. They do not establish fresh chemical application.

Detector confidence, stone inclusion, baseline timing, baseline/patch obstruction,
glare/applicator interference, minimum visible patch and successive-frame patch
persistence checks remain active. Classifier models, preprocessing, confidence
thresholds, three-image input requirements and reaction coverage rules are unchanged.
Recording remains independent of patch confirmation. No baseline-free classifier
fallback or fabricated input image is introduced.

The existing application-verification field identifies detector plus visible-patch
persistence. It is distinct from the new `fresh_application_status=UNVERIFIED`.
Measurements and this status are saved in the manifest and freshness evidence.
The existing PDF issues section warns that fresh application was not independently
verified; its layouts, colours, images and video buttons are unchanged. An otherwise
valid model prediction remains available, while SOP evidence review remains
`REVIEW_REQUIRED` when fresh application is unverified or uncertain. Execution
completion does not imply evidence verification or loan approval.

A persistent old mark/residue that the detector labels acid may now pass the
remaining patch checks. This is an explicit consequence of separating detection
from freshness. Such observations retain freshness uncertainty and must not be
described as verified fresh applications.

## Baseline flow is unchanged

The positive jewel-departure flow in `POSITIVE_RUBBING_COMPLETION.md` is retained.
It still captures a post-rubbing comparison, freezes the candidate-time boundary,
rejects post-candidate comparison frames, and recovers only compatible pre-acid
recorded frames. Acid disappearance or cleaning does not authorize a replacement
baseline. All associated logic in `step`, `_contact`, `_baseline`,
`_first_acid_candidate`, `_buffer_baseline`, `_recover_baseline_frames` and
`_restore_missing_baseline` was checked against the previous commit using Python
syntax trees and is unchanged. The workflow changes only persist advisory metadata
and ensure that unverified freshness cannot be published as verified SOP evidence.

## Validation

Tests cover sub-50% change, zero change with explicit unverified freshness, normal
persistent patches, unavailable/obstructed baselines, post-candidate baseline
rejection, independent recording, delayed callbacks, live and recorded recovery,
preservation of model predictions and separate review status. Older assertions
expecting the removed change gate to reject unchanged patches were updated to the
new advisory contract; obstruction and baseline protections were retained.

A bounded replay used the actual retained failed recording, stored detector
observations, saved baseline, retained geometry and the saved successful negative
baseline-hand observation. The previous verifier remained unconfirmed with
`NO_NEW_PATCH_SINCE_BASELINE`; the updated verifier supported a persistent patch
at approximately 24.8% changed pixels with `fresh_application_status=UNVERIFIED`.
The baseline timestamp was identical. This is a verifier replay, not newly performed
physical surveillance, a full classifier run or chemical-freshness validation.
Raw footage and diagnostic outputs remain ignored outside Git; historical session
reports are not rewritten by this change.

See `PRODUCTION_TEST_RESULTS.md` for deployment regression results. Restart an
independent Jewel Guard application after saving its active session to load the
change. Controller-managed engine processes load it on their next launch.

Final validation: **577 purity regression tests passed**; source/model integrity,
linked workflow replay and publication jobs passed. RESET replay passed in the
preceding validation run. The focused verifier/baseline/departure run passed 71
tests and the final freshness/export/baseline/departure run passed 38 tests.
Modified Python files compiled and whitespace checks passed. Physical bench
acceptance and any new full temporal-classifier measurement remain pending.
