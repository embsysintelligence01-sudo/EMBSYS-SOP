# Positive rubbing completion — 2 December 2026

The later [acid patch-change advisory](ACID_PATCH_CHANGE_ADVISORY.md) removes the
50% change rejection without modifying this baseline/departure flow.

This supersedes the contact-gap baseline trigger described in the earlier
post-rub notes. Recoverable source baseline: `backup/pre-positive-rub-end-20261202`.
The previous full purity regression passed 566 tests.

## Current production sequence

1. START begins acquisition and the existing recording buffer. During possible
   rubbing, contact observations continue even after mark segmentation completes.
   A detection gap, clear-looking stone, mask result or elapsed 0.3 seconds does
   not establish rubbing completion.
2. A known associated jewel, or the existing single provisional pickup candidate,
   must supply two distinct fresh detection observations with its box outside the
   stone. The existing less-than-5% jewel-box overlap criterion is reused. A held
   jewel can leave the stone without the entire hand leaving the testbed.
3. The first supported outside observation supplies the post-rub boundary; the
   second confirms it. Departure sampling uses the configured source-age budget
   (2.5 seconds) and rolling window (5 seconds), rather than imposing a new strict
   processing cadence. Repeated/stale sources do not count. No new inference runs.
4. After this event, an available stone-aligned comparison may be captured, even
   if the hand remains. It remains provisional until the relevant acid patch has
   a usable pre-acid comparison and application verification succeeds. Placement
   is retained as additional evidence, not a necessary full-hand-clear condition.
5. Retained comparisons and bounded recorded recovery must lie after the observed
   departure boundary and before the acid candidate. Missing pre-acid pixels never
   become a fabricated baseline. The acid model and recording continue without one.
6. If new jewellery contact is observed after departure but before confirmed acid,
   the comparison is invalidated, its image/provenance retained in history, and
   positive departure must be established again. Production baseline filenames
   include source timestamps to avoid overwriting these images. Existing validated
   retention/clip publication policies still apply at finalization.

The central baseline gate covers placement callbacks, confirmed-mask callbacks,
recorded recovery and old comparison paths. They cannot bypass departure. Confirmed
mask or baseline capture no longer closes production contact tracking. Confirmed
acid and cycle finalization retain their existing closure behavior.

Fresh outside observations also distinguish the associated jewel from a rubbed
mark that continues to produce gold/contact detections inside the stone. This
does not turn a provisional pickup association into a confirmed jewel identity.
Late contact results cannot invalidate a comparison after acid application has
already been confirmed and reaction recording has begun.

## Identity and uncertainty

Unrelated outside jewels and hand observations alone cannot satisfy departure.
The detector's current source timestamp and box are required; predicted positions
or a missing identity are not enough. A provisional pickup candidate may provide
departure observations while the recording assignment remains provisional; no ID
is promoted or invented. With no supported association, the rolling recording
continues and the comparison remains unavailable for automatic verification.

Developer diagnostics show `RUBBING END UNCONFIRMED — RECORDING CONTINUES`. LCD and
READY indications continue to describe operational surveillance only. Evidence
verification and workflow execution remain independent. The queue, session handoff,
classifier thresholds/preprocessing, PDF designs and model assets are unchanged.

## Temporary stone obstruction

A large detector-box change alone no longer proves relocation of established
precise geometry. Confirmation also requires the existing segmentation's rolling
corner consensus, a change in its location and comparable edge lengths. The new
`relocation_shape_tolerance` setting defaults to 0.15 relative edge-length change.
It governs relocation support, not detector confidence or acid verification.
Missing corners, box-only deformation and large contour stretching retain the
previous geometry/grip region with uncertainty. Genuine supported translation still
advances the revision and invalidates incompatible baseline alignment.

Physical rotation, camera scale changes or severe obstruction can remain uncertain;
this check does not certify arbitrary physical relocation or erase missing evidence.
The optional existing ArUco alignment remains disabled unless separately configured.

## Validation and remaining bench work

Tests cover continuous rubbing with missing contact observations, hidden/absent
jewels, unrelated jewellery, repeated/stale frames, partial box overlap, held-jewel
departure, slow fresh inference, provisional identities, all baseline entry gates,
continued contact tracking, resumed rubbing, immutable comparison history,
box/contour deformation, geometry recovery and genuine relocation. Existing
baseline/geometry tests were updated to require actual departure before capture;
geometry initialization alone no longer authorizes a comparison.

The deployment test report records full regression, source integrity, readiness,
linked handoff, RESET and publication checks. These are software/replay checks.
Physical acceptance remains pending: rub continuously with pauses and corner
occlusion, leave the stone while holding the jewel, place it back, resume rubbing,
apply acid immediately after departure, obscure the acid patch and move the stone.
Confirm frame-source times and uncertainty rather than treating a late display
update as a late source-frame capture. Closing/reopening the independent application
loads the change; do not terminate active recordings to reload code.

Software validation completed: **575 purity regression tests passed**. The final
focused baseline/departure/geometry/landmark run passed **56 tests**, including the
delayed-contact-after-application check. Source integrity, linked workflow replay,
RESET replay, operational readiness, stone controls and publication jobs passed.
Modified Python modules compiled and whitespace checks passed. No new physical
camera or appraiser session was performed as part of these checks.
