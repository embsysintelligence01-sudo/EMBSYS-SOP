# Production stone initialization and recording trigger

Implemented incrementally on `integration/production-controller-20261128`.
Recoverable baseline: `backup/pre-stone-geometry-20261201` (the complete source
before this refactor). Before modification, 77 stone/model/trigger/recovery tests
passed with the existing provisioned regression assets. No model binaries,
customer evidence, private calibration or environments were moved or deleted.

## Responsibility boundaries

The running purity engine uses one processing pipeline in production, debug and
independent development execution. `StoneGeometryManager` owns model localization
and geometry history. It does not own jewellery identities or SOP verification.
The old `StonePose.update`/`StoneRecordingArea` initializer remains available for
historical comparison and experiment tests; normal `ContinuousMonitor.run`
activates the new manager in every execution mode.

| State | Meaning |
|---|---|
| Localization | Fresh model observations support a position, or localization is pending. |
| Geometry | Independently reports validated model corners, bounds only, or unavailable geometry. |
| Visibility | Timestamped landmark observation: obstruction, no observed overlap, no hand observed, stale or unknown. |
| Grip availability | Current model localization, retained geometry, calibrated provisional zone, or unavailable. |
| Hand runtime | Initializing, available, or failed; independent from stone visibility. |
| Recording | Actual persisted-frame watermark; acquisition and recording begin with engine session startup. |
| Identity | Existing ARMING/LOCKED state and actual historical IDs; never synthesized from an anonymous grip. |
| Evidence | Rubbing, baseline, possible acid, verified application and prediction remain separate checks. |

A visible stone, captured photograph, available grip region and verified SOP are
four different facts. No visibility result is required merely to preserve a
possible-activity recording. Missing baseline or uncertain identity does not
become successful verification.

## Rolling localization and persistent geometry

The stone watcher reuses its existing INT8 OpenVINO stone prediction. It now
exposes the segmentation polygon/corners, source timestamp and confidence from
that same inference. Neural inputs, confidence threshold (0.20), output decoding
and model paths are unchanged. No additional segmentation model is loaded.

Default policy in `configs/stone_geometry.json`:

| Parameter | Default |
|---|---:|
| Required reliable observations / rolling observations | 3 / 5 |
| Rolling time window | 5 seconds |
| Maximum source-frame age | 2.5 seconds |
| Minimum bounding-box IoU | 0.65 |
| Relative centre tolerance | 0.08 of mean stone diagonal |
| Minimum relative area ratio | 0.70 |
| Hand obstruction padding | 0.08 of palm scale |
| Stone-region obstruction threshold | 0.08 |
| Landmark freshness | 0.65 seconds |
| Surface sampling interval | 0.3 seconds |
| Sparse grip observation budget | 2.5 seconds |
| ArUco support | Off until calibrated/validated |

Saved grip margins remain configurable; the default when no saved value exists
is 25% on each side. There is no six-pixel or uninterrupted half-second requirement
for production grip-region initialization. Repeated/out-of-order source frames
and expired results cannot count as new observations. One missed detection does
not erase all progress. Established geometry survives temporary obstruction,
misses and processing delay; its age and uncertainty remain visible in the audit.

Bounds alone can support provisional recording. Precise corners require
consistent existing-model segmentation observations, not an inferred rectangle
from hand/skin colours. Surface obstruction suppresses unsupported *relocation*
updates without preventing initial model-bounds localization.

A robust consensus outside the existing geometry advances the geometry revision.
Uncovering previously partial localization is recorded as refinement, not falsely
reported as physical relocation. Initial/refined geometry can support subsequent
valid evidence within an already provisional capture. A confirmed change to
previously established alignment invalidates the affected baseline, reference
and pose history while recording continues. Earlier alignment is retained as
uncertain audit history, not reused to create a verified result.

Fallback priority is reliable model localization/geometry, retained validated
geometry during temporary loss, then a calibrated working zone. Model bounds
without precise corners are explicitly provisional. A calibrated zone never
creates verified four-corner geometry or a classifier baseline by itself.
Automatically generated placement rectangles are not silently promoted to saved
calibration. Calibration must match the camera resolution and position.

## Landmarks and visibility

Production initialization bypasses the old HSV/dark-outline `StonePose.update`
gate. The production clearance API in `rubbing.py` explicitly requires landmark
observations. Palm geometry and padded finger segments approximate obstruction
against the relevant region. Gold pixels do not become a hand because of colour.

The existing bounded IMAGE-mode HandLandmarker service also handles these checks;
there is no second surface hand-model instance. The grip tracker's existing
VIDEO-mode model remains responsible for grip gestures. IMAGE mode is necessary
for immutable historical frames because VIDEO mode requires monotonically
ordered timestamps. Its worker remains bounded to one running and one queued
job. No new camera connection is opened.

Unknown, failed, missing and stale observations are never labelled clear. A
successful negative inference is recorded as `NO_HAND_OBSERVED`, with an explicit
limitation that absence of landmarks is not proof of an empty/clean surface.
Available frames can be retained as comparison candidates, but independent patch,
visibility and temporal evidence checks still decide verification.

The optional ArUco path reuses `engines/sealing/aruco_reference.py` in the bounded
image worker. Its existing marker identity, homography and planar trust checks
are retained. A trusted within-session camera shift invalidates old geometry,
transforms the provisional calibrated zone and records positional uncertainty
on historical jewel IDs. It does not create replacement IDs. Marker loss does
not erase the recording buffer. This option remains disabled by default; no
cross-engine/private calibration is assumed compatible. The marker reference is
acquired within the activity, so repositioning the camera between activities
requires checking/recalibrating the saved working zone.

## Independent recording and acid evidence

The existing frame journal and recording pre-roll remain active independently of
stone surface verification. Grip observations use current or retained localization
and can use the calibrated zone provisionally. Existing pickup ownership, home
observations, duplicate-cycle latches and ID recovery rules remain in place.

During ARMING, a qualifying grip **plus actual jewellery-model pixels in the
working region** can preserve an anonymous possible-activity cycle. A hand alone
cannot qualify. The cycle has no fabricated ID and cannot acquire an identity
merely because the batch initializes later. Normal ownership proof is still needed.

CPU processing gaps can preserve a possible grip window only within the configured
budget **and when actual recording remained continuous**. Such a capture is
provisional and marked `SPARSE_OBSERVATIONS`; a camera gap still breaks that
continuity. Repeated hand source timestamps cannot accumulate a hold. The ordinary
half-second grip hold is retained; it is no longer a stone-localization gate.

Acid detection continues over available stone bounds even if no precise baseline
exists. Candidate detections are recorded as `POSSIBLE_ONLY`, not verified fresh
acid. Candidate reaction footage is retained, with a minimum five-second candidate
observation opportunity before automatic inactivity finalization where possible.
STOP or a supported next-jewel transition still preserves available incomplete
footage rather than inventing a complete reaction.

Clean pre-candidate frames are collected using the existing bounded hand-checked
buffer and recorded-frame recovery. Old residue is not automatically declared a
new application. The existing changed-patch, persistence, coverage and classifier
input requirements remain. Temporal classification and complete training export
require genuine usable baseline/application/reaction images; no missing stage is
synthesized and no baseline-free fallback model is introduced.

When localization, visibility or alignment is inadequate, footage and uncertainty
remain available under the existing `pending_review/incomplete` organization.

## Readiness and diagnostics

The LCD remains operational-only: queued instructions, initialization, limited
monitoring, ready, stopping and finalization. It does not display stone/acid AI
verification results. Green readiness is not asserted merely on camera connection.

An acquired frame, real tracking-processing progress, monitor progress and a
recent **written** journal frame support degraded surveillance while visual setup
or identities remain incomplete. Full READY still follows actual initialized
identities/models and active recording. No stone corner/colour gate or fixed
geometry timer controls acquisition. Camera/recording failures cannot count as
operational recording.

The existing PyQt interfaces now display localization, geometry, visibility,
grip source and recording state separately. Provisional grip outlines are labelled.
The production browser remains queue/report management only; no debugging feed,
AI overlays or extra physical control buttons were added.

`<session>/stone_state.json` is a bounded background-published technical snapshot
and survives final compaction. Per-cycle manifests retain initial/latest geometry,
source timestamps, confidence, revision, candidate acid events and invalidated
alignment. Later cycle geometry events are not attributed to an already finished
cycle. Old reports and evidence are not rewritten by this update.

## HSV heuristic audit

| Location | Role and decision |
|---|---|
| `rubbing.clear_surface` | Production path uses landmarks. Legacy still-photo/experimental callers retain their original 8% colour check for compatibility. |
| `workflow.StonePose.update` | Legacy comparator only; production manager does not call this HSV/dark-rectangle initializer. |
| `workflow.surface_covered` | Existing reaction/recovery visibility heuristic, not grip initialization. Retained pending separate verification validation. |
| `acid_application.baseline_roi_interference` | Production baseline callback uses actual saved-frame landmarks. Legacy model-free checks remain for reference tests. |
| `acid_application.acid_roi_interference` | Existing current-candidate hand/glare/tool verification; unchanged. |
| `acid_area` | Existing visible footprint estimation/verification colour filters; unchanged. |
| `recorded_analysis` | Existing backup evidence verification includes legacy clearance/colour checks. May still return REVIEW_REQUIRED; it does not gate acquisition or grip availability. |
| `box_trigger.home_view` | Gold-mask-first and relative white-bench checks support pickup ownership; preserved. |
| Tracking/gold fractions/identity descriptors | Existing colour-based jewel filtering/features preserved; no retraining or ID algorithm change. |
| pH modules | Intentional indicator-colour analysis, preserved. |

This refactor does not claim every colour heuristic is replaced. Removing unrelated
verification filters without validation could introduce false SOP results.

## Validation and measured limits

See `STONE_INITIALIZATION_VALIDATION.json` for sanitized aggregate measurements and
`PRODUCTION_TEST_RESULTS.md` for regression results. Raw clips, images, per-frame
observations, generated reports and private calibration stay outside Git.

| Same retained input | Old initializer | New initializer |
|---|---:|---:|
| 32 retained camera frames: first grip availability | 1.03 s | 0.33 s |
| Same fragment: grip availability | 81.3% | 93.8% |
| 30 sampled frames from an actual recorded rubbing clip: first grip availability | Not reached | 0.82 s |
| Same video fragment: grip availability | 0% | 90% |

These are cold-initializer comparisons on retained fragments, not a replay of every
state in the original live activity. They are not proof of correct physical contact
or chemical application. The recorded-video validator used approximately 744 MiB
peak RSS, 18.5 seconds wall time and 22.7 CPU seconds; mean stone prediction time
was 0.190 seconds in that local offline workload. These are validation-process
measurements, not guaranteed production FPS or RAM limits.

Twenty-seven synthetic parameter combinations evaluated 2/3/4 observations,
relative tolerances 0.04/0.08/0.12 and IoU 0.55/0.65/0.75. The default remains the
explicit configurable 3-of-5 starting policy; no automatic production tuning occurs.
Labelled controls produced one expected jewellery/grip capture, zero captures in
four negative conditions, no duplicate event, recovery in both recoverable baseline
cases and no recovery in either missing/post-candidate-only case. Physical false/
missed-trigger rates and baseline recovery rates remain unmeasured without
independent action/application labels. Do not extrapolate the tiny synthetic rates.

The software regression covers missed/stale/repeated observations, resolution-
relative jitter, geometry refinement, genuine movement, unavailable hand results,
gold-colour false rejection, calibrated fallback, unknown identity, sparse processing,
camera discontinuity and classification without a baseline. Linked workflow, RESET,
readiness and report-publication replays preserve existing identities and evidence.
Physical bench acceptance remains pending.

The final full purity regression passed **554 tests**, including **21 new stone
initialization tests**. Operational readiness passed **10 tests**; source/model
integrity, linked handoff, RESET and background report-publication validation also
passed. The final focused rerun of the 21 stone tests and 10 readiness tests passed,
and modified Python modules compiled successfully. The acceptance manifest records
software integration only; it does not grant physical bench acceptance.

## Run and validate

Existing launch commands remain unchanged. Use the installed controller, or launch
one controller from the repository (never start a second on the same runtime):

```bash
python3 main.py --mode production --hardware virtual
# Or:
python3 main.py --mode debug --hardware virtual
# Separate desktop terminal when needed:
python3 ui/virtual_panel.py
```

Independent testing, after the active production camera owner finishes:

```bash
./development/run_engine.sh purity
```

Use the existing standalone **Draw stone** or **Draw test position ROI** controls
to configure a genuine working zone when needed. A zone is provisional localization,
not a verified chemical/stone alignment. Do not confuse the automatically displayed
placement box with saved calibration. Keep existing camera ROI/resolution/exposure
and anti-flicker settings; none are changed by this refactor.

```bash
runtime/environments/controller/bin/python deployment/validate.py --checks stone-initialization-controls,operational-readiness,purity-regression,source-model-integrity,headless-handoff,linked-replay,reset-replay,publication-jobs
runtime/environments/purity/bin/python deployment/validate_stone_initialization.py
# Optional local saved footage; outputs remain ignored:
runtime/environments/purity/bin/python deployment/validate_stone_initialization.py --session /path/to/session-or-video.avi --output outputs/local-stone-validation.json
```

The existing provisioned regression assets and engine model environments are required.
For direct engine unit commands set `EMBSYS_REGRESSION_ASSETS` to
`runtime/regression-assets`; the validation runner sets it automatically.

## Pending physical acceptance

Repeat and label these trials before treating measured software behavior as physical
production acceptance: known gold near skin-colour ranges; corners covered; complete
stone cover at startup with/without a calibrated zone; glare/reflections; repeated
bbox jitter; CPU delays; detector interruption; actual relocation/rotation; immediate
rubbing after START; missing baseline; residual acid; and consecutive jewellery tests.
Record first acquired/written frame, first grip region, grip action time, recording
start/pre-roll, geometry revision/recovery time, baseline recovery and review status.
Use independent action labels to count misses and false captures.

If the stone is completely hidden before any reliable localization and no calibrated
zone exists, its location cannot be guessed. The session recording buffer remains
available, but no precise stone region/verified alignment is claimed. Landmarks can
miss hands; a single planar marker cannot establish every 3D camera/stone motion;
and symmetric stone rotation after complete occlusion is not proved by four corners.
Delays beyond freshness/window budgets cannot count as fresh observations. A baseline
never seen by the camera cannot be recovered. These cases retain uncertainty and
incomplete evidence rather than forcing successful verification.
