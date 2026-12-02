# Purity recording activity lifecycle — 2 December 2026

## Behaviour

The existing session journal and pre-roll remain active independently of final
jewel ownership. A grip/pickup opens an activity with its own recording token.
An unresolved identity does not erase that activity or its video. A matching
late ownership confirmation attaches to the existing activity, without starting
another test. Historical identities and completed-jewel duplicate rules remain.

The standalone purity UI and controller diagnostics show a separate recording
caption, including the activity token and confirmed, candidate or unresolved
ownership. `RECORDING` and `BUFFER RECORDING` require a recent persisted journal
frame (at most 2.5 seconds old). Otherwise the caption says
`RECORDER PENDING / STALLED`. Processing and saved states are separate; an old
background completion cannot replace a newer activity's recording caption.
Saved means evidence was archived, not that rubbing or acid was verified.
The per-jewel table continues to distinguish confirmed and provisional ownership;
the separate caption also represents activities with no candidate jewel row.

## Departure and next pickup

When fresh global tracking is unavailable, the existing gold masks can support
provisional geometric continuity for one recording. This is not a new jewel ID
and does not run another inference pipeline. It starts at observed stone contact,
uses recent existing hand-grip observations where available, and rejects ambiguous
or stale observations. Two distinct fresh observations outside the stone can
establish provisional departure. Missing detections or hands alone cannot.

The local association uses box IoU of at least 0.1 or centre displacement within
half the stone diagonal. A single recent pinched hand restricts candidates to
0.6 stone diagonals from the grip. Near-equal scores (difference below 0.15)
remain ambiguous. A gap longer than 2.5 seconds cannot establish object continuity.
These are documented provisional association rules, not changed model thresholds.
Provisional departure and uncertain ownership force review-required audit status.

After positive departure, an observed stable placement can rearm pickup even if
the jewellery is not returned to its original home. It requires the corresponding
activity/pickup token, a functioning hand runtime, no recent held grip, and one
visible matching gold mask. Placement uses IoU at least 0.3 with the departure
box, the existing 15-pixel stability tolerance and 0.8-second placement interval.
Repeated source frames, missing masks or ambiguous placement cannot rearm it.
The existing original-home rearming path remains available.

### Follow-up: unassigned inactivity timeout

A subsequent physical session exposed a remaining deadlock: a provisional
recording ended on inactivity without verified departure. The earlier placement
rearming path required departure evidence, while the legacy rearming path
required all historical homes to contain gold. Moved jewellery could therefore
leave an old pickup latched after its activity had finalized.

The trigger now also separates grip episodes from SOP completion. With the
existing hand runtime operational, fresh bed-gold detections, no recent held
grip and no selected-hand landmarks in the work area, an observed quiet interval
of at least the existing 0.8 seconds rearms the next grip. Repeated hand source
timestamps, stale detections, absent gold and hand-runtime errors do not qualify.
Missing hand detections alone are insufficient: the working hand must be
observed outside the region, or every eligible tracked jewel must have fresh
actual gold pixels visible outside it. Other stationary jewels cannot mask an
unobserved active grip. The audit records which positive support was available.
The resulting audit event explicitly marks jewel return and identity as
unverified. It establishes neither rubbing completion nor a baseline. The next
pickup must independently pass the existing pickup/grip window.

Between grip episodes, trigger homes can follow a resting jewel to a new
position only when fresh detections share the track's actual gold mask and a
unique existing gallery answer agrees with that ID at confidence at least 0.6.
The existing 15-pixel stability tolerance and 0.8-second observation window
apply. Position-only or uncertain matches cannot rewrite homes or tracking IDs.
`stone_state.json` now includes bounded pickup-trigger diagnostics: pickup token,
candidate IDs, hand state, home views and last release event.

`test_pickup_episode_recovery.py` reproduces the unassigned, unrestored-home
failure and follows it through rearming, gallery-supported resting-home refresh
and exactly one subsequent pickup. The reproduction fails against the preceding
trigger implementation and passes with this correction. Negative tests cover
continuous/obscured grips, failed hands, missing/stale gold, repeated timestamps
and unsupported gallery matches. This is a deterministic replay of the failure
conditions; it is not a claim of running a new physical camera test.
Follow-up validation passed: the 596-test purity regression run, the final
53-test focused lifecycle/baseline/contact suite (including the additional
hand-miss safeguards), Qt diagnostics, source/model integrity, linked handoff
replay and reset replay. Results are recorded in the common test-results files.
The pre-fix baseline is available as `backup/pre-pickup-latch-fix-20261202`.

A later ambiguous pickup can open a new activity only with observed release of
the preceding pickup. The same confirmed jewel picked up again before acid
extends its existing activity. Multiple hands no longer permanently prohibit
later gallery recovery: the existing 0.6 gallery confidence and ownership checks
remain, with three distinct fresh agreeing arrivals required. No home-only
ownership inference is added for multiple hands.

## Baseline and acid boundaries

Production contact observations stay open during mask checking, baseline and
acid-search phases, closing on actual acid application or activity finalization.
The legacy path retains its prior phase-based closure behaviour.
The post-rubbing baseline concept is unchanged: positive departure precedes
baseline selection, resumed contact invalidates the comparison, and the acid
candidate boundary prevents later cleaning frames from replacing the baseline.
The UI no longer announces baseline capture merely because mask checking ran.
The preceding advisory-only acid patch-change change remains in place.
Classifier inputs, model preprocessing, rubbing verification, PDF layouts,
session handoff and camera ownership are unchanged.

## Validation and limitations

`test_activity_lifecycle.py` covers provisional departure, stale global tracks,
ambiguity, repeated frames, hand-based association, real writer status, stable
placement rearming, separate ambiguous trips, multiple-hand identity recovery
and the production worker contact gate. `test_purity_diagnostics.py` exercises
the recording caption in the actual Qt viewer without opening a camera.
Full regression and controller/replay results are recorded in
[PRODUCTION_TEST_RESULTS.md](PRODUCTION_TEST_RESULTS.md).
Final automated validation passed: 591 purity regression tests and 46 focused
activity/baseline/contact tests, plus the Qt diagnostics, controller API,
linked handoff replay, reset replay, publication jobs and source/model integrity.
The focused suite includes reacquisition after a long inference gap and an
archive-write failure that must remain visible rather than displaying `SAVED`.

Backup before this change: `backup/pre-activity-lifecycle-20261202`.
These checks do not constitute physical bench validation. Full occlusion,
ambiguous masks or long inference gaps can still leave departure unconfirmed;
recording continues and uncertainty must remain visible. Validate the new
association rules with live successive-jewel sessions before treating the
change as physically accepted. Stop and save an existing standalone session,
then reopen the purity application to load the updated code.
