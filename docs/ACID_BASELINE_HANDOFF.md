# Acid evidence, baseline validation and material classification

This correction preserves the existing models, confidence thresholds, temporal
classifier preprocessing, PDF theme, image panels and video links.

Current production capture ordering is documented in
[PROVISIONAL_REFERENCE_FLOW.md](PROVISIONAL_REFERENCE_FLOW.md). Saving a
reference no longer waits for classification-validity checks described below.

## Operational behaviour

Recording continues through uncertain rubbing, hand obstruction and missing
baseline verification. A rubbed-mark detection is not required to retain
post-rubbing frames. Jewellery contact and fresh departure observations still
establish the production rubbing boundary; no missing-detection timeout invents
completion or identity.

An early possible-acid hit is retained with its existing detector provenance.
If it precedes baseline validation, subsequent post-rubbing frames are retained
in a separate, bounded twelve-frame proposal buffer. These proposals are not
valid baselines and never automatically enter classification.

Finalization can resolve transient detector noise only using actual recorder
frames: the candidate source and subsequent clear observations must contain no
visible patch, use known geometry and pass the existing regional interference
and hand-landmark checks. This is bounded to twelve frame checks. A visible
source patch, obstruction, missing source, missing landmarks or uncertain
geometry leaves the candidate unresolved. A patch that later disappears cannot
be dismissed by looking at a cleaning frame. Confirmed applications remain
protected regardless of a resolution entry.

An unresolved early candidate may still prevent a valid baseline and therefore
prevent a material prediction. Recording, acid crops and reporting continue;
the system must communicate that uncertainty rather than manufacture a result.

## Shared live/recovery baseline boundaries

`engines/purity/baseline_policy.py` supplies common timestamp checks. A production
baseline must belong to this activity, follow the observed rubbing boundary and
contact, use compatible geometry, and precede unresolved acid candidates and the
confirmed application. Resolution history is retained separately from original
detector observations.

Recorded recovery no longer assigns a baseline timestamp while leaving the live
baseline image absent. It submits its proposed timestamp to the monitor. The
monitor retains a valid existing baseline, or searches bounded original
post-rubbing/pre-acid recorder frames and validates geometry and hand visibility
against the acid region. Accepted original pixels, original timestamp, source,
landmark observation and alignment enter the existing baseline gate together.
Rejected proposals and the selected alternative are recorded in
`baseline_recovery_validation`. A recovered frame before observed rubbing
completion is not silently accepted. No new frame after application or cleaning
can replace the test's pre-acid reference.

The temporal baseline window also stops at the earliest unresolved candidate.
Classification is evaluated after recovery has updated the validated inputs.
Missing baseline, application region, frame sequences, reaction coverage and
classifier availability have separate `classification_blockers`.

## Consistent UI and PDF wording

The existing report and both purity interfaces use the same result wording.
For acid evidence without a validated baseline:

> Acid detected; gold/non-gold classification unavailable
>
> Baseline not validated

Raw candidates remain labelled unverified. A real gold/non-gold prediction keeps
its original model label and confidence. The acid column can show `DETECTED`
independently of the result column; unavailable predictions are amber. Diagnostic
transport includes the acid timestamp and classification blockers so the
standalone interface, controller viewer and PDF agree. An inactivity close
reason remains workflow history; late recovery prevents it from being displayed
as a current claim that acid was never observed.

Historical reports are not rewritten. A synthetic example produced with the
existing generator is available locally at
`outputs/baseline-status-example/report.pdf`; its evidence page was rendered
and visually checked for wrapping and panel preservation.

## Validation

`test_acid_baseline_handoff.py` covers actual recorder-frame adoption, landmark
validation, rubbed-mark independence, unresolved early candidates, transient
noise, cleaning protection, missing recorder frames, bounded proposal storage,
unchanged predictions and PDF wording. `test_purity_diagnostics.py` checks the
actual Qt table and viewer without constructing a camera worker.
Regression results are recorded in `PRODUCTION_TEST_RESULTS.md` and its JSON
companion. New physical bench sessions remain necessary; synthetic/replay tests
do not establish chemical correctness or guarantee a prediction for every test.
Final checks passed: 607 purity regression tests, 62 focused lifecycle/baseline
tests, four Qt diagnostics tests, two recorded-source ownership tests, linked
handoff replay, report-publication jobs and source/model integrity. The PDF
example was rendered and visually checked; no new live physical test is claimed.

Recoverable pre-change branch: `backup/pre-acid-baseline-handoff-20261202`.

## Validation while the operator application is open

Temporary-fixture cleanup tests explicitly isolate their process-presence probe;
the production rule refusing historical cleanup while a legacy app is live is
unchanged. Recorded engine-host validation uses a separate exclusive lock for
an existing regular replay file. Missing files, directories and `/dev` sources
cannot use this path. Live camera acquisition still uses the original camera
lock and external-owner checks. This lets replay validation run without stopping
or stealing acquisition from the operator's live session.
