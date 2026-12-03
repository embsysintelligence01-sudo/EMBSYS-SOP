# Acid pictures and reaction snapshots without a validated baseline

The purity report now preserves visual acid evidence independently of baseline
validation and gold/non-gold classification. Existing models, inference
thresholds, baseline eligibility, classifier preprocessing, jewel ownership,
verification rules and report panel design are preserved.

## Capture and publication

The existing acid detector supplies the source timestamp, bounding box and
confidence. A bounded list retains up to four visual anchors without copying
full camera frames or running extra inference. Repeated hits at the same region
do not continually refresh an activity's recording deadline. A new region or
observed post-rubbing phase can protect a five-second recording window, with at
most four such extensions per activity. Explicit STOP still saves partial work.

New detector callbacks preserve the actual input frame in a bounded four-slot
working cache. Finalization uses that preserved source at its original timestamp;
an exact matching recorder sample remains the fallback. It never substitutes a
nearby frame while retaining another frame's detection timestamp. It
saves an annotated location image, a separate unannotated source image, an
initial crop and the latest available crop at or before source time plus five
seconds. Crops use the existing 45% detector-box padding in a fixed camera
region. Their alignment, obstruction and chemical meaning are explicitly
unverified; a snapshot is not a validated temporal-classifier input.

The actual source timestamps, observed interval, detector confidence, source
box, fixed-region alignment and complete-target/partial-window status are
stored in `acid_visual_evidence`. The reaction clip uses the existing recorder
and timestamp sidecar, including available pre-roll. The existing PDF video
buttons continue to link to it. If the exact source frame is missing, the
system records that error instead of drawing its box on a different frame.

Neither a missing baseline nor candidate rejection suppresses the visual
record. A resolved detector candidate retains its resolution status in the
audit. Existing populated acid/reaction images and predictions are preserved.
The fallback also runs after a verification/save exception where recorder
frames remain available.

## Existing PDF panels

Panel 03 shows the acid-location image and `DETECTED - UNVERIFIED` for raw
candidates. Panel 04 shows the initial and final available crops, their actual
timestamps and observed interval out of five seconds requested. The caption
does not call this interval "usable" or verified reaction evidence. Early STOP
or missing footage produces a partial window, never a fabricated five seconds.

The header still distinguishes the material result:

> Acid candidate detected (unverified); gold/non-gold classification unavailable
>
> Baseline not validated

The acid-capture summary includes saved candidate pictures; it does not imply
successful application verification or classification. Colours, image panels,
fonts and layout are retained. Baseline, `acid_onset`, reaction verification,
model prediction and SOP verification statuses are not promoted by this path.

Historical PDFs are not rewritten. New sessions must load the updated code.

## Validation

`test_acid_visual_evidence.py` covers baseline-free pictures/video, exact source
provenance, candidate rejection, verification exceptions, partial recordings,
preserved predictions, bounded recording extensions, missing sources and the
existing PDF panels/playback link. These tests require no camera or classifier.
The common regression results are in `PRODUCTION_TEST_RESULTS.md` and JSON.
Final validation passed: 615 purity regression tests, 70 focused lifecycle and
baseline tests, Qt diagnostics, source/model integrity and publication jobs.
No new physical camera/jewellery validation is claimed.

A synthetic recorded-frame example is available locally at
`outputs/acid-candidate-example/report.pdf`, with its actual linked clip and
assets in the same directory. The evidence page was rendered and visually
checked. This synthetic example does not constitute a physical jewellery test.

Recoverable baseline: `backup/pre-acid-visual-evidence-20261202`.
