# Reference capture and classifier comparison repair — 3 December 2026

## Scope and recoverable baseline

Backup: `backup/pre-reference-promotion-20261203` (before this change).

The previous implementation could retain an early provisional reference after jewellery departure was subsequently observed. The temporal classifier correctly rejected that image as `BASELINE_BEFORE_RUBBING_END`, but live-confirmed acid did not invoke the recorded-frame validation handoff. Capturing more frames alone did not repair the classifier input.

## Operational flow

1. Continue recording through uncertain jewellery tracking and hand obstruction. Preserve the first provisional reference and its original timestamp as `initial_reference`.
2. Following observed jewellery departure, retain bounded candidate frames with original source timestamps, source geometry and asynchronous MediaPipe hand observations.
3. Select a separate comparison only when existing timing, geometry and regional visibility checks pass. Use ready hand results in the live path; never wait for hand inference or run recorded-frame scans on the acquisition loop. At an acid detection, check the relevant application region instead of requiring the whole stone to be unobstructed.
4. Keep early model hits in the audit. Pre-departure raw/candidate events do not become the new interval's cutoff; accepted acid onset remains a hard cutoff even if it precedes departure. Archive pending earlier verifier events when observed departure establishes the interval.
5. During finalization, run bounded recorded comparison recovery for live-confirmed acid as well as recovered acid, before creating the classification record. Sample up to twelve frames across the complete eligible interval, including late clear frames. Do not adopt post-acid or cleaning images.
6. Preserve original model inputs, temporal crop generation, thresholds and reaction coverage requirements. Generate a prediction only if those existing requirements pass. Missing inputs still produce unavailable classification with saved visual evidence.
7. Publish separate original-reference and validated-comparison provenance in the manifest. The existing PDF theme and evidence panels retain both images on an additional reference evidence page. The development UI distinguishes a validated comparison from a provisional capture. Neither status asserts fresh application or purity verification.

Renewed jewellery contact clears the selected comparison for the new interval while retaining prior images/history. Geometry invalidation prevents promotion. Production queue, session handoff, recording ownership and hardware commands are unchanged.

## Validation

`test_reference_promotion` covers:

- original image preservation and separate live comparison;
- pending landmark inference without waiting;
- final recovery for live-confirmed acid;
- pre-departure candidates and later real candidates;
- preservation of accepted early acid timestamps and candidates exactly at departure;
- rejected geometry and post-acid images;
- late clear frames after prolonged obstruction;
- live detector-to-patch confirmation and the complete recording/finalization/classifier path, with original/reference PDF content.

The full-path test uses synthetic frames and a stub classifier to verify routing into the unchanged classifier interface; it does not measure model accuracy. The timing sequence reproduces an early reference followed by continued contact, observed departure, later acid and a complete reaction. No historical session/report is modified.

Regression execution and recorded integration results are in `PRODUCTION_TEST_RESULTS.json`. A synthetic sample and rendered reference page are generated locally under `outputs/reference-flow-validation/` (ignored by Git; no customer data). Physical mini-PC/camera verification with actual rubbing and acid is still required. Existing operator processes are not restarted by this change; a new application launch is required to load updated Python modules.

### Final automated results

- Purity regression: 635 tests passed.
- Recording activity lifecycle: 91 tests passed, including all 10 new comparison-flow tests.
- Focused boundary/baseline regression: 45 tests passed.
- Purity diagnostics, source/model integrity, linked purity-to-sealing replay and report publication jobs: recorded in the centralized validation results.
- Synthetic reference evidence PDF rendered and visually inspected; the existing theme and panel style remain intact.

These are software/replay results, not a claim of physical acid or camera validation.
