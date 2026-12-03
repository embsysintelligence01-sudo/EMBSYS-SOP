# Nonblocking reference capture after jewellery contact

This production-flow correction addresses the coin sequence where an acid
candidate preceded observed jewel departure and prevented a reference from
being saved. It also covers hidden jewellery and detector source frames that
were not selected by the sampled recorder.

## Capture ordering

After a recording has observed jewellery contact with the stone:

1. Observed departure starts a frozen reference and the current acid interval.
2. Missing/under-hand tracking or unknown identity can instead start a
   provisional reference and the current acid interval. It does not establish
   rubbing completion, a new rubbing mark, clean stone or confirmed ownership.
3. A raw reference is saved even when precise stone geometry is unavailable.
   Its geometry status is explicit; acid candidates and recording continue.
4. Earlier detector hits and delayed callbacks whose source timestamps precede
   the reference remain audit observations. They cannot freeze the reference
   cutoff or become this interval's acid application event.
5. Post-reference candidates use the existing application verifier. The existing
   classifier still requires valid inputs. A provisional capture is not an
   automatic gold/non-gold prediction or a verified SOP pass.

Rubbing-mask detection, hand/glare checks and acid scores do not veto saving the
reference. Their consequences for classification validity remain separate.
Recording never stops merely because this reference is provisional. A bounded
twelve-frame provisional comparison buffer retains available pre-event frames
without silently replacing the original reference or feeding proposals directly
to the classifier.

Reference history retains the original image path and source timestamp. Once
there is a post-reference acid candidate, renewed contact cannot cause an
acid-covered or cleaned frame to replace it; alignment becomes review required.
Before any such candidate, resumed rubbing retains the old comparison in history
and starts a new interval. First-reference capture is locked against later
placement/mask callbacks.
If stone/camera geometry changes, the saved reference image remains preserved
and alignment is marked uncertain. A geometry change does not silently replace
that reference with a newer frame; classification validity remains independent.

## Source preservation and display

New visual anchors preserve the detector's actual input frame immediately,
using at most four working JPEG slots per activity. These slots are a bounded
unpublished cache; they never overwrite a previous activity's evidence. The
final report copies the chosen source into its ordinary evidence images. It
does not require a detector timestamp to coincide with a sampled video frame.
The original source timestamp and `PRESERVED_DETECTOR_INPUT` provenance remain
separate from the clip's actual timestamp sidecar.

The debug preview draws an amber detector-location outline with an unverified
candidate label. This is not an estimated/filled acid mask or chemical-boundary
measurement. The standalone and controller viewer identify provisional reference
capture explicitly. Nonblocking reference/mask events do not prematurely close
the worker's contact-observation gate. LCD/controller operational readiness and
camera ownership are unchanged.

## Validation and execution

`test_nonblocking_reference.py` reproduces the coin's candidate-before-departure
ordering, delayed detector callbacks, hidden/unknown jewellery, absent geometry,
frozen reference protection, recorder-sampling mismatch, continued worker contact
observation and mandatory review of provisional references. Existing affected
tests retain strict verification assertions while checking the new capture and
location-outline behaviour. Qt diagnostics are exercised without a camera.

The same monitor code runs in production, debug and independent normal purity
execution. Existing strict model-free verification helpers remain available to
regression harnesses. Detector/classifier models, inference confidence limits,
temporal preprocessing, PDF panel design and historical reports are unchanged.

Save and close an already-open application before reopening it to load this
code. New physical bench validation is still required; regression and replay
tests do not establish chemical correctness or guarantee every classification.
Common results are recorded in `PRODUCTION_TEST_RESULTS.md` and JSON.
Final checks passed: the 625-test purity regression run, the final 81-test
focused lifecycle/reference suite, Qt diagnostics, source/model integrity,
linked purity-to-sealing replay and report-publication jobs. The additional
geometry-freeze case and affected geometry tests passed together in a 34-test
targeted run. These are software/recorded-source checks, not physical acceptance.

Recoverable pre-change branch: `backup/pre-provisional-reference-20261203`.
