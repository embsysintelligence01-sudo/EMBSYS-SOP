# Acid baseline timing correction

The baseline timing change preserves earlier comparison evidence when placement
notifications or acid inference arrive late. It does not add a fallback model,
change detector confidence, relax the changed-patch/persistence checks, or change
PDF designs. The same purity processing module serves controller and independent
execution.

Previously, a placement callback could replace an already captured baseline and
reset the application verifier, even after a candidate appeared. The first-candidate
calculation also excluded pending verification candidates before that placement.
Both paths could let a later wet image become the new comparison. In addition, retaining only the latest twelve
0.2-second samples discarded early post-rub frames during slow detector responses.

The corrected workflow:

- Retains an existing comparison and verifier if a requested replacement is at or
  after the first observed candidate's source timestamp. Rejected replacements are
  bounded to twenty audit entries in `baseline_rejections`.
- Keeps the verification-candidate cutoff across later placement events. Initial
  pre-placement model observations retain their existing advisory treatment, so
  dry-mark false positives do not poison a subsequent valid placement baseline.
  Detector hits remain provisional; they are not promoted to verified acid.
- Retains four early settled post-rub comparison images plus eight recent images,
  using the same twelve-image memory budget and 0.2-second sampling interval.
- Removes samples at or after a delayed candidate's source time. Further confirmed
  rubbing removes comparisons from the previous rubbing pass. A changed stone pose
  continues to invalidate the comparison buffer through the existing recovery path.
- Displays “Baseline captured — apply acid” while recording baseline context;
  there is no added baseline waiting timer. Existing two-second context collection
  still accepts early acid confirmation.

If the first available baseline is already too late, the existing verifier must
recover a usable earlier frame, or leave the application unverified. Initial model
false positives, occlusion, delayed detection, and insufficient visual change can
still prevent confirmation. This update does not promise a usable pre-application
view when the camera never recorded one.

Validation added five regression cases reproducing late baseline replacement,
forgotten pending verification candidates, loss of early buffer frames, resumed
rubbing, and post-candidate contamination of comparisons. All five failed before the fix
and passed afterward. Full purity regression and handoff/publication checks are
recorded in `PRODUCTION_TEST_RESULTS.md`.

A separate read-only replay of a locally saved acid-search clip used reconstructed
stone coordinates (the original live pose log was unavailable). It reproduced
`NO_NEW_PATCH_SINCE_BASELINE` with a pre-application comparison. The timing correction
therefore does not by itself resolve that clip's acid confirmation failure. The
changed-patch region/visual confirmation needs a separate investigation. Source
recordings, manifests, labels, predictions and historical reports were unchanged.
Physical bench validation of the timing change remains pending.

Original source remains recoverable from `backup/pre-production-20261128` and the
commit preceding this change. The checksum migration records the authorized
change to `engines/purity/workflow.py`.

Stop and finalize an active engine normally before relaunching it to load this
change. An idle controller whose engine process has exited will load the updated
module on its next START. No camera/controller restart is necessary merely to
change the browser page.

Final regression results on 30 November 2026: 524 purity tests passed, including
all five new timing cases; 4 headless handoff tests and 16 publication tests
passed; source/model integrity passed. The earlier compatibility failure was
resolved by retaining advisory treatment for initial pre-placement model hits
while preserving the cutoff of candidates already offered for verification.
Production acceptance checksums were refreshed after the successful checks.

The 1 December follow-up replaces the running engine’s baseline skin-colour
heuristic with landmark observations and adds bounded recorded-frame recovery
and explicit incomplete capture retention. See [landmark baselines](LANDMARK_BASELINES.md).
