# Landmark-based acid baselines and incomplete evidence

The running purity engine now uses the existing MediaPipe HandLandmarker asset
for baseline hand obstruction. Gold-coloured pixels are no longer treated as
skin for this check. Other detector, glare, current-frame interference,
changed-patch, persistence, tracking and classifier rules remain unchanged.
PDF templates are unchanged.

The hand model evaluates the actual frame being assessed. Its palm/finger hull
is mapped to the stone coordinates and compared with the acid candidate's
region. The existing 20% overlap limit is applied to hand geometry rather than
HSV skin pixels. A hull is conservative geometry, not a pixel-perfect hand mask.

The image-mode checker is lazy and reused across all jewels within the purity
activity. Historical images cannot be passed to the grip tracker's VIDEO-mode
instance, which requires monotonic timestamps; therefore this checker uses one
separate IMAGE-mode instance of the same model asset. It has one worker and at
most two submitted jobs. It opens no camera and does not duplicate the tracking
or acid detection pipeline. Camera recording continues while checks are pending.
The worker releases its model after finalization. Deferred finalization serializes
completed observations rather than futures or callbacks.

Missing jobs, failed inference, invalid landmarks and unavailable model assets
are explicitly unavailable/pending, not clear. A successful inference returning
zero hands is recorded as **NO_HAND_OBSERVED**, separately from errors. This
negative model observation can support comparison but does not prove the bed
empty or guarantee that a hand was not missed. The existing independent evidence
checks remain in force. Landmark false negatives and conservative hull overlaps
remain limitations requiring bench testing.

Before the first acid candidate, the workflow can replace an obstructed baseline
with an actual buffered image on which no hand overlaps the stone. Once a
candidate is observed, later images cannot replace the baseline. The verifier
may recover an earlier frame from the bounded buffer or recorded images. Recorded
recovery inspects at most twelve frames before the first candidate's source
timestamp (with the existing 0.25-second margin). It uses post-rub observations;
unconfirmed rubbing cannot select frames before the post-rub comparison began.
Successful recovery records the source timestamp and the selected hand observation.
A detector's first candidate is not proof of the physical application time.

The diagnostic UI distinguishes a baseline frame being captured from a usable
comparison being available. It requests a visible stone while a frame is obstructed
or checking is pending. Neither the virtual LCD nor browser displays these AI
verification results.

The temporal MobileNet still receives genuine baseline, application and reaction
frames. Classification and complete dataset export remain unavailable if the
required evidence is missing. No reaction frames are duplicated as fake baselines,
no GOLD label is substituted, and no fallback classifier is added.

Incomplete captures now have an explicit preserved location:

```
<session>/pending_review/incomplete/<test ID>/
    evidence.json
    README.txt
    baseline_start.jpg          # when available
    pickup_rubbing_return.avi   # when available
    acid_search.avi             # when available
```

Only explicit available evidence files are copied, duplicate clip references are
stored once, and the folder is published atomically before cleanup. Failed copies
retain originals and prevent compaction from deleting them. `training_eligible`
is false and prediction remains null. This folder is for manual video inspection;
it is deliberately excluded from the existing complete-triplet dataset importer
(which discovers `manifest.json`, not `evidence.json`). Complete captures continue
through the existing classification/import reviewer. Open the session recordings
folder to inspect incomplete captures.

Validation includes landmark overlap on saved-frame coordinates, gold/skin colour
false positives, unavailable/pending models, bounded worker submissions, buffered
and recorded recovery, stopping at the first candidate, preventing unsupported
classification, incomplete retention through compaction, and failed-copy cleanup.
The real local landmark model also detected a hand in the saved obstructed
baseline and returned NO_HAND_OBSERVED on two later pre-candidate recorded frames.
That image-only check used a manually bounded stone region, not the original live
pose log; it is not physical SOP acceptance or proof those frames precede actual
acid application. Original customer evidence was not modified.

On 1 December 2026, all 533 purity regression tests passed (including 9 new
landmark/retention cases), together with the actual headless purity replay,
23 controller/API tests, 4 headless handoff tests, 16 report-publication tests,
and source/model integrity. A separate overload check verified that a deferred
snapshot containing completed hand observations serializes without futures or
worker callbacks. Physical camera/chemical SOP acceptance is still pending.
