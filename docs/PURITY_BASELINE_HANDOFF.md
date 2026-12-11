# Purity baseline and activity handoff

The monitor retains up to 12 original pre-candidate frame observations for each activity. Each observation has a camera timestamp and a corresponding hand check. The first eligible acid candidate limits which source frames can become a baseline. Pending hand checks on earlier frames can still finish and validate those frames. Post-candidate timestamps are retained for audit, with the source images in the recorder.

When departure is unconfirmed, three distinct clear observations spanning at least 0.4 seconds establish clearance. The confirmed rubbed mask defines the comparison region when available. A localized acid candidate can supply the region if the rubbed mask is unavailable. Jewellery return remains driven by tracking. Acid application still requires the existing verifier. The workflow switches to `BASELINE_UNVERIFIED` if validation has no usable frame by the end of its three-second wait. Recording continues and later qualifying evidence can still validate the baseline.

| Reason in the manifest | Meaning |
| --- | --- |
| `BASELINE_BEFORE_ACTIVITY`, `BASELINE_BEFORE_RUBBING_END`, `BASELINE_DURING_JEWELLERY_CONTACT` | The source frame is outside the eligible post-contact comparison interval. |
| `BASELINE_RUBBING_END_UNCONFIRMED`, `BASELINE_CLEARANCE_NOT_SUSTAINED` | There is insufficient evidence of departure or sustained regional clearance to open the comparison window. |
| `AT_OR_AFTER_ACID_CANDIDATE`, `BASELINE_AT_OR_AFTER_APPLICATION` | The frame timestamp is too late for a dry comparison. |
| `JEWEL_OVER_COMPARISON_REGION`, `HAND_OVER_STONE`, `PARTIAL_HAND_OVER_STONE` | Jewellery or a hand obstructed the comparison region. The hand reason uses the rubbed region when one is known. |
| `BASELINE_HAND_LANDMARKS_PENDING`, `BASELINE_HAND_LANDMARKS_UNAVAILABLE`, `HAND_CHECK_UNAVAILABLE`, `BASELINE_STALE_HAND_CHECK` | The source frame lacks a completed, usable hand observation for its timestamp. |
| `BASELINE_GEOMETRY_UNAVAILABLE`, `BASELINE_GEOMETRY_INVALIDATED` | The comparison cannot be aligned to the stone at the source timestamp. |
| `BASELINE_SOURCE_FRAME_UNAVAILABLE`, `BASELINE_TIMESTAMP_UNAVAILABLE` | The original source frame or its timestamp is unavailable. |
| `BASELINE_OUTSIDE_VALIDATED_ACTIVITY_WINDOW`, `ACTIVITY_CLOSED_WITHOUT_VALIDATED_DRY_FRAME` | A handoff established the activity boundary before valid baseline evidence was available. |
| `NO_CLEAR_DRY_PRE_ACID_FRAME`, `NO_VALIDATED_DRY_COMPARISON` | Validation expired without a usable comparison or a more specific rejection. |

A confirmed next pickup closes the previous activity at the existing pickup timestamp and publishes the new activity before queuing the previous export. Only evidence from the previous recording interval is eligible for its reaction result. An interrupted reaction stays incomplete. Delayed results can populate the previous recording and its report. Live instructions and the same jewel's current attempt remain tied to the current activity token.

A wipe restart requires repeated clear observations that the established mark has disappeared, followed by confirmed rubbing and a matching fresh observation of the same jewel. This starts a separate attempt linked to the previous recording. The verified wipe frame can supply the new before-rubbing reference.

The five-jewel regression sends confirmed pickup cues through the production handoff while the first finalizer is held open. It checks all five manifests and that no incomplete test receives a material prediction. The saved J2 recording was also checked offline with the existing hand model and saved geometry. Using the saved rubbed region, the validation accepted a real source frame at 11:55:47.278 IST, about 0.213 seconds before the early acid detector hit. This replay exercised regional baseline validation using saved evidence. A physical five-jewel camera run remains to be verified.
