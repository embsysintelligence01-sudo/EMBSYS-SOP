# Operational readiness: physical SOP

The appraiser places all jewellery on the bed before pressing START. Queuing
purity displays `PLACE JEWELS ON BED — PRESS START` on the virtual LCD. The
browser's scheduling badge says `Awaiting START`; this is not surveillance readiness.
The green LED remains off until the active engine is operational.

## Purity and sealing

After START, the LCD displays `INITIALIZING JEWELS — DO NOT MOVE JEWELS`.
The original worker opens its configured camera, starts its original recording
and testing monitor, and observes fresh frames. The existing stone detection,
jewel counting/stabilization, crop capture, ID assignment and gallery training
run unchanged. The operator does not need to place jewellery after START.
Existing touchstone/ROI requirements still apply; readiness does not bypass them.

`READY - PROCEED` and solid green require actual initialization facts:

- A connected camera with recent frames and a recent accepted processing cycle.
- An initialized tracking model and original recording/testing monitor.
- A locked, non-empty batch with unique IDs and finite tracking positions.
- A trained gallery whose labels contain those IDs.
- Initialized stone, rubbing/acid and hand model runtimes for purity.

The worker emits initialization notifications when batch/gallery state changes.
The adapter also checks current engine state and frame timestamps to detect
loss/recovery. Readiness is never asserted by waiting a fixed number of seconds
or merely receiving a camera-connected event. The lifecycle's RUNNING state
means live acquisition has begun; operational readiness is a separate state.

Linked sealing uses the existing TrackingBridge/handoff, jewel IDs, gallery and
positions. It does not train a replacement batch for the same pledge. It waits
for its own fresh acquisition/processing and checks the retained identity state.
Historical uncertainty remains uncertainty. Sealing's LCD initialization cue is
`INITIALIZING SEALING — DO NOT MOVE JEWELS`.

If initialization exceeds the configured deadline while monitoring is active,
the LCD displays `LIMITED MONITORING — PROCEED`. Recording and the original
non-blocking processing continue. Blue remains active and green stays off.
Missing or uncertain identities are not invented or forced to match. If genuine
initialization later succeeds, readiness upgrades to green; the earlier uncertainty
is retained in the audit. Without working acquisition/monitoring, elapsed time
cannot produce either full readiness or a claim that surveillance is operational.
After a session has become ready, loss of processing readiness uses limited
monitoring immediately rather than asking the appraiser to initialize a new batch.

## Releasing

The queued cue is `PREPARE PACKET RELEASING — PRESS START`; after START it is
`INITIALIZING RELEASING — PLEASE WAIT`. Full readiness requires the actual
required model availability, valid configured ROI, fresh acquired frames and a
completed first pipeline processing cycle. A cached model manager alone is not
ready. A new pipeline/tracker is still created for each release session.

Readiness does not wait for OCR success, seal verification, a cut, mouth checks
or a jewel count. Those remain independent SOP observations in the original
reports. Missing required runtimes can produce degraded monitoring when the
existing pass-by pipeline supports it; readiness does not fabricate functionality.

## Queued model preparation

Only the next queued activity is eligible. Preparation runs in its existing
engine host on one background thread, without a camera lease, worker, tracker,
identity gallery, recording, evidence directory or attempt. Synthetic model
warm-up images never enter an SOP pipeline or evidence recorder.

Purity prepares/reuses its gold and stone models and identity feature extractor.
The extractor is warmed but is not trained with loan-specific jewellery before
START. Release prepares its existing model manager and warms its packet backend;
its original optional-SAM and remaining model startup behaviour is preserved.
Standalone sealing can prepare its host/import environment; worker-owned models
retain their native startup path. Linked sealing reuses the retained pledge host.

Preparation is skipped while another host is active/draining or retaining linked
identity state. It respects the CPU/host budgets and is attempted once per queued
session rather than entering a failure/reload loop. A closing native preparation
process still consumes a host slot until it actually exits. Failure to preload
does not prevent the normal START path from trying initialization again.

START during preparation is acknowledged and held pending in the host; it does
not start competing model initialization. STOP/RESET or controller EOF cancels a
pending START, retains the attempt as incomplete and does not open the camera
after preparation finishes. No activity automatically starts after STOP.

## Configuration, display and audit

Edit `configs/production.toml`, then safely restart the idle controller:

```toml
initialization_timeout = 45.0
readiness_frame_max_age = 2.5
preload_next = true
```

The timeout controls the degraded fallback, not successful readiness. The frame
age is an operational freshness check, not an AI confidence/detection threshold.
The deadline is measured from START, including any remaining model preparation.

The LCD shows Loan ID, current/next activity and operational instructions only.
It does not display predictions, verification outcomes, OCR matches or counts.
Green means operational readiness, not loan approval or verified SOP evidence.
Camera loss removes green and asks the operator to check the connection.
STOP/finalization displays `SAVING EVIDENCE — PLEASE WAIT`.

Initialization transitions, timeout reasons and uncertainty are retained in
`activity.json` (`operational_readiness` and `operational_readiness_events`) and
SQLite `OPERATIONAL_READINESS` events. They do not overwrite evidence verification.
Existing PDFs, recording logic, report layouts and session handoff are unchanged.

## Validation

Controller/readiness tests cover camera-only startup, actual gallery/position
requirements, stale frames, degraded timeout/recovery, historical uncertainty,
green/blue indications, queued preparation without attempts, preloader failure
and native-process budget accounting. Panel tests check that AI outcomes never
appear on the LCD.

Recorded-input acceptance uses the actual production workers and isolated
databases. Tests cover a positive bed before START, linked reuse, release first
processing readiness, degraded monitoring, START during preparation and STOP
during preparation. Camera ownership is checked before START; no pre-START
session evidence or attempts may exist. These are replay tests, not a physical
operator/camera-disconnection bench validation.

```bash
runtime/environments/controller/bin/python deployment/validate.py \
  --checks operational-readiness,readiness-linked,readiness-release,readiness-degraded,readiness-early-start,readiness-cancel
```

Raw logs and JSON results are local under ignored `outputs/readiness-*` and
`outputs/production-validation/`. The baseline is retained on
`backup/pre-operational-readiness-20261130`.
