# EMBSYS SOP

The [operational readiness flow](docs/OPERATIONAL_READINESS.md) follows the physical
SOP: place jewels before START, hold them still during initialization, and proceed
when the LCD and solid green LED indicate operational readiness.

Phase 2 preserves the existing engine PDF designs and publishes one final report
per logical session. See [report storage and operation](docs/PHASE2_REPORT_STORAGE.md)
and [Phase 2 validation](docs/PHASE2_VALIDATION.md).

The persistent three-engine application starts with `python3 main.py --mode production --hardware virtual`. Open **http://127.0.0.1:8765** for the queue and run `python3 ui/virtual_panel.py` separately for START/STOP/RESET.

Read the [production installation guide](docs/PRODUCTION_INSTALLATION.md), [architecture](docs/PRODUCTION_ARCHITECTURE.md), [engine integration report](docs/PRODUCTION_ENGINE_INTEGRATION.md), [dependencies](docs/PRODUCTION_DEPENDENCIES.md), [migration report](docs/PRODUCTION_MIGRATION_CLEANUP.md), [test results](docs/PRODUCTION_TEST_RESULTS.md) and [remaining physical validation](docs/PRODUCTION_KNOWN_LIMITATIONS.md).

Recorded-input measurements and pending physical tests are listed in [the acceptance matrix](docs/PRODUCTION_ACCEPTANCE_MATRIX.md). The installed service starts independently of the desktop; use the installation guide before starting a manual controller.

The sections below describe the preserved legacy launcher and earlier preparation phase. Production execution uses the persistent controller above.

Packet Releasing is now preserved under `engines/PacketReleasing/` for independent
development. The legacy launcher keeps it disabled; the validated new controller
enables all three adapters. See the
[three-engine preparation guide](docs/THREE_ENGINE_PREPARATION.md) and
[integration validation](docs/PACKET_RELEASING_VALIDATION.md).

```bash
./development/run_engine.sh purity
./development/run_engine.sh packet
./development/run_engine.sh releasing --camera 0
```

Run one engine at a time using these protected commands. Each opens its existing
PyQt interface under the same SOP camera-ownership lock. The purity-to-sealing
in-window handoff remains unchanged. Engine 3 uses its existing separate Python
environment; no detection or verification rules were changed during integration.

A PyQt5 desktop launcher for the existing purity testing and packet sealing applications. Both engines were copied from this PC's local working folders, including uncommitted changes and local models. The original folders are the preserved backups.

From this directory:

```bash
./scripts/install.sh
./run.sh
```

The installer discovers the existing Jeweltracker `.venv`, Jeweltracker `.venv-slic`, and packet sealing `.venv-ocr`. It writes interpreter locations into ignored `configs/local.toml` and inventories the installed versions in `configs/*-environment.txt`. It installs or upgrades **zero packages**. Existing environments remain necessary; keep the original directories in place. For a different installation, set `PURITY_PYTHON`, `PACKET_PYTHON`, and `PACKET_OCR_PYTHON` before running the installer. For headless setup use `QT_QPA_PLATFORM=offscreen ./scripts/install.sh`.

Click **PURITY TESTING** or **PACKET SEALING**. The existing engine window opens. Both start buttons remain disabled until it exits. Close the engine using its existing controls and allow evidence export to finish. Packet sealing may ask you to close its window again after saving. The launcher refuses to close while its workflow is active. No process is killed to switch workflows.

Both workflows default to the existing Jeweltracker SLIC environment so the in-window handoff has its required OpenCV modules. No package versions are changed. The original normal environment remains available through `PURITY_PYTHON` for purity-only operation; its missing OpenCV features prevent the integrated packet handoff.

In **Purity Testing**, connect the camera and let the detected stone settle clearly for half a second. The orange **STONE GRIP AREA** extends the stone box by **20% on each side**. Adjust **Stone grip margin** to cover corner grips and **Pinch distance** for wider bangle grips. Settings are saved locally. The area holds its last reliable position during occlusion and stays fixed from the pinch attempt through the jewel cycle. Margin changes take effect while idle. Wait for **Hand model: ready** before the first pickup.

A pickup candidate and a pinch inside this area start recording after half a second, with up to four seconds of pre-roll. A covered home can start a provisional recording. The standalone's **0.45-second recent-pinch tolerance** bridges brief missed hand detections. A raw gold mask confirming that a jewel remains at its home blocks that jewel's trigger. Reliable identities are retained, and uncertain pickups are saved as **UNASSIGNED** with provisional metadata. Stone-box movement alone cannot start a clip. The rubbed spot and acid still go through their usual checks.

The preview shows hand landmarks, the measured thumb–index gap, and progress toward the 0.5-second pickup trigger once the stone area is ready. **Pinch distance** defaults to **460 px** for the current bench trial. Green highlights indicate a grip within the distance limit and stone area. The message explains when jewel pickup is still pending.

The video canvas paints each frame without changing the window layout. When tracking is delayed, jewellery outlines briefly remain grey and dashed with **last observed** labels, for at most two seconds from their actual detection timestamps. Two distinct promptly delivered observations restore normal colours, avoiding flashing around the display expiry boundary. Expired acid masks, alerts and pinch states are not retained. A delayed camera keeps its last image with an explicit historical-frame warning. These are display rules only; the existing 0.5-second live-result limit, model inputs, pickup conditions and evidence timestamps remain unchanged.

Choose **Trigger hand** as **Any**, **Right**, or **Left** using the model labels shown beside the hands. The other hand stays visible with an ignored label when a specific hand is selected. Any mode preserves uncertain jewel attribution when two hands qualify together. The preview also shows whether each jewel's learned home appears gold, empty, or covered. Hand observations continue on fresh camera frames between the slower gold checks during rubbing.

The purity pickup hand model uses **0.25 detection and presence confidence thresholds**. Pinch distance, pickup evidence and hold timing remain separate trigger checks; lower confidence can also admit false hand detections.

The separate Jewel Guard development window has an **Experimental Features** section. Choose **Jewellery Tracking Optimization**, **Multiple Acid Detection** and **Enable Performance Profiling** before clicking **Connect**. These controls remain locked until the entire session has finished, including shutdown and pending evidence export. The controller diagnostics viewer remains read only. **Current Logic** remains the default. **Multi-Region Logic** assigns R1/R2 IDs to distinct verified rub locations and A1/A2 IDs to acid candidates within the same jewel recording. Repeated patch detections retain their ID. Each application has its own local baseline, five-second observation clock, landmark obstruction checks and temporal classifier crops. Recording ends at the existing activity boundary, and the shared finalizer then classifies eligible reactions. The developer panel and PDF list each test, including pending windows, dry untested marks and conflicting predictions. Experimental results require review.

**Compare Only** observes the existing inference results and saves a separate multi-region section without replacing production predictions, capture boundaries or residue history. Its observations are limited by the current workflow's sampling and first-reaction capture boundary, so later applications and some comparison windows may remain unavailable. Neither experimental mode changes pickup, pinch, identity assignment or duplicate recording prevention. A second application over existing residue requires observed dry clearance before it receives a new application ID; spreading or indistinguishable dosing remains uncertain. Confirmed geometry changes invalidate pending region alignment. Validate representative recorded sessions and camera operation before changing the default. The tracker now retains local frame history before rub validation finishes, groups split detector boxes by visible wet streaks, and keeps rejected candidates separate from previous residue. Missing rub association remains a process warning; eligible material crops still use the existing classifier and confidence thresholds.

Multi-region reports always include a **Rubbing Overview** and a **Rubbing Evidence** page for each Rub ID, including when acid is absent or classification is unavailable. Available pre-contact reference, after-mark, location and support-mask images are retained from existing model source frames; image export adds no inference pipeline. Missing or late references remain explicitly unavailable/unverified. Reports embed these images before archive cleanup. Image export errors retain the original activity recording for review.

Rubbing counts are separate: **observed episodes**, **estimated directional strokes**, and **distinct rubbed locations**. A back-and-forth movement is two directional strokes. Counts come from existing confirmed stone-contact observations, not detector frame totals. Episodes separate on existing positive departure/return evidence. Missing frames or contact-shape changes flag uncertainty rather than inventing lifts or strokes; a vertical lift that has no distinguishable departure evidence cannot be reliably counted. The movement estimate uses a six-pixel minimum directional travel in normalized 256-pixel stone coordinates; this display threshold does not change SOP verification or model confidence thresholds. Acid totals are labelled **verified acid tests**; persistent patches, merged fragments and uncertain spreading/reapplication are reported separately, without guessing additional doses.

Tracking offers five independently selectable modes:

- **Current Logic** (default): original tracking path; no experimental caching, prioritization or scoring pruning.
- **SLIC Cache Optimization**: bounded, short-lived caches reuse validated results only when every source crop pixel is unchanged. Identity features use the existing loaded extractor.
- **Dynamic Active/Resting Tracking**: prioritizes movement, hand interaction and uncertainty for each jewel, anywhere on the bed. Every jewel remains under full-frame detection; multiple moving jewels are supported. Unknown hand observations keep jewels active. This mode can cost more than Current Logic during rubbing because it maintains global surveillance.
- **Complete Optimized Tracking**: combines exact-input caching, dynamic priority, per-frame geometry reuse and signature-score pruning only where a mathematical bound preserves the best two identity scores.
- **Compare Mode**: uses Current Logic live. After disconnecting and completing export, **Compare recorded session** runs the four strategies sequentially on the same saved clips. It never starts a second live tracking pipeline.

Performance profiling displays actual jewellery inference, tracking update and persisted camera recording FPS, jewel activity counts, SLIC and identity call rates, cache hits, per-jewel identity latency, frame age, process CPU/memory and missed/rejected observations. The selected configuration is saved in the session manifest. Optimization failures restore the original matcher and record the effective fallback in session metadata. Models, confidence thresholds, model input sizes and pickup/recording/SOP rules are unchanged.

Run recorded tracking comparisons with:

```bash
runtime/environments/purity/bin/python development/benchmark_tracking.py \
  --inventory engines/Jeweltracker/captures/sessions \
  --output outputs/validation/tracking-comparison
```

Use repeated `--session PATH` arguments for specific sessions. `--annotations PATH` accepts JSON keyed by session folder name, containing `frames` entries with `clip` (zero-based source clip index), `frame` (zero-based decoded frame index) and `jewels` (`id`, `bbox` as x1/y1/x2/y2, optional `visible`). Identity IDs follow initial top-to-bottom, left-to-right detection order. Clip hashes, source code hashes, frame sampling, trajectories and timing results are saved outside original evidence. The benchmark prepares shared hand observations once and excludes gallery training from processing FPS. It measures tracking throughput and optional annotated identity accuracy; recording reliability and SOP accuracy require a separate annotated end-to-end trial.

Available recorded trials cover **1, 3 and 5 jewels**. All experimental modes agreed with Current Logic's fresh identity trajectories on those sampled frames, with mixed throughput results. This agreement is not identity ground truth. Recordings for **8, 11 and 15 jewels**, independently annotated identities, and end-to-end recording/SOP validation are still required. Synthetic tests cover all six counts, including multiple movers and missed observations. Keep Current Logic selected until representative validation is complete.

**Acid Reaction Classification** is a separate session-locked experiment with **Current Logic** as its default. To test **Independent Background Classification**, also select **Multiple Acid Detection → Multi-Region Logic** before Connect. Each completed five-second window queues immediately on one background worker. The existing pickup starts the next activity without waiting for earlier results. Confirmed unfinished reactions retain their own recording-buffer pins and observations through their original end times, even across that pickup; the old activity boundary and extended evidence end are saved separately. No new acid candidates are attributed to an old jewel after handoff. Stopping the session preserves truncated windows as incomplete. The worker reuses existing hand/stone models to recover missing observations from recorded frames, with the same obstruction, geometry, preprocessing and confidence checks. Unrecoverable evidence stays unavailable. Per-test sidecars and UI results carry the cycle, Jewel ID (or unassigned status) and Acid Test ID. INVALID and failed classifications remain visible without blocking the next pickup. The Current Logic mode retains end-of-activity classification.

For offline regression, run the configured purity interpreter with `development/replay_multi_region.py PATH/TO/SESSION --output PATH/OUTSIDE/SESSION --classify`. It reads original activity clips, caches shared model observations as numeric arrays, and writes separate replay results. `--cached-only` reuses those observations after checking clip, frame-timestamp and geometry fingerprints. Replay uses saved initial stone corners for each cycle; live scheduling and stone movement need separate validation.

A provisional pickup with exactly one candidate is shown under that jewel as **PROVISIONAL**. Double-click its table status or result to open the saved recording folder. Saved manifests retain an unassigned confirmed identity alongside the candidate ID; reports label the association as provisional. Multiple candidates stay unassigned until later evidence resolves ownership. Candidate evidence does not mark a jewel DONE or supply a confirmed per-jewel prediction to packet sealing. A confirmed test takes precedence in the jewel's table row.

Pickup ownership now retains the standalone recorder's departure, arrival and return evidence for each grip episode. A uniquely confirmed home departure (with the other eligible jewels still at home), or confidently recognized raw gold inside the stone area, can resolve a provisional pickup while its test is active. The original recording, rubbing evidence and acid reaction clock continue in the same cycle; ownership confirmation never starts another test. Confirmation records its reason and source observations in the manifest. A returned jewel can establish a new home after 0.8 seconds of clear, stable placement outside the work area. Multiple qualifying hands or conflicting arrivals remain unassigned. Closed cycles are not reassigned by later pickups.

Duplicate prevention checks actual pickup candidates as well as confirmed IDs. A grip whose remaining candidates identify only the current jewel continues that recording without resetting its baseline or acid timers. Closed single-candidate provisional recordings reserve that candidate for duplicate prevention while retaining an unconfirmed identity. A candidate set containing an unused jewel remains uncertain and is never silently converted into that jewel's confirmed ID. Continued grip episode IDs are tracked separately from the original pickup evidence, so a later genuine pickup can still start. Suppressed cues are saved in `duplicate_pickups.json` during the session.

Hand checks use current camera frames even when the last accepted gold observation is delayed. Gold masks older than 0.5 seconds cannot assert home occupancy or a gold arrival; fresh pixels at the learned home still support pickup checks. Ownership recovered during an acid reaction must be supported by observations from before its onset; a later arrival cannot inherit an earlier reaction. Unresolved identity crops are retried at most once every 0.4 seconds instead of caching an ambiguous result indefinitely. Confirmed stationary identities keep their cache.

PDF summaries include the candidate jewel's photo with the provisional label. New compressed clips use **AVI with MPEG-4/Xvid video**, avoiding the H.264-in-AVI stream rejected by this Ubuntu video pipeline. Original recorder clips remain Motion-JPEG AVI. `scripts/export_ubuntu_review.py SOURCE_SESSION NEW_OUTPUT_FOLDER` makes a separate review copy of an existing session with photos, linked AVI clips and preserved full jewel reports; it does not change the original evidence.

When rubbing and acid refer to the same continuous recording, archive export stores one `activity.avi`; both PDF buttons link to it. The complete duration is retained and counted once against the existing storage budget. MPEG-4 export uses single-pass rate control to avoid low-bitrate two-pass encoder failures. Unreadable videos or clips that cannot fit the budget remain on disk with `REVIEW_REQUIRED`, without endless automatic retries. Other failures retry at most three times before review. An unreadable report image is labelled as unavailable; it never aborts the other evidence pages. Long audit rows split across pages. Disconnect and Close let export drain in the background while the window remains responsive; experiment controls unlock only when saving ends.

The stone placement check uses its **centre inside the test ROI**; its four corners may extend outside. This check documents verified jewel return. Whole-stone clearance and jewellery-box overlap are advisory logs, not gates for rubbed-mark inference or acid baseline preparation. Those paths use available stone geometry and checks on their own regions. The new-mark verification separately checks that the mark itself lies inside the stone and test ROI.

Acid confirmation and reaction visibility check only the detected acid ROI plus a **10% margin on each side**. Hands, cloth or glare elsewhere on the stone do not veto an otherwise visible acid patch when its position remains trackable. Two distinct clear patch frames confirm the application using the first qualifying frame's timestamp. The five-second reaction clock and recording continue through ROI interference; live and recorded checks report obstructed frames separately. Actual ROI obstructions or unavailable geometry can still leave the reaction incomplete and prevent a material prediction.

After an initial stone outline is established, rubbed-mark inference, acid confirmation, baseline capture and reaction-frame alignment reuse those coordinates on a stationary bed. Outline age alone does not block them. Detector bounds that overlap the established bounds by less than 65% IoU require coordinate recovery. The stone tracker can recover a displaced outline after three distinct detector-supported observations spanning at least **0.2 seconds**; recovery does not validate the old mark reference. When the stone detector is unavailable, continued alignment assumes the stone has stayed in place. Acid monitoring continues independently of missing rubbed-mask evidence. Jewel placement captures the baseline without whole-bed clearance or local-visibility gates; obstruction inside the actual acid ROI is still reported during comparison and classification. Each recording clears the previous cycle's mark-detection message.

The verified rubbed-mask source frame is the preferred acid comparison baseline, using that same unannotated image and its capture timestamp when it precedes the first acid candidate. Stationary bright rubbed streaks are baseline texture, not applicator rejections. If the saved baseline has skin or broad glare inside the actual acid ROI, a bounded cache of earlier pre-acid frames can replace it; post-candidate frames are never eligible. Exact rejection reasons, the selected source and recovery history are recorded. Current hand/applicator obstruction and patch persistence are still checked independently.

**Stone-area gold fallback** is off by default. If enabled, a fresh assigned gold detection inside the area can trigger a pickup candidate after the selected hand has been absent from the area for one second. An ignored hand does not block this fallback. A hand-model failure is shown explicitly and can use the enabled fallback. The preview distinguishes **PINCH HOLD** and **GOLD HOLD**, and saved trigger metadata records the source and any hand-model error. An unconfirmed pickup stays provisional.

To continue the **same batch**, use **Packet Sealing + OCR inside the purity window**. Missing rubbing, masks, acid detections, invalid classification, pending recovery and incomplete tests do not block that transition. The handoff stops and joins the purity camera before packet acquisition starts; recorded-video analysis and PDF work can continue in the background. The root launcher's separate PACKET SEALING button starts an independent session and remains disabled while another engine owns the camera.

Known J1/J2/J3 labels are retained without renumbering. Uncertain IDs remain uncertain and cannot own a named transfer. With no reliable IDs, packet surveillance records from the first frame with an explicit UNASSIGNED status. Reports contain separate purity and packet evidence statuses; completing packet sealing never passes an incomplete purity test. This application monitors evidence and does not approve or control a physical gold-loan transaction.

The separate OCR environment is preserved through `PACKET_OCR_PYTHON`. No internet is required to open the launcher or engines; OCR requires its existing local Paddle model cache. Startup never installs packages.

- Purity engine: `engines/Jeweltracker/jewel_tracker_5.py`
- Packet engine: `engines/Packetsealing_001/packet_app.py`
- Local cameras/ROI/settings: copied JSON files beside each engine, ignored by Git.
- Safe examples: `configs/*.example.json`. Copy examples only on a new installation; do not overwrite the migrated camera/ROI configuration.
- Local models: original engine-relative locations, ignored by Git. A clone alone cannot run inference; provision the local model assets separately.
- Purity evidence stays in the real, ignored `engines/Jeweltracker/captures/` directory because archive integrity rejects symlink parents. Telemetry and packet output live under ignored `runtime/`, with compatible engine-relative links. All existing saved evidence remains intact. Separate packet storage prevents purity archival from pruning an active packet session.
- Optional recordings reviewer: uses the existing external `puritytesting/acid_temporal_lab`, configured locally. Other standalone/legacy tools retain their original extra environment requirements.

Run validation:

```bash
python3 scripts/validate.py
python3 scripts/validate.py --quick
```

See the [verified per-file cleanup report](docs/CLEANUP_REPORT.md), [development tools](development/README.md), [surveillance handoff contract](docs/SURVEILLANCE_HANDOFF.md), [validation results](docs/VALIDATION.md), [architecture](docs/ARCHITECTURE.md), [cleanup/dependency report](docs/DEPENDENCY_REPORT.md), [security review](docs/SECURITY.md), and [change record](docs/CHANGELOG.md), and [directory tree](docs/TREE.md). Raw test logs are local under `outputs/validation/` and are excluded from Git. `scripts/cleanup.sh` removes only Python/test caches, preserving recordings and models.

The launcher locks managed workflows across launcher instances. Do not run either original backup application, or engine Python entry points directly, alongside this launcher; those external launches do not participate in its ownership lock. The copied legacy shell launchers now open the main launcher. Bench hardware validation is required before production use; consult the report for passed, failed and untested checks. No remote was configured and nothing was pushed.
