# Purity jewellery identity and performance investigation

## Recorded failures

The December 16 session `20261216_110939_b009dfc4` registered the coin as J4 and the right-side chain as J3. In its first archived rubbing clip the operator lifted the coin around 3.5 seconds, rubbed it around 5–8 seconds, and returned it by 12 seconds. The right-side chain stayed on the bench during the coin rub. The original manifest nevertheless confirmed J3 via `LIVE_HOME_DEPARTURE_AND_RETURN`. It cites two return observations at 15.16 and 15.40 seconds, after the operator was already reaching for a tool. The registration photos identify both pieces correctly. The first **provable wrong ownership** is the post-rub return decision. The original capture lacks a frame-by-frame positional tracker trace, so the first erroneous intermediate tracking observation cannot be timed from that manifest alone.

The four-jewel session `20261216_110346_7e145d1a` provides archived rubbing clips with visually verifiable coin, right-side chain, bangle and left-side chain handling, in that order. Its four original linked results match those registration photos (J4, J3, J2, J1). Its three later clips were unassigned. The raw frame journal retains portions of the session. The exported clips cover the earlier pickups.

The December 15 session `20261215_120010_b0b17cdb` contains two visits by the same round pendant. The matched replay uses seconds 0–52 and 124–171 from the retained journal, resampled to 12 FPS at 1280 × 720. The cut includes a rearrangement of the bench. Verify ID by the registered image and location in each replay, since the numeric ID can differ with model and registration order.

## Independent model and trigger comparison

All four runs used the same video and 320-pixel input. They used the pre-fix tracking and workflow code, with the model and trigger changed independently. The new model is the currently configured `purity.small_jewel_int8` export. The preceding Purity version used `shared.gold`.

| Model | Trigger | Registered | Correct first pendant ownership | False confirmed exports | Unassigned pickup exports | Gold FPS | Recording FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old | Current Logic | 3 | 1 | 1 | 4 | 6.36 | 12.00 |
| Old | Previous Simplified | 3 | 1 | 0 | 0 | 8.61 | 12.00 |
| New | Current Logic | 4 | 1 | 2 | 3 | 7.49 | 12.00 |
| New | Previous Simplified | 4 | 1 | 0 | 0 | 9.21 | 12.00 |

Counts describe exported activities. A correct clip that spans both visits counts once. A confirmed interval assigned to the wrong registered piece counts as false even if it overlaps later footage of the correct jewellery. FPS uses 16 five-second samples after startup, through the live replay interval. No swap I/O was recorded in these samples.

The small lower-right bench piece was absent even from the old model's **raw** boxes on all 47 sampled setup frames across both old-model runs. It was present in both raw and accepted output on all 41 sampled setup frames across both new-model runs. That omission began at segmentation and produced three registrations instead of four under either trigger. The later wrong ownership in Current Logic persisted when the new model correctly registered all four.

## Candidate changes

Simplified Hand Entry bases recording ownership on a registered bench reference, a hand approach associated with that entry, and two fresh observations showing exposed bench at the original mask. A temporary track, a moved box, or a jewellery detection that returns to the bench cannot confirm ownership. Departure remains provisional through occlusion. Confirmation uses independent rubbing evidence or matching fresh gallery observations at the stone. Each hand still creates its own entry observation and can immediately pin raw footage. The existing gallery trains on the setup crops and retains those appearance features.

Setup uses a 3-second observation window and 1 second of registration stability. The registration crop and home mask come from the same sampled frame. The preview can hold the last valid visible mask for 600 ms. Verification still requires fresh observations within 500 ms, and an appearance result copied from a previous frame can only assist temporary tracking.

Current Logic and its registration timing remain selectable. The candidate uses the existing CPU Budget Optimization setting for the performance trial. It adds separate instrumentation for preprocessing, OpenVINO execution, mask postprocessing, tracking, appearance matching, JPEG writing and preview. Neither the model choice nor the CPU mode is forced on live deployments.

## Coin replay and component profile

The before replay of the first archived coin clip reproduced the failure. The chain was J2 in this replay and the coin was J3. At 13.58 seconds J2 had the full chain box at approximately `[843, 313, 1020, 530]`. At 13.91 seconds the tracked box covered a visible fragment at `[847, 339, 921, 528]`. Through 14.66 seconds the tracked fragment remained inside the chain's original bench footprint. The earlier departure verifier read that changing footprint as `MASK_TRACK_LEFT_HOME` for J2 at about 14.7 seconds. It then confirmed recording ownership from two frames of the full chain around 15 seconds. The chain label had stayed on the chain fragment. The first wrong interpretation was **departure verification**, more than ten seconds after the coin recording opened.

The candidate retained the clip as UNASSIGNED in both cold-start resource modes and produced no false confirmation. The earlier 3-second/1-second setup had insufficient stable observations of the coin before the operator lifted it in these runs. The candidate registered three pieces after the pickup. The controlled setup replay below tests the same actual pickup with all four references available.

The following profile used the candidate on the same archived coin clip with the diagnostic Qt preview running at 5 Hz. CPU percentages use one core as 100%. FPS means completed gold inferences per second. Times are wall-clock per call and can overlap across components. The FPS calculation includes short startup windows and should be compared within this pair of runs.

| Metric | Current resource mode | CPU Budget Optimization |
| --- | ---: | ---: |
| Gold FPS, average | 5.64 | 7.41 |
| Gold FPS, lowest 5-second sample | 4.21 | 6.08 |
| Recording FPS, average | 10.55 | 10.54 |
| Process CPU | 428% | 368% |
| Full gold call, p95 | 204 ms | 99 ms |
| Gold preprocessing, mean | 1.7 ms | 1.1 ms |
| Gold OpenVINO execution, mean | 97.8 ms | 76.7 ms |
| Gold mask postprocessing, mean | 17.1 ms | 8.9 ms |
| Tracker update, mean | 11.1 ms | 6.3 ms |
| Appearance matching, mean | 24.7 ms | 13.2 ms |
| Hand landmarks, mean | 81.9 ms | 42.1 ms |
| Stone inference, mean | 346 ms | 353 ms |
| Live acid detector, mean | 376 ms | 348 ms |
| Rubbed-mark model, mean | 210 ms | 159 ms |
| JPEG writing, mean | 9.7 ms | 6.3 ms |
| Diagnostic Qt composition, mean | 56 ms | 33 ms |
| Registered departure evaluation, mean | 0.9 ms | 0.6 ms |

In the original slow bench session, gold averaged 88 ms when the stone worker was also active, 106 ms with concurrent stone and acid work, and 131 ms with concurrent stone, acid and rubbed-mark work in the sampled overlap groups. The live 5-second probes had a median of 6.93 gold FPS and a low of 4.04 FPS. The controlled resource-mode replay improved gold latency and throughput with practically identical recording FPS and zero swap I/O in either arm. The evidence points to CPU inference contention and preview work. Installed RAM by itself does not determine inference throughput.

## Running the replay

Use the same footage and calibration for each replay. For the previous assignment implementation, run the same arguments from the pre-change source snapshot. Keep resource mode and preview settings identical when measuring only model or assignment changes. Use a different output directory for every run.

```bash
.venv-purity/bin/python -m engines.purity.headless \
  --replay /path/to/capture.avi \
  --replay-gold-model purity.small_jewel_int8 \
  --trigger-mode 'Simplified Hand Entry Trigger' \
  --resource-mode 'CPU Budget Optimization' \
  --replay-observations /tmp/purity-replay-observations.jsonl \
  --output /tmp/purity-replay
```

Repeat with `--replay-gold-model shared.gold`, the `Current Logic` trigger, or the `Current Logic` resource mode to compare each factor independently. Add `--preview` when measuring the diagnostic Qt preview. On the standalone UI, Enable Performance Profiling measures the regular preview. The replay writes session outcomes, resource timings and camera/recording rates into the output session. The production controller accepts `EMBSYS_PURITY_TRIGGER_MODE` and `EMBSYS_PURITY_RESOURCE_MODE` separately.

## Registration and display checks

A second coin replay repeated the first two quiet seconds of the archived clip three times before the original sequence. This provided a controlled six-second setup period while preserving all pickup and rubbing frames from the failed clip. The candidate registered all four correct reference photos after 3.21 seconds of counting. It confirmed J4 from the left hand's approach, two fresh observations of the exposed coin spot, and confirmed rubbing from the same activity. The chain received no ownership claim. The additional setup time was part of the test input. The cold-start result remains relevant when operating immediately after connection or reset.

Using the resulting replay trace and a simulated 67 ms preview refresh, the most recent non-empty overlay was within its display age limit on 59% of refreshes at 250 ms and 99% at 600 ms. This measures whole-overlay availability. A jewel missing from a newer segmentation can still disappear individually. Tests verify that an overlay visible at 550 ms supplies no identity evidence.

An isolated detector pass on identical archived frames reached 21.76 FPS for the old export and 24.61 FPS for the new export with the normal thread budget. The same isolated runs reached 11.51 and 15.17 FPS with CPU Budget Optimization. That setting trades isolated detector throughput for lower contention in the complete pipeline. The coin resource-mode comparison peaked at about 1.6 GiB of process RSS in both arms.

The same controlled coin clip was also run across both model versions and both versions of Simplified Hand Entry. All four runs used CPU Budget Optimization with the preview disabled. Both versions of Simplified confirmed the coin once the new model registered it during the controlled setup. The old model omitted the coin from registration under both assignment implementations.

| Gold export | Simplified assignment | Registered | Correct owner | False owner | Unassigned exports | Gold FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Old | Previous | 3 | 0 | 0 | 2 | 7.23 |
| Old | Revised | 3 | 0 | 0 | 2 | 7.38 |
| New | Previous | 4 | 1 | 0 | 1 | 8.20 |
| New | Revised | 4 | 1 | 0 | 1 | 7.96 |

The revised four-piece replay completed with all four correct reference photos, three correct confirmed exports (coin, right-side chain, and bangle) and two unassigned exports. The left-side chain did not receive independent ownership in that run. The second visit in the separate pendant replay confirmed the correct registered pendant. The first visit remained unassigned. These runs support rejection of false ownership while showing where pickup recall still needs review.

A timed STOP on the coin replay released camera ownership in 0.30 seconds. Evidence finalization took 7.58 seconds and produced a PDF with no reported finalization errors. In the four-piece replay, the bangle archive exceeded the existing compression budget and the original evidence was retained. The physical camera and production hardware remain outside this replay acceptance.

## Late pickup follow-up

The follow-up replay used the first eight seconds of the controlled setup and the bangle/left-chain portion of the four-piece reel. Landmark and gold results can arrive out of capture order. An occupied bench observation that arrived later could previously hide an earlier occupied observation needed to associate a hand approach. The revised matcher looks for a fresh occupied observation preceding the hand's source timestamp and allows the approached location to remain pending through occlusion.

The bangle again confirmed as J2. The left-side chain now produced a verified J1 departure and opened its own provisional recording. It finalized UNASSIGNED with J1 retained as the review candidate because live recording did not supply confirming rubbing or gallery evidence before the identity window closed. Existing recorded recovery subsequently verified rubbing and preserved the footage. J2 retained its earlier ownership. This is a remaining acceptance gap for full automatic assignment in this footage.

