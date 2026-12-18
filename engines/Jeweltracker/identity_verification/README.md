# Before–During–After Jewellery Identity Verification

To test with the live camera, run from the repository root:

```sh
EMBSYS_LIVE_IDENTITY=1 ./run.sh
```

Open **PURITY TESTING**, choose **Experimental Features → Recording trigger → Simplified Hand Entry Trigger**, then click **Connect**. Lay out the jewellery beside the touchstone and wait for **Live identity verification ready** in Events. Rub a piece, then return it, optionally to a different position. Events shows any direct assignments as they happen. Click **Disconnect** to finish the run and wait for **Identity experiment report**.

The live tracker uses its regular detector and rubbing verifier. This experiment samples their evidence in the background and reports its own assignments. Look under `engines/Jeweltracker/captures/identity-experiments/<session>/batch-<number>/comparison.json`. An ordinary launch omits the experiment.

Both encoders now report the first confident on-stone appearance as `arrival_candidate_id` and confirm it on a second fresh match as `arrival_confirmed_id`. These recording identity decisions can happen before rubbing. The existing `predicted_jewel_id` still represents verified rubbing ownership.

Run from the repository root with the purity environment and the registered ONNX assets.

```sh
.venv-purity/bin/python -m engines.Jeweltracker.identity_verification evidence.json --output identity-run
```

The experiment replays sparse detector observations through SigLIP 2 and the existing ResNet18 image feature extractor. Both receive the same segmented crops. The live tracker and its recording, rubbing, acid and reaction outputs are independent of this run. Use a new output directory.

The evidence manifest contains one `registration` object and an ordered `events` list. Use a common clock in seconds and original frame coordinates. Each detection supplies a frame-local `key`, a lossless binary `mask` of the crop, and `origin` as `[x,y]`. Supply either a cropped `image` or a full source `frame`. Add a permanent `jewel_id` at registration and a `tracker_id` when comparing the tracker's claimed Jewel ID. Paths are relative to the evidence manifest. Register every jewel using a reliable whole detection.

```json
{
  "registration": {
    "timestamp": 1.0,
    "detections": [
      {"jewel_id": "J1", "key": "d0", "image": "reference.png", "mask": "reference-mask.png", "origin": [80, 40]}
    ]
  },
  "events": [
    {"type": "begin", "timestamp": 2.0, "activity_id": "cycle-1", "status": "UNASSIGNED", "expected_jewel_id": "J1"},
    {"type": "during", "timestamp": 2.4, "stone_mask": "stone.png", "verified_contact_mask": "verified-contact.png",
      "detections": [
        {"key": "d0", "frame": "rubbing-frame.png", "mask": "jewel-mask.png", "origin": [300, 250], "tracker_id": "J2"}
      ]
    },
    {"type": "end", "timestamp": 3.0},
    {"type": "close", "timestamp": 3.1}
  ]
}
```

- Submit an `inventory` event with reliable bench detections before each `begin` when available. The verifier keeps the latest complete appearance match, including a reliable return view from the preceding activity, and persists the before snapshot at `begin`. An older snapshot is reported with its timestamp.
- Submit selected `during` frames covering stone contact and nearby jewellery. Supply a full-frame stone mask. For contact, supply a full-frame mask from independently verified rubbing at that exact timestamp, or use `record_manifest` pointing to a saved purity cycle manifest and provide detections from its `rub_source_frame`. The reader uses the archived segmentation contact only when `rubbing_verified` is true and its source timestamp matches. Observations with only a stone mask can document changes and cannot assign rubbing ownership.
- Supply `end` when rubbing ends and optional `after` return views before `close`. The experiment examines return views and ambiguous during observations at STOP, which the CLI calls at the end of the event stream. Whole detections use global one-to-one matching with an unmatched option. Set `whole: false` for visible fragments. Include `component_of` only when independent physical evidence links the fragment to a named whole detection in the same frame. Unlinked fragments require distinctive appearance against reference subviews and corroboration from reliable inventory observations around verified contact.
- Include `original_jewel_id` to show the recording's existing assignment or provisional candidate. Include `expected_jewel_id` only for independently labeled activities. Use JSON `null` if the label calls for abstention.

Each encoder writes `registration.npz` and per-activity before snapshots with permanent IDs, reference images, masks, home positions and normalized embeddings. `comparison.json` reports direct, recovered and conflicting decisions, corrected tracker identity claims, changes in position relative to other matched jewels, contact similarities, labeled assignment counts, and encoding work before and after STOP. The direct decision uses the verified contact frame; an independently observed competing contact can invalidate it in the final report.

The default cosine floor and global assignment margin are 0.80 and 0.04 for each encoder. Use `--siglip-min`, `--resnet-min`, `--siglip-margin` and `--resnet-margin` to calibrate on labeled recordings before scoring a separate evaluation set. The core API also accepts a `Policy` for scene scale and sample limits. It retains up to 12 during views, favoring verified contact, and 4 return views per activity.
