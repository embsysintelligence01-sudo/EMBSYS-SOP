# Experimental evidence processing

Current Logic remains the default. Select **Evidence processing** before connecting the standalone purity camera. Production accepts the same live strings in `EMBSYS_PURITY_EVIDENCE_MODE`.

- **Live First — Recovery After STOP** disables recorded retry inference during capture and spools completed activities for finalization after camera release.
- **Live Only — No Recorded Inference** uses the same scheduling boundary and additionally blocks native recorded recovery after STOP. Completed live observations may still be reused.
- **Offline Compare** compares the three execution modes on one native Full HD recording.

Both experimental modes defer material classification and compression until capture closes. At most two finalization snapshots remain in memory and further snapshots use the existing session spool. Live stone crops keep their source timestamps in a 32-entry RAM buffer. The twelve baseline candidates also retain their exact immutable camera source; an inference timestamp need not exist in the sampled recording. At Full HD this adds at most approximately 75 MB of source-frame storage per active attempt, before shared references.

An unconfirmed gold mask after verified rubbing departure and either a verified return or validated baseline cannot restart contact in these modes. Confirmed rubbing observations still follow the existing path. Pickup and verification thresholds retain their existing values. Baseline-hand model work receives the same resource admission rank as live gold and grip work, with source-time deadlines. Admission cannot preempt a native inference already running.

The existing trigger may open an unassigned evidence attempt without confirmed ownership in the experimental modes. Identity confirmation still requires the existing ownership evidence; candidate IDs do not become confirmed IDs. This is a downstream evidence-preservation change, not a change to grip or pinch detection. Current Logic retains its existing ownership gate.

```bash
runtime/environments/purity/bin/python development/benchmark_purity_resources.py \
  --compare-evidence --replay /path/to/full-hd-recording.avi \
  --output outputs/purity-evidence-comparison
```

Live Only can retain unverified results. It does not turn a missing observation into a successful test. Frame reuse and source timestamps remain recorded in the audit. Physical accuracy and missed-pickup counts need an operator-labelled activity sequence.

For a physical diagnostic with a lightweight raw camera preview:

```bash
PYTHONPATH=.:engines/Jeweltracker:engines/Packetsealing_001 \
runtime/environments/purity/bin/python -m engines.purity.headless \
  --camera 0 --resolution 1920x1080 --preview \
  --evidence-mode 'Live First — Recovery After STOP' \
  --output outputs/purity-live-first
```

Run only one camera owner. Without `--preview`, the diagnostic remains headless. This command runs the purity worker directly; production continues to use its existing controller and camera ownership mechanism.

`pipeline_performance.jsonl` records `live_evidence_closed` before recovery. The headless summary records `live_resources_at_stop`, separate from the final resource totals. Use these to distinguish live outcomes and live recorded-inference calls from final recovery results. Native admission queue latency and baseline-hand pool queue latency are reported separately. The session configuration records requested and effective classification/compression modes.

Validation measurements and outstanding physical checks are recorded in `outputs/purity-evidence-processing/RESULTS.md`. No experimental mode is promoted automatically.
