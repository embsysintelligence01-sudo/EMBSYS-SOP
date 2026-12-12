# Temporal reaction classifier scheduling

**Current Logic** is the default. Choose a mode under **Acid Reaction Classification** before connecting the camera. The production adapter accepts the live modes through `EMBSYS_PURITY_CLASSIFICATION_MODE`. The older independent multi-region mode remains available in the standalone UI.

- **Idle-Time Classification** runs an eligible queued job when no activity or pending grip needs verification, the active model checks allow it, and the process and host have measured CPU headroom. Pending jobs drain after STOP.
- **Classification After STOP** records and validates the same source evidence and stores an exact lossless copy of the prepared model input. Material inference starts after camera release and evidence extraction. The classifier can load at initialization, with synthetic classifier warm-up disabled.
- **Offline Compare** runs the three live modes sequentially on the same Full HD file. The selection uses Current Logic during live capture.

Pending entries are durable, carry the session, jewel and test association, and record the model version and input digest. A single consumer runs them. A successfully inferred result is saved before report publication so a publication retry can reuse it. The camera releases independently of this queue. Frame selection, eligibility, coverage, and classification thresholds use the existing workflow.

For a stopped session with interrupted classification, use the original configured model and run:

```bash
PYTHONPATH=.:engines/Jeweltracker runtime/environments/purity/bin/python \
  -m engines.purity.deferred_classification /path/to/purity/session
```

The command repairs the engine session manifest and PDF. It does not replace a production loan PDF already published before interruption.

Run a comparison:

```bash
runtime/environments/purity/bin/python development/benchmark_purity_resources.py \
  --compare-classification --replay /path/to/full-hd-session.avi \
  --output outputs/purity-classification-comparison --repeat 2
```

The inference profiler counts material calls, including calls that overlap live gold, separately from synthetic warm-up. Per-record timings measure recorded-frame decoding and model preprocessing. Caller-thread CPU omits native helper threads, which are included in the aggregate process metrics.
