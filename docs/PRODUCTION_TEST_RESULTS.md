# Production integration test results

Camera-free automated validation. Physical USB disconnect/reconnect, serial hardware, monitor hot unplug and power-cycle testing are pending.

| Check | Status | Time (s) | Detail |
|---|---|---:|---|
| debug-close-replay | PASSED | 14.46 |  · outputs/production-validation/debug-close-replay.log |
| model-budget | PASSED | 2.562 | Ran 1 test in 2.562s; OK · outputs/model-budget-tests.log |
| model-cache-replay | PASSED | 19.07 |  · outputs/production-validation/model-cache-replay.log |
| offline-sealing-ocr | PASSED | 5.58 |  · outputs/production-validation/offline-sealing-ocr.log |
| local-regression-fixtures | PASSED | 14.66 | Ran 51 tests in 12.262s; OK · outputs/production-validation/local-regression-fixtures.log |
| release-imports | PASSED | 4.07 |  · outputs/production-validation/release-imports.log |
| purity-diagnostics | PASSED | 2.23 | Ran 3 tests in 0.108s; OK · outputs/production-validation/purity-diagnostics.log |
| linked-replay | PASSED | 29.96 |  · outputs/production-validation/linked-replay.log |
| reset-replay | PASSED | 34.11 |  · outputs/production-validation/reset-replay.log |
| crash-replay | PASSED | 28.35 |  · outputs/production-validation/crash-replay.log |
| purity-only-replay | PASSED | 23.04 |  · outputs/production-validation/purity-only-replay.log |
| releasing-replay | PASSED | 19.03 |  · outputs/production-validation/releasing-replay.log |
| standalone-sealing-replay | PASSED | 30.4 |  · outputs/production-validation/standalone-sealing-replay.log |
| linked-debug-close-replay | PASSED | 31.62 |  · outputs/production-validation/linked-debug-close-replay.log |
| http-service-recovery | PASSED | 10.45 |  · outputs/production-validation/http-service-recovery.log |
| desktop-integration | PASSED | 19.37 | Ran 59 tests in 15.997s; OK (skipped=2) · outputs/production-validation/desktop-integration.log |
| sealing-regression | PASSED | 13.02 | Ran 356 tests in 10.243s; OK · outputs/production-validation/sealing-regression.log |
| release-regression | PASSED | 29.27 | Ran 94 tests in 22.318s; OK (skipped=1) · outputs/production-validation/release-regression.log |
| headless-handoff | PASSED | 3.32 | Ran 4 tests in 0.070s; OK · outputs/production-validation/headless-handoff.log |
| virtual-panel | PASSED | 0.67 | Ran 3 tests in 0.504s; OK · outputs/production-validation/virtual-panel.log |
| readiness-early-start | PASSED | 62.83 |  · outputs/production-validation/readiness-early-start.log |
| purity-regression | PASSED | 183.68 | Ran 519 tests in 180.038s; OK · outputs/production-validation/purity-regression.log |
| readiness-linked | PASSED | — | Actual preplaced jewel initialization and linked reuse; no pre-START attempt/evidence/camera ownership (acceptance invoked separately; total duration not captured) · outputs/readiness-linked.log |
| readiness-release | PASSED | — | Actual release model/ROI/frame/processing readiness without verification gating (acceptance invoked separately; total duration not captured) · outputs/readiness-release.log |
| readiness-degraded | PASSED | — | Configurable degraded fallback, no false green, retained uncertainty (acceptance invoked separately; total duration not captured) · outputs/readiness-degraded.log |
| readiness-cancel | PASSED | — | STOP during preparation; no camera acquisition/media; incomplete attempt retained (acceptance invoked separately; total duration not captured) · outputs/readiness-cancel.log |
| operational-readiness | PASSED | 0.62 | Ran 8 tests in 0.524s; OK · outputs/production-validation/operational-readiness.log |
| report-downloads | PASSED | 3.22 | Ran 8 tests in 2.750s; OK · outputs/production-validation/report-downloads.log |
| controller-api | PASSED | 4.93 | Ran 23 tests in 4.491s; OK · outputs/production-validation/controller-api.log |
| source-model-integrity | PASSED | 15.11 |  · outputs/production-validation/source-model-integrity.log |
| publication-jobs | PASSED | 6.54 | Ran 16 tests in 6.151s; OK · outputs/production-validation/publication-jobs.log |
