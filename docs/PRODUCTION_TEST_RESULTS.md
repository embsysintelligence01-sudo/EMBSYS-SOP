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
| crash-replay | PASSED | 28.35 |  · outputs/production-validation/crash-replay.log |
| releasing-replay | PASSED | 19.03 |  · outputs/production-validation/releasing-replay.log |
| standalone-sealing-replay | PASSED | 30.4 |  · outputs/production-validation/standalone-sealing-replay.log |
| linked-debug-close-replay | PASSED | 31.62 |  · outputs/production-validation/linked-debug-close-replay.log |
| http-service-recovery | PASSED | 10.45 |  · outputs/production-validation/http-service-recovery.log |
| desktop-integration | PASSED | 19.37 | Ran 59 tests in 15.997s; OK (skipped=2) · outputs/production-validation/desktop-integration.log |
| sealing-regression | PASSED | 13.02 | Ran 356 tests in 10.243s; OK · outputs/production-validation/sealing-regression.log |
| release-regression | PASSED | 29.27 | Ran 94 tests in 22.318s; OK (skipped=1) · outputs/production-validation/release-regression.log |
| virtual-panel | PASSED | 0.67 | Ran 3 tests in 0.504s; OK · outputs/production-validation/virtual-panel.log |
| readiness-release | PASSED | — | Actual release model/ROI/frame/processing readiness without verification gating (acceptance invoked separately; total duration not captured) · outputs/readiness-release.log |
| readiness-cancel | PASSED | — | STOP during preparation; no camera acquisition/media; incomplete attempt retained (acceptance invoked separately; total duration not captured) · outputs/readiness-cancel.log |
| report-downloads | PASSED | 3.22 | Ran 8 tests in 2.750s; OK · outputs/production-validation/report-downloads.log |
| readiness-linked | PASSED | 59.62 |  · outputs/production-validation/readiness-linked.log |
| readiness-degraded | PASSED | 44.0 |  · outputs/production-validation/readiness-degraded.log |
| readiness-early-start | PASSED | 55.85 |  · outputs/production-validation/readiness-early-start.log |
| purity-only-replay | PASSED | 21.98 |  · outputs/production-validation/purity-only-replay.log |
| operational-readiness | PASSED | 0.62 | Ran 10 tests in 0.526s; OK · outputs/production-validation/operational-readiness.log |
| headless-handoff | PASSED | 2.27 | Ran 4 tests in 0.069s; OK · outputs/production-validation/headless-handoff.log |
| reset-replay | PASSED | 27.89 |  · outputs/production-validation/reset-replay.log |
| controller-api | PASSED | 4.83 | Ran 23 tests in 4.216s; OK · outputs/production-validation/controller-api.log |
| purity-diagnostics | PASSED | 2.22 | Ran 3 tests in 0.107s; OK · outputs/production-validation/purity-diagnostics.log |
| stone-initialization-controls | PASSED | 5.68 |  · outputs/production-validation/stone-initialization-controls.log |
| purity-regression | PASSED | 179.91 | Ran 566 tests in 177.084s; OK · outputs/production-validation/purity-regression.log |
| source-model-integrity | PASSED | 8.59 |  · outputs/production-validation/source-model-integrity.log |
| linked-replay | PASSED | 26.49 |  · outputs/production-validation/linked-replay.log |
| publication-jobs | PASSED | 6.74 | Ran 16 tests in 6.532s; OK · outputs/production-validation/publication-jobs.log |
