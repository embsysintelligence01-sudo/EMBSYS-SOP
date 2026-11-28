# Production integration test results

Camera-free automated validation. Physical USB disconnect/reconnect, serial hardware, monitor hot unplug and power-cycle testing are pending.

| Check | Status | Time (s) | Detail |
|---|---|---:|---|
| debug-close-replay | PASSED | 14.46 |  · outputs/production-validation/debug-close-replay.log |
| model-budget | PASSED | 2.562 | Ran 1 test in 2.562s; OK · outputs/model-budget-tests.log |
| model-cache-replay | PASSED | 19.07 |  · outputs/production-validation/model-cache-replay.log |
| offline-sealing-ocr | PASSED | 5.58 |  · outputs/production-validation/offline-sealing-ocr.log |
| local-regression-fixtures | PASSED | 14.66 | Ran 51 tests in 12.262s; OK · outputs/production-validation/local-regression-fixtures.log |
| virtual-panel | PASSED | 0.21 | Ran 2 tests in 0.071s; OK · outputs/production-validation/virtual-panel.log |
| release-imports | PASSED | 4.07 |  · outputs/production-validation/release-imports.log |
| purity-diagnostics | PASSED | 2.23 | Ran 3 tests in 0.108s; OK · outputs/production-validation/purity-diagnostics.log |
| sealing-regression | PASSED | 13.55 | Ran 356 tests in 9.451s; OK · outputs/production-validation/sealing-regression.log |
| source-model-integrity | PASSED | 12.3 |  · outputs/production-validation/source-model-integrity.log |
| headless-handoff | PASSED | 2.57 | Ran 4 tests in 0.068s; OK · outputs/production-validation/headless-handoff.log |
| linked-replay | PASSED | 29.96 |  · outputs/production-validation/linked-replay.log |
| reset-replay | PASSED | 34.11 |  · outputs/production-validation/reset-replay.log |
| crash-replay | PASSED | 28.35 |  · outputs/production-validation/crash-replay.log |
| purity-only-replay | PASSED | 23.04 |  · outputs/production-validation/purity-only-replay.log |
| controller-api | PASSED | 4.93 | Ran 23 tests in 4.219s; OK · outputs/production-validation/controller-api.log |
| desktop-integration | PASSED | 20.48 | Ran 50 tests in 17.469s; OK (skipped=2) · outputs/production-validation/desktop-integration.log |
| releasing-replay | PASSED | 19.03 |  · outputs/production-validation/releasing-replay.log |
| standalone-sealing-replay | PASSED | 30.4 |  · outputs/production-validation/standalone-sealing-replay.log |
| purity-regression | PASSED | 174.78 | Ran 519 tests in 171.392s; OK · outputs/production-validation/purity-regression.log |
| linked-debug-close-replay | PASSED | 31.62 |  · outputs/production-validation/linked-debug-close-replay.log |
| release-regression | PASSED | 28.85 | Ran 94 tests in 21.848s; OK (skipped=1) · outputs/production-validation/release-regression.log |
| http-service-recovery | PASSED | 10.45 |  · outputs/production-validation/http-service-recovery.log |
| publication-jobs | PASSED | 5.89 | Ran 16 tests in 5.647s; OK · outputs/production-validation/publication-jobs.log |
