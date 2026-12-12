# Purity inference scheduling

Current Logic remains the production default. Select **Inference resources** in the standalone application before connecting the camera. Production accepts the same live mode strings through `EMBSYS_PURITY_RESOURCE_MODE` in the controller environment.

| Mode | Runtime behavior |
|---|---|
| Current Logic | Existing inference dispatch and activity cadence with task profiling. |
| CPU Budget Optimization | One native thread for the configured OpenVINO, ONNX Runtime, PyTorch, OpenCV, BLAS and FAISS work, with shared admission. |
| Priority-Based Inference Scheduling | Default model thread settings with shared priority admission and reserved capacity for the live gold and grip paths. |
| Complete Resource Optimization | Native thread limits and priority admission, with exact observation reuse and adaptive idle stone refresh. |
| Offline Compare | Runs the four live modes sequentially on one Full HD file through **Compare recorded session**. The live selection uses Current Logic. |

MediaPipe does not expose a per-instance thread limit through the installed API. Its hand calls are charged two scheduler slots. Encoder subprocesses retain their lower OS priority and existing encoding settings. A queued inference job can be prioritized before it starts. Native inference already in progress runs to completion.

The adaptive stone refresh operates only with valid corner geometry on a stationary idle bench. Movement, a pending grip, or an active cycle restores the existing stone cadence. The acid scheduler retains idle residue checks and raises their priority during an activity. Reference creation, candidate cutoffs, hand checks, evidence encoding, and tests for accepting an observation retain their existing rules.

Run the comparison from the project directory:

```bash
runtime/environments/purity/bin/python development/benchmark_purity_resources.py \
  --replay /path/to/full-hd-session.avi \
  --output outputs/purity-resource-comparison \
  --repeat 2
```

Each completed run writes `inference_resources.json` with model and admission latency, caller-thread CPU, captured-frame age, and gold-task overlap. The benchmark joins these with recording, CPU, memory, swap, and STOP measurements. Caller-thread CPU excludes work on a model's native helper threads. Overlap groups record the tasks active at the start of inference. They describe correlation and can be compared with controlled single-task contention tests.

Identity accuracy and physical pickup miss rates require independently labelled footage. Unassigned pickups, confirmed ownership, rubbing and baseline outcomes, verified patch detection, and fresh application are reported separately.
