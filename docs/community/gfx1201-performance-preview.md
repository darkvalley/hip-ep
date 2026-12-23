# gfx1201 / Windows ROCm 10 community performance preview

Experimental source preview, based on release/rocm10-gfx1201-rc3
(50df13ee0336c151d6dfbaae7dea050fb982aff0). Not an official release.
Requires the companion darkvalley/amdgpu-server community performance preview
for phase-specific request fields. No model changes, weights, cached machine code
or binaries are distributed here.

## Changes and use

- Dynamic hyper-connection kernel selection, opt-in through
  `HIPDNN_EP_HC_EXPERIMENTAL=1`; default HC1024 remains available.
  See the server preview for the phase-specific API and fallback semantics.
- Shared LLVM ORC runtime JIT, opt-in `HIPDNN_EP_SHARED_JIT=1`. The process
  reuses existing runtime/plugin JIT infrastructure. Separate model JITDylibs
  are retained. The value is read once per process; there is no automatic
  fallback after partial shared initialization.
- `HIPDNN_EP_TIMING=1` emits startup-stage timings. They are wall-clock
  measurements; do not sum overlapping stages.
- QMoE tuning uses existing environment options, not a new kernel change:
  `HIPDNN_EP_QMOE_FUSED_MAX_TOKENS=8`, `HIPDNN_EP_QMOE_BURST=1`,
  `HIPDNN_EP_QMOE_EXPERT_MAJOR=2`, `HIPDNN_EP_QMOE_BURST_FC2_FUSED=1`.
  These are experimental settings, not proposed global defaults.

## Prior local validation (2026-12-23)

AMD Radeon AI PRO R9700 (gfx1201, 32 GB), native Windows, ROCm 10,
MSVC/Ninja, ONNX Runtime GenAI 0.20.0. RC3 baseline wheel smoke tests:
12/12 passed (three clean processes, four tests each, CPU fallback disabled).
The targeted HC512/HC1024 regression comparison passed 42 checks.
The dynamic HC path passed direct GPU numerical checks, ORT regression
and phase-switch checks; the included direct ABI test is Windows/gfx1201 only.
Shared JIT on/off numerical and multi-session lifetime checks passed locally.
The final combined runtime passed all six A/B/A server-start runs with
identical generated output (SHA-256
6e499d7161cfbacf5e042712387bd64fb75c5922bf85b44d21e413efae3017a1).

| Metric | Isolated JIT | Shared JIT | Reduction |
| --- | ---: | ---: | ---: |
| Mean server startup | 56.81 s | 32.41 s | 43.0% |
| JIT artifact initialization | 29.54 s | 8.79 s | 70.2% |

The initial reference start was unusually slow; six runs are not a broad
hardware study. No demonstrated decode throughput improvement is claimed
for shared JIT. QMoE tuning showed substantial performance variability.
Direct HC prefill tests fell back; decode HC736 showed actual dispatch hits
without fallback in the corresponding recorded phase. No proven prefill
speedup is claimed. Tested only on the stated local stack.

## Reproduce

Use the existing project build procedure with compatible ROCm 10/LLVM/MLIR.
In a prepared numeric-test environment run the existing
`test_hyper_connection.py` and included
`test_hyper_connection_qwen4_decode.py` using the AMDGPU EP, with CPU
fallback disabled. For direct GPU ABI verification:
`python test/community/gfx1201_hc_numeric.py --bin <directory containing HIP runtime and custom_kernels_gfx1201.dll>`.
Compare isolated/shared under identical conditions in separate processes,
setting `HIPDNN_EP_SHARED_JIT=0` or `1`. Record real startup, output hashes
and phase counters, not merely API success. Do not warm up before timing.

Persistent ORC object-code cache (INIT-P2) and MLIR compilation cache
(INIT-P5) are future work, not implemented or validated by this preview.
