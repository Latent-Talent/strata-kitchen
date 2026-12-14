# Live ComfyUI qualification — RTX 4090

Maintainer-supplied one-file report qualification-20261214T053849Z-e0a6f908.json. Started 2026-12-14 05:38:49.118756 UTC, finished 05:39:12.837036 UTC, elapsed 23.71828 s. User-run results, not independently reproduced or CI artifacts.

## Exact environment

- Strata Kitchen 8f2e8402790ace8b15f01e9ac8989065028b7e1a
- ComfyUI 9d1abc0aca81b7fc0fe8a7e8817560910e83ffac
- Comfy Kitchen 0.2.43; comfy-aimdo 0.6.2
- PyTorch 2.15.0+cu132, reported CUDA 13.2, Python 3.12.3
- WSL2 Linux 6.18.58.1-microsoft-standard-WSL2, RTX 4090, one visible GPU
- Running ComfyUI allocator cudaMallocAsync; AIMDO enabled, ModelPatcherDynamic
- Library SHA256 33a1a0a070227c1fc44a589f04b5d06ad60ec74c555ba4e612ae19bdb133ad60
- cycles=3, iterations=200, repeats=5, allocator_mode=both_standalone

## Results

Overall passed, all eleven stages passed, no pytest failures, errors or skips and no child timeouts.

| Stage | Seconds |
|---|---:|
| Runtime preflight | 0.0014 |
| CPU tests (58 passed) | 3.6874 |
| Native CUDA tests (30 passed) | 3.4974 |
| Native MoE benchmark | 2.9602 |
| Native GDN benchmark | 4.1708 |
| cudaMallocAsync CUDA tests (30 passed) | 2.8567 |
| cudaMallocAsync MoE benchmark | 2.6725 |
| cudaMallocAsync GDN benchmark | 3.3915 |
| Live weights | 0.1363 |
| Live leases | 0.0546 |
| Live state | 0.1595 |

## Benchmark summary

Median and range of per-geometry wall-speedup ratios over our eager reference. Not comparisons to optimized Kitchen kernels or full LLM throughput.

| Operator | Allocator | Min speedup | Median | Max | Strata wall range, us |
|---|---|---:|---:|---:|---:|
| MoE combine | native | 5.22 | 7.25 | 9.90 | 11.32–14.95 |
| MoE combine | cudaMallocAsync | 4.77 | 5.94 | 9.61 | 13.03–16.21 |
| GDN step | native | 2.81 | 4.80 | 9.48 | 15.69–66.00 |
| GDN step | cudaMallocAsync | 4.25 | 6.80 | 10.81 | 15.99–31.67 |

Native GDN head-major 8/16-head case recorded 65.99995 us Strata wall latency versus 15.99365 us under async. Earlier qualification observed much lower native latency for this case. Investigate timing variance with controlled repetitions and profiling before drawing conclusions about the cause; not a correctness failure.

## Live memory observations

Nine weight and three writable state cycles each reclaimed exactly 33,554,432 bytes of native loaded memory and driver free memory. Output parity passed throughout, VBAR path present in weight probes, state snapshot parity passed. Exceptions before/after launch, clone and independent model switching, and second model reload passed. Both Strata weight probes returned to their own pre-probe driver free baseline.

| Checkpoint | Driver free bytes | Torch allocated bytes | Torch reserved bytes | Loaded model count | Pending VBAR casts |
|---|---:|---:|---:|---:|---:|
| Before | 24104665088 | 0 | 0 | 0 | 0 |
| After weights | 24022876160 | 0 | 0 | 0 | 0 |
| After leases | 23989321728 | 0 | 33554432 | 0 | 0 |
| After state / final | 23989321728 | 0 | 33554432 | 0 | 0 |

Total additional driver-level usage 110 MiB: 78 MiB during the initial reference weight probe, 32 MiB during leases (matching increase in reported Torch reserved bytes), zero during state. The first 78 MiB is not attributed by this telemetry; do not declare complete leak freedom. No outstanding models, live Torch allocations or pending casts. Multiple long-running queued requests are still untested.

## Gate decision

The installed custom node, successful one-report orchestration and initial live synthetic native memory paths are qualified with the running asynchronous allocator. Both standalone allocator modes passed; live tests in this particular run used cudaMallocAsync only, with previous headless results covering both. No additional identical baseline run required before proceeding to packed format development. Failure/cancellation of the complete workflow orchestration, real-model pressure, simultaneous packed leases, native compiler graphs, production async state handling, speculative rollback and end-to-end LLM parity/performance remain open gates. Keep actual ComfyUI allocator settings unchanged.
