# One-run test and benchmark node

Add **Strata Kitchen — Test & Benchmark** from Strata Kitchen/Diagnostics to an otherwise empty workflow. Queue it once while no other generation or GPU-heavy process is running. Default cycles=3, iterations=200, repeats=5, allocator_mode=both_standalone, profile=routed_phase4. Rebuild the CUDA extension after updating to Phase 4, with ComfyUI stopped. It is an output node and never caches the diagnostic result.

The node writes a single qualification-*.json under the configured ComfyUI output directory in strata-kitchen/. The absolute path is logged and returned as STRING together with overall status. Upload only that file, even on failure. Atomic checkpoints update the same file after each stage and on interruption. Logs, test counts, benchmark JSON, native telemetry, errors, source commits, library SHA256 and environment information are embedded. No separate report files persist. Child stdout/stderr are capped at 256 KiB each with truncation flagged.

## Baseline profile (eleven stages)

- Runtime preflight and all non-CUDA pytest tests (in a child).
- Native allocator and cudaMallocAsync standalone CUDA tests, including ordinary Torch graph replay, plus MoE and GDN microbenchmarks (six isolated child stages).
- Live native weight, lease lifecycle, and writable-state suites on the running ComfyUI execution thread (three stages, active allocator only).

The node does NOT initialize AIMDO in a second process, change the server allocator, build a library, install packages, reset global caches, or load real checkpoints. It reuses the explicit local .build extension. Existing native admission can evict idle models. Run on an idle GPU; standalone GPU workers require at least 2 GiB driver free memory and one visible GPU. If insufficient, unload models using normal ComfyUI controls, then retry. The active_only option runs only the active allocator's standalone stages, not a second configuration. To qualify live AIMDO under a different allocator, use the earlier headless command with ComfyUI stopped or restart with that allocator deliberately; no launcher change is required for normal use.

Independent standalone failures are recorded and remaining independent workers run. Benchmarks require CUDA correctness for their allocator; live native suites also require CPU and active-allocator CUDA correctness. An in-process native failure stops subsequent native suites. No pass if a test suite skips or is inconclusive. ComfyUI interruption stops the child process and saves the partial report, then propagates interruption. The scope is synthetic FP32 operator correctness, microbenchmarks, and native memory integration; packed experts, native compiler CUDA graphs, production model throughput, multi-GPU, pressure/concurrency and speculative rollback are not qualified. Requires the existing pytest, PyTorch CUDA and successfully built extension. The new orchestration requires actual runtime testing; earlier headless GPU passes do not validate this node itself.

## Hardware result

The maintainer successfully ran the node on RTX 4090: all 11 stages passed, 58 CPU tests, 30 CUDA tests per allocator, 23.72 s total. See [live qualification](qualification/RTX4090-PHASE2-LIVE.md). This verifies the successful workflow path; cancellation and failure behavior in the full server remain unqualified.

## Packed Phase 3 profile

Seven stages with both standalone allocators; five with active_only. No repetition of the earlier baseline tests. Full runs all three profiles with shared preflight (23 or 16 stages).

- Runtime preflight verifies the rebuilt extension, including packed_gemv_out.
- CPU: scalar oracle vs vectorized dequantization, known blocks, packed tensor validation, safetensors byte-preserving round trip for Q4_K, IQ4_XS and IQ3_S.
- For each allocator: CUDA decode and fused same-bank packed matvec parity, stream and graph replay, output alias/shape rejection, live allocation stability. Matched benchmarks compare fused packed with eager decode+matmul and already-resident FP32 matmul, across 15 format/geometry/token cases per allocator.
- Live native AIMDO: load each raw uint8 packed bank through the native cast path, confirm byte and output parity, partial eviction and reacquisition, final cleanup, with three cycles per format by default.

The fused operator directly decodes each GGML block during FP32 dot products without materializing dense GPU weights, with caller-owned output and zero kernel workspace. It supports multiple tokens sharing a bank, not routed multi-expert fusion, quantized activations or optimized grouped prefill yet. Benchmarks use synthetic packed matrices, not a checkpoint. A resident FP32 baseline may be faster; speedup is measured, not assumed. Packed storage and raw native cast are experimental and must qualify before model use. No dependency upgrades or allocator changes. No claim of actual LLM throughput.

Rebuild command (with ComfyUI stopped): activate the existing ComfyUI venv in the Strata Kitchen checkout and run python -m strata_kitchen.build. Restart, select packed_phase3 on the existing Test & Benchmark node, queue once, upload the single qualification JSON. No changes to model files.


## Routed Phase 4 profile (default)

Seven stages (five active_only). Runtime preflight, routed CPU reference and profile runner tests, two isolated allocator CUDA correctness suites and matched grouped expert benchmarks, live mixed-format packed bank with native cast/reclamation. See [Phase 4](PHASE_4.md) for pinned Strata source references and deliberate deviations. The three providers measured are previous sequential packed GEMV calls, grouped tile1 and grouped tile4. No rerun of previously qualified baseline/packed tests unless full is selected. The new CUDA operator must be rebuilt and the server restarted. Upload one JSON report as before. Q8_1, real checkpoints and end-to-end throughput remain unqualified.

## Q8_1 Phase 5 (default)

Select q81_phase5. Seven stages (five active_only), matched DP4A vs grouped FP32 timings, separate quantization delta and staged reference parity, live native lease. Rebuild first. Full includes 29 stages (20 active_only). See [Q8 phase](Q8_PHASE.md).

Q8_1 optimization update: the q81_phase5 profile now includes the full-group DP4A candidate, six matched paths and 256-expert/64-token cases. Rebuild and use the same profile. See Q8_PHASE.md.

Fused epilogue update: q81_phase5 now includes 8/16-lane fused gate/up SwiGLU quantization, interleaved samples and standalone short-batch graph replay, with full 256-expert native lease. Rebuild first; default profile remains unchanged.
