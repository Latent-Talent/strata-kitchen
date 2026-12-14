# One-run test and benchmark node

Add **Strata Kitchen — Test & Benchmark** from Strata Kitchen/Diagnostics to an otherwise empty workflow. Queue it once while no other generation or GPU-heavy process is running. Default cycles=3, iterations=200, repeats=5, allocator_mode=both_standalone. It is an output node and never caches the diagnostic result.

The node writes a single qualification-*.json under the configured ComfyUI output directory in strata-kitchen/. The absolute path is logged and returned as STRING together with overall status. Upload only that file, even on failure. Atomic checkpoints update the same file after each stage and on interruption. Logs, test counts, benchmark JSON, native telemetry, errors, source commits, library SHA256 and environment information are embedded. No separate report files persist. Child stdout/stderr are capped at 256 KiB each with truncation flagged.

## Default eleven stages

- Runtime preflight and all non-CUDA pytest tests (in a child).
- Native allocator and cudaMallocAsync standalone CUDA tests, including ordinary Torch graph replay, plus MoE and GDN microbenchmarks (six isolated child stages).
- Live native weight, lease lifecycle, and writable-state suites on the running ComfyUI execution thread (three stages, active allocator only).

The node does NOT initialize AIMDO in a second process, change the server allocator, build a library, install packages, reset global caches, or load real checkpoints. It reuses the explicit local .build extension. Existing native admission can evict idle models. Run on an idle GPU; standalone GPU workers require at least 2 GiB driver free memory and one visible GPU. If insufficient, unload models using normal ComfyUI controls, then retry. The active_only option runs only the active allocator's standalone stages (eight total), not a second configuration. To qualify live AIMDO under a different allocator, use the earlier headless command with ComfyUI stopped or restart with that allocator deliberately; no launcher change is required for normal use.

Independent standalone failures are recorded and remaining independent workers run. Benchmarks require CUDA correctness for their allocator; live native suites also require CPU and active-allocator CUDA correctness. An in-process native failure stops subsequent native suites. No pass if a test suite skips or is inconclusive. ComfyUI interruption stops the child process and saves the partial report, then propagates interruption. The scope is synthetic FP32 operator correctness, microbenchmarks, and native memory integration; packed experts, native compiler CUDA graphs, production model throughput, multi-GPU, pressure/concurrency and speculative rollback are not qualified. Requires the existing pytest, PyTorch CUDA and successfully built extension. The new orchestration requires actual runtime testing; earlier headless GPU passes do not validate this node itself.

## Hardware result

The maintainer successfully ran the node on RTX 4090: all 11 stages passed, 58 CPU tests, 30 CUDA tests per allocator, 23.72 s total. See [live qualification](qualification/RTX4090-PHASE2-LIVE.md). This verifies the successful workflow path; cancellation and failure behavior in the full server remain unqualified.
