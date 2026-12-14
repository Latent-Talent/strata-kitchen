# Phase 2 — native integration, first diagnostic

Status: first opt-in ComfyUI integration prototype. Phase 1 standalone hardware qualification passed. The new diagnostic has not yet run in the real ComfyUI process. The five CPU mock-lease tests cover acquisition scope, caller-owned output, no copy of the leased bank, cleanup on exceptions and rejection of unsupported geometry/API. Mock results are not AIMDO evidence.

## Design

The custom node registers only StrataKitchenMemoryProbe; importing does not build/load CUDA, modify loader functions, patch model forwards, change registry priority, or change any global memory setting. When executed, it uses the running ComfyUI's actual CoreModelPatcher, load_models_gpu, CastBiasWeightContext(offloadable=True), and native partially_unload/unload_model_and_clones. It does not emulate AIMDO initialization outside ComfyUI.

A small synthetic FP32 manual_cast.Linear bank stores [T*8,2048] values. A single cast lease gives a view [T,8,2048] to the previously qualified MoE reduction. This is not packed MoE GEMM; it is a concrete test of passing borrowed native weight storage to a CUDA operator and releasing it according to native stream ordering. State is held only during the call. The native helper never retains a pointer or view. The diagnostic synchronizes only AFTER lease exit, compares against independent CPU FP64 arithmetic, checks pending VBAR casts when exposed, requests partial reclamation of its own patcher, and reacquires through native admission. Final cleanup targets only the synthetic model and its clones. The normal native admission call can evict inactive models, so run while ComfyUI is idle.

A pass requires a dynamic patcher, observed VBAR path, successful numeric comparisons and actual reduction in native loaded bytes after each partial unload, no new tracked pending casts, and zero native loaded bytes after final unload. If the allocator chooses not to establish resident pages, or required telemetry is unavailable, report inconclusive rather than treating numerical success as a paging pass. Driver free bytes and Torch bytes are observations, not strict leak thresholds. Native caches may legitimately retain capacity. This test does not yet prove reclamation during dynamic-to-dynamic pressure or concurrent prompt execution.

## Install and test

Use the existing source checkout in ~/strata-kitchen. Switch to phase-2-native-integration. The CUDA sources are unchanged from Phase 1; the existing compiled extension marker remains valid. If absent, build explicitly with the same ComfyUI Python environment. Install the checkout as a custom node (symlink is sufficient on Linux/WSL). Do not overwrite an existing directory or symlink. Restart ComfyUI normally with its existing allocator and AIMDO settings.

Search for **Strata Kitchen — Native Memory Probe**, add it to an otherwise empty workflow, select strata, cycles=3, tokens=32, require_dynamic=true, and queue. The output JSON is printed to the ComfyUI terminal and returned as STRING. Save or copy it for review. No real model file is needed. Do not run while another request is active.

Repeat with native backend if needed to isolate failures in native casting versus the CUDA bridge. If AIMDO is disabled, stop and inspect the existing ComfyUI configuration; do not enable it from this node or change allocator flags.

## Remaining gates

- Real installed-version compatibility, actual native VBAR residency and reclamation.
- Multi-bank packed formats and lease aliasing; native ModelState lifecycle for recurrent state.
- Pressure from a second managed model, clone switching, actual diffusion/LLM workflow switching, cancellation under native execution.
- Matched full-layer comparison versus Kitchen fused GDN; shape and patch-aware model adapters.
- Explicit model-local acceleration configuration. No transparent default loader hook or automatic enablement until the above tests pass.

## Headless qualification before installing the node

See [HEADLESS_QUALIFICATION.md](HEADLESS_QUALIFICATION.md). From the source checkout, run python scripts/qualify_comfy.py --comfy-root ~/ComfyUI in the existing virtual environment. No custom node installation or server startup required. Complete all six independent stages before trying the workflow node. Headless tests still need to run on the target installation.

## Hardware state qualification update

Both headless writable-state stages passed on RTX 4090 with AIMDO enabled and ModelPatcherDynamic. Six cycles recovered exactly 32 MiB of driver free memory per unload, with output/snapshot parity and constant live Torch bytes within each allocator. See [state qualification results](qualification/RTX4090-PHASE2-STATE.md). The supplied summary covers only state; weight and lease lifecycle results remain outstanding. No real-model acceleration or full native integration pass is claimed.

## Full headless hardware qualification update

All six initial headless stages passed on the installed ComfyUI with AIMDO enabled, across both allocators. The remaining weight and lease tests are no longer outstanding. All 18 weight and six state unload cycles recovered exactly 32 MiB of driver free memory. Both Strata weight probes returned to their pre-probe driver free baselines and zero live Torch bytes. See [complete headless qualification](qualification/RTX4090-PHASE2-HEADLESS.md). Proceed to packed operator development; preserve the remaining production integration gates. Custom node installation is not required for the next standalone tests.

## One-run workflow qualification

See [Test & Benchmark node](QUALIFICATION_NODE.md). It consolidates standalone CPU/CUDA tests, both standalone allocator benchmarks, and live native integration checks into one output JSON file. No separate upload of individual reports is needed.

## Live workflow hardware qualification update

The installed Test & Benchmark node passed all 11 stages on RTX 4090 with ComfyUI 9d1abc0, Kitchen 0.2.43 and AIMDO 0.6.2. Both standalone allocators passed; the live native tests ran with cudaMallocAsync. See [live qualification results](qualification/RTX4090-PHASE2-LIVE.md). Proceed to packed formats; preserve production gates.
