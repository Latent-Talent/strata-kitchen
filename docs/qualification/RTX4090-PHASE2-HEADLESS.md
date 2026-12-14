# Phase 2 headless native memory qualification — RTX 4090

Maintainer-provided summary and six suite reports. Source revision not embedded in reports. These are user-run results, not CI artifacts. RTX 4090, PyTorch 2.15.0+cu132, CUDA 13.2, installed ComfyUI, AIMDO enabled, ModelPatcherDynamic under both allocators.

## Results

Summary status passed; all six stage exit codes zero.

| Suite | native | cudaMallocAsync |
|---|---|---|
| weights | passed | passed |
| leases | passed | passed |
| state | passed | passed |

Weights: each allocator ran three probes (native reference 2 MiB, Strata 2 MiB, Strata 4 MiB), three cycles per probe. All 18 cycles showed output parity, observed VBAR path, native resident bytes 33,554,432 before partial unload and zero afterward, native-reported freed bytes 33,554,432, and driver free bytes increased by exactly 33,554,432. Each probe finished with zero native and Torch live allocated bytes. Both Strata probes returned driver free bytes to their respective pre-probe baseline under each allocator. The first eager native probe ended with 190 MiB (native) or 220 MiB (async) less driver free memory than at its start, despite zero live Torch bytes; exact cause not measured. Subsequent probes did not increase this retained amount.

Leases: both allocators passed injected exceptions before and after launch, numerical recovery, three cycles of clone/other/original switches and second-model reload. Pending cast tracking available; live Torch bytes constant at 263,168 across reported switch checkpoints. Driver free memory stepped down on initial second-model admission and remained stable thereafter. Reports do not include a final driver snapshot after all lease-suite cleanup.

State: all six cycles passed output and CPU snapshot parity. Native resident bytes 33,554,432 -> 0 and driver free increase 33,554,432 in every cycle. Live Torch bytes constant (25,600 native; 24,704 async). Driver post-unload free bytes decreased by 2 MiB after cycle one, then stabilized.

## Gate decision

Initial headless native integration is qualified for the tested synthetic FP32 single-bank and writable state paths. The observed driver reclamation agrees with native counters. No further repetitions of these six stages are required before developing packed kernels. These results support using the native cast and state lifecycle rather than an independent cache, but do not qualify simultaneous packed bank leases, native compiler CUDA graphs, real-model memory pressure, asynchronous writable-state cleanup, concurrent prompts, long-duration leak freedom, or production model parity. No automatic model acceleration or custom-node discovery has been tested. Keep cudaMallocAsync supported; no reason from these tests to alter the user's allocator settings.

Next: establish a byte-exact packed tensor descriptor and independent reference for the selected GGML format; then a standalone fused packed expert operator and a native lease qualification for its actual storage representation. Preserve source quantization without requantization; compare against existing Kitchen optimized paths before automatic enablement.
