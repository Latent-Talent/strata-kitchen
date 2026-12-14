# Architecture and delivery plan

Date: 2026-12-13. Status: proposed, source-reviewed; not implemented or GPU-tested.

## 1. Scope and acceptance hierarchy

P0 invariants: unmodified core/package files, default allocator, native model admission and reclamation, no stale pointers, no model duplication, correct native model semantics. P1: actual performance improvement on Ada. P2: transparent stock-loader integration, broader quantizations/architectures, persistent caches. A feature that cannot meet P0 is disabled, even if faster in isolation. Do not inherit implementation choices from any private/custom Qwen4 branch.

## 2. Integration alternatives

| Alternative | Decision |
|---|---|
| Full Strata runtime embedded in ComfyUI | Reject initially: its own residency, scheduler, raw allocations and state contracts would need substantial changes. |
| Independent external Strata service | Reject for this project: cannot share native model state/residency reliably. |
| Kernel-only provider using Kitchen registry | Adopt for exactly matching operation contracts. Registration alone does not change model forwards, and register() does not insert a new name into priority order. |
| Model-local fused operator adapter | Adopt for MoE/QSA/GDN contracts not exposed by Kitchen. |
| Standalone CLIP loader/patch node | Adopt for MVP, return real native CLIP/patcher-compatible objects. Prefer upstream Qwen4 when available; optional adapter for unsupported core versions. |
| Transparent stock loader interception | Later, version-gated, reversible and cooperative with existing hooks. Do not stack multiple global wrappers. |
| Separate external VRAM expert pool | Reject initially; revisit only with demonstrably reclaimable managed storage or upstream allocator integration. |

No mandatory dependency on Native LLM API or PK Calibrator. Optional adapters may be added after native behavior passes.

## 3. Package layout (proposed)

    strata-kitchen/
      __init__.py                 # optional ComfyUI node entry; no heavy GPU allocation
      pyproject.toml              # extension/build metadata
      strata_kitchen/
        capabilities.py           # per-device, per-op, per-layout probe
        dispatch.py               # scoped native/strata/auto selection
        ops.py                    # registered Torch operators + reference paths
        layouts/                  # typed packed layout descriptors, converters
        bridge/                   # C++/CUDA bindings, upstream kernel adapters
        comfy/
          loader.py               # opt-in CLIP loader
          adapters/               # model-local forward substitutions
          lifecycle.py            # leases, admission, graph epochs, cleanup
          state.py                # native managed state integration
        diagnostics.py
      third_party/               # only approved pinned sources + notices
      tests/                     # standalone kernel + ComfyUI integration
      benchmarks/
      docs/

Prefer a buildable kernel package independent of ComfyUI imports and an optional custom-node front end. Ship explicit build/install instructions; no compilation, dependency upgrades, downloads or allocations as a surprise at node discovery. Version matrix tracks PyTorch, CUDA toolkit/ABI, Python, SM, ComfyUI, Kitchen and AIMDO. Initial Linux/WSL2 SM89; Windows and other GPUs follow after qualification.

## 4. Kernel ABI and memory ownership

Use namespaced torch.library/ATen custom operators and C++ CUDA bindings. Each operator declares tensor schemas, mutations/aliasing (especially GDN state), dtype/device/layout/shape constraints, scratch byte query, output shape, and capture eligibility. Register fake/meta implementations where useful; run torch.library.opcheck where applicable plus independent numerical tests. Do not claim opcheck establishes mathematical parity.

Inputs: tensors, scalar shape/algorithm metadata, explicit caller-owned workspace and outputs where appropriate. Current CUDA device guard and current PyTorch CUDA stream; no implicit default stream or host synchronization. If a side stream is necessary, use explicit events and allocator-compatible lifetime tracking (record_stream for applicable PyTorch storage); AIMDO-backed pointers require the native lease and completion contract, not merely record_stream. No pointers retained by extension between calls. Verify alignment, bounds, contiguous strides, capacity, dtype and actual device. Use checked scratch arithmetic, guard integer overflow. No hidden cudaMalloc/cudaFree, process-static GPU pointer caches, automatic device-wide synchronization or unbounded workspaces.

Use native cast contexts (CastBiasWeightContext, MoEExperts._cast_bank where present) for weights; never bypass weight functions/LoRA patches. Keep leases through the final dependent kernel on the correct stream, release in finally. Do not assume separate gate/up and down leases can coexist: native cast buffers may alias/recycle on misses; stage projections or prove simultaneous independent storage before a fused whole-expert call. This is a major design gate for Strata blob fusion. For a compatible fused blob, prefer a single managed packed module with an explicit adapter and patch semantics; avoid duplicating full banks just to concatenate.

### Resource ownership

| Resource | Owner | Lifetime |
|---|---|---|
| Packed weights / codebooks / scale tensors | Native registered model parameters or compatible managed buffers | Native model lifecycle |
| Routing / activation / outputs | PyTorch | Request or operation |
| Expert pointer table | Request tensors tied to current leases | Operation or verified capture scope |
| Temporary scratch | Caller-managed PyTorch tensors, budgeted before allocation | Request |
| KV/recurrent/QSA/PLE state | Native ModelState / managed state model where supported | Explicit request or conversation snapshot |
| MTP/draft weights | Native additional model patcher or architecture-owned registered weights | Native admission/eviction |
| CUDA graph and graph pool | Explicit request owner | Request initially |
| Host PLE backing | Native mmap/managed host storage, sparse row gather | Managed host lifecycle |

No persistent unmanaged device tensors or unaccounted pinned RAM. A managed tensor resource must be truly releasable, not merely included in a byte estimate. Count logical vs resident storage separately, dedup shared storages, do not count reserved allocator bytes twice. Use conservative admission peak = concurrent live activations + scratch + state + graph-private memory + required weight leases. Native free-memory estimates are advisory; recheck before allocation, reduce chunk/window or fall back before OOM. Do not clear caches or evict unrelated active prompts arbitrarily.

### AIMDO and eviction

Upstream dynamic-to-dynamic free_memory may not call partially_unload; no public partial-VRAM callback was found. ON_DETACH is late and may run for a clone swap with unpatch_all=False. Therefore do not design around callbacks alone. MVP releases non-weight acceleration allocations at request exit (success, cancellation, exception) and leaves all idle GPU residency to native managed weights/state. Register extra models with native patchers, use ModelState snapshot/release where supported and verify actual reclamation. Persistent resource pools are forbidden until a pressure-path experiment proves they can be reclaimed in both dynamic-to-dynamic and conventional admission. If an exposed path cannot meet that test, leave feature disabled or propose a minimal upstream API separately; no blanket global free_memory monkeypatch.

### Graphs

Capture only after kernel warmup, shape validation, stable address checks, admitted workspace and demonstrated lifetime of all input/weight/state buffers. Graph key includes model identity, patch revision, device, weight layout, mapping/residency generation, state layout/capacity, request shape and backend configuration. Native virtual addresses alone are insufficient evidence of valid replay. Initially request-scoped, with leases held for graph lifetime only where feasible; don't pin the whole model invisibly. If native paging cannot supply a safe replay lease, use eager or capture a smaller purely resident segment. Destroy graph and release dependencies before reclaiming/moving backing buffers; test allocator compatibility, cancellation and replay after attempted eviction. No automatic retry after illegal address/device-side assert.

## 5. Dispatch

Modes: native (baseline), strata (prefer compatible verified ops, log fallbacks), auto (validated measured policy), optional strict test mode (error instead of silent fallback). Explicit operator provider or scoped Kitchen use_backend; no process-global priority changes. Kitchen registry's current compute capability is cached from current device, so independently verify each tensor's actual device/capability. Scope selection to synchronous execution; thread-local context is not automatically safe across awaits or thread hops. For each op key record architecture, dtypes, layout, shape, token count, routing pattern, patch state, capture mode, workspace limit and device. Unsupported cases fall back before launch. Failures after mutation require rollback or abort; never retry against partially modified state. Fatal CUDA errors propagate. Log provider, selection reason and measured phase timings.

## 6. Quantization and model formats

Two parallel tracks with no assumption that W3A8 is the fastest:

A. Existing Kitchen-packed W3A8/W4A8: benchmark installed kernels first, adapt Strata techniques when mathematically compatible. Their GGUF codebooks/blocks and q8_1 activations are not drop-in compatible with convrot metadata.
B. Strata-native packed bytes in safetensors: exact block preservation (IQ3_S/IQ3_XXS/IQ4_XS/Q4_K and actual per-tensor mixed types as supported), versioned descriptors, original shape, block geometry, order, alignment, gate/up/down offsets, scales/codebooks, activation quant semantics, tokenizer/config and MTP sidecar identities. Quant layouts must be registered/represented in native model ops rather than inferred from byte tensor dtype. Test lossless byte roundtrip against original GGUF and numerical logits against the same quantization. No conversion via BF16 or requantization in lossless path. Permit offline repack with provenance. Reject unknown layout and corrupt dimensions.

The grouped Strata ABI uses per-expert blobs with raw GGUF blocks and Q8_1 activation blocks; OWN-I8 has a different FP32-scale activation layout. Geometry constraints differ by specialization. Never reinterpret one layout as another. Prefer fused coherent pipeline only if native managed layout and scratch permit it. Quantization changes can alter Plato Key calibration; preserve the exact hidden-state contract and benchmark/recalibrate keys if quantization changes. LoRA initially falls back where packed operator bypasses patch math; later implement exact patch-aware paths.

## 7. Prioritized research and implementation

| Stage | Deliverable | Exit criterion |
|---|---|---|
| 0 | Pin sources; provenance/license/dependency inventory; baseline matrix, source-only compatibility probes | Reproducible references, no unsupported claims |
| 1 | Independent Torch extension bridge + one simple allocation-free Strata op (candidate native_gdn_step or native_moe_combine) | SM89 build, correctness, stream, workspace, error and capture tests |
| 2 | Opt-in ComfyUI adapter with native cast lease and real CLIP integration; use existing matching Kitchen op or small model-local substitution | Native model output, no core modification, memory switching/cancellation passes |
| 3 | Packed quantization parity track: lossless safetensors descriptor + one Strata-compatible grouped expert geometry; compare existing W3A8/W4A8 | Same-format reference parity, real performance gain, no duplicate bank storage |
| 4 | Grouped MoE end-to-end decode/verify/prefill, GPU routing plan; tune for SM89 | Faster model phase vs matched baseline, stable workspace peak |
| 5 | GDN preprocess/recurrence, QSA attention, hyper-connection fusion | Per-op and end-to-end parity, only enable faster paths |
| 6 | Native state, PLE row gathering and optional quantized KV | Correct snapshots, long-context budget and reclaim tests |
| 7 | Request-scoped graph capture, updated MTP integration, adaptive cost-aware verification, DFlash2 draft adapter | Correct greedy AND sampled distribution, state rollback, higher accepted throughput |
| 8 | Native loader transparency, optional API and PK adapters, packaging | Compatibility and mixed-workload regression suite |
| 9 | Persistent graphs/cache and expert-specific residency only if pressure contract proven | Both dynamic and non-dynamic pressure reclaim; otherwise defer |

Stages 2 and 3 may proceed in parallel after stage 1. All stages require memory tests; do not defer memory correctness to stage 6. Do not assume native_gdn_step is faster than existing Kitchen GDN. QSA prefill kernel has documented geometry restrictions; validate Qwen4-35B-A3B's exact head geometry before selecting it. Unsloth dynamic quant and MTP-vs-DFlash2 selection are policy references, not wholesale runtime imports.

## 8. Reproducible validation

Record upstream SHAs, model checksum/quant manifest, prompt IDs/tokenization, actual device, allocator, WSL/native platform, CUDA/PyTorch/Kitchen versions, memory budget, residency and clock/power settings. Use identical model bytes and sampling settings where possible; otherwise label cross-quant comparisons. Compare unaccelerated upstream native model, our extension native and accelerated modes, and external Strata as a reference only; include Unsloth actual selected backend, not its UI name. No speedup attribution from unmatched benchmarks.

Kernel suite: real shapes plus boundary/invalid inputs, FP32/BF16 reference, quant block parity, random and adversarial routing, zero/duplicate routes, noncontiguous inputs, stream ordering, allocation-free launch, scratch bounds, mutation/aliasing, graph replay, multiple devices when supported. Validate finite outputs, tolerances chosen per op, logits/top-k, deterministic greedy, sampled distribution where appropriate. Use CUDA events for isolated GPU timing; report cold and warm timings separately.

Model suite: prompt lengths 128/512/1024/4096/16384, generated tokens 128/512/1024, context 4K/16K/32K/64K where fits, speculative width 1/2/3/4/8 as supported, full and paged expert residency, MTP off/on, DFlash2 separately, text/vision/video, LoRA and PK taps, prefix reuse and rollback. Report median/p95 prefill/decode, TTFT, accepted tokens/s, draft/verify timing, acceptance, PCIe bytes, cache hits, kernel attribution, peak allocated/reserved/native resident VRAM and host RSS/pins.

Memory suite: 100 sequential requests after warmup, alternating Qwen4/H3/MOSS/Krea2 and competing dynamic models, partial unload, clone swap with unpatch_all=False, non-dynamic delegate, low-VRAM fallback, explicit unload, cancellation during prefill/decode/MTP, exception injection, concurrent API/workflow calls, graph invalidation, changing LoRA, uninstall/restart. Compare baseline free memory after synchronize and normal native cache cleanup, account for allocator reservation separately from live storage, no increasing live allocations or unexpected OOM. Define tolerances before experiments (e.g. repeated steady state live-byte drift <= 64 MiB after excluding documented native caches); test with default cudaMallocAsync. Capture a failure report rather than calling unsupported mode compatible.

Promotion rule: each automatic path must have numerical and memory passes and statistically repeatable positive end-to-end improvement under matched conditions (proposed minimum 5% phase gain or material memory reduction with no meaningful regression). Profile bottlenecks first; roofline estimates are bounds, not promises. Target Strata parity only after establishing comparable checkpoint, context and hardware. No fixed token/s promises.

## 9. Release and rollback

Default disabled initially, opt-in per workflow/model. No mandatory global hooks or allocator changes. On missing ABI/device support, load node with diagnostics and native fallback; strict mode for development. Build artifacts keyed by source/toolchain/ABI and architecture. Keep CI CPU import and schema tests, CUDA build and GPU hardware tests separately; CI without GPU cannot certify CUDA behavior. Publish capability matrix, third-party notices, checksums and test reports. Removing extension and restarting restores native behavior, unless a user separately chooses a new packed checkpoint unsupported by stock loaders.

## 10. Open design questions

- Can native managed bank representation supply all simultaneous leased pointers needed by grouped blob kernels without extra weight copies?
- Can fused prefill operate on page-limited active groups without losing most gain?
- Which exact upstream Qwen4 geometry and Strata kernel variants match SM89?
- Can graph capture safely coexist with AIMDO paging without retaining unreclaimable weight leases?
- Which native ModelState geometry and writable VBAR APIs support compressed KV and rollback efficiently?
- What portions of GGML/llama.cpp/other upstream dependencies are required by the selected Strata translation units and under what licenses?
- Does an optional new model adapter need upstream permission/API for transparent loader detection? If no safe interface, retain dedicated loader.

These are explicit go/no-go gates, not solved implementation details.
