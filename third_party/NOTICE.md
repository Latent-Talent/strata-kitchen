# Third-party provenance

The initial CUDA weighted expert reduction is a narrow adaptation of Strata's ordered scalar MoE combine, not a vendored inference engine.

- Strata commit: [68d642db54d4e41054f74ff09d9d173dbcaa446d](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d).
- Original file: [native_moe.cu](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/kernels/cuda/native_moe.cu), blob 81944d76afdbc45051bdd8dbb2128500e1612351.
- That file attributes the arithmetic to MIT-licensed ggml CUDA moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
- Local changes: flatten/grid-stride token indexing, explicitly rounded multiply/FMA/add, ATen tensor validation, current Torch stream/device guard, Torch dispatcher registration, no Strata runtime headers or global configuration.
- Applicable MIT text: STRATA-MIT.txt. No other Strata source or GGML quantization tables are imported in this phase. Future source imports require separate dependency and license review.

## Gated DeltaNet recurrence

- Original: [native_gdn.cu](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/kernels/cuda/native_gdn.cu), blob 0ee3131fc3529f13b7f91bcf27a90c378356c27b.
- The source attributes arithmetic to MIT-licensed llama.cpp gated_delta_net.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d. The associated [head pairing contract](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/include/strata/kernels/gdn_pairing.hpp) distinguishes tiled GGUF from grouped HF Qwen4.
- Adapted warp-per-column recurrence, explicit runtime choice of head pairing and state layout, ATen validation and current stream, no Strata headers or global enable flag. No fast-math build flag; validate numerical tolerance rather than promise bitwise equivalence.
- Same MIT notices apply; no additional external code dependencies imported.

## Packed format reference and CUDA prototype

GGML block layouts and codebooks from Strata commit 68d642db54d4e41054f74ff09d9d173dbcaa446d, vendored strata-ggml ggml/src/ggml-common.h (blob 1dbbe326d0fc6a5ce8a86d237cb94901340443af), and ggml/src/ggml-quants.c. The IQ3_S grid and IQ4_XS nonlinear values are included verbatim. See GGML-MIT.txt for copyright and license. Python and warp-per-output-row CUDA implementations are local adaptations of those format contracts, not the upstream optimized Strata expert GEMV. No full ggml runtime dependency.

## Grouped routed expert design

See [PHASE_4.md](../docs/PHASE_4.md) for pinned Strata NativeExpertLayout and native_gu_multi_kernel references. Local CUDA adaptation uses compact index-based grouping, shared IQ codebooks and four-entry FP32 weight reuse; not an upstream Q8_1 vecdot port. The existing ggml MIT codebook notices apply.
