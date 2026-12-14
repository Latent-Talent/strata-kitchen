# Third-party provenance

The initial CUDA weighted expert reduction is a narrow adaptation of Strata's ordered scalar MoE combine, not a vendored inference engine.

- Strata commit: [68d642db54d4e41054f74ff09d9d173dbcaa446d](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d).
- Original file: [native_moe.cu](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/kernels/cuda/native_moe.cu), blob 81944d76afdbc45051bdd8dbb2128500e1612351.
- That file attributes the arithmetic to MIT-licensed ggml CUDA moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
- Local changes: flatten/grid-stride token indexing, explicitly rounded multiply/FMA/add, ATen tensor validation, current Torch stream/device guard, Torch dispatcher registration, no Strata runtime headers or global configuration.
- Applicable MIT text: STRATA-MIT.txt. No other Strata source or GGML quantization tables are imported in this phase. Future source imports require separate dependency and license review.
