# Strata router and BF16 projection port
Source: Niko1221/Strata 68d642db54d4e41054f74ff09d9d173dbcaa446d, engine/src/q4lite/q4_router.cu.
MIT notice retained in the CUDA translation unit. Uses the upstream ticket
router and vectorized multi-token BF16 projection, with Torch-owned scratch,
native slab-scoped inputs and GGUF route scaling. Short decode/verify only;
larger prefill keeps its existing matrix multiplication path.
Default integration enables both. Console logs report best per-prompt
greedy and exact MTP rates, generated length, prefill and acceptance.
No full-model CUDA graph or tensor-core packed MoE port in this commit.
GPU validation remains required.
