# Small-window packed MoE verification
The prior Q8 WMMA dense prefill policy is no longer default after the
measured prefill regression. It remains available as an operator.
The existing Strata-inspired gate/up, SwiGLU and Q8_1 fused path now has
a full-warp implementation for 2..16 token rows. It retains the previous
group32 dot order and warp reduction; eight warps per CTA, four output
rows per warp. The intermediate remains available for diagnostics, but
the separate quantization pass and intermediate reread are eliminated.
This is a local SM89 adaptation, not a direct upstream tensor-core MoE port.
Default native_integration uses the new path; no extra benchmarks.
CUDA compilation and performance need hardware verification.
