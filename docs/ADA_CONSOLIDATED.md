# Ada consolidated execution candidate
Base 603eb4bd. Direct GGUF INT8 MMA dense projection is adapted from
Strata dense_i8_tc.cu fragment layout, with local bit-reversed binary
reduction preserving the established 32-lane DP4A sum order. Applied
to eligible large Q8_0 projections in verification and prompt prefill;
does not repack or duplicate model weights. The shared expert now
projects gate/up in one paired kernel, shares activation reads and
preserves separate reductions and the original PyTorch SwiGLU.
GDN recurrent state now uses contiguous key rows per value column
in native INT8 window mode, without changing allocation size. Request
metadata travels with fork/export and verification/commit. Fused GDN
finish writes original FP32 output and Q8_1 activation in one CTA,
bypassing the standalone quantizer before the output projection.
These are candidates, not measured gains. Exact CUDA operator
regression tests added; existing integration profile unchanged.
Not implemented here: full persistent GDN/whole-layer megakernel,
upstream repacked dense weight planes, tree speculation, quantized KV
cache, GPU-only scheduler or full dedicated prefill pipeline.
The CPU PLE backing is still a mandatory boundary. SM120-specific
paths are not portable verbatim to SM89. No launch changes.

## Lossless native weight planes
ed2e2558 passed all six cases on RTX4090. 98.42 t/s graph greedy
and 99.61 t/s K6 MTP at 3982 prompt tokens. K6 cost 28.31 ms
verification and 6.52 ms draft per round. K4 is restored.
Eligible large dense Q8_0 matrices are now packed directly into
the native CPU backing slab as 16-row, K32-major code and scale
planes. Every original byte is retained and checked at assembly.
The layout uses exactly the original byte count, with no additional
native allocation or GPU weight copy. Original GGUF stays unchanged.
Aligned INT8 MMA operand loads and DP4A/FP32 kernels consume planes
directly. All profiles understand the new layout, including reload
and eager reference. Original vocabulary and shared GU ABI retained.
The benchmark reports repacked bytes. Expert banks are unchanged;
full persistent megakernels and GPU-only scheduling remain outstanding.
CPU roundtrip and CUDA exact parity tests added; hardware unverified.
