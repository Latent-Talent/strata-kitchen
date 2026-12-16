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
