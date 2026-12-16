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

## Expert tile layout
c440b1df passed all six cases. Long K4 MTP 114.57 t/s,
prefill 691.41 t/s, graph greedy 89.88 t/s. Short MTP
57.99 t/s. Native Q8 plane packing covered 1,359,216,640 bytes.
Default native_integration now packs IQ4_XS and Q4_0 expert
superblocks into 16-row, K256-major tiles, preserving every
byte. Gate, up and down occupy the same native offsets and
size as before. INT8 MMA loads nearby output-row blocks;
native DP4A and FP32 reload access the same tiled bank,
without copying weights. Other profiles keep original expert
layout. This is a local coalescing adaptation of the Strata
native tiled approach, not a port of its SM120 quantization.
Potential tradeoff: the changed stride may hurt single-row DP4A
locality. Strict token and reload qualification retained; exact
operator tests compare old and new layouts. GPU unverified.

## Fused HC activation handoff
e9eb3fa2 qualified all six cases with 17,565,745,152 expert bytes
repacked. Short graph greedy/MTP 73.10/75.06 t/s; long graph
greedy/MTP 93.48/115.89 t/s; long MTP prefill 786.91 t/s.
Verification remains the primary bottleneck. This candidate fuses
the established HC normalization and mixing arithmetic with the
Q8_1 warp quantizer. The resulting FP32 tensor and code image are
handed directly to the next projection, routed expert and vocabulary
screen, removing redundant quantization launches. No change to
weight storage, cache precision or speculative depth. The optional
prequantized expert ABI is used only for a matching in-lease tensor
identity. Existing paths default to quantizing internally. Exact
FP32/Q81 operator regression tests added; hardware unverified.
