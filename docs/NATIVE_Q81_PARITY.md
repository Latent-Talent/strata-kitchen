# Native quantized parity correction
The cc99ce21 RTX4090 run compiled and loaded, but short graph greedy
failed its eager token comparison. The report discarded the actual graph
output, so the exact divergence was not established.
Two concrete numerical inconsistencies are corrected: dense graph
attention and eager attention now share native causal indexed FP32-query
split-K arithmetic in the quantized modes; grouped INT8 MMA accumulates
the same four K-block lanes and eight sub-block lanes in the same tree as
the small-group integer DP4A path, with explicit rounded products and sums.
This prevents arithmetic order changing solely because an expert has
four routed tokens rather than one. The FP32 profile is unaffected.
Failed candidates are retained with the first mismatch location and both
token IDs; qualification remains strict, no silent fallback.
CUDA compile and model parity require the existing hardware regression.
