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

## Second correction
bd2673e3 passed exact graph greedy (56.13 t/s) but MTP diverged at
output index 25 (62.46 t/s unqualified). The F32 recurrent gate projection
used different cuBLAS paths for single-row and multi-row execution. It
now uses the same native upstream-style warp row dot at all widths.
Quantized-mode RMS and PLE dot reductions have fixed CTA-per-row order
across eager, verification and draft. FP32 profile remains unchanged.
On MTP mismatch only, replay the actual verification window on a common
true prefix with batched and single-row eager operations, saving per-layer
error and argmax. Exact-token qualification is not relaxed. This is a
candidate correction, not established hardware parity.
