# Native quantized activation and packed expert modes (SM89)
The validated FP32 path is retained, and all modes skip intermediate
vocabulary projections during chunked prefill (only the final chunk
needs logits).

STRATA_NATIVE_MODE=strata_q81 selects Q8_1 for all packed projections
and upstream native_mmvq.cu IQ4_XS integer-domain signed scale arithmetic
for grouped expert gate/up and down projections. Same arithmetic
for greedy, verification and draft; no single-row subwarp substitution.
STRATA_NATIVE_MODE=strata_i8 additionally uses SM80+ INT8 m16n8k32
tensor cores on expert groups with at least four entries. Fragment
layout follows the pinned upstream vhead_bitplane.cu. Packed IQ4_XS
and Q4_0 are decoded in registers; no expanded weights. Smaller groups
use the native DP4A arithmetic. This is an Ada GGUF adaptation, not
the upstream SM120 FWHT layout.
Both modes are explicitly experimental, opt-in, not a claim of
FP32 output equivalence. Matched eager/graph/MTP greedy qualification
runs under the chosen mode. The quantized head uses upstream exact Q8_0/Q8_1 candidate refinement
with the same INT8 high-plane screen. Warmup checks argmax against the
matched full Q81 projection. The FP32 path retains its previous refinement. Existing native_integration profile
remains the one test. Build and GPU correctness remain unverified.
