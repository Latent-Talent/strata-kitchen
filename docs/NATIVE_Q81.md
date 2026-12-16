# Native quantized activation and packed expert modes (SM89)
The validated FP32 path is retained as `native_integration_fp32`, and all modes skip intermediate
vocabulary projections during chunked prefill (only the final chunk
needs logits).

The node profile `native_integration_q81` selects Q8_1 for all packed projections
and upstream native_mmvq.cu IQ4_XS integer-domain signed scale arithmetic
for grouped expert gate/up and down projections. Same arithmetic
for greedy, verification and draft; no single-row subwarp substitution.
The default node profile `native_integration` additionally uses SM80+ INT8 m16n8k32
tensor cores on expert groups with at least four entries. Fragment
layout follows the pinned upstream vhead_bitplane.cu. Packed IQ4_XS
and Q4_0 are decoded in registers; no expanded weights. Smaller groups
use the native DP4A arithmetic. This is an Ada GGUF adaptation, not
the upstream SM120 FWHT layout.
Both quantized modes are experimental, not a claim of
FP32 output equivalence. Matched eager/graph/MTP greedy qualification
runs under the chosen mode. The quantized head uses upstream exact Q8_0/Q8_1 candidate refinement
with the same INT8 high-plane screen. Warmup checks argmax against the
matched full Q81 projection. The FP32 path retains its previous refinement. Existing native_integration profile
remains the one test. Build and GPU correctness remain unverified.

No launch changes or STRATA_NATIVE_MODE environment variable are required.
The existing profile widget controls precision, and native_integration now
selects the experimental INT8 candidate. No automatic fallback hides failures.

## Fused native gate/up quantization
5f0d61ff qualified all six INT8 cases on RTX4090: 68.24/71.37 t/s
short graph greedy/MTP and 86.13/116.63 t/s long graph greedy/MTP.
Long prefill remained 508.64 t/s. The next candidate uses the same
qualified DP4A and MMA dot orders, but fuses gate/up, SwiGLU and the
Q8_1 intermediate store in both expert group paths, matching Strata's
native GU quantization structure. The 64-row MMA tile stages eight
routes in shared memory; each warp quantizes two consecutive 32-row
blocks using the established q81_store routine. Small groups use the
existing warp fusion with native integer scaling. Decode widths below
four omit the MMA launches; prefill and verification retain grouped
MMA for larger expert groups. Intermediate FP32 values remain available
for regression checks. Old selector 128 remains the unfused reference;
selector 256 is used by native_integration. No new profile, environment
variable, weight packing, or native allocator change. Exact buffer
and graph replay tests compare selectors 128 and 256. GPU build and
throughput are not yet verified.

## Wider verification and decode traffic
5ca3cdc1 passed all six cases. The 4K graph greedy improved to 87.72
t/s; long MTP was 113.99 t/s versus 116.63 on the prior commit.
One measured 128-token segment reached 149.44 t/s. This candidate
retains fused GU for fewer than four rows and qualified unfused MMA
for wider batches, reuses the routed input Q81 codes for the shared
expert, removes the redundant dequantize/residual calculation from
the quantized bitplane head, and schedules 128 refinement CTAs per
token rather than 32 (FP32 path unchanged). Dense Q81 projections
reuse each weight row across up to eight columns; widths five to
eight use one tile. The integration runs K6 on the long INT8 case
and K4 on the short case, with unchanged strict greedy parity, so
the same six-case suite measures wider speculative amortization.
Both target verification and draft refresh/chain graphs support
fixed K4/K6/K8. No extra launch settings or policy sweep. Longer
speculation may waste draft/verify work on low-acceptance prompts;
the speed and additional graph allocation must be measured.
