# Consolidated SM89 graph and head integration
Direct upstream port: Strata vhead_bitplane.cu Q8_0 repack and INT8 m16n8k32
screen (68d642db54d4e41054f74ff09d9d173dbcaa446d). Local FP32 contract
adapter adds a residual bound for activation quantization, row-norm safety
slack, and exact FP32 warp refinement; warmup argmax is checked against
the old full head. Raw weights remain pinned by AIMDO. Screening buffers
are shared across draft and target graphs when both are live. No persistent
model-level packed copy; approximately 280 MiB of request-local head planes
and norms, plus the existing packed embedding upload. GPU memory guard
still applies. Short-context fixed causal SDPA buckets now support target,
draft refresh and draft-chain capture, without selecting sparse groups
below the model budget. Long-context graph semantics unchanged.
The integration keeps independent eager greedy references and qualifies
both captured greedy and MTP on short and long prompts. Six runs, one
profile, no policy matrix.
Not a complete Strata port: SM120 FWHT MoE and head paths are incompatible
with this GGUF/SM89 layout; QSA warp scoring retained by default; CPU PLE row
lookup and host round orchestration remain. CUDA compile, actual
accuracy and memory/performance need RTX4090 validation.

## Grouped QSA and upstream tensor-core scorer
FP16 attention now follows Strata's qsa_decode_attn.cu grouped-query
chunk body: one CTA per KV head, one shared K/V load for eight query
heads, parallel per-head softmax, common merge weights. Adapted to
existing explicit selected IDs, token-major cache and 32-cell scratch
contract. Old path retained for other ratios/dtypes. This changes
softmax reduction order and needs numerical qualification.
The native_qsa_score.cu TF32 MMA tile has also been ported to the
position-driven selector, with explicit TF32 rounding and one output
per complete group. It is opt-in via STRATA_QSA_TF32=1 because it
changes score ordering near ties. Default integration uses FP32.

## PLE boundary and greedy graph
Target verification now transfers only packed PLE rows and performs their
IQ4_NL dequantization on GPU. CPU hash and physical row gathering remain.
When a draft graph is available, target uses the same packed token table
instead of doing a second host embedding lookup. Target graph reuses
request-local expert workspace. Width-one greedy capture uses the same
graph and commit machinery, with exact independent eager token comparison.
No full GPU loop: host PLE gathering still requires token IDs.
