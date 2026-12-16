# Consolidated SM89 graph and head integration
Direct upstream port: Strata vhead_bitplane.cu Q8_0 repack and INT8 m16n8k32
screen (68d642db54d4e41054f74ff09d9d173dbcaa446d). Local FP32 contract
adapter adds a residual bound for activation quantization, row-norm safety
slack, and exact FP32 warp refinement; warmup argmax is checked against
the old full head. Raw weights remain pinned by AIMDO. Screening buffers
are shared across draft and target graphs when both are live. No persistent
model-level packed copy; approximately 293 MiB of request-local head planes
and norms, plus the existing packed embedding upload. GPU memory guard
still applies. Short-context fixed causal SDPA buckets now support target,
draft refresh and draft-chain capture, without selecting sparse groups
below the model budget. Long-context graph semantics unchanged.
The current benchmark remains an independent eager greedy reference
against captured MTP on short and long prompts. No policy matrix.
Not a complete Strata port: SM120 FWHT MoE and head paths are incompatible
with this GGUF/SM89 layout; exact QSA warp scoring retained; CPU PLE
lookup and host round orchestration remain. CUDA compile, actual
accuracy and memory/performance need RTX4090 validation.
