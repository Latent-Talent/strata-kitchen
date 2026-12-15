# Sparse QSA and sustained generation
Based on Strata pinned source 68d642db54d4e41054f74ff09d9d173dbcaa446d:
engine/tests/q4lite/q4_attn_ref.py, engine/src/q4lite/q4_attn.hpp.
Implements four-token raw-key mean, normalization, group-first RoPE, rectified
multi-head group scoring, stable top groups, exact unfinished tail, and grouped
selected-token attention. Indexer state is immutable and trimmed on prefix
rollback; full target and draft caches are independently owned.
Default long_context profile enables 8192 context and 512 generated tokens;
max_new_tokens=1024 also exercises 1024-token sustained cases. Real chat respects
EOS; sustained stress cases explicitly ignore EOS. Reports include MTP decode
segments, actual output length, exact greedy comparison, and peak memory.
This is a Torch correctness-first implementation, not Strata's fused CUDA
QSA selector, paged FP16 KV or graph-captured engine. FP32 KV is still appended
by concatenation; 8K may be memory-limited on 24 GB and must be qualified.
MTP group origin is cache-relative starting at absolute position 1; independent
Strata parity remains to be checked. Existing short profiles are preserved.
No CUDA rebuild required after the prior HC build.
