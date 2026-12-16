# Native target verification graph (SM89 / AIMDO)
Reference: Strata q4_engine.cu body_verify and body_commit, pinned
68d642db54d4e41054f74ff09d9d173dbcaa446d. The target K4 window is now
captured end-to-end from precomputed CPU table embeddings through every
base layer, vocabulary projection, device acceptance and recurrent/history
commit. A warmup round executes eagerly; subsequent rounds replay a
single graph. QSA selects using a device position scalar, not Python
lengths. Fixed-size KV and index storage supports replay with changing
positions. Accepted length is the only logical state update on the host.
AIMDO CastBiasWeightContext holds native vbar pins for all captured
weights until graph destruction. No second weight allocation. The graph
is request scoped; no graph survives native reload or offload. Never
capture or release a lease inside a graph. Graph errors fail the request
rather than replay partially advanced state.
Only long-context five-row K4 target windows are graph-enabled initially.
Short/dense attention, prefill, MTP draft and final partial windows remain
eager; EOS shortened windows export state and close the graph first.
The previous regressing warp-fused verification variant is disabled.
This is a Torch CUDA graph adaptation of upstream execution architecture,
not a wholesale port of the C++ engine. Graph memory, compilation and
end-to-end parity require hardware validation. No new benchmark matrix.
