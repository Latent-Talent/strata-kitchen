# Native runtime parity: first orchestration batch

The reference is the pinned Strata source in SOURCE_AUDIT.md. This batch
reduces work around existing packed operators, not a claim of equal speed.

* Shared rotary factors for all layers of a forward.
* Lease-local Q8_1 activation code reuse for the same immutable input.
* One draft-block lease covering input projection, block, and HC output mixer,
  followed by the separate shared vocabulary head lease (previously four
  leases total). Seed-only calls skip both output mixers/projections.
* Avoid a throwaway draft state clone for single-token speculation and
  immediate EOS. Trim rejected KV with replace-only prefix views.
* The new `parity` benchmark profile compares control/runtime and matched
  tiled/fused/fast variants with full prompts, prefill, forced prefix commit,
  and K=1/2/4/8/adaptive MTP. The existing profiles remain available.

Run the existing Checkpoint Benchmark node with profile parity (new default),
include_fused=true, run_suite=true, max_new_tokens=64, repeats=2. Old saved
workflows may retain their previous profile. No allocator changes, no
persistent pointers, and no mandatory CUDA graph capture. The optimized
runtime is selected only as an explicit benchmark policy; keep legacy control
until validated on the actual GPU. The optimization profile independently
qualifies the existing dense tile and fused GDN kernels.

The remaining parity gaps include sparse long-context QSA, CUDA graph-safe
native residency, device-side speculative state commit, broader packed
formats, and a matched independent Strata engine run with identical GGUF,
prompt/template, context, generation parameters and hardware. Report actual
TTFT, prefill and accepted decode throughput, memory, and output agreement.
No performance result is implied by this source change.
