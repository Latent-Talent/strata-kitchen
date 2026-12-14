# First connected native Qwen4 text-model benchmark

The components report checkpoint-components-20261214T073114Z-52d0b775.json
at 8201887667dadbb8c8ff78d41dd5ee7c907b6230 passed all five stages in
40.00 s. 7 dense matrices x 3 batch sizes, 4 MTP modes x 4 batch sizes.
10.73 GiB PLE table copy 6.63 s. RAM lookup median gather 0.027/0.028/
0.092/0.880 ms for 1/16/128/512 tokens; zero page faults, vs 16/221/869/
647 major faults in first mapped accesses. Single-token complete RAM
lookup/decode/transfer median 0.261 ms. Actual vocabulary output module
FP32 vs Q8_1 911.67/657.46 us (T1), 3488.12/2459.83 (T4),
14201.93/9307.74 (T16). Q4_0 MTP expert fastest T1 fused8 78.67 us;
T64 group32 602.75 vs FP32 1180.59 us. All owned native weights reclaimed;
no live allocated Torch bytes/models/leases, 78 MiB driver difference.

New profile model (default): actual checkpoint token embedding, 40 base
blocks, output HC head and vocabulary logits, plus appended MTP block.
One contiguous byte slab per block under one native dynamic model patcher.
All original packed weights, including plain BF16/F32 matrices, are kept
in the slab with 256-byte offsets; packed expert layout stays unchanged.
One scoped lease per block (no nested casts; MTP re-acquires its input
and head mixer separately), no independent allocator. CPU owns the PLE
and token embedding tables; preflight requires model + tables + 8 GiB RAM
and aligned slab estimate + 2 GiB VRAM headroom. Actual resident bytes
measured, full residency required at final stage. Full model cleanup.

Reference math from llama.cpp src/models/qwen4exp.cpp blob
1c21d3060a0c4dd885cd2e28d24b4eecd9490f57 (HC 363+, model 465+,
MTP 574+, QKVZ 690+, attention 1138+, GDN 1216+, FFN 1348+, PLE
1563+). Strata pinned 68d642db54d4e41054f74ff09d9d173dbcaa446d:
q4lite/q4_hc.cu blob d5b3148d84e4ee0f718e2830d60e9ef9c6656707,
q4_gdn.cu 4ada66701d499cc9dc3e277749732a9d28867724,
q4_attn.cu 281c9265c773e0dde325303557a4c993b9125285;
gdn_pairing.hpp default tiled GGUF ordering; use already-qualified
gdn_step_out. GGUF folded HC gamma, sigmoid gates, PLE grouped norm
and dilated causal convolution, QKV+Z split, recurrent GDN state,
gated attention, router-normalized shared+routed FFN. Text-only
split-half IMRoPE; reject non-none/nonlinear scaling. For sequence length
<= indexer_top_k, all visible complete pools fit the selection budget
and tail is retained, so dense causal GQA is used exactly in that domain.
Cap at 512 and routed capacity. No long-context sparse selection,
KV quantization, multimodal positions, PK/LoRA, tokenizer/chat-template
support, production state integration or graph capture yet. Explicit
request state invalidated on failure.

Seven stages: inventory/assemble/cold forward/chunk parity/prefill &
greedy decode/MTP teacher-forced/cleanup. Short prompt from exact
GGUF vocabulary pieces where available, else documented fixed token IDs.
FP32 refers to activation arithmetic, not unquantized weights.
Chunk parity checks identical prompt and state semantics with 0.5%
normalized error limit and matching argmax, not an external engine
oracle. Test prefill 16/64/128 tokens when within bound, max two repeats;
16 greedy autoregressive steps per mode. include_fused enables the
fast candidate with previously qualified group32/fused8/fused16 and
selective Q8_1 dense. Report actual token pieces and timings, not
estimated throughput. MTP conditions on previous target wide hidden
and next actual token, compares next greedy predictions, with separate
draft KV. This is teacher-forced acceptance, NOT speculative acceleration
or multi-token verification/rollback. No quality claim until matching
an independent Qwen4 reference at the same tokens and state.
New profile uses already-built extension; Python-only change.
Hardware and full-model correctness not yet verified in authoring environment.

Cold forward records native residency and hidden RMS at the first and every tenth layer; cold timing includes these diagnostics. Draft attention masks use the cache's actual absolute start position (draft starts at position one). The model profile uses a fixed bounded sequence workload rather than the iterations setting, and caps prefill repeats at two. Test helper covers absolute-offset causal mask.

## Host memory pressure correction

The original constructor assembled all anonymous CPU slabs and copied the PLE table before native GPU admission; Windows could reach 99% RAM while VRAM stayed idle. Use bounded per-layer staging into private temporary U8 safetensors files and the native ComfyUI load_safetensors/TensorFileSlice contract (ComfyUI 9d1abc0, comfy/utils.py:125+, memory_management.py:11+, ops.py:215+). Linux/WSL only: unlink each file after mapping so backing survives only through live mmap/file handles. File-backed weights may still occupy reclaimable file cache. No global cache clearing. Source-specific madvise/fadvise are best-effort. Requires scratch disk approximately the raw model slab size plus 2 GiB free headroom in ComfyUI's actual temp directory (not tmpfs recommended). Native patcher fast_disk=True avoids duplicating resident transfers in pinned RAM unless user configuration overrides native policy. Acquire/check each native slab, log VRAM and host availability, then own the PLE and embedding in CPU RAM. Report nine stages, separate assembly/GPU fault/CPU table timings and progress; cold forward now means first computation after admission, not end-to-end load. All source files read-only. No new CUDA build. Not yet hardware tested; native file mapping lifetime/fast_disk behavior must be verified on installed ComfyUI. This changes loading, not model math or long-context capability.


## Prompt-response profile

The connected model passed all nine stages; see qualification/RTX4090-CONNECTED-MODEL.md.
Default profile prompts loads the same model once then runs actual user text
and optional two additional prompts. GGUF BPE vocab, merges, token types,
pretokenizer and embedded chat template reconstructed with tokenizers and
transformers; qwen4 uses QWEN35 regex and ignore_merges from llama.cpp
llama-vocab.cpp blob c164d1c4271c7584e47cc215e129c91d7429fa2e. Strict
vocab ID parity and known five-token prompt check; no remote code or external
tokenizer downloads. Missing/incompatible metadata fails with JSON.
No guessed chat template. enable_thinking=False requested through template.
A 512-token combined prompt/output limit remains. Greedy baseline and K1 MTP
with width-two target verification, snapshot mutable GDN tensors and preserve
replace-only conv/KV/PLE histories, restore and replay one guaranteed token
on reject. Accepted draft refreshed using true target hidden in next draft
call. Strata reference pinned q4lite/q4_spec.hpp blob 18737d0d9b99d28fd344c3ae60fbf4e2e6917dc0
and q4_spec.cu fb59e6ab9d1fa74e77a5586ca0a606dc1c0d60cf; q4_mtp.hpp
16156abff2cd03dd1a8cab746cb0b73b5f0de69e. Unlike Strata GPU prefix commit,
this first implementation snapshots/replays on CPU-orchestrated steps, not
the efficient on-device graph. No speculative sampling; optional temperature
>0 runs additional ordinary sampled generation. Reports actual response,
prompt IDs, TTFT, prefill/decode rates, per-round verify/rollback times,
acceptance and token equality. Fast mode can change target arithmetic at
different batch widths: divergent output is flagged, speedup withheld.
No quality or independent engine parity claim. Two repeats maximum.
Python-only, no CUDA rebuild. Existing model benchmark retained.

Prompt outputs are also emitted in the node UI and console. CPU toy-model regressions exercise mutable-state rollback, accepted-prefix refresh and accepted EOS, independent of the GPU model. Actual tokenizer and speculative generation still require hardware qualification.


## Autonomous qualification
Default Comprehensive profile: load the actual checkpoint once, two repeats,
64 output tokens, include_fused=true, run_suite=true, temperature=0.
Quick and Exhaustive profiles selectable. New SM89 gdn_window_out keeps
state in registers across 1..512 rows, optional caller-owned snapshots
for at most nine rows. Same qualified warp math as gdn_step_out. Test
16 combinations of lengths/layouts/pairings, then forced prefix commits
1..4 against independent replay. Strata pinned q4_gdn.cu blob
4ada66701d499cc9dc3e277749732a9d28867724 (gdn_verify/gdn_commit_dev)
and q4_spec.hpp 18737d0d9b99d28fd344c3ae60fbf4e2e6917dc0 (accept/refresh).
Local adaptation snapshots intermediate GDN state and slices histories/KV;
no device-controlled commit or graph over native leases. More snapshot
traffic than upstream, measured against replay. Multi-depth MTP uses
true accepted-prefix hidden refresh; checks exact greedy output and stop.
Screen full-group/fused8/fused16/all-Q8_1, GQA, original step and new
window GDN; compare prefill chunks with FP32 reference, record per-layer
CUDA event intervals and host enqueue time. Per-case peak Torch allocations
and native residency, immediate JSON checkpoint. Recover only explicit
qualification failures, assertions, and input ValueError; unknown runtime,
CUDA, lease, and cancellation errors abort rather than reuse invalid state.
Ranking eligibility requires exact matched output and complete repeats.
Long-context QSA, graph replay over leased weights, external reference
engine logits, and speculative sampling explicitly deferred. Rebuild
required for GDN op. No change to installed ComfyUI or allocator.

Comprehensive/exhaustive also measure standalone GDN graph replay (no model lease capture), per-operation stream intervals, peak Torch reserve, full native eviction/reload and FP32 logit parity. Native residency and driver headroom are checked after each recoverable case. Fatal errors terminate the suite with its partial JSON intact. The full model is not reassembled between cases. Existing saved workflows may retain prior widget values; newly created nodes use the updated defaults.

## Optimization profile (next round)
Default optimization, repeats 2, max_new_tokens 64, include_fused and run_suite true. Keeps comprehensive as regression. Dense32 tile 2/4/8 reuses raw weights across token rows; old tile1 unchanged. New GDN prepare/finish combines conv/SiLU/L2 and RMS/gate, following Strata q4_gdn.cu gdn_conv_l2_multi and gdn_step_norm_multi concepts at 68d642db54d4e41054f74ff09d9d173dbcaa446d. Local kernels independently implemented, not upstream tuned kernels. Gate actual Q8_0 dense matrices against old operator and fused GDN against eager math. Context bounded by min(indexer_top_k,2048), batch cap 512, long prefill chunked. No sparse QSA past all-visible domain. Choose exact greedy control-matching target on all three short prompts; fixed 2/4/8 and adaptive draft depth, separate fast drafter, exact matched greedy response. Native reload and per-case reporting retained. Rebuild required, GPU tests not yet run. Previous comprehensive report: 86 cases, 7 stages passed; K2 2.45x median, K4 2.35x, K8 2.30x; all 30 speculative runs matched. Prior fast target modes diverged from FP32, not a quality verdict.
