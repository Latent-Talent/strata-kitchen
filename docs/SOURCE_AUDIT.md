# Source audit — 2026-12-13

This is a source review, not a GPU benchmark. Evidence is pinned wherever possible. External documentation may contain results from other hardware, contexts and models; do not treat them as measured Strata Kitchen results.

## Source baseline

- ComfyUI master: [e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69](https://github.com/Comfy-Org/ComfyUI/tree/e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69), 2026-12-13.
- Official ComfyUI Qwen4 experimental branch: [c3cc46c5b445c96fd37a58ba298be73365cc9e1d](https://github.com/Comfy-Org/ComfyUI/tree/c3cc46c5b445c96fd37a58ba298be73365cc9e1d), 2026-12-05.
- Comfy Kitchen: [714d444fd7ae46a7d2380ab4aff67916683dcdea](https://github.com/Comfy-Org/comfy-kitchen/tree/714d444fd7ae46a7d2380ab4aff67916683dcdea), 2026-12-13.
- Strata: [68d642db54d4e41054f74ff09d9d173dbcaa446d](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d), 2026-12-12.
- [Unsloth releases](https://github.com/unslothai/unsloth/releases), [Unsloth Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): policy and quantization reference; not a pinned kernel-level source audit. Pin a release and actual inference engine when benchmarking.
- [PyTorch custom C++/CUDA operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html), [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html): extension interface, allocator and stream reference.

## Findings and design consequences

| Source | Confirmed behavior | Consequence |
|---|---|---|
| [Kitchen registry](https://github.com/Comfy-Org/comfy-kitchen/blob/714d444fd7ae46a7d2380ab4aff67916683dcdea/comfy_kitchen/registry.py) | register takes name/module/capabilities; fixed initial priority list excludes new name; use_backend is thread-local; explicit backend call validates given kwargs; compute capability is cached | Register matching contracts, select explicitly or in scoped synchronous calls; independently check actual device. No global priority change. |
| [Kitchen allocation](https://github.com/Comfy-Org/comfy-kitchen/blob/714d444fd7ae46a7d2380ab4aff67916683dcdea/comfy_kitchen/allocation.py) | Process-global context holder for persistent allocations, not standalone allocator | Never overwrite from extension; audit consumer before using. |
| [Core free_memory/load_models_gpu](https://github.com/Comfy-Org/ComfyUI/blob/e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69/comfy/model_management.py#L892-L1014) | Dynamic-to-dynamic admission can skip explicit unloading; clone replacement detaches with unpatch_all=False; includes dependent models | Cannot use partial-unload callback as universal pressure notification; keep private allocations request-local. |
| [ModelPatcher](https://github.com/Comfy-Org/ComfyUI/blob/e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69/comfy/model_patcher.py) | Dynamic partially_unload frees VBAR pages and backups; loaded_size counts managed memory; ON_DETACH follows unpatch | No assumption that external pools become reclaimable; graph invalidation must precede backing-storage changes. |
| [Patcher callbacks](https://github.com/Comfy-Org/ComfyUI/blob/e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69/comfy/patcher_extension.py) | Clone/load/detach/RAM cleanup callbacks and injections exist; no dedicated partial VRAM eviction or LLM generation wrapper in inspected definitions | Model-local adapters and request ownership, not global monkeypatching. |
| [Cast leases and MoE banks](https://github.com/Comfy-Org/ComfyUI/blob/e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69/comfy/ops.py) | offload-aware cast/uncast, CastBiasWeightContext, MoEExperts._cast_bank and bank_resident | Borrow native weights for kernel calls; no escaped raw pointers; check aliasing between simultaneous leases. |
| [ModelState](https://github.com/Comfy-Org/ComfyUI/blob/e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69/comfy/model_state.py) | Writable model backed by managed patcher, snapshot/flush/release, owner sharing, prompt references | Prefer native state for KV/recurrent caches. Snapshot or release explicitly; ephemeral registration is not a persistent cache promise. |
| [Official Qwen4 model](https://github.com/Comfy-Org/ComfyUI/blob/c3cc46c5b445c96fd37a58ba298be73365cc9e1d/comfy/text_encoders/qwen4.py) | Qwen4Experts using ops.MoEExperts; Qwen4 GDN/QSA/HC/PLE; host embeddings; FixedKV; custom_operations in te factory; MTP head exists, generate discards mtp option | Good architecture reference; not complete speculative generation. Support compatible core releases, standalone opt-in adapter otherwise. |
| [Official Qwen4 loader](https://github.com/Comfy-Org/ComfyUI/blob/c3cc46c5b445c96fd37a58ba298be73365cc9e1d/comfy/sd.py) | Qwen4 state dict detection and tokenizer/model factory | Prefer native loader after upstream integration. No claim that stock master has Qwen4 support. |

## Strata operator portability audit

| Candidate | Evidence | Portability / next decision |
|---|---|---|
| Native GDN step | [native_gdn.hpp](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/include/strata/kernels/native_gdn.hpp) | Excellent first bridge candidate: caller-owned F32 state/output, ordered stream, no allocation or wait; S=128, q/k normalized and not pre-scaled, specific state ordering. Compare transpose/cast cost and existing Kitchen GDN. |
| MoE weighted reduction | [native_moe.hpp](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/include/strata/kernels/native_moe.hpp) | Another small bridge candidate: caller-owned output, explicit stream, no allocation; F32 accumulation in defined order, optional shared expert semantics. |
| Fused GDN preprocessing/step/norm | [fused_gdn.hpp](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/include/strata/kernels/fused_gdn.hpp) | Cohesive operation group; sigmoid vs SiLU output gate and state layout are architecture-sensitive. Compare complete operator group, not just recurrence. |
| Grouped IQ expert execution | [iq_kernels.hpp](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/include/strata/kernels/iq_kernels.hpp) | Caller-provided pointer array, group bounds, entries, scratch/output/stream and scratch size query are suitable for a tensor bridge. Packed gate/up/down blob and Q8_1 activation contracts differ from W3A8. Need managed combined blob or a staged variant. |
| IQ translation unit | [iq_kernels.cu](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/kernels/cuda/iq_kernels.cu) | Not standalone: numerous Strata headers, GGML tables and trellis headers. Contains static device sign cache using raw cudaMalloc. Extract audited subset or refactor caller-supplied tensors; no blanket source import. |
| EXPDEC grouped verify | [EXPDEC.md](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/EXPERTDEC.md) | Shared activation/codebook staging can help grouped verification, but selected geometry and hardware matter. Documented end-to-end gain in one multi-GPU long-context setup only 1.1%; do not prioritize this variant solely on microbench. |
| QSA prompt attention | [qsa_prompt_attn.hpp](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/include/strata/kernels/qsa_prompt_attn.hpp) | Tensor-core prompt op with geometry constraints (24 query heads, 2 KV heads, 256 dimension for documented entry). Verify actual model config and alternative kernels. Not bitwise equivalent to decode kernel; qualify tolerance/end-to-end accuracy. |
| Qwen4 MTP and DFlash2 | [QWEN4_35B.md](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/QWEN4_35B.md) | Packed MTP and sidecar layouts differ; DFlash2 opt-in NVIDIA sm75+, documented hidden-state taps and fallback. Native generation integration must independently reproduce draft/state semantics. |
| License | [Strata LICENSE](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/LICENSE) | Root MIT confirmed; preserve notice and audit every transitive file, GGML/forks and optional third-party code before vendoring. No source copied yet. |

## Unsloth policy research

Use per-tensor dynamic quantization as a benchmark candidate, not as a reason to standardize on a single bit rate. Preserve packed weights and quantization provenance rather than requantizing GGUF into a superficially similar format. Compare MTP and DFlash2 on accepted tokens/s including verification, context growth, extra draft memory and offload. Unsloth can select different engines; record actual backend and version. Its full UI/runtime, training monkeypatches and global inference policies are not required for this extension.

## Unknowns / follow-up experiments

- Full dependency closure and compilation of selected translation units on CUDA SM89; no compiled proof.
- Native cast lease lifetime, aliasing and graph replay with AIMDO under pressure; source alone cannot guarantee correctness.
- Actual Qwen4 model config, kernel layout and format support for each candidate; not all source specializations apply.
- Same-checkpoint baseline and performance on RTX 4090; no hardware benchmarks executed.
- Full Unsloth source and release pinning before any copied code or benchmark claims.
- Local installation versions and optional custom-node compatibility; no access to installed environment in this audit.
