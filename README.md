# Strata Kitchen

**Experimental Qwen4 GGUF text loader for SM89 with dynamic AIMDO. The benchmark has passed on RTX 4090. Live Generate Text validation is pending.**

An optional, in-process ComfyUI acceleration extension combining selected Strata CUDA algorithms and kernels with Comfy Kitchen's operation dispatch and ComfyUI's model/state memory management. First target: Qwen4-35B-A3B on NVIDIA Ada SM89 (RTX 4090, 24 GiB), then other native LLM architectures. The project is independent of Latent-Talent/ComfyUI-Native-LLM-API and its Qwen4 development branch.

## Goals and non-goals

- Install as a custom node and optional compiled Python/PyTorch extension. No edits to ComfyUI or installed Comfy Kitchen, no subprocess inference server, no allocator flag changes, no global allocator replacement.
- Preserve native CLIP model interfaces, normal text generation/conditioning, streaming, multimodal inputs, model cloning, weight patch semantics and ComfyUI's ability to run diffusion/video workflows.
- Preserve safetensors as the primary storage format. Permit lossless import of GGUF packed tensor bytes and independently benchmark native Kitchen formats; GGUF is neither required for runtime nor prohibited as an import/reference format.
- ComfyUI remains authoritative for admission, weight residency and eviction. AIMDO paging and the default cudaMallocAsync configuration are first-class requirements.
- Prefer externally registered compatible operations, explicit model-local adapters and reversible hooks; never silently alter unrelated models.
- Strata and Unsloth are research baselines, not mandatory dependencies. No full-engine integration, no second model cache or API server, no fixed VRAM reservation that survives a request.
- Performance is measured, not promised. Correctness and memory reclamation are release gates, not later polish.

## Architecture

```mermaid
flowchart TD
    A[Stock ComfyUI or opt-in Strata CLIP loader] --> B[Native CLIP and model adapter]
    C[Optional API consumer] --> B
    B --> D[Native ModelPatcher, ModelState and AIMDO]
    B --> E[Scoped acceleration policy]
    D --> F[Leased packed weight banks and managed state]
    E --> G[Kitchen registry for existing operation contracts]
    E --> H[Strata Kitchen explicit custom ops for new contracts]
    F --> G
    F --> H
    G --> I[Existing Kitchen or compatible Strata provider]
    H --> J[Audited CUDA kernels, caller workspace, current stream]
    I --> K[Native sampling, state commit and conditioning]
    J --> K
```

Three separable components: (1) reusable Torch/Kitchen kernel bridge, (2) ComfyUI memory/CLIP integration layer, (3) optional model-specific execution plans. The kernel bridge must run in tests without ComfyUI or the Native LLM API. Model adapters use upstream interfaces when available; custom API integrations are optional.

## Key decisions

| Decision | Rationale |
|---|---|
| Start with independent kernels, then coherent operator groups | A native expert operation expects a particular packed layout, activation quantization and routing plan. Blindly swapping a GEMM loses fusion and can cost more than it saves. |
| Two quantization tracks | Existing W3A8/W4A8 for installed models; compatible IQ/Q4 packed safetensors for closest Strata parity. Do not insist that all Strata kernels be rewritten for W3A8 before evaluating them. |
| Use official Qwen4 branch as a reference, not a dependency on its unmerged code | The inspected upstream branch already has native Qwen4, PLE, QSA, MoE, FixedKV and custom operations, but generation explicitly defers MTP. Support stock master for kernel-only mode and add opt-in standalone adapters where architecture support is absent. |
| No global loader hook in the MVP | Dedicated loader/model patch node returns an actual CLIP; existing workflows can consume it. Transparent stock loader integration is conditional on a safe registration mechanism or one reversible, version-gated dispatcher, not stacked monkeypatches. |
| No custom expert allocator initially | Use native packed banks and scoped casting; model layouts determine paging granularity. Compare full-resident and paged configurations. |
| No idle GPU cache or graph pools initially | Dynamic-to-dynamic admission can bypass explicit partial unload. A callback or accounting counter alone cannot make private VRAM reclaimable. |
| No global backend priority or allocation-context change | Kitchen registry registration is not automatic activation; use explicit calls or request-local selection, validate hardware and argument geometry, and restore scope on failure. |
| Keep native sampler and state semantics | Fast math must not skip patches, change routing, commit rejected tokens or return incorrectly tapped hidden states. Greedy and stochastic speculation require separate correctness gates. |
| Preserve original code provenance | Pin upstream commits; audit transitive licenses, notices and dependencies before copying. Strata root is MIT; do not assume every bundled component inherits MIT. |

See [design and roadmap](docs/DESIGN.md) and [source audit](docs/SOURCE_AUDIT.md) for detailed contracts and experiments.

## Initial deliverable

A self-contained SM89 kernel proof with an existing native equivalent or a reference implementation, numerical and stream tests, explicit workspace accounting and no persistent unmanaged GPU allocations. Demonstrate this in a normal ComfyUI process with AIMDO enabled and the existing allocator, then qualify it for real model use. Do not enable automatic acceleration on installation.

## Installation

The Phase 2 development branch registers an opt-in loader and diagnostic nodes. Build the extension explicitly with the existing ComfyUI environment; see [Phase 1 build](docs/PHASE_1.md), [native integration](docs/PHASE_2.md) and [one-run Test & Benchmark node](docs/QUALIFICATION_NODE.md). No dependency installers, binaries or model weights are shipped. No automatic acceleration yet.

## Actual Qwen4 GGUF checkpoint benchmarking

See [Checkpoint Benchmark](docs/CHECKPOINT_BENCHMARK.md) for the real packed weight loader, opt-in routed module, native AIMDO checkpoint benchmark and optional external full-model reference.

## Generate Text with Strata

Use **Strata Kitchen — Load Qwen4 CLIP (GGUF)** with the same local Qwen4exp
IQ4_XS GGUF used for native_integration. Enter the first shard path. The
compiled extension is required. Connect CLIP to **Generate Text**, then
connect generated_text to a text display. Set sampling off, MTP auto (K4)
and max_length 128. MTP off runs graph greedy. Compare both outputs using
the same prompt. Check that changing only the prompt does not log another
assembly. Native eviction can require reloading banks. Losing the loader
cache entry requires a fresh assembly, including CPU tables and scratch files.

The 8192-token limit includes the rendered prompt and output budget.
Single-turn text only. No sampling, penalties, media, diffusion conditioning,
weight patches or conversation-state continuation. Previews use ComfyUI's
token_stream reporter when available. No global loader or API hooks.
