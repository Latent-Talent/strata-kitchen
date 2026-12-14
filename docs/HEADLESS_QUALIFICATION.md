# Phase 2 command-line qualification (no custom node installation)

Run from the existing Strata Kitchen checkout with the same Python environment as ComfyUI:

    python scripts/qualify_comfy.py --comfy-root ~/ComfyUI

This uses the existing Phase 1 CUDA build marker; it never installs packages, starts a server, imports main.py, discovers custom nodes, patches real model forwards, or modifies ComfyUI files. Stop active GPU generation first. The worker initializes AIMDO in a fresh process using the inspected upstream startup sequence (control.init before Torch, then init_devices and the native CoreModelPatcher selection). It verifies the actual allocator and selected ComfyUI path. The installed ComfyUI/AIMDO APIs may differ from the inspected revision; errors are reported, not bypassed. This is headless native API qualification, not evidence that full ComfyUI startup/custom-node discovery works.

Each suite runs in its own subprocess under both native and cudaMallocAsync allocators. Both configurations are local to the worker; your launcher and environment are unchanged. Six reports plus a summary and logs are saved under .build/comfy-qualification-*. A failure or inconclusive result returns nonzero and is not counted as a pass; independent suites still run.

## Suites

- weights: real native patcher admission, VBAR lease acquisition, native and Strata output parity, partial unload and reacquisition for 2 and 4 MiB synthetic banks. Requires actual native reclamation telemetry, no new outstanding tracked casts, and zero native loaded bytes after final unload.
- leases: real native leases with injected exceptions before and after CUDA launch, post-error recovery, clone replacement, alternating independent synthetic models and explicit unload/reload. No real model files or artificial full-VRAM allocations. Not a test of concurrent requests or dynamic-to-dynamic pressure.
- state: real ModelState and WritableWeight, native prefetch and access, CUDA GDN mutation, output and persisted CPU snapshot parity, release/unload and reload for multiple tokens. Explicit synchronization before prefetched pin cleanup is a diagnostic safety boundary; production async state handling and speculative rollback remain unqualified.

The inputs are deterministic synthetic tensors, not LLM checkpoints. A pass does not establish end-to-end model correctness, native compiler graph capture, actual real-model memory pressure, packed expert execution or transparent loader compatibility.

For a quick initial check using the normal asynchronous allocator:

    python scripts/qualify_comfy.py --comfy-root ~/ComfyUI --allocator cudaMallocAsync --suite weights

To run a single suite, use --suite weights, --suite leases or --suite state. Default --cycles 3; permitted 1–10. Provide the summary and per-suite JSON/logs if a test fails. Do not work around failures by disabling AIMDO or changing the real ComfyUI launcher.

Source baseline: ComfyUI e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69; main.py startup, comfy/model_state.py, comfy/ops.py WritableWeight/CastBiasWeightContext, comfy/model_prefetch.py pin_modules/cleanup_prefetched_modules. This initial headless implementation is source-reviewed but has not been run on an installed ComfyUI/AIMDO GPU environment by the author.
