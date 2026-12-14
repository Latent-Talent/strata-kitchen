# Phase 1 — standalone kernel bridge

Status: standalone operators passed initial RTX 4090 CPU/GPU tests under both allocators; native integration and remaining profiling gates open. Not a ComfyUI custom node yet. No core files, installed packages, launch flags or model files are changed. First kernel is a Strata-derived MoE output reduction, not packed expert GEMM or a complete transformer. Chosen because its allocation-free ordered stream ABI lets us verify the integration boundary without confounding quantization or residency.

## Contract

FP32 contiguous [tokens, experts, hidden] parts, [tokens, experts] routing weights, optional [tokens, hidden] **already scaled** shared-expert output, disjoint caller-provided [tokens, hidden] output. 1..15 experts; no autograd; CPU reference and CUDA SM89 prototype. First rounded product, then ordered FP32 FMA, then shared add. Compare tolerance against independent FP64 reference (native Torch may round differently). No workspace, raw CUDA allocation, synchronization, model ownership or retained pointers in the CUDA kernel. The caller owns cross-stream tensor lifetimes; a future AIMDO adapter must hold native leases. CUDA graph tests cover ordinary Torch tensors only.

Default backend native; explicit strata errors if unavailable, auto falls back before launch. No retry after a failed launch. No global Kitchen registration yet: this is a new operation contract, so a later adapter must explicitly invoke it or match an existing Kitchen operation. No speedup claim from this first operation.

## Local validation (from repo root)

Use an existing environment with torch, pytest, a compatible CUDA toolkit and ninja for the GPU build. Do not upgrade ComfyUI's dependencies automatically.

    python -m pytest -q -m "not cuda"

Explicit build:

    python -m strata_kitchen.build

The command prints STRATA_KITCHEN_EXTENSION=/absolute/path/to/library and writes the successful build path into .build/extension-path.txt. In the same shell:

    export STRATA_KITCHEN_EXTENSION="$(cat .build/extension-path.txt)"

Only proceed if the build succeeded.

    python -m pytest -q -m cuda --require-cuda

Run the matched microbenchmark only after the GPU tests pass:

    python -m benchmarks.bench_moe_combine > .build/moe-combine-benchmark.json

The benchmark compares the same inputs and outputs with native Torch and the CUDA operator, recording median stream and wall times. It does not measure LLM throughput.

Run with the existing allocator. For explicit qualification of cudaMallocAsync, start a fresh shell/process with PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync. Do not change ComfyUI's launcher. Also qualify native allocator separately.

## Evidence and acceptance

CPU reference tests: 19 passed on CPU PyTorch 2.10.0, testing arithmetic, fallback and input rejection including overlapping storage. CUDA compilation and GPU tests have not run in the authoring environment (CPU-only PyTorch, no nvcc); the SM89 gate is open. GPU tests cover FP64 comparison, raw operator input validation, nondefault stream, repeated live tensor bytes and request-scoped graph replay. Live Torch bytes do not alone establish driver-level reclamation; full native memory-pressure validation belongs to phase 2. GPU tests fail rather than skip when --require-cuda is specified and prerequisites are absent.

Before promotion: compile on target toolkit/ABI; run GPU tests under both allocator modes; collect event-based timing against matched native Torch (and actual Kitchen equivalent if one exists); inspect raw allocations with profiler; review any observed failures. No automatic selection in ComfyUI, no packed formats and no persistent graphs at this milestone.

## Second operator: Gated DeltaNet recurrence

The extension now includes gdn_step_out, a single-token, FP32 recurrence derived from Strata native_gdn.cu. It is not a full GDN layer: callers supply normalized q/k, unscaled q, pre-exponential log decay, post-sigmoid beta, and value vectors. The output incorporates the 1/sqrt(128) scale once. It updates the caller-owned state and output in place and requires no CUDA scratch.

State is explicitly either [128,Hv,128] (strata) or [Hv,128,128] (head_major); the latter is compatible with a single-batch view of Comfy Kitchen's documented recurrent state. The kernel indexes both layouts directly; no full transpose/copy is necessary. Grouped pairing h/(Hv/Hk) matches HF Qwen4; tiled h%Hk matches reordered GGUF layouts. Callers must select pairing explicitly. Positive head counts with Hv divisible by Hk, 128-wide heads, batch size one, ordinary contiguous FP32 tensors, disjoint writable spans. No autograd. No automatic fallback after mutation/launch. CPU reference uses temporary state tensors.

The CUDA implementation reuses the ordered warp reduction approach; it does not use the full Strata GDN preprocessing/output norm or Kitchen's fused/deferred multi-step contract. A model adapter must handle normalization, sigmoid/SiLU output gates, state ownership, rollback, native device and dtype conversion. A single-token recurrence benchmark is NOT a comparison with Kitchen's fused layer. Directly compare full matched layer variants including layout/dtype/preprocessing costs before automatic enablement.

**Local CPU result (2026-12-13): 39 tests passed** using CPU PyTorch 2.10.0+cpu. This includes 20 additional GDN tests of both head pairings, both layouts, repeated state updates against FP64, zero beta and validation before mutation. CUDA tests added for repeated-state parity, raw op alias/dtype/layout validation, nondefault stream, live allocation accounting and request-scoped graph replay. Neither CUDA operator has been compiled or executed here; both require GPU qualification. Rebuild the extension, since old binaries expose only MoE combine. No changes to ComfyUI, Kitchen, model files or its launcher.

## One-command qualification

From the source checkout, activate the intended Python environment and run:

    python -m strata_kitchen.qualify

Runs CPU tests, explicitly builds both CUDA operators, executes strict GPU tests in separate processes with native and cudaMallocAsync allocator settings, then runs both matched microbenchmarks under each allocator. Logs and a summary JSON are written to a new .build/qualification-* directory. The GPU fixture verifies the actual allocator backend, and failures stop qualification. No automatic package installation, source modifications outside the checkout, or ComfyUI launch changes. Use --cpu-only for reference tests without a CUDA build. Do not run qualification while ComfyUI is actively generating on the GPU.

The GDN benchmark can also be run directly after a successful build/export:

    python -m benchmarks.bench_gdn_step

Both microbenchmarks time isolated operators; neither establishes full-model throughput or AIMDO reclamation.

## Hardware qualification update

See [RTX 4090 results, December 13](qualification/RTX4090-20261213.md). User-run CUDA build and 30/30 GPU tests succeeded with both allocator settings. The qualification runner reached its final report. Native allocator MoE reduction speedup over the eager reference was 6.54–9.14x. Full GDN and asynchronous allocator benchmark numbers are now recorded. All eight qualification stages exited successfully; standalone qualification is complete. This validates the standalone bridge, not AIMDO integration or overall model speed.
