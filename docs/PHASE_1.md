# Phase 1 — standalone kernel bridge

Status: prototype implementation, GPU qualification pending. Not a ComfyUI custom node yet. No core files, installed packages, launch flags or model files are changed. First kernel is a Strata-derived MoE output reduction, not packed expert GEMM or a complete transformer. Chosen because its allocation-free ordered stream ABI lets us verify the integration boundary without confounding quantization or residency.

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
