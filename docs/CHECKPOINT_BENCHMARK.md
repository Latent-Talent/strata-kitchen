# Actual checkpoint integration (first gate)

Use Qwen4-35B-A3B-Unbound GGUF IQ4_XS (both split parts in one directory).
The model publisher's [tensor-type manifest](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/blob/main/docs/TENSOR_TYPES.tsv)
confirms standard GGUF tensor naming, F32 routers, and supported IQ4_XS
expert tensors at layer 0. Do not assume all layers/formats match; inspect
the real file. The 1207 MTP head is reported included by the publisher,
but presence is not proof of functioning speculative execution.

Source contracts: pinned Strata 68d642db54d4e41054f74ff09d9d173dbcaa446d
engine/include/strata/artifact/gguf_reader.hpp (blob b573d8a13379dc717c7276276520bba87a6a5783)
and NativeExpertLayout in iq_kernels.hpp. Strata's actual Qwen4-native .strata
container uses distinct S_K formats and expert slabs (q4_file.hpp/q4_model.cu);
this GGUF path does not pretend to load those formats. Native Qwen4 model
class reference: ComfyUI c3cc46c5b445c96fd37a58ba298be73365cc9e1d,
comfy/text_encoders/qwen4.py Qwen4Experts and Qwen4SparseMoe. Tested installed
ComfyUI 9d1abc0 does not have qwen4.py. Do not modify ComfyUI or revive old
conflicting qwen4-dev branch.

Install gguf in existing venv if missing. Node Strata Kitchen — Checkpoint Benchmark:
model_path = absolute path of first GGUF, layers=auto (first/middle/last eligible
base layer), iterations=50, repeats=3, include_fused=false (fused epilogue not yet
hardware qualified). Queue idle workflow once. Reads memory-mapped headers of
both parts; inventories every tensor format, validates split IDs, gate/up/down
geometry and F32 router. One packed bank at a time, byte-exact copies into
Strata layout, per-bank SHA256. Actual router selects top-k with normalized
softmax, deterministic artificial unit-RMS hidden states; benchmark 1/4/16/64
tokens. Native AIMDO lease, FP32 and qualified full-group Q8_1 variants,
independent CPU reference for first token, exact activation byte checks,
native module forward parity and reclamation. Times exclude routing, load,
CPU reference and cast acquisition; actual model layer weights, not full
transformer execution. No persistent extra VRAM owner. The module is an
opt-in building block, not a patch of an existing CLIP. Shared expert,
attention, PLE, tokenizer, MTP, remaining dense GGUF formats still need
integration. Report one checkpoint-*.json; failure report retained.

Optional full-model baseline: with ComfyUI stopped, run
scripts/benchmark_reference_model.py with --binary /absolute/path/to/llama-bench,
--model first GGUF part, --output output.json, optionally --checkpoint-report
prior checkpoint JSON. Requires a user-installed Qwen4-compatible llama.cpp
build (no installation by node). PLE CPU tensor override, prompt 512/2048,
decode 128, repetitions 3. This is a reference baseline, not Strata Kitchen
or MTP speed. Exact model identity/quantization and all benchmark rows retained;
do not compare to expert-layer microseconds as full-model throughput.

Next: native Qwen4 loader mapping dense/PLE/MTP types and a scoped expert
replacement with same checkpoint weights; no claim of full native generation
until implemented and verified. Do not benchmark with the 256-expert
synthetic qualification as a substitute.

The report includes independently decoded sample rows from gguf-py (up to 27 rows per projection), per-layer admission and synchronized cast acquisition time, and complete FP32 module timing including lease and scratch allocations. These are distinct from hot kernel latency. The split filename remains logical when files are symlinks. Fused candidates remain opt-in.


## qwen4exp compatibility repair

Maintainer checkpoint report checkpoint-20261214T070735Z-e3659720.json,
revision b51a9fd538b559c928eb7fc3cfce8b071f69a9e5, failed before any bank computation because the GGUF declares
general.architecture=qwen4exp, not qwen4_moe. The extension loaded successfully.
Accept the two explicit architecture names only; resolve block_count,
expert_used_count and nextn_predict_layers under the declared metadata
prefix. The llama.cpp src/models/qwen4exp.cpp contract uses appended next-n
blocks: total block count includes the drafter, and only the base layers
are eligible for the routed benchmark. Report both counts, actual
architecture, layer roles, and the full tensor inventory (names, shapes,
formats, bytes) to diagnose further checkpoint-specific mismatches. No
format or shape guard relaxed. MTP presence is inventoried, not executed.
Combined gate/up tensors are detected for inventory but not yet supported
by this separate gate/up packing implementation. Python-only repair; no
CUDA rebuild required. Regression tests use mocked GGUF reader metadata
and validate MTP exclusion and unsupported architecture rejection.
