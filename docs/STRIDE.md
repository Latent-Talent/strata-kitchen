# Stride profile
New CUDA HC normalization, gated stream reduction and residual injection operators
replace several eager operations with three caller-owned kernels per HC sequence.
Packed projections remain unchanged. Current Torch stream and native weight leases
are preserved. The stride profile compares the previous runtime_tile4_fused
policy to fused HC, HC+GQA and an optional quantized candidate; runs a synthetic
operator gate first, then real prefill, greedy output parity and speculative
generation. Rebuild the extension before restarting ComfyUI:
`python -m strata_kitchen.build --build-dir .build` using the ComfyUI Python.
The old library remains usable for old profiles. Full-model graph capture and
device-side MTP commit are not implemented in this batch. GPU performance and
numerical qualification remain required.
