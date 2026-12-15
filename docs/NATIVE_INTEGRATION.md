# Native integration path
The default native_integration profile uses fused HC/GDN, packed experts,
request scratch reuse, FP16 fixed-capacity KV and direct indexed split-K CUDA
attention. This follows the q4lite split-K and FP16 cache concepts, but the
CUDA kernel is a local implementation, not a verbatim upstream port.
It avoids materializing gathered K/V and uses caller-owned partial reductions.
Forked KV pools copy on first write; prefix rollback trims the live length.
A single short chat and one 4K+ sustained prompt compare greedy and K4 output.
No policy sweep. Old profiles remain available. Rebuild extension and restart.
Limitations: selector remains Torch, contiguous rather than paged KV, full
model CUDA graphs and device-side speculative commit not yet implemented.
Numerical and runtime validation required on SM89.
