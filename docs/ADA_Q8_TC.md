# Ada Q8 tensor-core projection
Strata's tiled packed verification design motivates this SM89 WMMA adapter;
it is not a verbatim Blackwell kernel port. Q8_0 weights and existing Q8_1
activations are decoded into CTA-local FP16 integer codes, with exact FP32
integer dot products and independent group scales. No persistent expansion.
Enabled for existing quantized multirow projections of 8..512 rows, excluding
the vocabulary head. Small verification windows and IQ4_XS experts continue
using existing kernels; accumulation order differs from DP4A, so exact token
parity must be checked. Native reload disables this and the new router flags.
No new benchmark matrix or graph capture in this change.
