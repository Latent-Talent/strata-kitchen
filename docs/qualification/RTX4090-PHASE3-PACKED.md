# Phase 3 packed hardware qualification

Maintainer report qualification-20261214T055433Z-48730564.json; source revision 15b4a6cd93194fc64f3e079d8bf8993fe0fd7b26, ComfyUI 9d1abc0aca81b7fc0fe8a7e8817560910e83ffac, RTX 4090, Torch 2.15.0+cu132, CUDA 13.2, Kitchen 0.2.43, AIMDO 0.6.2. Library SHA256 77b0a49996f5b906b6e188ac2f0d02c0602f67b645f0823a9a2a59bbd44369a1. 22.85 seconds wall; all seven stages passed, 18 CPU and 23 GPU tests per allocator, no skips/errors.

| Format | Allocator | Min / median / max speedup vs eager decode | Min / median / max vs resident FP32 |
|---|---|---|---|
| Q4_K | native | 14.80 / 22.56 / 24.92 | 0.72 / 0.89 / 1.53 |
| IQ4_XS | native | 4.96 / 19.94 / 27.27 | 0.25 / 0.74 / 1.26 |
| IQ3_S | native | 12.22 / 36.04 / 41.45 | 0.48 / 0.74 / 1.97 |
| Q4_K | cudaMallocAsync | 19.37 / 28.68 / 42.85 | 0.84 / 1.06 / 2.45 |
| IQ4_XS | cudaMallocAsync | 11.23 / 18.71 / 26.39 | 0.76 / 1.02 / 1.95 |
| IQ3_S | cudaMallocAsync | 14.86 / 39.76 / 44.90 | 0.87 / 1.39 / 1.81 |

All nine native packed-bank cycles recovered exactly 32 MiB of driver free bytes and native loaded memory. End: zero loaded models, pending casts and Torch live bytes. Driver free decreased by 110 MiB, of which 32 MiB matches reported reserved Torch bytes; 78 MiB unattributed. Live allocator cudaMallocAsync. Same-bank FP32 activation prototype, not routed or Q8_1. 16-token IQ4_XS was slower than resident FP32; motivates grouped weight reuse and shared codebook staging. No reason to rerun identical phase3 suite before Phase 4. User-run hardware qualification, not independently reproduced.
