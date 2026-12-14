# Full-group DP4A hardware qualification

Maintainer report qualification-20261214T064557Z-1a56b820.json, source 390b81dd5442d75edd67603e12ccece0a3ae5bec, extension SHA256 b48d6c87df5ca1424b863e686dd9185501cdcb1882d7591a65ea92f1fb85973f. RTX4090, Torch 2.15.0+cu132, ComfyUI 9d1abc0, Kitchen 0.2.43, AIMDO 0.6.2. Seven stages passed in 77.777s; 27 CPU and 30 CUDA tests per allocator, no skips/errors. 38 cases, zero activation byte mismatches across all quantized variants; max normalized arithmetic error 2.77e-7; quantization delta 0.11–6.91% synthetic only.

| Allocator | Full group vs best FP32 min/median/max | Faster cases | Full group vs best partial Q8_1 min/median/max | Faster cases |
|---|---|---|---|---|
| native | 0.372/1.417/3.241 | 16/19 | 0.368/1.329/3.019 | 14/19 |
| cudaMallocAsync | 0.790/1.398/1.864 | 16/19 | 0.900/1.340/1.712 | 16/19 |

256 experts IQ3_S/Q4_K, async, best wall us for FP32/partial/full: T1 78.23/94.17/98.23; T4 126.93/91.58/101.25; T16 485.03/348.74/260.22; T64 1226.00/1244.84/776.31. Native T1 full group 140.21 us vs 52.12 FP32 is an outlier relative to other runs. Timings are sequential per candidate; order/clock variability cannot be ruled out. Do not select backend globally yet.

Live 256 expert bank 381,681,664 bytes = 364 MiB; 3 cycles exact 402,653,184 bytes (384 MiB) driver and native reclaimed, 0 native loaded after each, final zero live Torch bytes, pending casts and loaded models. Additional 110 MiB driver reservation (32 MiB reported Torch reserved, 78 MiB unattributed), same as earlier phases. No actual full checkpoint/forced pressure. Next: fuse gate/up with quantization using upstream native_gu_swiglu_kernel strategy and compare interleaved timings; retain qualified candidates.
