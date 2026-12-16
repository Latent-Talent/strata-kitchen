// Q8_0-only port of Niko1221/Strata engine/src/kernels/cuda/vhead_bitplane.cu
// pinned 68d642db54d4e41054f74ff09d9d173dbcaa446d.
// Upstream tiled nibble repack, INT8 MMA screen and interval selection.
// Local additional FP32 activation-error bound and exact FP32 refinement.
/*
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
namespace {
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr float kBoundSafety = 1.005f;
constexpr int kRhoGroups = 8;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_VHEAD_SM80 1
#else
#define STRATA_VHEAD_SM80 0
#endif

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    const int32_t i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __int_as_float(o >= 0 ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    return (uint32_t) float_to_ordered(f) ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return ((unsigned long long) float_to_u32_ordered(val) << 32) | (unsigned long long) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ void atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, float_to_ordered(val));
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

#if STRATA_VHEAD_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- Load-time lossless tiled repack kernels (ALL types -> 4-bit uint2 hi_tiled + 8-group fp16 rho_sb) ----

__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__global__ void repack_q8_0_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb, uint16_t* __restrict__ wn,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nb * 34u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0, w_sq0=0.0, w_sq1=0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (v0) {
                const uint8_t* blk = src0 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p00 = pack_q8_hi4(qs, tig * 4);
                p01 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq0 += (double) d * (double) d * (double) lsq;
                int wsq=0;
                #pragma unroll
                for(int j=0;j<4;++j){int z0=qs[tig*4+j],z1=qs[16+tig*4+j];wsq+=z0*z0+z1*z1;}
                w_sq0+=(double)d*(double)d*wsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + g] = 0;
            }
            if (v1) {
                const uint8_t* blk = src1 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p10 = pack_q8_hi4(qs, tig * 4);
                p11 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq1 += (double) d * (double) d * (double) lsq;
                int wsq=0;
                #pragma unroll
                for(int j=0;j<4;++j){int z0=qs[tig*4+j],z1=qs[16+tig*4+j];wsq+=z0*z0+z1*z1;}
                w_sq1+=(double)d*(double)d*wsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        w_sq0+=__shfl_xor_sync(0xffffffffu,w_sq0,1);
        w_sq0+=__shfl_xor_sync(0xffffffffu,w_sq0,2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        w_sq1+=__shfl_xor_sync(0xffffffffu,w_sq1,1);
        w_sq1+=__shfl_xor_sync(0xffffffffu,w_sq1,2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if(v0) wn[(size_t)r0*kRhoGroups+grp]=f32_to_f16_round_up((float)sqrt(w_sq0)*kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
            if(v1) wn[(size_t)r1*kRhoGroups+grp]=f32_to_f16_round_up((float)sqrt(w_sq1)*kBoundSafety);
        }
    }
}


__global__ void vhead_prep_kernel(const Q81Block* __restrict__ xq, int n_in, int T,
                                  float* __restrict__ x_norm, float* __restrict__ x_norm_sb,
                                  float* __restrict__ x_sum, int32_t* __restrict__ d_max_lo,
                                  unsigned long long* __restrict__ d_seed_best,
                                  unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int nb32 = n_in >> 5;
    const int bpg = nb32 / kRhoGroups;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    if (tid == 0) {
        d_max_lo[t] = float_to_ordered(-1e30f);
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }

    __shared__ double s_grp[kRhoGroups];
    if (tid < kRhoGroups) s_grp[tid] = 0.0;
    __syncthreads();

    for (int b = tid; b < nb32; b += blockDim.x) {
        const float dx = __low2float(xt[b].ds);
        const int8_t* q = xt[b].qs;
        int s = 0, q_sq = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int v = (int) q[j];
            s += v;
            q_sq += v * v;
        }
        x_sum[(size_t) t * nb32 + b] = (float) s * dx;
        const int grp = b / bpg;
        atomicAdd(&s_grp[grp], (double) dx * (double) dx * (double) q_sq);
    }
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int g = 0; g < kRhoGroups; ++g) {
            tot += s_grp[g];
            x_norm_sb[(size_t) t * kRhoGroups + g] = (float) sqrt(s_grp[g]);
        }
        x_norm[t] = (float) sqrt(tot);
    }
}

// ---- Stage 1 Screen: High-occupancy K-chunked INT8 m16n8k32 streaming over 4-bit hi_tiled ----
// MODE: 0 = Q8_0 (k32 + 8*x_sum), 1 = Q6_K (k32, zero-offset!), 2 = Q4_K / Q5_K (k32 + m_tiled * x_sum).
template <int MODE, int MAX_NTILES>
__global__ void __launch_bounds__(128) vhead_stage1_tc_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const uint16_t* __restrict__ m_tiled,
    const uint16_t* __restrict__ rho_sb, const Q81Block* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, const uint16_t* __restrict__ wn,const float* __restrict__ err,int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_VHEAD_SM80
    constexpr bool IS_Q6K = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[IS_Q6K ? 1 : (MAX_T * 8)];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];

    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = t < T ? x_norm_sb[(size_t) t * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint2* hi2_base = hi_tiled + (size_t) tile * nb32 * 32u + lane;
    const uint16_t* dt_base = d_tiled + (size_t) tile * nb32 * 16u;
    const uint16_t* mt_base = HAS_OFF ? (m_tiled + (size_t) tile * nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[idx] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[idx] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(src32[0], src32[1], src32[2], src32[3]);
                dst4[1] = make_uint4(src32[4], src32[5], src32[6], src32[7]);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
            const uint32_t a0 = unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
            const uint32_t a1 = unpack_s4x4((uint16_t) (pk.x >> 16));
            const uint32_t a2 = unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
            const uint32_t a3 = unpack_s4x4((uint16_t) (pk.y >> 16));
            const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
            const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
            const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
            float off0 = 0.0f, off1 = 0.0f;
            if constexpr (HAS_OFF) {
                const uint16_t* mb = mt_base + (size_t) (k_blk0 + b) * 16u;
                off0 = __half2float(__ushort_as_half(__ldg(mb + g)));
                off1 = __half2float(__ushort_as_half(__ldg(mb + 8 + g)));
            }

#pragma unroll
            for (int nt = 0; nt < MAX_NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float f0 = float(d[0]);
                const float f1 = float(d[1]);
                const float f2 = float(d[2]);
                const float f3 = float(d[3]);
                if constexpr (IS_Q6K) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, acc[nt][3]);
                } else if constexpr (HAS_OFF) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, fmaf(off0, s_xsum[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, fmaf(off0, s_xsum[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, fmaf(off1, s_xsum[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, fmaf(off1, s_xsum[t1 * 8 + b], acc[nt][3]));
                } else {
                    acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], f0, s_xsum[t0 * 8 + b]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], f1, s_xsum[t1 * 8 + b]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], f2, s_xsum[t0 * 8 + b]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], f3, s_xsum[t1 * 8 + b]), acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // Load 8 fp16 per-group residual norms in a single 16B coalesced transaction per row!
    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r0 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r1 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = tc < T;
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float rad0 = 0.0f, rad1 = 0.0f;
            if (active) {
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[tc][gg];
                    rad0 = fmaf(r0_g[gg], xn, rad0);
                    rad1 = fmaf(r1_g[gg], xn, rad1);
                    // Additional bound for screening FP32 (rather than Q8_1)
                    // inputs: |w dot (x-xq)| <= ||w|| ||x-xq||.
                    // Include conservative absolute accumulation slack.
                    const float er=err[tc*kRhoGroups+gg];
                    float w0=v0?__half2float(__ushort_as_half(wn[r0*kRhoGroups+gg])):0.f;
                    float w1=v1?__half2float(__ushort_as_half(wn[r1*kRhoGroups+gg])):0.f;
                    rad0+=w0*(er*1.01f+0.002f*(xn+er));
                    rad1+=w1*(er*1.01f+0.002f*(xn+er));
                }
                // Guard FP32 accumulation differences across all 4 quant formats
                rad0 += 1e-3f * fabsf(ap0) + 1e-4f;
                rad1 += 1e-3f * fabsf(ap1) + 1e-4f;
            }
            const float lo0 = (active && v0) ? (ap0 - rad0) : -1e30f;
            const float hi0 = (active && v0) ? (ap0 + rad0) : -1e38f;
            const float lo1 = (active && v1) ? (ap1 - rad1) : -1e30f;
            const float hi1 = (active && v1) ? (ap1 + rad1) : -1e38f;

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);

            const float my_ap0 = (active && v0) ? ap0 : -1e38f;
            const float my_ap1 = (active && v1) ? ap1 : -1e38f;
            float best_ap = (my_ap1 > my_ap0) ? my_ap1 : my_ap0;
            int32_t best_r = (my_ap1 > my_ap0) ? r1 : r0;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
                const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
                const int32_t o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
            if (active && g == 0) {
                d_tile_hi[(size_t) tc * (size_t) n_tiles + (size_t) tile] = tile_hi;
                if (tile_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tc))) {
                    atomic_max_float(d_max_lo + tc, tile_lo);
                }
                const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tc)) {
                    atomicMax(d_seed_best + tc, seed_cand);
                }
            }
        }
    }
#else
    (void) hi_tiled; (void) d_tiled; (void) m_tiled; (void) rho_sb; (void) xq; (void) x_norm_sb; (void) x_sum;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}


__device__ float exact_fp32(const uint8_t* raw,const float* x,int row,int cols,int lane){
    const uint8_t* r=raw+int64_t(row)*(cols/32)*34;
    float val=0.f;
    for(int g=0;g<cols/32;++g){
        const uint8_t* w=r+g*34;
        float d=__half2float(__ushort_as_half(uint16_t(w[0])|(uint16_t(w[1])<<8)));
        val=fmaf(d*float(int8_t(w[2+lane])),x[g*32+lane],val);
    }
    for(int o=16;o;o>>=1)val+=__shfl_down_sync(0xffffffffu,val,o);
    return val;
}
__device__ __forceinline__ float exact_dot_q8_0_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int nb32, int lane) {
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nb32 * 34u;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = rsrc + (size_t) b * 34u;
        const float dw = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t* p = blk + 2 + j * 4;
            const int wv = (int) ((uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24));
            dot = __dp4a(wv, x4[j], dot);
        }
        sum = fmaf(dw * dx, (float) dot, sum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    return sum;
}


template<bool Q81>
__device__ __forceinline__ float exact_head_dot(const uint8_t* raw,const float* x,const Q81Block* q,int t,int row,int cols,int lane){
    if constexpr(Q81)return exact_dot_q8_0_warp(raw,row,q+int64_t(t)*(cols/32),cols/32,lane);
    else return exact_fp32(raw,x+int64_t(t)*cols,row,cols,lane);
}
template<bool Q81>
__global__ void seed_fp32(const uint8_t* raw,const float* x,const Q81Block* q,int cols,int rows,const unsigned long long* seed,int32_t* lo,unsigned long long* best){
    int t=blockIdx.x,lane=threadIdx.x;
    unsigned long long pk=seed[t];
    if(!pk)return;
    int row=int(0xffffffffu-uint32_t(pk));
    if(row<0||row>=rows)return;
    float v=exact_head_dot<Q81>(raw,x,q,t,row,cols,lane);
    if(lane==0&&isfinite(v)){atomic_max_float(lo+t,v);atomicMax(best+t,pack_val_row(v,row));}
}
template<bool Q81>
__global__ void refine_fp32(const uint8_t* raw,const float* x,const Q81Block* q,int cols,int rows,const int32_t* lo,const float* hi,unsigned long long* best){
    int t=blockIdx.y,lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int nt=rows/16;
    float bound=ordered_to_float(lo[t]);
    unsigned long long local=0;
    for(int tile=blockIdx.x*4+warp;tile<nt;tile+=gridDim.x*4){
        if(hi[t*nt+tile]<bound)continue;
        for(int j=0;j<16;++j){
            int row=tile*16+j;
            float v=exact_head_dot<Q81>(raw,x,q,t,row,cols,lane);
            if(lane==0&&isfinite(v)){auto p=pack_val_row(v,row);local=p>local?p:local;}
        }
    }
    if(lane==0&&local)atomicMax(best+t,local);
}
__global__ void extract_fp32(const unsigned long long* best,const float* norm,const float* err,int64_t* out,int n){
    int t=threadIdx.x;
    if(t>=n)return;
    bool ok=best[t]!=0ull&&isfinite(norm[t]);
    for(int g=0;g<8;++g)ok=ok&&isfinite(err[t*8+g]);
    out[t]=ok?int64_t(0xffffffffu-uint32_t(best[t])):-1;
}
void ck(const at::Tensor& a,const at::Device& dev,at::ScalarType dtype,int64_t count){
    TORCH_CHECK(a.is_cuda()&&a.device()==dev&&a.scalar_type()==dtype&&a.is_contiguous()&&!a.requires_grad()&&a.numel()==count,"Invalid bitplane buffer");
}
void repack(const at::Tensor& raw,at::Tensor hi,at::Tensor scale,at::Tensor rho,at::Tensor wn){
    TORCH_CHECK(raw.dim()==2&&raw.size(0)>0&&raw.size(0)%64==0&&raw.size(1)>0&&raw.size(1)%272==0,"Q8 head requires 64-row/256-column alignment");
    int64_t rows=raw.size(0),nb=raw.size(1)/34;
    auto dev=raw.device();
    ck(raw,dev,at::kByte,rows*nb*34);ck(hi,dev,at::kByte,rows*nb*16);ck(scale,dev,at::kShort,rows*nb);ck(rho,dev,at::kShort,rows*8);ck(wn,dev,at::kShort,rows*8);
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(raw.get_device()).stream();
    repack_q8_0_tiled_kernel<<<(rows/16+7)/8,256,0,st>>>(raw.data_ptr<uint8_t>(),reinterpret_cast<uint2*>(hi.data_ptr<uint8_t>()),reinterpret_cast<uint16_t*>(scale.data_ptr<int16_t>()),reinterpret_cast<uint16_t*>(rho.data_ptr<int16_t>()),reinterpret_cast<uint16_t*>(wn.data_ptr<int16_t>()),int(nb*32),int(rows));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void argmax(const at::Tensor& raw,const at::Tensor& x,const at::Tensor& q,const at::Tensor& hi,const at::Tensor& scale,const at::Tensor& rho,const at::Tensor& wn,const at::Tensor& err,at::Tensor norm,at::Tensor norms,at::Tensor sums,at::Tensor lo,at::Tensor tile,at::Tensor seed,at::Tensor best,at::Tensor out,bool quantized){
    TORCH_CHECK(raw.dim()==2&&x.dim()==2&&raw.size(0)%64==0&&raw.size(0)>0&&x.size(1)>0&&x.size(1)%256==0&&raw.size(1)==x.size(1)/32*34&&x.size(0)>=1&&x.size(0)<=16,"Invalid bitplane geometry");
    int rows=raw.size(0),cols=x.size(1),n=x.size(0),nb=cols/32,nt=rows/16;
    auto dev=raw.device();
    ck(raw,dev,at::kByte,int64_t(rows)*nb*34);ck(x,dev,at::kFloat,n*cols);ck(q,dev,at::kByte,n*nb*36);
    ck(hi,dev,at::kByte,int64_t(rows)*nb*16);ck(scale,dev,at::kShort,int64_t(rows)*nb);ck(rho,dev,at::kShort,rows*8);ck(wn,dev,at::kShort,rows*8);
    ck(err,dev,at::kFloat,n*8);ck(norm,dev,at::kFloat,n);ck(norms,dev,at::kFloat,n*8);ck(sums,dev,at::kFloat,n*nb);ck(lo,dev,at::kInt,n);ck(tile,dev,at::kFloat,n*nt);ck(seed,dev,at::kLong,n);ck(best,dev,at::kLong,n);ck(out,dev,at::kLong,n);
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(raw.get_device()).stream();
    auto xq=reinterpret_cast<const Q81Block*>(q.data_ptr<uint8_t>());
    auto sd=reinterpret_cast<unsigned long long*>(seed.data_ptr<int64_t>()),bd=reinterpret_cast<unsigned long long*>(best.data_ptr<int64_t>());
    vhead_prep_kernel<<<n,128,0,st>>>(xq,cols,n,norm.data_ptr<float>(),norms.data_ptr<float>(),sums.data_ptr<float>(),lo.data_ptr<int32_t>(),sd,bd);
    #define SCREEN(N) vhead_stage1_tc_kernel<0,N><<<nt/4,128,0,st>>>(reinterpret_cast<const uint2*>(hi.data_ptr<uint8_t>()),reinterpret_cast<const uint16_t*>(scale.data_ptr<int16_t>()),nullptr,reinterpret_cast<const uint16_t*>(rho.data_ptr<int16_t>()),xq,norms.data_ptr<float>(),sums.data_ptr<float>(),reinterpret_cast<const uint16_t*>(wn.data_ptr<int16_t>()),err.data_ptr<float>(),cols,rows,n,lo.data_ptr<int32_t>(),tile.data_ptr<float>(),sd)
    if(n<=8){SCREEN(1);}else{SCREEN(2);}
    #undef SCREEN
    #define EXACT(Q) seed_fp32<Q><<<n,32,0,st>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),xq,cols,rows,sd,lo.data_ptr<int32_t>(),bd); \
    refine_fp32<Q><<<dim3(quantized?128:32,n),128,0,st>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),xq,cols,rows,lo.data_ptr<int32_t>(),tile.data_ptr<float>(),bd)
    if(quantized){EXACT(true);}else{EXACT(false);}
    #undef EXACT
    extract_fp32<<<1,32,0,st>>>(bd,norm.data_ptr<float>(),err.data_ptr<float>(),out.data_ptr<int64_t>(),n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY_FRAGMENT(strata_kitchen,m){
m.def("vhead_repack_out(Tensor raw, Tensor(a!) hi, Tensor(b!) scale, Tensor(c!) rho, Tensor(d!) wn) -> ()");
m.def("vhead_argmax_out(Tensor raw, Tensor x, Tensor q, Tensor hi, Tensor scale, Tensor rho, Tensor wn, Tensor err, Tensor(a!) norm, Tensor(b!) norms, Tensor(c!) sums, Tensor(d!) lo, Tensor(e!) tile, Tensor(f!) seed, Tensor(g!) best, Tensor(h!) out, bool quantized=False) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen,CUDA,m){m.impl("vhead_repack_out",&repack);m.impl("vhead_argmax_out",&argmax);}
