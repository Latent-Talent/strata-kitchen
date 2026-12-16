// Adapted from Strata engine/src/kernels/cuda/qsa_select.cu at 68d642db54d4e41054f74ff09d9d173dbcaa446d.
// Upstream warp scorer and radix selector retained; Torch-owned buffers,
// contiguous query positions, complete-group budget and explicit tail.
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
#include <cuda_runtime.h>
#include <cstdint>
namespace {
constexpr int IDX_DIM=128, IDX_HEADS=4, R=4, SCORE_WARPS=8, TOPK_T=256;
__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ q_idx,
                                                                        int64_t first,
                                                                        int64_t max_blocks, float* __restrict__ out,const int64_t* pos=nullptr) {
    const int64_t qi = blockIdx.y;
    const int64_t requested=(pos?*pos+1:first)+qi;
    const int64_t n_kv=requested<1?1:(requested>max_blocks*R+3?max_blocks*R+3:requested), n_bid=n_kv/R;
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b >= n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = pooled + b * IDX_DIM;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            int64_t first, int64_t max_blocks,
                                                            int64_t cap, int64_t budget, int64_t* __restrict__ ids, bool* __restrict__ valid,const int64_t* pos=nullptr) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int64_t requested=(pos?*pos+1:first)+qi;
    const int64_t n_kv=requested<1?1:(requested>max_blocks*R+3?max_blocks*R+3:requested), n_bid=n_kv/R,width=budget;
    int64_t* out = ids + qi * cap;
    bool* mask = valid + qi * cap;
    const int t = threadIdx.x;
    const int64_t full = n_bid * R;
    const int64_t live = (full < width ? full : width) + n_kv % R;
    for (int64_t j=t;j<cap;j+=TOPK_T) {out[j]=0;mask[j]=j<live;}
    __syncthreads();
    if (full <= width) {
        for (int64_t j=t;j<n_kv;j+=TOPK_T) out[j]=j;
        return;
    }
    for (int64_t j=t;j<n_kv%R;j+=TOPK_T) out[width+j]=full+j;
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid;                          // complete groups only; tail is explicit
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return R; };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}



void select_cuda(const at::Tensor& qi,const at::Tensor& pooled,at::Tensor scores,at::Tensor ids,at::Tensor valid,int64_t first,int64_t budget) {
    auto dev=qi.device();
    for(const auto* a:{&qi,&pooled})TORCH_CHECK(a->is_cuda()&&a->device()==dev&&a->is_contiguous()&&a->scalar_type()==at::kFloat&&!a->requires_grad(),"Invalid QSA input");
    TORCH_CHECK(qi.dim()==3&&qi.size(1)==IDX_HEADS&&qi.size(2)==IDX_DIM&&pooled.dim()==2&&pooled.size(1)==IDX_DIM,"Invalid QSA geometry");
    int64_t n=qi.size(0),ng=pooled.size(0),last=first+n-1;
    TORCH_CHECK(n>=1&&n<=512&&first>=1&&last<=32768&&ng>=last/R&&ng<=8192&&budget>=R&&budget%R==0&&budget<=8192,"Invalid QSA capacity");
    int64_t cap=(budget<last/R*R?budget:last/R*R)+R-1;
    TORCH_CHECK(scores.dim()==2&&scores.size(0)==n&&scores.size(1)==ng&&scores.scalar_type()==at::kFloat,"Invalid score scratch");
    TORCH_CHECK(ids.dim()==2&&ids.size(0)==n&&ids.size(1)==cap&&ids.scalar_type()==at::kLong&&valid.sizes()==ids.sizes()&&valid.scalar_type()==at::kBool,"Invalid QSA output");
    for(const auto* a:{&scores,&ids,&valid})TORCH_CHECK(a->device()==dev&&a->is_contiguous()&&!a->requires_grad(),"Invalid QSA output storage");
    auto overlap=[](const at::Tensor& a,const at::Tensor& b){auto x=reinterpret_cast<uintptr_t>(a.data_ptr()),y=reinterpret_cast<uintptr_t>(b.data_ptr());return a.numel()&&b.numel()&&x<y+b.nbytes()&&y<x+a.nbytes();};
    for(const auto* a:{&qi,&pooled})for(const auto* z:{&scores,&ids,&valid})TORCH_CHECK(!overlap(*a,*z),"QSA input/output overlap");
    TORCH_CHECK(!overlap(scores,ids)&&!overlap(scores,valid)&&!overlap(ids,valid),"QSA output overlap");
    c10::cuda::CUDAGuard guard(dev);auto stream=c10::cuda::getCurrentCUDAStream(qi.get_device());
    if(ng&&last/R*R>budget){
        block_scores_kernel<<<dim3((ng+SCORE_WARPS-1)/SCORE_WARPS,n),SCORE_WARPS*32,0,stream.stream()>>>(pooled.data_ptr<float>(),qi.data_ptr<float>(),first,ng,scores.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    block_topk_kernel<<<n,TOPK_T,0,stream.stream()>>>(scores.data_ptr<float>(),first,ng,cap,budget,ids.data_ptr<int64_t>(),valid.data_ptr<bool>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void select_dev_cuda(const at::Tensor& qi,const at::Tensor& pooled,at::Tensor scores,at::Tensor ids,at::Tensor valid,const at::Tensor& pos,int64_t budget){
 auto dev=qi.device();
 for(const auto* a:{&qi,&pooled,&pos})TORCH_CHECK(a->is_cuda()&&a->device()==dev&&a->is_contiguous()&&!a->requires_grad(),"Invalid device QSA input");
 TORCH_CHECK(qi.scalar_type()==at::kFloat&&pooled.scalar_type()==at::kFloat&&pos.scalar_type()==at::kLong&&pos.numel()==1,"Invalid device QSA dtype");
 TORCH_CHECK(qi.dim()==3&&qi.size(1)==IDX_HEADS&&qi.size(2)==IDX_DIM&&pooled.dim()==2&&pooled.size(1)==IDX_DIM,"Invalid device QSA geometry");
 int64_t n=qi.size(0),ng=pooled.size(0),cap=budget+3;
 TORCH_CHECK(n>=1&&n<=16&&ng>=1&&ng<=8192&&budget>=4&&budget%4==0&&budget<=8188,"Invalid device QSA capacity");
 TORCH_CHECK(scores.dim()==2&&scores.size(0)==n&&scores.size(1)==ng&&scores.scalar_type()==at::kFloat&&ids.dim()==2&&ids.size(0)==n&&ids.size(1)==cap&&ids.scalar_type()==at::kLong&&valid.sizes()==ids.sizes()&&valid.scalar_type()==at::kBool,"Invalid device QSA output");
 for(const auto* a:{&scores,&ids,&valid})TORCH_CHECK(a->device()==dev&&a->is_contiguous()&&!a->requires_grad(),"Invalid device QSA storage");
 auto overlap=[](const at::Tensor& a,const at::Tensor& b){auto x=reinterpret_cast<uintptr_t>(a.data_ptr()),y=reinterpret_cast<uintptr_t>(b.data_ptr());return a.numel()&&b.numel()&&x<y+b.nbytes()&&y<x+a.nbytes();};
 for(const auto* a:{&qi,&pooled,&pos})for(const auto* z:{&scores,&ids,&valid})TORCH_CHECK(!overlap(*a,*z),"Device QSA overlap");
 TORCH_CHECK(!overlap(scores,ids)&&!overlap(scores,valid)&&!overlap(ids,valid),"Device QSA output overlap");
 c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(qi.get_device());
 block_scores_kernel<<<dim3((ng+SCORE_WARPS-1)/SCORE_WARPS,n),SCORE_WARPS*32,0,st.stream()>>>(pooled.data_ptr<float>(),qi.data_ptr<float>(),0,ng,scores.data_ptr<float>(),pos.data_ptr<int64_t>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 block_topk_kernel<<<n,TOPK_T,0,st.stream()>>>(scores.data_ptr<float>(),0,ng,cap,budget,ids.data_ptr<int64_t>(),valid.data_ptr<bool>(),pos.data_ptr<int64_t>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY_FRAGMENT(strata_kitchen,m){m.def("qsa_select_dev_out(Tensor qi, Tensor pooled, Tensor(a!) scores, Tensor(b!) ids, Tensor(c!) valid, Tensor pos, int budget) -> ()");m.def("qsa_select_out(Tensor qi, Tensor pooled, Tensor(a!) scores, Tensor(b!) ids, Tensor(c!) valid, int first, int budget) -> ()");}
TORCH_LIBRARY_IMPL(strata_kitchen,CUDA,m){m.impl("qsa_select_out",&select_cuda);m.impl("qsa_select_dev_out",&select_dev_cuda);}
