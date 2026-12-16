// Port from Strata engine/src/q4lite/q4_router.cu at 68d642db54d4e41054f74ff09d9d173dbcaa446d.
// Torch-owned scratch, int64 route IDs, and checkpoint route scale.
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
#include <cmath>
namespace {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// dot of an fp32 row (D % 128 == 0) with x: lane l reads float4 chunks l, l + 32, ...
__device__ __forceinline__ float row_dot_f32(const float* __restrict__ w, const float* __restrict__ x, int D, int lane, bool fast) {
    float acc = 0.0f;
    if (fast && D == 2048) {   // STRATA_Q4_D_ROUTER (default on, =0 off): all 16 weight and 16 activation float4 loads in flight before the first use; the same arithmetic in the same order
        float4 a[16], b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) { a[k] = reinterpret_cast<const float4*>(w)[lane + 32 * k]; b[k] = reinterpret_cast<const float4*>(x)[lane + 32 * k]; }
#pragma unroll
        for (int k = 0; k < 16; ++k) acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
        return warp_sum(acc);
    }
    for (int i = lane; i < D / 4; i += 32) {
        const float4 a = reinterpret_cast<const float4*>(w)[i], b = reinterpret_cast<const float4*>(x)[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(acc);
}

// grid E / 8 + 1 blocks of 256 threads (8 warps): warp (b, w) computes row b * 8 + w; the extra last block computes the shared-expert gate dot in its warp 0.
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
                                                float* __restrict__ logits, float* __restrict__ sg, int64_t* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr, bool fast, float route_scale) {
    __shared__ int is_last;
    const int tok = blockIdx.y;
    x += static_cast<size_t>(tok) * D;
    logits += static_cast<size_t>(tok) * E;
    sg += tok;
    out_idx += tok * top_k;
    out_w += tok * top_k;
    ctr += tok;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        const float v = row_dot_f32(gate + static_cast<size_t>(row) * D, x, D, lane, fast);
        if (lane == 0) logits[row] = v;
    } else if (warp == 0) {
        const float v = row_dot_f32(sgw, x, D, lane, fast);
        if (lane == 0) *sg = v;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp != 0) return;
    // softmax over E (E <= 256 -> 8 per lane), then top-k with the lowest index winning ties
    float p[8];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = (i * 32 + lane < E) ? __ldcg(logits + i * 32 + lane) : -INFINITY;
        m = fmaxf(m, p[i]);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    float ssum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = (i * 32 + lane < E) ? expf(p[i] - m) : 0.0f; ssum += p[i]; }
    ssum = warp_sum(ssum);
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = p[i] / ssum;
    float chosen[16];
    int cidx[16];
    float csum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = i * 32 + lane;
            if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
        }
        float mv = bv;
        int mi = bi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        chosen[k] = mv;
        cidx[k] = mi;
        csum += mv;
        if (mi < E && (mi & 31) == lane) p[mi >> 5] = -1.0f;
    }
    if (lane == 0) {
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = cidx[k] < E ? cidx[k] : -1;
            out_w[k] = (norm_topk ? chosen[k] / csum : chosen[k])*route_scale;
        }
        *ctr = 0;
    }
}


template <int NT>
__device__ __forceinline__ void row_dot_bf16_nt(const uint16_t* __restrict__ w, const float* __restrict__ x, int D, int nv, int lane, bool fast, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (fast && D == 2048 && NT == 1) {
        uint4 a[8];
        float4 b0[8], b1[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a[k] = reinterpret_cast<const uint4*>(w)[lane + 32 * k];
            b0[k] = reinterpret_cast<const float4*>(x)[2 * (lane + 32 * k)];
            b1[k] = reinterpret_cast<const float4*>(x)[2 * (lane + 32 * k) + 1];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u[4] = {a[k].x, a[k].y, a[k].z, a[k].w};
            const float xs[8] = {b0[k].x, b0[k].y, b0[k].z, b0[k].w, b1[k].x, b1[k].y, b1[k].z, b1[k].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[0] += __uint_as_float(u[j] << 16) * xs[2 * j] + __uint_as_float(u[j] & 0xFFFF0000u) * xs[2 * j + 1];
            }
        }
        acc[0] = warp_sum(acc[0]);
        return;
    }
    for (int i = lane; i < D / 8; i += 32) {
        const uint4 w4 = reinterpret_cast<const uint4*>(w)[i];
        const uint32_t u[4] = {w4.x, w4.y, w4.z, w4.w};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[2 * j] = __uint_as_float(u[j] << 16);
            wf[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nv) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D) + 2 * i;
                const float4 x0 = xp[0], x1 = xp[1];
                const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[t] += wf[j] * xs[j];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nv) acc[t] = warp_sum(acc[t]);
}


template <int NT>
__global__ void __launch_bounds__(256) k_gemv_bf16(const uint16_t* __restrict__ W, int rows, int D, int N, const float* __restrict__ x, float* __restrict__ out, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int tok0 = blockIdx.y * NT, nv = min(NT, N - tok0);
    if (nv <= 0) return;
    float v[NT];
    row_dot_bf16_nt<NT>(W + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok0) * D, D, nv, lane, fast, v);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) if (t < nv) out[static_cast<size_t>(tok0 + t) * rows + row] = v[t];
    }
}

void validate(const at::Tensor& t,c10::Device dev,at::ScalarType dtype){
 TORCH_CHECK(t.is_cuda()&&t.device()==dev&&t.scalar_type()==dtype&&t.is_contiguous()&&!t.requires_grad(),"Invalid router/projection buffer");
}
bool alias(const at::Tensor& a,const at::Tensor& b){
 auto x=reinterpret_cast<uintptr_t>(a.data_ptr()),y=reinterpret_cast<uintptr_t>(b.data_ptr());
 return x<y+b.nbytes()&&y<x+a.nbytes();
}
void route_cuda(const at::Tensor& gate,const at::Tensor& x,const at::Tensor& sgw,at::Tensor logits,at::Tensor sg,at::Tensor ids,at::Tensor weights,at::Tensor ctr,double scale){
 auto dev=x.device();
 for(const auto* a:{&gate,&x,&sgw})validate(*a,dev,at::kFloat);
 for(const auto* a:{&logits,&sg,&weights})validate(*a,dev,at::kFloat);
 validate(ids,dev,at::kLong);validate(ctr,dev,at::kInt);
 TORCH_CHECK(x.dim()==2&&x.size(1)==2048&&gate.dim()==2&&gate.size(0)==256&&gate.size(1)==2048&&sgw.numel()==2048,"Invalid router geometry");
 int n=x.size(0),k=ids.size(1);
 TORCH_CHECK(n>=1&&n<=16&&ids.dim()==2&&ids.size(0)==n&&k>=1&&k<=16&&weights.sizes()==ids.sizes()&&logits.dim()==2&&logits.size(0)==n&&logits.size(1)==256&&sg.numel()==n&&ctr.numel()==n&&std::isfinite(scale)&&scale>0,"Invalid router workspace");
 for(const auto* a:{&gate,&x,&sgw})TORCH_CHECK(reinterpret_cast<uintptr_t>(a->data_ptr())%16==0,"Router input alignment");
 const at::Tensor writes[]={logits,sg,ids,weights,ctr};
 for(int i=0;i<5;++i){for(const auto* a:{&gate,&x,&sgw})TORCH_CHECK(!alias(writes[i],*a),"Router input overlap");for(int j=i+1;j<5;++j)TORCH_CHECK(!alias(writes[i],writes[j]),"Router output overlap");}
 c10::cuda::CUDAGuard guard(dev);auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());
 C10_CUDA_CHECK(cudaMemsetAsync(ctr.data_ptr(),0,ctr.nbytes(),stream.stream()));
 k_router<<<dim3(33,n),256,0,stream.stream()>>>(gate.data_ptr<float>(),x.data_ptr<float>(),sgw.data_ptr<float>(),256,2048,k,1,logits.data_ptr<float>(),sg.data_ptr<float>(),ids.data_ptr<int64_t>(),weights.data_ptr<float>(),reinterpret_cast<unsigned int*>(ctr.data_ptr<int32_t>()),false,float(scale));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// Fixed per-row FP32 projection, using the upstream router dot layout.
__global__ void native_f32_proj(const float* w,const float* x,float* out,int rows,int cols){
    int row=blockIdx.x*8+(threadIdx.x>>5),t=blockIdx.y,lane=threadIdx.x&31;
    if(row>=rows)return;
    float v=row_dot_f32(w+size_t(row)*cols,x+size_t(t)*cols,cols,lane,false);
    if(lane==0)out[size_t(t)*rows+row]=v;
}
void f32_proj_cuda(const at::Tensor& w,const at::Tensor& x,at::Tensor out){
    auto dev=x.device();validate(w,dev,at::kFloat);validate(x,dev,at::kFloat);validate(out,dev,at::kFloat);
    TORCH_CHECK(w.dim()==2&&x.dim()==2&&w.size(1)==x.size(1)&&x.size(1)>0&&x.size(1)%128==0&&w.size(0)>0&&x.size(0)>0&&x.size(0)<=512&&out.dim()==2&&out.size(0)==x.size(0)&&out.size(1)==w.size(0),"Invalid F32 projection shape");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr())%16==0&&reinterpret_cast<uintptr_t>(x.data_ptr())%16==0&&!alias(out,w)&&!alias(out,x),"Invalid F32 projection storage");
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(x.get_device());
    native_f32_proj<<<dim3((w.size(0)+7)/8,x.size(0)),256,0,st.stream()>>>(w.data_ptr<float>(),x.data_ptr<float>(),out.data_ptr<float>(),int(w.size(0)),int(x.size(1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// One CTA per logical row, independent of token batch width. Used by
// quantized modes to prevent ATen choosing different reduction trees.
template<bool RMS>
__global__ void row_reduce(const float* x,const float* w,float* out,int cols,int weight_rows,float eps){
    int r=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const float* a=x+size_t(r)*cols;
    const float* b=w+size_t(r%weight_rows)*cols;
    float v=0.f;
    for(int j=tid;j<cols;j+=128){
        if constexpr(RMS)v=fmaf(a[j],a[j],v);
        else v=fmaf(a[j],b[j],v);
    }
    v=warp_sum(v);
    __shared__ float parts[4],scale;
    if(lane==0)parts[warp]=v;
    __syncthreads();
    if(tid==0){
        float z=(parts[0]+parts[1])+(parts[2]+parts[3]);
        if constexpr(RMS)scale=rsqrtf(z/cols+eps);
        else out[r]=z;
    }
    if constexpr(RMS){
        __syncthreads();
        for(int j=tid;j<cols;j+=128)out[size_t(r)*cols+j]=(a[j]*scale)*b[j];
    }
}
void row_rms_cuda(const at::Tensor& x,const at::Tensor& w,at::Tensor out,double eps){
    auto dev=x.device();validate(x,dev,at::kFloat);validate(w,dev,at::kFloat);validate(out,dev,at::kFloat);
    TORCH_CHECK(x.dim()==2&&w.dim()==2&&x.size(1)>0&&x.size(1)==w.size(1)&&w.size(0)>0&&x.size(0)>0&&x.size(0)%w.size(0)==0&&out.sizes()==x.sizes()&&eps>0,"Invalid row RMS");
    TORCH_CHECK(!alias(out,x)&&!alias(out,w),"Row RMS output aliases input");
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(x.get_device());
    row_reduce<true><<<x.size(0),128,0,st.stream()>>>(x.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),int(x.size(1)),int(w.size(0)),float(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void row_dot_cuda(const at::Tensor& x,const at::Tensor& w,at::Tensor out){
    auto dev=x.device();validate(x,dev,at::kFloat);validate(w,dev,at::kFloat);validate(out,dev,at::kFloat);
    TORCH_CHECK(x.dim()==2&&x.sizes()==w.sizes()&&x.size(0)>0&&x.size(1)>0&&out.numel()==x.size(0),"Invalid row dot");
    TORCH_CHECK(!alias(out,x)&&!alias(out,w),"Row dot output aliases input");
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(x.get_device());
    row_reduce<false><<<x.size(0),128,0,st.stream()>>>(x.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),int(x.size(1)),int(w.size(0)),0.f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bf16_cuda(const at::Tensor& w,const at::Tensor& x,at::Tensor out){
 auto dev=x.device();validate(w,dev,at::kBFloat16);validate(x,dev,at::kFloat);validate(out,dev,at::kFloat);
 TORCH_CHECK(w.dim()==2&&x.dim()==2&&w.size(1)==x.size(1)&&x.size(1)%256==0&&w.size(0)>0&&x.size(0)>=1&&x.size(0)<=16&&out.dim()==2&&out.size(0)==x.size(0)&&out.size(1)==w.size(0),"Invalid BF16 projection shape");
 TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr())%16==0&&reinterpret_cast<uintptr_t>(x.data_ptr())%16==0&&!alias(out,w)&&!alias(out,x),"Invalid BF16 projection storage");
 c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(x.get_device());
 int n=x.size(0),d=x.size(1),rows=w.size(0);
 const auto* p=reinterpret_cast<const uint16_t*>(w.data_ptr<at::BFloat16>());
 if(n==1)k_gemv_bf16<1><<<dim3((rows+7)/8,n),256,0,st.stream()>>>(p,rows,d,n,x.data_ptr<float>(),out.data_ptr<float>(),false);
 else k_gemv_bf16<4><<<dim3((rows+7)/8,(n+3)/4),256,0,st.stream()>>>(p,rows,d,n,x.data_ptr<float>(),out.data_ptr<float>(),false);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY_FRAGMENT(strata_kitchen,m){
 m.def("strata_route_out(Tensor gate, Tensor x, Tensor sgw, Tensor(a!) logits, Tensor(b!) sg, Tensor(c!) ids, Tensor(d!) weights, Tensor(e!) ctr, float scale) -> ()");
 m.def("strata_bf16_out(Tensor w, Tensor x, Tensor(a!) out) -> ()");
 m.def("strata_f32_out(Tensor w, Tensor x, Tensor(a!) out) -> ()");
 m.def("strata_row_rms_out(Tensor x, Tensor w, Tensor(a!) out, float eps) -> ()");
 m.def("strata_row_dot_out(Tensor x, Tensor w, Tensor(a!) out) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen,CUDA,m){m.impl("strata_route_out",&route_cuda);m.impl("strata_bf16_out",&bf16_cuda);m.impl("strata_f32_out",&f32_proj_cuda);m.impl("strata_row_rms_out",&row_rms_cuda);m.impl("strata_row_dot_out",&row_dot_cuda);}
