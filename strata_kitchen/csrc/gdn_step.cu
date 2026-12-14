// Derived from Strata native_gdn.cu at 68d642db54d4e41054f74ff09d9d173dbcaa446d.
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2023-2026 The ggml authors
// MIT; see STRATA-MIT.txt and third_party/NOTICE.md.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int S = 128;
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// One warp owns a complete value column; keep all four rows per lane in
// registers across both reductions. Layout and pairing are explicit and
// specialized at launch, not inferred from a possibly ambiguous shape.
template<bool Grouped, bool HeadMajor>
__global__ void __launch_bounds__(128, 2)
step(float* state, const float* q, const float* k, const float* v,
     const float* gate, const float* beta, float* out, int hk, int hv) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int col = blockIdx.y * 4 + threadIdx.y;
    const int qh = Grouped ? head / (hv / hk) : head % hk;
    const int64_t row_stride = HeadMajor ? S : int64_t(hv) * S;
    const int64_t base = HeadMajor ? int64_t(head) * S * S + col
                                  : int64_t(head) * S + col;
    float sr[4], kr[4], qr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = 32 * r + lane;
        sr[r] = state[base + i * row_stride];
        kr[r] = k[qh * S + i];
        qr[r] = q[qh * S + i];
    }
    const float decay = expf(gate[head]);
    float sk = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) sk = fmaf(sr[r], kr[r], sk);
    const float delta = (v[head * S + col] - decay * warp_sum(sk)) * beta[head];
    float readout = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        sr[r] = fmaf(kr[r], delta, decay * sr[r]);
        readout = fmaf(sr[r], qr[r], readout);
    }
    const float result = warp_sum(readout);
    if (lane == 0) out[head * S + col] = result * 0.08838834764831845f;
#pragma unroll
    for (int r = 0; r < 4; ++r)
        state[base + (32 * r + lane) * row_stride] = sr[r];
}

void check(const at::Tensor& t, const at::Device& device) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == device,
                "Expected tensors on the same CUDA device");
    TORCH_CHECK(t.layout() == at::kStrided && t.scalar_type() == at::kFloat &&
                t.is_contiguous() && !t.is_neg() && !t.is_conj(),
                "Expected contiguous ordinary FP32 tensors");
    TORCH_CHECK(!t.requires_grad(), "Inference only");
}
bool overlaps(const at::Tensor& a, const at::Tensor& b) {
    auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return pa <= pb ? pb - pa < a.nbytes() : pa - pb < b.nbytes();
}
void gdn_step_cuda(at::Tensor state, const at::Tensor& q, const at::Tensor& k,
                   const at::Tensor& v, const at::Tensor& gate,
                   const at::Tensor& beta, at::Tensor out, bool grouped,
                   bool head_major) {
    const auto dev = state.device();
    check(state, dev);
    check(out, dev);
    const at::Tensor* inputs[] = {&q, &k, &v, &gate, &beta};
    for (const auto* t : inputs) check(*t, dev);
    TORCH_CHECK(state.dim() == 3 && state.size(2) == S &&
                state.size(head_major ? 1 : 0) == S, "Invalid state geometry");
    const int64_t hv = state.size(head_major ? 0 : 1);
    TORCH_CHECK(q.dim() == 2 && q.size(1) == S && k.sizes() == q.sizes(),
                "Incorrect q/k shape");
    const int64_t hk = q.size(0);
    TORCH_CHECK(hk > 0 && hv >= hk && hv <= 65535 && hv % hk == 0,
                "Invalid head counts");
    TORCH_CHECK(v.dim() == 2 && v.size(0) == hv && v.size(1) == S &&
                out.sizes() == v.sizes(), "Incorrect v/out shape");
    TORCH_CHECK(gate.dim() == 1 && gate.size(0) == hv &&
                beta.sizes() == gate.sizes(), "Incorrect gate/beta shape");
    TORCH_CHECK(!overlaps(state, out), "state overlaps output");
    for (const auto* t : inputs)
        TORCH_CHECK(!overlaps(state, *t) && !overlaps(out, *t),
                    "state or output overlaps input");
    const c10::cuda::CUDAGuard guard(dev);
    const auto* prop = at::cuda::getDeviceProperties(state.get_device());
    TORCH_CHECK(prop->major == 8 && prop->minor == 9, "Phase 1 supports SM89 only");
    const auto stream = c10::cuda::getCurrentCUDAStream(state.get_device());
    const dim3 grid(static_cast<unsigned>(hv), S / 4);
    const dim3 block(32, 4);
#define SK_LAUNCH(G, H) step<G, H><<<grid, block, 0, stream.stream()>>>( \
        state.data_ptr<float>(), q.data_ptr<float>(), k.data_ptr<float>(), \
        v.data_ptr<float>(), gate.data_ptr<float>(), beta.data_ptr<float>(), \
        out.data_ptr<float>(), static_cast<int>(hk), static_cast<int>(hv))
    if (grouped) {
        if (head_major) { SK_LAUNCH(true, true); }
        else { SK_LAUNCH(true, false); }
    } else {
        if (head_major) { SK_LAUNCH(false, true); }
        else { SK_LAUNCH(false, false); }
    }
#undef SK_LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/* Register-resident recurrence across a bounded token window. Based on
 * Strata q4lite GDN verify/commit design; retains the qualified SM89
 * warp-per-column math. Optional caller-owned prefix snapshots. */
template<bool Grouped,bool HeadMajor>
__global__ void __launch_bounds__(128,2)
window(float* state,const float* q,const float* k,const float* v,const float* gate,
       const float* beta,float* out,float* trace,int n,int hk,int hv) {
    const int head=blockIdx.x,lane=threadIdx.x,col=blockIdx.y*4+threadIdx.y;
    const int qh=Grouped?head/(hv/hk):head%hk;
    const int64_t stride=HeadMajor?S:int64_t(hv)*S;
    const int64_t base=HeadMajor?int64_t(head)*S*S+col:int64_t(head)*S+col;
    const int64_t sn=int64_t(hv)*S*S;
    float sr[4];
    #pragma unroll
    for(int r=0;r<4;++r)sr[r]=state[base+(32*r+lane)*stride];
    for(int t=0;t<n;++t) {
        float kr[4],qr[4],sk=0.f,readout=0.f;
        #pragma unroll
        for(int r=0;r<4;++r) {
            int i=32*r+lane;
            kr[r]=k[(int64_t(t)*hk+qh)*S+i];qr[r]=q[(int64_t(t)*hk+qh)*S+i];
            sk=fmaf(sr[r],kr[r],sk);
        }
        const float decay=expf(gate[int64_t(t)*hv+head]);
        const float delta=(v[(int64_t(t)*hv+head)*S+col]-decay*warp_sum(sk))*beta[int64_t(t)*hv+head];
        #pragma unroll
        for(int r=0;r<4;++r) {
            sr[r]=fmaf(kr[r],delta,decay*sr[r]);
            readout=fmaf(sr[r],qr[r],readout);
            if(trace&&t+1<n)trace[int64_t(t)*sn+base+(32*r+lane)*stride]=sr[r];
        }
        const float result=warp_sum(readout);
        if(lane==0)out[(int64_t(t)*hv+head)*S+col]=result*0.08838834764831845f;
    }
    #pragma unroll
    for(int r=0;r<4;++r)state[base+(32*r+lane)*stride]=sr[r];
}
void gdn_window_cuda(at::Tensor state,const at::Tensor& q,const at::Tensor& k,
 const at::Tensor& v,const at::Tensor& gate,const at::Tensor& beta,at::Tensor out,
 at::Tensor trace,bool grouped,bool head_major) {
    auto dev=state.device();
    for(const auto* a:{&q,&k,&v,&gate,&beta})check(*a,dev);
    check(state,dev);check(out,dev);check(trace,dev);
    TORCH_CHECK(state.dim()==3&&state.size(2)==S&&state.size(head_major?1:0)==S,"Invalid state geometry");
    int64_t hv=state.size(head_major?0:1);
    TORCH_CHECK(q.dim()==3&&q.size(2)==S&&q.sizes()==k.sizes(),"Invalid window q/k");
    int64_t n=q.size(0),hk=q.size(1);
    TORCH_CHECK(n>=1&&n<=512&&hk>=1&&hv>=hk&&hv<=65535&&hv%hk==0,"Invalid window dimensions");
    TORCH_CHECK(v.dim()==3&&v.size(0)==n&&v.size(1)==hv&&v.size(2)==S&&out.sizes()==v.sizes(),"Invalid window v/out");
    TORCH_CHECK(gate.dim()==2&&gate.size(0)==n&&gate.size(1)==hv&&beta.sizes()==gate.sizes(),"Invalid window gate/beta");
    TORCH_CHECK(trace.dim()==4&&(trace.size(0)==0||(n<=9&&trace.size(0)==n-1))&&trace.size(1)==state.size(0)&&trace.size(2)==state.size(1)&&trace.size(3)==S,"Invalid prefix trace");
    TORCH_CHECK(!overlaps(state,out),"Window state overlaps output");
    for(const auto* a:{&q,&k,&v,&gate,&beta})TORCH_CHECK(!overlaps(state,*a)&&!overlaps(out,*a)&&(!trace.numel()||!overlaps(trace,*a)),"Window writes overlap input");
    TORCH_CHECK(!trace.numel()||(!overlaps(trace,state)&&!overlaps(trace,out)),"Window trace overlap");
    c10::cuda::CUDAGuard guard(dev);
    auto* prop=at::cuda::getDeviceProperties(state.get_device());
    TORCH_CHECK(prop->major==8&&prop->minor==9,"SM89 required");
    auto stream=c10::cuda::getCurrentCUDAStream(state.get_device());
    dim3 grid(static_cast<unsigned>(hv),S/4),block(32,4);
    #define W(G,H) window<G,H><<<grid,block,0,stream.stream()>>>(state.data_ptr<float>(),q.data_ptr<float>(),k.data_ptr<float>(),v.data_ptr<float>(),gate.data_ptr<float>(),beta.data_ptr<float>(),out.data_ptr<float>(),trace.numel()?trace.data_ptr<float>():nullptr,int(n),int(hk),int(hv))
    if(grouped){if(head_major){W(true,true);}else{W(true,false);}}else{if(head_major){W(false,true);}else{W(false,false);}}
    #undef W
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(strata_kitchen, m) {
    m.def("gdn_window_out(Tensor(a!) state, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(b!) out, Tensor(c!) trace, bool grouped, bool head_major) -> ()");
    m.def("gdn_step_out(Tensor(a!) state, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(b!) out, bool grouped, bool head_major) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen, CUDA, m) {
    m.impl("gdn_step_out", &gdn_step_cuda);
    m.impl("gdn_window_out", &gdn_window_cuda);
}
