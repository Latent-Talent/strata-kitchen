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
#include <cuda_fp16.h>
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
template<bool Grouped,bool HeadMajor,bool Transposed=false>
__global__ void __launch_bounds__(128,2)
window(float* state,const float* q,const float* k,const float* v,const float* gate,
       const float* beta,float* out,float* trace,int n,int hk,int hv,bool write_state,const int64_t* keep_dev=nullptr) {
    const int head=blockIdx.x,lane=threadIdx.x,col=blockIdx.y*4+threadIdx.y;
    const int qh=Grouped?head/(hv/hk):head%hk;
    const int64_t stride=Transposed?1:(HeadMajor?S:int64_t(hv)*S);
    const int64_t base=Transposed?(int64_t(head)*S+col)*S:(HeadMajor?int64_t(head)*S*S+col:int64_t(head)*S+col);
    const int64_t sn=int64_t(hv)*S*S;
    float sr[4];
    #pragma unroll
    for(int r=0;r<4;++r)sr[r]=state[base+(32*r+lane)*stride];
    const int64_t requested=keep_dev?*keep_dev:n;
    const int limit=requested<1?1:(requested>n?n:int(requested));
    for(int t=0;t<limit;++t) {
        float kr[4],qr[4],sk=0.f,readout=0.f;
        #pragma unroll
        for(int r=0;r<4;++r) {
            int i=32*r+lane;
            kr[r]=k[(int64_t(t)*hk+qh)*S+i];qr[r]=out?q[(int64_t(t)*hk+qh)*S+i]:0.f;
            sk=fmaf(sr[r],kr[r],sk);
        }
        const float decay=expf(gate[int64_t(t)*hv+head]);
        const float delta=(v[(int64_t(t)*hv+head)*S+col]-decay*warp_sum(sk))*beta[int64_t(t)*hv+head];
        #pragma unroll
        for(int r=0;r<4;++r) {
            sr[r]=fmaf(kr[r],delta,decay*sr[r]);
            if(out)readout=fmaf(sr[r],qr[r],readout);
            if(trace&&t+1<n)trace[int64_t(t)*sn+base+(32*r+lane)*stride]=sr[r];
        }
        if(out){const float result=warp_sum(readout);
        if(lane==0)out[(int64_t(t)*hv+head)*S+col]=result*0.08838834764831845f;}
    }
    if(write_state){
    #pragma unroll
    for(int r=0;r<4;++r)state[base+(32*r+lane)*stride]=sr[r];
    }
}
void gdn_window_cuda(at::Tensor state,const at::Tensor& q,const at::Tensor& k,
 const at::Tensor& v,const at::Tensor& gate,const at::Tensor& beta,at::Tensor out,
 at::Tensor trace,bool grouped,bool head_major,bool transposed) {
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
    #define W(G,H,T) window<G,H,T><<<grid,block,0,stream.stream()>>>(state.data_ptr<float>(),q.data_ptr<float>(),k.data_ptr<float>(),v.data_ptr<float>(),gate.data_ptr<float>(),beta.data_ptr<float>(),out.data_ptr<float>(),trace.numel()?trace.data_ptr<float>():nullptr,int(n),int(hk),int(hv),true)
    if(transposed){TORCH_CHECK(!head_major&&!grouped,"Transposed GDN uses tiled heads");W(false,false,true);}
    else if(grouped){if(head_major){W(true,true,false);}else{W(true,false,false);}}else{if(head_major){W(false,true,false);}else{W(false,false,false);}}
    #undef W
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// Read-only GDN verification and device-controlled replay commit.
// Contract follows q4lite gdn_verify / gdn_commit_dev, using our existing
// SM89 register-resident recurrence and the checkpoint's head pairing.
void gdn_verify_cuda(const at::Tensor& state,const at::Tensor& q,const at::Tensor& k,
 const at::Tensor& v,const at::Tensor& gate,const at::Tensor& beta,at::Tensor out,bool transposed) {
    auto dev=state.device();
    for(const auto* a:{&state,&q,&k,&v,&gate,&beta})check(*a,dev);check(out,dev);
    TORCH_CHECK(state.dim()==3&&state.size(0)==S&&state.size(2)==S&&q.dim()==3&&q.size(2)==S&&q.sizes()==k.sizes(),"Invalid verify shape");
    int n=q.size(0),hk=q.size(1),hv=state.size(1);
    TORCH_CHECK(n>=1&&n<=16&&hk>=1&&hv>=hk&&hv%hk==0&&v.dim()==3&&v.size(0)==n&&v.size(1)==hv&&v.size(2)==S&&out.sizes()==v.sizes(),"Invalid verify geometry");
    TORCH_CHECK(gate.dim()==2&&gate.size(0)==n&&gate.size(1)==hv&&beta.sizes()==gate.sizes(),"Invalid verify gate");
    for(const auto* a:{&state,&q,&k,&v,&gate,&beta})TORCH_CHECK(!overlaps(out,*a),"Verify output alias");
    c10::cuda::CUDAGuard guard(dev);auto stream=c10::cuda::getCurrentCUDAStream(state.get_device());
    #define VERIFY(T) window<false,false,T><<<dim3(hv,S/4),dim3(32,4),0,stream.stream()>>>(state.data_ptr<float>(),q.data_ptr<float>(),k.data_ptr<float>(),v.data_ptr<float>(),gate.data_ptr<float>(),beta.data_ptr<float>(),out.data_ptr<float>(),nullptr,n,hk,hv,false)
    if(transposed){VERIFY(true);}else{VERIFY(false);}
    #undef VERIFY
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gdn_commit_cuda(at::Tensor state,const at::Tensor& k,const at::Tensor& v,
 const at::Tensor& gate,const at::Tensor& beta,const at::Tensor& keep,bool transposed) {
    auto dev=state.device();
    check(state,dev);for(const auto* a:{&k,&v,&gate,&beta})check(*a,dev);
    TORCH_CHECK(keep.device()==dev&&keep.scalar_type()==at::kLong&&keep.is_contiguous()&&keep.numel()==1,"Invalid device keep");
    TORCH_CHECK(state.dim()==3&&state.size(0)==S&&state.size(2)==S&&k.dim()==3&&k.size(2)==S,"Invalid commit shape");
    int n=k.size(0),hk=k.size(1),hv=state.size(1);
    TORCH_CHECK(n>=1&&n<=16&&hk>=1&&hv>=hk&&hv%hk==0&&v.dim()==3&&v.size(0)==n&&v.size(1)==hv&&v.size(2)==S,"Invalid commit geometry");
    TORCH_CHECK(gate.dim()==2&&gate.size(0)==n&&gate.size(1)==hv&&beta.sizes()==gate.sizes(),"Invalid commit gate");
    for(const auto* a:{&k,&v,&gate,&beta,&keep})TORCH_CHECK(!overlaps(state,*a),"Commit state alias");
    c10::cuda::CUDAGuard guard(dev);auto stream=c10::cuda::getCurrentCUDAStream(state.get_device());
    #define COMMIT(T) window<false,false,T><<<dim3(hv,S/4),dim3(32,4),0,stream.stream()>>>(state.data_ptr<float>(),nullptr,k.data_ptr<float>(),v.data_ptr<float>(),gate.data_ptr<float>(),beta.data_ptr<float>(),nullptr,nullptr,n,hk,hv,true,keep.data_ptr<int64_t>())
    if(transposed){COMMIT(true);}else{COMMIT(false);}
    #undef COMMIT
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/* Convolution, SiLU and Q/K L2 normalization in one CTA per 128
 * channels. History is passed explicitly; write new history in Python
 * from the input prefix so speculative commit remains request-owned. */
__device__ __forceinline__ float block_sum_128(float a,float* scratch) {
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    a=warp_sum(a);
    if(lane==0)scratch[warp]=a;
    __syncthreads();
    float result=scratch[0]+scratch[1]+scratch[2]+scratch[3];
    __syncthreads();
    return result;
}
__global__ void gdn_prepare_kernel(const float* x,const float* w,const float* hist,
                                    float* q,float* k,float* v,int t,int hk,int hv,int width,float eps) {
    int row=blockIdx.x,head=blockIdx.y,lane=threadIdx.x;
    int C=(2*hk+hv)*S,c=head*S+lane;
    float z=0.f;
    for(int j=0;j<width;++j) {
        int pos=row+j-(width-1);
        float a=pos<0?hist[(pos+width-1)*C+c]:x[pos*C+c];
        // Keep multiply and add separate, matching eager causal_conv.
        z=__fadd_rn(z,__fmul_rn(a,w[c*width+j]));
    }
    z=z/(1.f+expf(-z));
    if(head<2*hk) {
        __shared__ float scratch[4];
        z*=rsqrtf(block_sum_128(z*z,scratch)+eps);
        if(head<hk)q[(row*hk+head)*S+lane]=z;
        else k[(row*hk+head-hk)*S+lane]=z;
    } else v[(row*hv+head-2*hk)*S+lane]=z;
}
__global__ void gdn_finish_kernel(const float* x,const float* z,const float* w,float* out,int hv,float eps) {
    int row=blockIdx.x,head=blockIdx.y,lane=threadIdx.x;
    int i=(row*hv+head)*S+lane;
    float a=x[i];
    __shared__ float scratch[4];
    float mean=block_sum_128(a*a,scratch)/S;
    out[i]=a*rsqrtf(mean+eps)*w[lane]/(1.f+expf(-z[i]));
}
// Native post-op fusion: existing GDN finish + the established Q8_1
// warp quantizer. Output is retained for diagnostics, and the following
// projection consumes the already-produced Q8_1 codes.
__global__ void gdn_finish_quant_kernel(const float* x,const float* z,const float* w,float* out,uint8_t* q,int hv,float eps){
    int row=blockIdx.x,head=blockIdx.y,lane=threadIdx.x;
    int64_t i=(int64_t(row)*hv+head)*S+lane;
    float a=x[i];
    __shared__ float scratch[4];
    float mean=block_sum_128(a*a,scratch)/S;
    float v=a*rsqrtf(mean+eps)*w[lane]/(1.f+expf(-z[i]));
    out[i]=v;
    bool finite=__all_sync(0xffffffff,isfinite(v));
    float maxv=fabsf(v),sum=v;
    for(int o=16;o;o>>=1){maxv=fmaxf(maxv,__shfl_xor_sync(0xffffffff,maxv,o));sum+=__shfl_xor_sync(0xffffffff,sum,o);}
    float d=fminf(__fdiv_rn(maxv,127.f),65504.f);
    float code=finite&&d>0?roundf(__fdiv_rn(v,d)):0.f;
    uint8_t* dst=q+(i/32)*36;
    dst[4+(lane&31)]=uint8_t(int(fmaxf(-127.f,fminf(127.f,code))));
    if((lane&31)==0){
        float scale=finite?d:__int_as_float(0x7fc00000);
        float total=finite?fmaxf(-65504.f,fminf(65504.f,sum)):__int_as_float(0x7fc00000);
        *reinterpret_cast<__half2*>(dst)=__floats2half2_rn(scale,total);
    }
}
void gdn_finish_quant_cuda(const at::Tensor& x,const at::Tensor& z,const at::Tensor& w,at::Tensor out,at::Tensor q,double eps){
    auto dev=x.device();check(x,dev);check(z,dev);check(w,dev);check(out,dev);
    TORCH_CHECK(q.is_cuda()&&q.device()==dev&&q.scalar_type()==at::kByte&&q.is_contiguous()&&!q.requires_grad()&&reinterpret_cast<uintptr_t>(q.data_ptr())%4==0,"Invalid GDN Q81 buffer");
    TORCH_CHECK(x.dim()==3&&x.size(0)>=1&&x.size(0)<=512&&x.size(1)>=1&&x.size(1)<=1024&&x.size(2)==S&&z.sizes()==x.sizes()&&out.sizes()==x.sizes()&&w.dim()==1&&w.size(0)==S&&eps>0&&q.dim()==2&&q.size(0)==x.size(0)&&q.size(1)==x.size(1)*S/32*36,"Invalid GDN fused finish shape");
    TORCH_CHECK(!overlaps(out,x)&&!overlaps(out,z)&&!overlaps(out,w)&&!overlaps(q,x)&&!overlaps(q,z)&&!overlaps(q,w)&&!overlaps(q,out),"GDN fused finish alias");
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(x.get_device());
    gdn_finish_quant_kernel<<<dim3(x.size(0),x.size(1)),128,0,st.stream()>>>(x.data_ptr<float>(),z.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),q.data_ptr<uint8_t>(),int(x.size(1)),float(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gdn_prepare_cuda(const at::Tensor& x,const at::Tensor& w,const at::Tensor& hist,
                      at::Tensor q,at::Tensor k,at::Tensor v,double eps) {
    auto dev=x.device();
    check(x,dev);check(w,dev);check(hist,dev);check(q,dev);check(k,dev);check(v,dev);
    TORCH_CHECK(q.dim()==3&&k.sizes()==q.sizes()&&q.size(2)==S&&v.dim()==3&&v.size(2)==S,"Invalid GDN prepare shape");
    int64_t t=q.size(0),hk=q.size(1),hv=v.size(1),C=(2*hk+hv)*S;
    TORCH_CHECK(t>=1&&t<=512&&hk>=1&&hv>=hk&&hv<=1024&&hv%hk==0&&v.size(0)==t&&x.dim()==2&&x.size(0)==t&&x.size(1)==C,"Invalid GDN prepare input");
    TORCH_CHECK(w.dim()==2&&w.size(0)==C&&w.size(1)>=1&&w.size(1)<=16&&hist.dim()==2&&hist.size(0)==w.size(1)-1&&hist.size(1)==C&&eps>0,"Invalid GDN convolution");
    TORCH_CHECK(!overlaps(q,k)&&!overlaps(q,v)&&!overlaps(k,v),"GDN prepare output alias");
    for(const auto* a:{&x,&w,&hist})TORCH_CHECK(!overlaps(q,*a)&&!overlaps(k,*a)&&!overlaps(v,*a),"GDN prepare input alias");
    c10::cuda::CUDAGuard guard(dev);
    auto* prop=at::cuda::getDeviceProperties(x.get_device());
    TORCH_CHECK(prop->major==8&&prop->minor==9,"SM89 required");
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());
    gdn_prepare_kernel<<<dim3(t,2*hk+hv),128,0,stream.stream()>>>(x.data_ptr<float>(),w.data_ptr<float>(),hist.data_ptr<float>(),q.data_ptr<float>(),k.data_ptr<float>(),v.data_ptr<float>(),int(t),int(hk),int(hv),int(w.size(1)),float(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gdn_finish_cuda(const at::Tensor& x,const at::Tensor& z,const at::Tensor& w,at::Tensor out,double eps) {
    auto dev=x.device();check(x,dev);check(z,dev);check(w,dev);check(out,dev);
    TORCH_CHECK(x.dim()==3&&x.size(0)>=1&&x.size(0)<=512&&x.size(1)>=1&&x.size(1)<=1024&&x.size(2)==S&&z.sizes()==x.sizes()&&out.sizes()==x.sizes()&&w.dim()==1&&w.size(0)==S&&eps>0,"Invalid GDN finish shape");
    TORCH_CHECK(!overlaps(out,x)&&!overlaps(out,z)&&!overlaps(out,w),"GDN finish output alias");
    c10::cuda::CUDAGuard guard(dev);
    auto* prop=at::cuda::getDeviceProperties(x.get_device());
    TORCH_CHECK(prop->major==8&&prop->minor==9,"SM89 required");
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());
    gdn_finish_kernel<<<dim3(x.size(0),x.size(1)),128,0,stream.stream()>>>(x.data_ptr<float>(),z.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),int(x.size(1)),float(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(strata_kitchen, m) {
    m.def("gdn_verify_out(Tensor state, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!) out, bool transposed=False) -> ()");
    m.def("gdn_commit_dev(Tensor(a!) state, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor keep, bool transposed=False) -> ()");
    m.def("gdn_window_out(Tensor(a!) state, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(b!) out, Tensor(c!) trace, bool grouped, bool head_major, bool transposed=False) -> ()");
    m.def("gdn_prepare_out(Tensor x, Tensor w, Tensor hist, Tensor(a!) q, Tensor(b!) k, Tensor(c!) v, float eps) -> ()");
    m.def("gdn_finish_out(Tensor x, Tensor z, Tensor w, Tensor(a!) out, float eps) -> ()");
    m.def("gdn_finish_quant_out(Tensor x, Tensor z, Tensor w, Tensor(a!) out, Tensor(b!) q, float eps) -> ()");
    m.def("gdn_step_out(Tensor(a!) state, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(b!) out, bool grouped, bool head_major) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen, CUDA, m) {
    m.impl("gdn_step_out", &gdn_step_cuda);
    m.impl("gdn_prepare_out", &gdn_prepare_cuda);
    m.impl("gdn_finish_out", &gdn_finish_cuda);
    m.impl("gdn_finish_quant_out", &gdn_finish_quant_cuda);
    m.impl("gdn_verify_out",&gdn_verify_cuda);
    m.impl("gdn_commit_dev",&gdn_commit_cuda);
    m.impl("gdn_window_out", &gdn_window_cuda);
}
