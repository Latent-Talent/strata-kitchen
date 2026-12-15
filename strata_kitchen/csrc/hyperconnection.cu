// Caller-owned FP32 outputs, current Torch CUDA stream, no raw allocation.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr int H=2048, C=4;
void check(const at::Tensor& a,const c10::Device& dev) {
    TORCH_CHECK(a.device()==dev && a.is_cuda() && a.scalar_type()==at::kFloat &&
        a.is_contiguous() && !a.requires_grad(),"Expected same-device contiguous CUDA FP32 inference tensor");
}
bool overlap(const at::Tensor& a,const at::Tensor& b) {
    auto x=reinterpret_cast<uintptr_t>(a.data_ptr()),y=reinterpret_cast<uintptr_t>(b.data_ptr());
    return x<y+b.nbytes() && y<x+a.nbytes();
}
void disjoint(const at::Tensor& out,const at::Tensor& in) {
    TORCH_CHECK(!overlap(out,in),"Output overlaps input");
}
__device__ float sigmoid(float x) {return 1.f/(1.f+expf(-x));}
__device__ float sumwarp(float x) {
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}
__global__ void norm_kernel(const float* x,const float* w,float* y,float eps) {
    int row=blockIdx.x, lane=threadIdx.x, base=row*H;
    float total=0.f;
    for(int j=lane;j<H;j+=blockDim.x){float a=x[base+j];total+=a*a;}
    total=sumwarp(total);
    __shared__ float sums[8],scale;
    if((lane&31)==0)sums[lane>>5]=total;
    __syncthreads();
    if(lane==0){float v=0.f;for(int i=0;i<8;++i)v+=sums[i];scale=rsqrtf(v/H+eps);}
    __syncthreads();
    for(int j=lane;j<H;j+=blockDim.x)y[base+j]=(x[base+j]*scale)*w[(row%C)*H+j];
}
__global__ void mix_kernel(const float* norm,const float* gate,float* out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*H)return;
    int base=(i/H)*C*H+i%H;
    float s=0.f;
    #pragma unroll
    for(int c=0;c<C;++c)s+=norm[base+c*H]*sigmoid(gate[base+c*H]);
    out[i]=s*.25f;
}
__global__ void combine_kernel(const float* h,const float* y,const float* inj,float* out,int n,int stride) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*C*H)return;
    int row=i/(C*H),c=(i/H)%C;
    float gate=2.f*sigmoid(inj[row*stride+c]);
    out[i]=__fadd_rn(h[i],__fmul_rn(y[row*H+i%H],gate));
}
void geom(const at::Tensor& x) {
    TORCH_CHECK(x.dim()==3&&x.size(0)>=1&&x.size(0)<=512&&x.size(1)==C&&x.size(2)==H,"Invalid HC geometry");
}
void hc_norm_cuda(const at::Tensor& x,const at::Tensor& w,at::Tensor out,double eps) {
    auto dev=x.device();check(x,dev);check(w,dev);check(out,dev);geom(x);
    TORCH_CHECK(w.dim()==2&&w.size(0)==C&&w.size(1)==H&&out.sizes()==x.sizes()&&eps>0&&std::isfinite(eps),"Invalid HC norm geometry");
    disjoint(out,x);disjoint(out,w);
    c10::cuda::CUDAGuard guard(dev);
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());
    norm_kernel<<<x.size(0)*C,256,0,stream.stream()>>>(x.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),float(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void hc_mix_cuda(const at::Tensor& x,const at::Tensor& gate,at::Tensor out) {
    auto dev=x.device();check(x,dev);check(gate,dev);check(out,dev);geom(x);
    TORCH_CHECK(gate.sizes()==x.sizes()&&out.dim()==2&&out.size(0)==x.size(0)&&out.size(1)==H,"Invalid HC mix geometry");
    disjoint(out,x);disjoint(out,gate);
    c10::cuda::CUDAGuard guard(dev);auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());
    mix_kernel<<<(out.numel()+255)/256,256,0,stream.stream()>>>(x.data_ptr<float>(),gate.data_ptr<float>(),out.data_ptr<float>(),int(x.size(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void hc_combine_cuda(const at::Tensor& h,const at::Tensor& y,const at::Tensor& inj,at::Tensor out) {
    auto dev=h.device();check(h,dev);check(y,dev);check(out,dev);geom(h);
    // Injection is a column slice of the down+inject projection.
    TORCH_CHECK(inj.device()==dev&&inj.scalar_type()==at::kFloat&&!inj.requires_grad()&&
        inj.dim()==2&&inj.size(0)==h.size(0)&&inj.size(1)==C&&inj.stride(1)==1&&inj.stride(0)>=C&&inj.stride(0)<=8192,"Invalid HC injection");
    TORCH_CHECK(y.dim()==2&&y.size(0)==h.size(0)&&y.size(1)==H&&out.sizes()==h.sizes(),"Invalid HC combine geometry");
    disjoint(out,h);disjoint(out,y);
    auto p=reinterpret_cast<uintptr_t>(inj.data_ptr()),q=reinterpret_cast<uintptr_t>(out.data_ptr());
    auto span=((inj.size(0)-1)*inj.stride(0)+C)*sizeof(float);
    TORCH_CHECK(!(p<q+out.nbytes()&&q<p+span),"Output overlaps injection");
    c10::cuda::CUDAGuard guard(dev);auto stream=c10::cuda::getCurrentCUDAStream(h.get_device());
    combine_kernel<<<(out.numel()+255)/256,256,0,stream.stream()>>>(h.data_ptr<float>(),y.data_ptr<float>(),inj.data_ptr<float>(),out.data_ptr<float>(),int(h.size(0)),int(inj.stride(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY_FRAGMENT(strata_kitchen,m) {
    m.def("hc_norm_out(Tensor x, Tensor w, Tensor(a!) out, float eps) -> ()");
    m.def("hc_mix_out(Tensor x, Tensor gate, Tensor(a!) out) -> ()");
    m.def("hc_combine_out(Tensor h, Tensor y, Tensor inj, Tensor(a!) out) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen,CUDA,m) {
    m.impl("hc_norm_out",&hc_norm_cuda);
    m.impl("hc_mix_out",&hc_mix_cuda);
    m.impl("hc_combine_out",&hc_combine_cuda);
}
