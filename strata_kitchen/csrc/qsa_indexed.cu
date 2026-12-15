// Indexed split-K attention, adapted to the Torch-owned q4lite KV contract.
// Each warp handles a selected key and each CTA reduces a 32-token split.
// FP32 softmax statistics and weighted values; FP16 or FP32 KV inputs.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
namespace {
constexpr int D=256, TILE=32;
template<typename T> __device__ float cv(T x){return float(x);}
template<> __device__ float cv<half>(half x){return __half2float(x);}
template<typename T> __global__ void qsa_split(
 const float* q,const T* k,const T* v,const int64_t* ids,const bool* valid,
 float* tmp,int nq,int nk,int ctx,int width,int splits,float scale){
 int row=blockIdx.x,head=blockIdx.y,split=blockIdx.z;
 int lane=threadIdx.x,warp=lane>>5,tid=lane&31;
 int kh=head/(nq/nk),begin=split*TILE;
 __shared__ float scores[TILE],weights[TILE],maximum,denom;
 __shared__ int positions[TILE];
 for(int j=warp;j<TILE;j+=8){
   int col=begin+j;
   int64_t pos=col<width?ids[row*width+col]:-1;
   bool ok=col<width&&valid[row*width+col]&&pos>=0&&pos<ctx;
   float dot=0;
   if(ok)for(int d=tid;d<D;d+=32)
       dot+=q[(row*nq+head)*D+d]*cv(k[(pos*nk+kh)*D+d]);
   for(int d=16;d;d>>=1)dot+=__shfl_down_sync(0xffffffff,dot,d);
   if(tid==0){scores[j]=ok?dot*scale:-INFINITY;positions[j]=ok?int(pos):-1;}
 }
 __syncthreads();
 if(lane==0){
   float m=-INFINITY,s=0;
   for(int j=0;j<TILE;++j)m=fmaxf(m,scores[j]);
   for(int j=0;j<TILE;++j){float w=positions[j]<0?0:expf(scores[j]-m);weights[j]=w;s+=w;}
   maximum=m;denom=s;
 }
 __syncthreads();
 float a=0;
 for(int j=0;j<TILE;++j)if(positions[j]>=0)
     a+=weights[j]*cv(v[(positions[j]*nk+kh)*D+lane]);
 int base=((row*nq+head)*splits+split)*(D+2);
 tmp[base+lane]=a;
 if(lane==0){tmp[base+D]=maximum;tmp[base+D+1]=denom;}
}
__global__ void qsa_merge(const float* tmp,float* out,int nq,int splits){
 int row=blockIdx.x,head=blockIdx.y,d=threadIdx.x;
 int base=(row*nq+head)*splits*(D+2);
 __shared__ float m,den;
 if(d==0){
   float mx=-INFINITY,s=0;
   for(int j=0;j<splits;++j)mx=fmaxf(mx,tmp[base+j*(D+2)+D]);
   for(int j=0;j<splits;++j){
     float z=tmp[base+j*(D+2)+D+1];
     if(z>0)s+=z*expf(tmp[base+j*(D+2)+D]-mx);
   }
   m=mx;den=s;
 }
 __syncthreads();
 float a=0;
 for(int j=0;j<splits;++j){
   int p=base+j*(D+2);
   if(tmp[p+D+1]>0)a+=tmp[p+d]*expf(tmp[p+D]-m);
 }
 out[(row*nq+head)*D+d]=den>0?a/den:NAN;
}
void qsa_indexed_cuda(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
 const at::Tensor& ids,const at::Tensor& valid,at::Tensor tmp,at::Tensor out,double scale){
 auto dev=q.device();
 for(const auto* a:{&q,&k,&v,&ids,&valid})TORCH_CHECK(a->is_cuda()&&a->device()==dev&&a->is_contiguous()&&!a->requires_grad(),"Invalid indexed attention input");
 TORCH_CHECK(q.scalar_type()==at::kFloat&&out.scalar_type()==at::kFloat&&tmp.scalar_type()==at::kFloat,"FP32 query/scratch/output required");
 TORCH_CHECK((k.scalar_type()==at::kHalf||k.scalar_type()==at::kFloat)&&v.scalar_type()==k.scalar_type(),"Invalid KV dtype");
 TORCH_CHECK(q.dim()==3&&k.dim()==3&&v.sizes()==k.sizes()&&q.size(2)==D&&k.size(2)==D,"Invalid attention shape");
 TORCH_CHECK(q.size(0)>0&&q.size(0)<=512&&k.size(0)>0&&k.size(0)<=32768&&k.size(1)>0&&q.size(1)>0&&q.size(1)<=32&&q.size(1)%k.size(1)==0,"Invalid attention geometry");
 TORCH_CHECK(ids.dim()==2&&ids.size(0)==q.size(0)&&ids.size(1)>0&&ids.size(1)<=8192&&ids.scalar_type()==at::kLong&&valid.sizes()==ids.sizes()&&valid.scalar_type()==at::kBool,"Invalid selection");
 int n=q.size(0),nq=q.size(1),nk=k.size(1),ctx=k.size(0),width=ids.size(1),splits=(width+TILE-1)/TILE;
 TORCH_CHECK(tmp.device()==dev&&out.device()==dev&&tmp.is_contiguous()&&out.is_contiguous()&&!tmp.requires_grad()&&!out.requires_grad()&&out.sizes()==q.sizes()&&tmp.numel()==int64_t(n)*nq*splits*(D+2),"Invalid output/scratch");
 auto overlap=[](const at::Tensor& a,const at::Tensor& b){auto x=reinterpret_cast<uintptr_t>(a.data_ptr()),y=reinterpret_cast<uintptr_t>(b.data_ptr());return x<y+b.nbytes()&&y<x+a.nbytes();};
 for(const auto* a:{&q,&k,&v,&ids,&valid})TORCH_CHECK(!overlap(tmp,*a)&&!overlap(out,*a),"Scratch/output overlaps input");
 TORCH_CHECK(!overlap(tmp,out)&&std::isfinite(scale)&&scale>0,"Invalid scratch or scale");
 c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(q.get_device());
 dim3 grid(n,nq,splits);
 #define RUN(T, KP, VP) qsa_split<T><<<grid,256,0,st.stream()>>>(q.data_ptr<float>(),KP,VP,ids.data_ptr<int64_t>(),valid.data_ptr<bool>(),tmp.data_ptr<float>(),nq,nk,ctx,width,splits,float(scale))
 if(k.scalar_type()==at::kHalf){RUN(half,reinterpret_cast<const half*>(k.data_ptr<at::Half>()),reinterpret_cast<const half*>(v.data_ptr<at::Half>()));}
 else {RUN(float,k.data_ptr<float>(),v.data_ptr<float>());}
 #undef RUN
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 qsa_merge<<<dim3(n,nq),256,0,st.stream()>>>(tmp.data_ptr<float>(),out.data_ptr<float>(),nq,splits);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY_FRAGMENT(strata_kitchen,m){
 m.def("qsa_indexed_out(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor valid, Tensor(a!) tmp, Tensor(b!) out, float scale) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen,CUDA,m){m.impl("qsa_indexed_out",&qsa_indexed_cuda);}
