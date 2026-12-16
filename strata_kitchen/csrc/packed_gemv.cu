// GGML block decoding and codebooks follow the pinned Strata vendored ggml.
// Copyright (c) 2023-2026 The ggml authors. MIT; third_party/GGML-MIT.txt.
// Original warp-per-output-row FP32 dot-product prototype. No weight expansion.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cstdint>

namespace {
__device__ __constant__ int8_t iq4[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
__device__ __constant__ uint32_t iq3[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

__device__ __forceinline__ float half_at(const uint8_t* p) {
    unsigned short bits = static_cast<unsigned short>(p[0] | (unsigned(p[1]) << 8));
    return __half2float(__ushort_as_half(bits));
}

template<int F> __device__ __forceinline__ float weight_at(const uint8_t* p, int g, int j, const uint32_t* grid=nullptr, const int8_t* lut=nullptr) {
    const float d = half_at(p);
    if constexpr (F == 0) {
        const uint8_t* s = p + 4;
        const int scale = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
        const int mn = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
        const int q = (p[16 + (g / 2) * 32 + j] >> (4 * (g & 1))) & 15;
        return (d * scale) * q - (half_at(p+2) * mn);
    } else if constexpr (F == 1) {
        const unsigned high = p[2] | (unsigned(p[3]) << 8);
        const int scale = ((p[4 + g/2] >> (4*(g&1))) & 15) | (((high >> (2*g)) & 3) << 4);
        const int q = (p[8 + g*16 + (j&15)] >> (4*(j/16))) & 15;
        return (d * (scale - 32)) * (lut ? lut[q] : iq4[q]);
    } else if constexpr (F == 3) {
        const uint8_t* q=p+18*g;
        return half_at(q)*(int((q[2+(j&15)]>>(4*(j/16)))&15)-8);
    } else {
        const unsigned index = p[2 + g*8 + j/4] | (((p[66+g] >> (j/4)) & 1) << 8);
        const int magnitude = ((grid ? grid[index] : iq3[index]) >> (8*(j&3))) & 255;
        const int sign = ((p[74+g*4+j/8] >> (j&7)) & 1) ? -1 : 1;
        const int scale = (p[106+g/2] >> (4*(g&1))) & 15;
        return (d * (1 + 2*scale)) * (magnitude * sign);
    }
}

// Four warps per block; each warp computes one [token,row] dot product.
// Contiguous rows and caller-owned output; no global scratch or raw allocations.
template<int F, int BYTES>
__global__ void gemv(const uint8_t* raw, const float* x, float* out,
                     int64_t rows, int64_t cols, int64_t tokens) {
    const int lane = threadIdx.x & 31;
    const int64_t stride = int64_t(gridDim.x) * 4;
    for (int64_t work = int64_t(blockIdx.x)*4 + (threadIdx.x >> 5);
         work < rows*tokens; work += stride) {
        const int64_t row = work % rows, token = work / rows;
        const uint8_t* p = raw + row*(cols/256)*BYTES;
        const float* a = x + token*cols;
        float sum = 0.0f;
        for (int64_t b=0; b<cols/256; ++b) {
            #pragma unroll
            for (int g=0; g<8; ++g) {
                const float w = weight_at<F>(p+b*BYTES, g, lane);
                sum = fmaf(w, a[b*256+g*32+lane], sum);
            }
        }
        #pragma unroll
        for (int delta=16; delta>0; delta>>=1)
            sum += __shfl_down_sync(0xffffffff, sum, delta);
        if (lane == 0) out[work] = sum;
    }
}

bool overlaps(const at::Tensor& a, const at::Tensor& b) {
    auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return pa <= pb ? pb-pa < a.nbytes() : pa-pb < b.nbytes();
}
void check(const at::Tensor& t, const at::Device& dev, at::ScalarType dtype) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device()==dev && t.scalar_type()==dtype &&
                t.layout()==at::kStrided && t.is_contiguous() && !t.is_neg() && !t.is_conj() &&
                !t.requires_grad(), "Invalid packed GEMV tensor");
}

void packed_gemv_out_cuda(const at::Tensor& raw, const at::Tensor& x,
                          at::Tensor out, int64_t format) {
    const auto dev = raw.device();
    check(raw,dev,at::kByte); check(x,dev,at::kFloat); check(out,dev,at::kFloat);
    TORCH_CHECK(format>=0 && format<=3, "Invalid packed format");
    TORCH_CHECK(raw.dim()==2 && x.dim()==2 && out.dim()==2, "Invalid packed GEMV dimensions");
    const int64_t rows=raw.size(0), tokens=x.size(0), cols=x.size(1);
    const int64_t bytes = format==0 ? 144 : format==1 ? 136 : format==2 ? 110 : 144;
    TORCH_CHECK(rows>0 && tokens>0 && cols>0 && cols%256==0 &&
                raw.size(1)==cols/256*bytes && out.size(0)==tokens && out.size(1)==rows,
                "Invalid packed GEMV geometry");
    TORCH_CHECK(!overlaps(out,raw) && !overlaps(out,x), "out overlaps input");
    const c10::cuda::CUDAGuard guard(dev);
    const auto* prop=at::cuda::getDeviceProperties(raw.get_device());
    TORCH_CHECK(prop->major==8 && prop->minor==9, "SM89 required");
    auto stream=c10::cuda::getCurrentCUDAStream(raw.get_device());
    unsigned blocks=static_cast<unsigned>(std::min<int64_t>(65535,1+(out.numel()-1)/4));
    if (format==0) gemv<0,144><<<blocks,128,0,stream.stream()>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),out.data_ptr<float>(),rows,cols,tokens);
    else if (format==1) gemv<1,136><<<blocks,128,0,stream.stream()>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),out.data_ptr<float>(),rows,cols,tokens);
    else if (format==2) gemv<2,110><<<blocks,128,0,stream.stream()>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),out.data_ptr<float>(),rows,cols,tokens);
    else gemv<3,144><<<blocks,128,0,stream.stream()>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),out.data_ptr<float>(),rows,cols,tokens);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
/* Grouping follows Strata NativeExpertLayout and native_gu_multi_kernel:
 * [gate|up|down], compact active groups and entry indices, up to four
 * entries reuse each decoded weight. Unlike upstream, this first variant
 * uses FP32 activations, not the Q8_1 integer-dot contract.
 * Group IDs are expert indices into one leased tensor, not persistent pointers.
 */
__global__ void build_groups(const int64_t* ids,int32_t* plan,int e,int n,uint8_t* invalid_hq,int qrow) {
    if(invalid_hq) {
        for(int i=threadIdx.x;i<n;i+=blockDim.x) {
            if(ids[i]<0||ids[i]>=e) {
                int* dst=reinterpret_cast<int*>(invalid_hq+int64_t(i)*qrow);
                for(int j=0;j<qrow/4;++j) dst[j]=0;
            }
        }
    }
    __shared__ int counts[256], offsets[256];
    int expert=threadIdx.x;
    int count=0;
    if(expert<e) {
        for(int i=0;i<n;++i) count+=(ids[i]==expert);
        counts[expert]=count;
    }
    __syncthreads();
    int32_t* group=plan+1;
    int32_t* starts=group+e;
    int32_t* entries=starts+e+1;
    if(expert==0) {
        int ng=0,off=0;
        for(int i=0;i<e;++i) {
            offsets[i]=off;
            if(counts[i]) {group[ng]=i;starts[ng++]=off;off+=counts[i];}
        }
        starts[ng]=off;
        plan[0]=ng;
    }
    __syncthreads();
    if(expert<e && count) {
        int off=offsets[expert];
        for(int i=0;i<n;++i) if(ids[i]==expert) entries[off++]=i;
    }
}

// Tile rows adjacent at a common K256 block, preserving GGUF superblocks.
template<int B> __device__ __forceinline__ const uint8_t* expert_block(
    const uint8_t* matrix,int64_t row,int64_t b,int64_t nb,bool tiled){
    int64_t ix=tiled?((row/16*nb+b)*16+row%16):row*nb+b;
    return matrix+ix*B;
}
template<int F,int B,int TILE,bool GU>
__global__ void grouped_projection(const uint8_t* raw,const float* x,const int32_t* plan,
                                    float* dst,int e,int k,int64_t h,int64_t f,
                                    int64_t stride,int64_t down_off,bool tiled) {
    const int group_id=blockIdx.y;
    if(group_id>=plan[0]) return;  // block uniform
    __shared__ uint32_t shared_grid[512];
    __shared__ int8_t shared_lut[16];
    if constexpr(F==2) {
        for(int i=threadIdx.x;i<512;i+=blockDim.x) shared_grid[i]=iq3[i];
    }
    if constexpr(F==1) {
        if(threadIdx.x<16) shared_lut[threadIdx.x]=iq4[threadIdx.x];
    }
    __syncthreads();
    const int lane=threadIdx.x&31;
    const int64_t row=int64_t(blockIdx.x)*4+(threadIdx.x>>5);
    const int64_t nrows=GU?f:h,cols=GU?h:f;
    if(row>=nrows) return;  // complete warp
    const int32_t* groups=plan+1;
    const int32_t* starts=groups+e;
    const int32_t* entries=starts+e+1;
    const uint8_t* blob=raw+int64_t(groups[group_id])*stride;
    const int64_t rb=cols/256*B;
    const uint8_t* wr=blob+(GU?0:down_off);
    const uint8_t* ur=GU?blob+f*rb:nullptr;
    for(int first=starts[group_id];first<starts[group_id+1];first+=TILE) {
        const int n=min(TILE,starts[group_id+1]-first);
        int ent[TILE]={};
        const float* a[TILE]={};
        float s[TILE]={},u[TILE]={};
        #pragma unroll
        for(int j=0;j<TILE;++j) if(j<n) {
            ent[j]=entries[first+j];
            a[j]=x+int64_t(GU?ent[j]/k:ent[j])*cols;
        }
        for(int64_t b=0;b<cols/256;++b) {
            #pragma unroll
            for(int g=0;g<8;++g) {
                const float w=weight_at<F>(expert_block<B>(wr,row,b,cols/256,tiled),g,lane,shared_grid,shared_lut);
                float up=0;
                if constexpr(GU) up=weight_at<F>(expert_block<B>(ur,row,b,cols/256,tiled),g,lane,shared_grid,shared_lut);
                const int64_t i=b*256+g*32+lane;
                #pragma unroll
                for(int j=0;j<TILE;++j) if(j<n) {
                    const float v=a[j][i];
                    s[j]=fmaf(w,v,s[j]);
                    if constexpr(GU) u[j]=fmaf(up,v,u[j]);
                }
            }
        }
        #pragma unroll
        for(int j=0;j<TILE;++j) if(j<n) {
            #pragma unroll
            for(int d=16;d>0;d>>=1) {
                s[j]+=__shfl_down_sync(0xffffffff,s[j],d);
                if constexpr(GU) u[j]+=__shfl_down_sync(0xffffffff,u[j],d);
            }
            if(lane==0) {
                float v=s[j];
                if constexpr(GU) v=(v/(1.0f+expf(-v)))*u[j];
                dst[int64_t(ent[j])*nrows+row]=v;
            }
        }
    }
}
__global__ void grouped_reduce(const float* parts,const float* scores,const int64_t* ids,
                               float* out,int e,int64_t t,int k,int64_t h) {
    for(int64_t w=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;w<t*h;w+=int64_t(gridDim.x)*blockDim.x) {
        const int64_t token=w/h,row=w%h,base=token*k;
        float v=0;
        for(int j=0;j<k;++j) {
            // Invalid route IDs cannot be used as addresses, and their
            // intermediate slots are not initialized by the grouped kernels.
            if(ids[base+j]<0 || ids[base+j]>=e) {v=__int_as_float(0x7fc00000);break;}
            const float p=parts[(base+j)*h+row],s=scores[base+j];
            v=j==0?p*s:fmaf(p,s,v);
        }
        out[w]=v;
    }
}

void packed_grouped_moe_out_cuda(const at::Tensor& raw,const at::Tensor& x,const at::Tensor& ids,
                        const at::Tensor& scores,at::Tensor plan,at::Tensor mid,at::Tensor parts,at::Tensor out,
                        int64_t gu_fmt,int64_t down_fmt,int64_t tile,bool tiled) {
    const auto dev=raw.device();
    check(raw,dev,at::kByte);check(x,dev,at::kFloat);check(ids,dev,at::kLong);
    check(scores,dev,at::kFloat);check(plan,dev,at::kInt);check(mid,dev,at::kFloat);
    check(parts,dev,at::kFloat);check(out,dev,at::kFloat);
    TORCH_CHECK(gu_fmt>=0&&gu_fmt<=3&&down_fmt>=0&&down_fmt<=3&&(tile==1||tile==4),"Invalid packed formats or tile");
    TORCH_CHECK(raw.dim()==2&&x.dim()==2&&ids.dim()==2&&scores.dim()==2&&plan.dim()==1&&mid.dim()==3&&parts.dim()==3&&out.dim()==2,
                "Invalid routed dimensions");
    const int64_t e=raw.size(0),t=x.size(0),h=x.size(1),k=ids.size(1),f=mid.size(2);
    TORCH_CHECK(e>0&&e<=256&&t>0&&t<=4096&&k>0&&k<=15&&t*k<=4096&&
                h>0&&h<=65536&&h%256==0&&f>0&&f<=65536&&f%256==0&&ids.size(0)==t&&
                scores.sizes()==ids.sizes()&&plan.numel()==2*e+2+t*k&&mid.size(0)==t&&mid.size(1)==k&&
                parts.size(0)==t&&parts.size(1)==k&&parts.size(2)==h&&out.size(0)==t&&out.size(1)==h,
                "Invalid routed geometry");
    const int64_t gb=gu_fmt==0?144:gu_fmt==1?136:gu_fmt==2?110:144,db=down_fmt==0?144:down_fmt==1?136:down_fmt==2?110:144;
    const int64_t off=2*f*(h/256)*gb,stride=off+h*(f/256)*db;
    TORCH_CHECK(raw.size(1)==stride,"Invalid packed expert stride");
    const at::Tensor writes[]={plan,mid,parts,out};
    const at::Tensor reads[]={raw,x,ids,scores};
    for(int i=0;i<4;++i) {
        for(const auto& in:reads) TORCH_CHECK(!overlaps(writes[i],in),"Writable tensor overlaps input");
        for(int j=i+1;j<4;++j) TORCH_CHECK(!overlaps(writes[i],writes[j]),"Writable tensors overlap");
    }
    const c10::cuda::CUDAGuard guard(dev);
    const auto* prop=at::cuda::getDeviceProperties(raw.get_device());
    TORCH_CHECK(prop->major==8&&prop->minor==9,"SM89 required");
    const auto stream=c10::cuda::getCurrentCUDAStream(raw.get_device()).stream();
    const unsigned cap=static_cast<unsigned>(std::min(e,t*k));
    const dim3 ggrid(static_cast<unsigned>((f+3)/4),cap),dgrid(static_cast<unsigned>((h+3)/4),cap);
    build_groups<<<1,256,0,stream>>>(ids.data_ptr<int64_t>(),plan.data_ptr<int32_t>(),int(e),int(t*k),nullptr,0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    #define GU(F,B,TILE) grouped_projection<F,B,TILE,true><<<ggrid,128,0,stream>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),plan.data_ptr<int32_t>(),mid.data_ptr<float>(),int(e),int(k),h,f,stride,off,tiled)
    #define DOWN(F,B,TILE) grouped_projection<F,B,TILE,false><<<dgrid,128,0,stream>>>(raw.data_ptr<uint8_t>(),mid.data_ptr<float>(),plan.data_ptr<int32_t>(),parts.data_ptr<float>(),int(e),int(k),h,f,stride,off,tiled)
    #define RUN(TILE) if(gu_fmt==0) {GU(0,144,TILE);} else if(gu_fmt==1) {GU(1,136,TILE);} else if(gu_fmt==2) {GU(2,110,TILE);} else {GU(3,144,TILE);} \
        C10_CUDA_KERNEL_LAUNCH_CHECK(); \
        if(down_fmt==0) {DOWN(0,144,TILE);} else if(down_fmt==1) {DOWN(1,136,TILE);} else if(down_fmt==2) {DOWN(2,110,TILE);} else {DOWN(3,144,TILE);}
    if(tile==1) {RUN(1)} else {RUN(4)}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    #undef RUN
    #undef GU
    #undef DOWN
    const unsigned rb=static_cast<unsigned>(std::min<int64_t>(65535,1+(out.numel()-1)/256));
    grouped_reduce<<<rb,256,0,stream>>>(parts.data_ptr<float>(),scores.data_ptr<float>(),ids.data_ptr<int64_t>(),out.data_ptr<float>(),int(e),t,int(k),h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


/* Q8_1 format and rounding: Strata iq_kernels.cu:q8_1_store and
 * q8_1_finite.hpp, pinned in docs/Q8_PHASE.md. 32 signed codes, half d/s.
 * Q4_K min correction uses sum of QUANTIZED codes, as upstream vmmq.
 */
__device__ __forceinline__ void q81_store(float v,uint8_t* dst,int lane) {
    bool finite=__all_sync(0xffffffff,isfinite(v));
    float a=fabsf(v),s=v;
    for(int o=16;o;o>>=1) {
        a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,o));
        s+=__shfl_xor_sync(0xffffffff,s,o);
    }
    float d=fminf(__fdiv_rn(a,127.f),65504.f);
    float z=finite&&d>0?roundf(__fdiv_rn(v,d)):0.f;
    int c=int(fmaxf(-127.f,fminf(127.f,z)));
    dst[4+lane]=uint8_t(c);
    if(lane==0) {
        // Store the two halves as one aligned header, matching upstream
        // block_q8_1::ds. Avoid four scalar byte stores and half->ushort
        // extraction (hardware report 20261214: corrupt sum low byte).
        const float scale=finite?d:__int_as_float(0x7fc00000);
        const float sum=finite?fmaxf(-65504.f,fminf(65504.f,s)):__int_as_float(0x7fc00000);
        *reinterpret_cast<__half2*>(dst)=__floats2half2_rn(scale,sum);
    }
}
__global__ void q81_quant(const float* x,uint8_t* q,int64_t rows,int64_t cols,
                          const int64_t* ids,int experts) {
    for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<rows*cols;i+=int64_t(gridDim.x)*blockDim.x) {
        int lane=threadIdx.x&31;
        int64_t row=i/cols;
        bool valid=!ids||(ids[row]>=0&&ids[row]<experts);
        float v=valid?x[i]:0.f;
        q81_store(v,q+(i/32)*36,lane);
    }
}
void launch_q81(const float* x,uint8_t* q,int64_t rows,int64_t cols,const int64_t* ids,int e,cudaStream_t stream) {
    unsigned blocks=static_cast<unsigned>(std::min<int64_t>(65535,(rows*cols+255)/256));
    q81_quant<<<blocks,256,0,stream>>>(x,q,rows,cols,ids,e);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void q81_out_cuda(const at::Tensor& x,at::Tensor q) {
    const auto dev=x.device();
    check(x,dev,at::kFloat);check(q,dev,at::kByte);
    TORCH_CHECK(x.dim()==2&&q.dim()==2&&x.size(0)>0&&x.size(1)>0&&x.size(1)%32==0&&q.size(0)==x.size(0)&&q.size(1)==x.size(1)/32*36,"Invalid Q8_1 geometry");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr())%alignof(__half2)==0,"Q8_1 header alignment");
    TORCH_CHECK(!overlaps(x,q),"Q8_1 output overlaps input");
    const c10::cuda::CUDAGuard guard(dev);
    const auto* prop=at::cuda::getDeviceProperties(x.get_device());
    TORCH_CHECK(prop->major==8&&prop->minor==9,"SM89 required");
    launch_q81(x.data_ptr<float>(),q.data_ptr<uint8_t>(),x.size(0),x.size(1),nullptr,0,c10::cuda::getCurrentCUDAStream(x.get_device()).stream());
}

__device__ __forceinline__ uint32_t bytes4(const uint8_t* p) {
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
struct Dot4 {int code; float d,m;};
template<int F> __device__ __forceinline__ Dot4 dot4(const uint8_t* p,int g,int j,const uint32_t* grid,const int8_t* lut) {
    uint32_t c=0;
    float d=half_at(p),m=0;
    if constexpr(F==0) {
        const uint8_t* s=p+4;
        int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        c=(bytes4(p+16+(g/2)*32+j)>>(4*(g&1)))&0x0f0f0f0f;
        d*=scale;m=half_at(p+2)*mn;
    } else if constexpr(F==1) {
        int high=p[2]|(int(p[3])<<8);
        int scale=((p[4+g/2]>>(4*(g&1)))&15)|(((high>>(2*g))&3)<<4);
        uint32_t codes=(bytes4(p+8+g*16+(j&15))>>(4*(j/16)))&0x0f0f0f0f;
        #pragma unroll
        for(int k=0;k<4;++k) c|=uint32_t(uint8_t(lut[(codes>>(8*k))&15]))<<(8*k);
        d*=scale-32;
    } else if constexpr(F==3) {
        const uint8_t* q=p+18*g;
        uint32_t codes=(bytes4(q+2+(j&15))>>(4*(j/16)))&0x0f0f0f0f;
        c=__vsub4(codes,0x08080808u);
        d=half_at(q);
    } else {
        int ix=p[2+g*8+j/4]|(((p[66+g]>>(j/4))&1)<<8);
        uint32_t mag=grid[ix];
        int signs=p[74+g*4+j/8]>>(j&7);
        #pragma unroll
        for(int k=0;k<4;++k) {
            int v=(mag>>(8*k))&255;
            c|=uint32_t(uint8_t(signs&(1<<k)?-v:v))<<(8*k);
        }
        d*=1+2*((p[106+g/2]>>(4*(g&1)))&15);
    }
    return {int(c),d,m};
}
template<int F> __device__ __forceinline__ float qdot(Dot4 w,const uint8_t* a,int j) {
    const int codes=int(bytes4(a+4+j));
    const int dot=__dp4a(w.code,codes,0);
    const float d=half_at(a);
    if constexpr(F==0) return d*(w.d*dot-w.m*__dp4a(0x01010101,codes,0));
    else return d*(w.d*dot);
}

/* Full 32-value Q8_1 group dot. Adapt the pinned Strata vec_dot_*_q8_1
 * integer accumulation, byte permute IQ4 lookup, and vector sign operations.
 * One lane owns one activation block (four GGML blocks per warp).
 * Strata/ggml source lineage and differences: docs/Q8_PHASE.md.
 */
struct GroupScale {float d,m;};
template<int F> __device__ __forceinline__ GroupScale group_scale(const uint8_t* p,int g) {
    float d=half_at(p),m=0;
    if constexpr(F==0) {
        const uint8_t* s=p+4;
        int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        d*=scale;m=half_at(p+2)*mn;
    } else if constexpr(F==1) {
        int high=p[2]|(int(p[3])<<8);
        int scale=((p[4+g/2]>>(4*(g&1)))&15)|(((high>>(2*g))&3)<<4);
        d*=scale-32;
    } else if constexpr(F==3) {
        d=half_at(p+18*g);
    } else {
        d*=1+2*((p[106+g/2]>>(4*(g&1)))&15);
    }
    return {d,m};
}
// NVIDIA register lookup following the two-half permute approach in
// Strata get_int_from_table_16. Select four nibbles in separate bytes.
__device__ __forceinline__ int iq4_perm(uint32_t codes) {
    const uint32_t sel=(codes&7u)|((codes>>4)&0x70u)|((codes>>8)&0x700u)|((codes>>12)&0x7000u);
    const uint32_t high=((codes>>1)&4u)|((codes>>5)&0x40u)|((codes>>9)&0x400u)|((codes>>13)&0x4000u);
    const uint32_t lo=__byte_perm(0xbfad9881u,0xf6eaddcfu,sel);
    const uint32_t hi=__byte_perm(0x26190d01u,0x71594535u,sel);
    return int(__byte_perm(lo,hi,0x3210u|high));
}
template<int F> __device__ __forceinline__ int group_code4(const uint8_t* p,int g,int j,const uint32_t* grid) {
    if constexpr(F==0) {
        return int((bytes4(p+16+(g/2)*32+j)>>(4*(g&1)))&0x0f0f0f0f);
    } else if constexpr(F==1) {
        return iq4_perm((bytes4(p+8+g*16+(j&15))>>(4*(j/16)))&0x0f0f0f0f);
    } else if constexpr(F==3) {
        const uint8_t* q=p+18*g;
        uint32_t codes=(bytes4(q+2+(j&15))>>(4*(j/16)))&0x0f0f0f0f;
        return int(__vsub4(codes,0x08080808u));
    } else {
        const int ix=p[2+g*8+j/4]|(((p[66+g]>>(j/4))&1)<<8);
        const int mag=int(grid[ix]);
        const unsigned signs=(p[74+g*4+j/8]>>(j&7))&15;
        // Expand sign bits to four 0xff bytes, then negate independently
        // without cross-byte carry, as in Strata vec_dot_iq3_s_q8_1.
        const unsigned msb=((signs&1u)<<7)|((signs&2u)<<14)|((signs&4u)<<21)|((signs&8u)<<28);
        const int mask=__vcmpne4(msb,0u);
        return int(__vsub4(unsigned(mag)^unsigned(mask),unsigned(mask)));
    }
}
template<int F,int TILE,bool GU,bool STRATA_IQ4=false>
__device__ __forceinline__ void full_group_dot(const uint8_t* wr,const uint8_t* ur,
                     int g,const uint8_t* const (&a)[TILE],int n,int64_t block,
                     const uint32_t* grid,float (&s)[TILE],float (&u)[TILE]) {
    const GroupScale w=group_scale<F>(wr,g);
    GroupScale up{};
    if constexpr(GU)up=group_scale<F>(ur,g);
    int acc[TILE]={},accu[TILE]={},sum[TILE]={};
    const uint8_t* ax[TILE]={};
    #pragma unroll
    for(int t=0;t<TILE;++t)if(t<n)ax[t]=a[t]+(block*8+g)*36;
    #pragma unroll
    for(int j=0;j<32;j+=4) {
        const int code=group_code4<F>(wr,g,j,grid);
        int codeu=0;
        if constexpr(GU)codeu=group_code4<F>(ur,g,j,grid);
        #pragma unroll
        for(int t=0;t<TILE;++t)if(t<n) {
            // Q8_1 headers and code vectors are 4-byte aligned by contract.
            const int x=*reinterpret_cast<const int*>(ax[t]+4+j);
            acc[t]=__dp4a(code,x,acc[t]);
            if constexpr(GU)accu[t]=__dp4a(codeu,x,accu[t]);
            if constexpr(F==0)sum[t]=__dp4a(0x01010101,x,sum[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<TILE;++t)if(t<n) {
        const float d=half_at(ax[t]);
        if constexpr(F==0) {
            s[t]+=d*(w.d*acc[t]-w.m*sum[t]);
            if constexpr(GU)u[t]+=d*(up.d*accu[t]-up.m*sum[t]);
        } else if constexpr(F==1 && STRATA_IQ4) {
            // Strata native_mmvq.cu iq4_xs_q8_dot, MIT ggml authors:
            // multiply signed IQ4_XS scale in the integer domain, then
            // multiply the two FP16 scales and the integer dot.
            int high=wr[2]|(int(wr[3])<<8);
            int ls=((wr[4+g/2]>>(4*(g&1)))&15)|(((high>>(2*g))&3)<<4);
            s[t]=__fadd_rn(s[t],__fmul_rn(__fmul_rn(half_at(wr),d),float(acc[t]*(ls-32))));
            if constexpr(GU){
                int uh=ur[2]|(int(ur[3])<<8);
                int us=((ur[4+g/2]>>(4*(g&1)))&15)|(((uh>>(2*g))&3)<<4);
                u[t]=__fadd_rn(u[t],__fmul_rn(__fmul_rn(half_at(ur),d),float(accu[t]*(us-32))));
            }
        } else if constexpr(F==3 && STRATA_IQ4) {
            s[t]=__fadd_rn(s[t],__fmul_rn(__fmul_rn(d,w.d),float(acc[t])));
            if constexpr(GU)u[t]=__fadd_rn(u[t],__fmul_rn(__fmul_rn(d,up.d),float(accu[t])));
        } else {
            s[t]+=(d*w.d)*acc[t];
            if constexpr(GU)u[t]+=(d*up.d)*accu[t];
        }
    }
}

template<int F,int B,int TILE,bool GU,bool GROUP32,bool STRATA_IQ4=false,bool SMALL_ONLY=false>
__global__ void grouped_q81(const uint8_t* raw,const uint8_t* x,const int32_t* plan,
                             float* dst,int e,int k,int64_t h,int64_t f,int64_t stride,int64_t down_off,bool tiled=false) {
    const int group_id=blockIdx.y;
    if(group_id>=plan[0])return;
    __shared__ uint32_t grid[512];
    __shared__ int8_t lut[16];
    if constexpr(F==2) for(int i=threadIdx.x;i<512;i+=blockDim.x)grid[i]=iq3[i];
    if constexpr(F==1) if(threadIdx.x<16)lut[threadIdx.x]=iq4[threadIdx.x];
    __syncthreads();
    const int lane=threadIdx.x&31,j4=(lane&7)*4;
    const int64_t row=int64_t(blockIdx.x)*4+(threadIdx.x>>5);
    const int64_t nrows=GU?f:h,cols=GU?h:f,rb=cols/256*B,ab=cols/32*36;
    if(row>=nrows)return;
    const int32_t* groups=plan+1;
    const int32_t* starts=groups+e;
    const int32_t* entries=starts+e+1;
    if constexpr(SMALL_ONLY) if(starts[group_id+1]-starts[group_id]>=4)return;
    const uint8_t* blob=raw+int64_t(groups[group_id])*stride;
    const uint8_t* wr=blob+(GU?0:down_off);
    const uint8_t* ur=GU?blob+f*rb:nullptr;
    for(int first=starts[group_id];first<starts[group_id+1];first+=TILE) {
        const int n=min(TILE,starts[group_id+1]-first);
        int ent[TILE]={};
        const uint8_t* a[TILE]={};
        float s[TILE]={},u[TILE]={};
        #pragma unroll
        for(int t=0;t<TILE;++t)if(t<n) {
            ent[t]=entries[first+t];a[t]=x+int64_t(GU?ent[t]/k:ent[t])*ab;
        }
        if constexpr(GROUP32) {
            const int g=lane&7;
            for(int64_t b=lane>>3;b<cols/256;b+=4) {
                full_group_dot<F,TILE,GU,STRATA_IQ4>(expert_block<B>(wr,row,b,cols/256,tiled),GU?expert_block<B>(ur,row,b,cols/256,tiled):nullptr,g,a,n,b,grid,s,u);
            }
        } else {
            for(int64_t b=0;b<cols/256;++b) {
                #pragma unroll
                for(int g0=0;g0<8;g0+=4) {
                    int g=g0+(lane>>3);
                    Dot4 w=dot4<F>(expert_block<B>(wr,row,b,cols/256,tiled),g,j4,grid,lut),up{};
                    if constexpr(GU)up=dot4<F>(expert_block<B>(ur,row,b,cols/256,tiled),g,j4,grid,lut);
                    #pragma unroll
                    for(int t=0;t<TILE;++t)if(t<n) {
                        const uint8_t* ax=a[t]+(b*8+g)*36;
                        s[t]+=qdot<F>(w,ax,j4);
                        if constexpr(GU)u[t]+=qdot<F>(up,ax,j4);
                    }
                }
            }
        }
        #pragma unroll
        for(int t=0;t<TILE;++t)if(t<n) {
            for(int d=16;d;d>>=1) {
                s[t]+=__shfl_down_sync(0xffffffff,s[t],d);
                if constexpr(GU)u[t]+=__shfl_down_sync(0xffffffff,u[t],d);
            }
            if(lane==0) {
                float v=s[t];
                if constexpr(GU)v=(v/(1.f+expf(-v)))*u[t];
                dst[int64_t(ent[t])*nrows+row]=v;
            }
        }
    }
}



// INT8 m16n8k32 operand layout follows upstream Strata vhead_bitplane.cu
// (MIT, Niko1221 and contributors; pinned 68d642db54d4e41054f74ff09d9d173dbcaa446d).
// Adapted here for direct, unrepacked IQ4_XS and Q4_0 routed expert rows.
__device__ __forceinline__ void expert_mma(int (&d)[4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
      : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
template<int F> __device__ __forceinline__ float native_group_scaled(const uint8_t* w,int g,float dx,int dot){
    if constexpr(F==1){
        int high=w[2]|(int(w[3])<<8);
        int ls=((w[4+g/2]>>(4*(g&1)))&15)|(((high>>(2*g))&3)<<4);
        return __fmul_rn(__fmul_rn(half_at(w),dx),float(dot*(ls-32)));
    }else return __fmul_rn(__fmul_rn(half_at(w+18*g),dx),float(dot));
}
template<int F,int B,bool GU,bool FUSE_Q=false>
__global__ void grouped_i8_mma(const uint8_t* raw,const uint8_t* x,const int32_t* plan,float* dst,
    int e,int k,int64_t h,int64_t f,int64_t stride,int64_t down_off,uint8_t* hq=nullptr,bool tiled=false){
    const int group=blockIdx.y;
    if(group>=plan[0])return;
    const int32_t* groups=plan+1;const int32_t* starts=groups+e;const int32_t* entries=starts+e+1;
    const int count=starts[group+1]-starts[group];
    if(count<4)return; // smaller groups use exact grouped DP4A kernel
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,tig=lane&3;
    const int64_t nr=GU?f:h,nc=GU?h:f,rb=nc/256*B,ab=nc/32*36;
    // A complete CTA produces 64 rows for up to eight routes. Each
    // route is quantized in its original 32-row blocks, exactly as q81_quant.
    __shared__ float activated[(GU&&FUSE_Q)?8:1][(GU&&FUSE_Q)?64:1];
    const int64_t row0=int64_t(blockIdx.x)*64+warp*16+g,row1=row0+8;
    if(row0>=nr)return; // supported expert dimensions divisible by 256
    const uint8_t* blob=raw+int64_t(groups[group])*stride+(GU?0:down_off);
    const uint8_t* wr0=blob;const uint8_t* wr1=blob;
    const uint8_t* ur0=GU?blob+f*rb:nullptr;const uint8_t* ur1=ur0;
    for(int first=starts[group];first<starts[group+1];first+=8){
        const int n=min(8,starts[group+1]-first);
        const int ent=g<n?entries[first+g]:0;
        const uint8_t* ax=x+int64_t(GU?ent/k:ent)*ab;
        float sub_sum[8][4]={},sub_up[8][4]={};
        #pragma unroll 1
        for(int sub=0;sub<8;++sub){
            float partial[4][4]={},partial_up[4][4]={};
            for(int64_t b=0;b<nc/256;++b){
                int bb=int(b)&3;
                const uint8_t* w0=expert_block<B>(wr0,row0,b,nc/256,tiled);const uint8_t* w1=expert_block<B>(wr1,row1,b,nc/256,tiled);
                const uint8_t* u0=GU?expert_block<B>(ur0,row0,b,nc/256,tiled):nullptr;const uint8_t* u1=GU?expert_block<B>(ur1,row1,b,nc/256,tiled):nullptr;
                const uint8_t* a=ax+(b*8+sub)*36;
                uint32_t bx0=g<n?bytes4(a+4+tig*4):0u;
                uint32_t bx1=g<n?bytes4(a+4+16+tig*4):0u;
                float dx=g<n?half_at(a):0.f;
                float d0=__shfl_sync(0xffffffffu,dx,(2*tig)*4);
                float d1=__shfl_sync(0xffffffffu,dx,(2*tig+1)*4);
                int z[4]={};
                expert_mma(z,group_code4<F>(w0,sub,tig*4,nullptr),group_code4<F>(w1,sub,tig*4,nullptr),
                    group_code4<F>(w0,sub,16+tig*4,nullptr),group_code4<F>(w1,sub,16+tig*4,nullptr),bx0,bx1);
                partial[bb][0]=__fadd_rn(partial[bb][0],native_group_scaled<F>(w0,sub,d0,z[0]));partial[bb][1]=__fadd_rn(partial[bb][1],native_group_scaled<F>(w0,sub,d1,z[1]));
                partial[bb][2]=__fadd_rn(partial[bb][2],native_group_scaled<F>(w1,sub,d0,z[2]));partial[bb][3]=__fadd_rn(partial[bb][3],native_group_scaled<F>(w1,sub,d1,z[3]));
                if constexpr(GU){
                    int zz[4]={};
                    expert_mma(zz,group_code4<F>(u0,sub,tig*4,nullptr),group_code4<F>(u1,sub,tig*4,nullptr),
                        group_code4<F>(u0,sub,16+tig*4,nullptr),group_code4<F>(u1,sub,16+tig*4,nullptr),bx0,bx1);
                    partial_up[bb][0]=__fadd_rn(partial_up[bb][0],native_group_scaled<F>(u0,sub,d0,zz[0]));partial_up[bb][1]=__fadd_rn(partial_up[bb][1],native_group_scaled<F>(u0,sub,d1,zz[1]));
                    partial_up[bb][2]=__fadd_rn(partial_up[bb][2],native_group_scaled<F>(u1,sub,d0,zz[2]));partial_up[bb][3]=__fadd_rn(partial_up[bb][3],native_group_scaled<F>(u1,sub,d1,zz[3]));
                }

            }
            #pragma unroll
            for(int j=0;j<4;++j){
                sub_sum[sub][j]=__fadd_rn(__fadd_rn(partial[0][j],partial[2][j]),__fadd_rn(partial[1][j],partial[3][j]));
                if constexpr(GU)sub_up[sub][j]=__fadd_rn(__fadd_rn(partial_up[0][j],partial_up[2][j]),__fadd_rn(partial_up[1][j],partial_up[3][j]));
            }
        }
        #pragma unroll
        for(int d=4;d;d>>=1){
            #pragma unroll
            for(int sub=0;sub<d;++sub){
                #pragma unroll
                for(int j=0;j<4;++j){
                    sub_sum[sub][j]=__fadd_rn(sub_sum[sub][j],sub_sum[sub+d][j]);
                    if constexpr(GU)sub_up[sub][j]=__fadd_rn(sub_up[sub][j],sub_up[sub+d][j]);
                }
            }
        }
        const float* sum=sub_sum[0];const float* up=sub_up[0];
        #pragma unroll
        for(int j=0;j<4;++j){
            int col=2*tig+(j&1);
            if(col<n){
                int en=entries[first+col];int64_t row=j<2?row0:row1;
                float v=sum[j];if constexpr(GU)v=(v/(1.f+expf(-v)))*up[j];
                dst[int64_t(en)*nr+row]=v;
                if constexpr(GU&&FUSE_Q)activated[col][warp*16+g+(j>=2?8:0)]=v;
            }
        }
        if constexpr(GU&&FUSE_Q){
            __syncthreads();
            // Each warp owns a route's two contiguous activation blocks.
            // q81_store retains the established XOR reduction and rounding.
            for(int col=warp;col<n;col+=4){
                int en=entries[first+col];
                uint8_t* dstq=hq+(int64_t(en)*(f/32)+2*blockIdx.x)*36;
                q81_store(activated[col][lane],dstq,lane);
                q81_store(activated[col][lane+32],dstq+36,lane);
            }
            __syncthreads();
        }
    }
}

/* Strata native_gu_swiglu_kernel-inspired gate/up + SwiGLU + Q8_1.
 * 32 subwarps own 32 output rows. Stage their results in shared memory,
 * then one warp per entry writes one complete activation block. Explicit
 * rounded product before quantization; no additional launch or global
 * intermediate read. Retain mid for diagnostic parity (caller-owned).
 * SUB=8 or 16 are Ada candidates, not upstream bitwise dot order.
 */
template<int F,int B,int TILE,int SUB>
__global__ void grouped_gu_quant(const uint8_t* raw,const uint8_t* x,const int32_t* plan,
                float* mid,uint8_t* hq,int e,int k,int64_t h,int64_t f,int64_t stride) {
    const int group_id=blockIdx.y;
    if(group_id>=plan[0])return;
    __shared__ uint32_t grid[512];
    __shared__ float values[TILE][32];
    if constexpr(F==2) for(int i=threadIdx.x;i<512;i+=blockDim.x)grid[i]=iq3[i];
    __syncthreads();
    const int lane=threadIdx.x&(SUB-1),r=threadIdx.x/SUB;
    const int64_t row=int64_t(blockIdx.x)*32+r,rb=h/256*B,ab=h/32*36;
    // f is a multiple of 256, so every launched block is complete.
    const int32_t* groups=plan+1;
    const int32_t* starts=groups+e;
    const int32_t* entries=starts+e+1;
    const uint8_t* blob=raw+int64_t(groups[group_id])*stride;
    const uint8_t* wr=blob+row*rb;
    const uint8_t* ur=blob+(f+row)*rb;
    for(int first=starts[group_id];first<starts[group_id+1];first+=TILE) {
        const int n=min(TILE,starts[group_id+1]-first);
        int ent[TILE]={};
        const uint8_t* a[TILE]={};
        float s[TILE]={},u[TILE]={};
        #pragma unroll
        for(int t=0;t<TILE;++t)if(t<n) {
            ent[t]=entries[first+t];
            a[t]=x+int64_t(ent[t]/k)*ab;
        }
        const int g=lane&7;
        for(int64_t b=lane>>3;b<h/256;b+=SUB/8)
            full_group_dot<F,TILE,true>(wr+b*B,ur+b*B,g,a,n,b,grid,s,u);
        #pragma unroll
        for(int t=0;t<TILE;++t)if(t<n) {
            for(int d=SUB/2;d;d>>=1) {
                s[t]+=__shfl_down_sync(0xffffffff,s[t],d,SUB);
                u[t]+=__shfl_down_sync(0xffffffff,u[t],d,SUB);
            }
            if(lane==0) {
                const float v=__fmul_rn(s[t]/(1.f+expf(-s[t])),u[t]);
                values[t][r]=v;
                mid[int64_t(ent[t])*f+row]=v;
            }
        }
        __syncthreads();
        const int warp=threadIdx.x>>5,wl=threadIdx.x&31;
        if(warp<n) {
            uint8_t* dst=hq+(int64_t(ent[warp])*(f/32)+blockIdx.x)*36;
            q81_store(values[warp][wl],dst,wl);
        }
        // Prevent the next tile overwriting shared values still read by warps.
        __syncthreads();
    }
}

// Full-warp fused gate/up + SwiGLU + Q8_1 for speculative windows.
// Each warp produces four rows with the same arithmetic as grouped_q81.
// This keeps the CTA at 256 threads rather than 1024 and does not alter
// the quantized dot or warp reduction order. Inspired by Strata native GU.
template<int F,int B,int TILE,bool STRATA_IQ4=false,bool SMALL_ONLY=false>
__global__ void grouped_gu_quant_warp(const uint8_t* raw,const uint8_t* x,const int32_t* plan,
                float* mid,uint8_t* hq,int e,int k,int64_t h,int64_t f,int64_t stride,bool tiled=false) {
    const int group_id=blockIdx.y;
    if(group_id>=plan[0])return;
    __shared__ uint32_t grid[512];
    __shared__ float values[TILE][32];
    if constexpr(F==2) for(int i=threadIdx.x;i<512;i+=blockDim.x)grid[i]=iq3[i];
    __syncthreads();
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int64_t rb=h/256*B,ab=h/32*36;
    const int32_t* groups=plan+1;
    const int32_t* starts=groups+e;
    const int32_t* entries=starts+e+1;
    if constexpr(SMALL_ONLY)if(starts[group_id+1]-starts[group_id]>=4)return;
    const uint8_t* blob=raw+int64_t(groups[group_id])*stride;
    for(int first=starts[group_id];first<starts[group_id+1];first+=TILE) {
        const int n=min(TILE,starts[group_id+1]-first);
        int ent[TILE]={};
        const uint8_t* a[TILE]={};
        #pragma unroll
        for(int t=0;t<TILE;++t)if(t<n) {
            ent[t]=entries[first+t];a[t]=x+int64_t(ent[t]/k)*ab;
        }
        #pragma unroll
        for(int j=0;j<4;++j){
            const int r=warp+j*8;
            const int64_t row=int64_t(blockIdx.x)*32+r;
            const uint8_t* wr=blob;
            const uint8_t* ur=blob+f*rb;
            float s[TILE]={},u[TILE]={};
            const int g=lane&7;
            for(int64_t b=lane>>3;b<h/256;b+=4)
                full_group_dot<F,TILE,true,STRATA_IQ4>(expert_block<B>(wr,row,b,h/256,tiled),expert_block<B>(ur,row,b,h/256,tiled),g,a,n,b,grid,s,u);
            #pragma unroll
            for(int t=0;t<TILE;++t)if(t<n){
                for(int d=16;d;d>>=1){
                    s[t]+=__shfl_down_sync(0xffffffff,s[t],d);
                    u[t]+=__shfl_down_sync(0xffffffff,u[t],d);
                }
                if(lane==0){
                    float v=(s[t]/(1.f+expf(-s[t])))*u[t];
                    values[t][r]=v;
                    mid[int64_t(ent[t])*f+row]=v;
                }
            }
        }
        __syncthreads();
        if(warp<n)q81_store(values[warp][lane],hq+(int64_t(ent[warp])*(f/32)+blockIdx.x)*36,lane);
        __syncthreads();
    }
}

void packed_q81_moe_out_cuda(const at::Tensor& raw,const at::Tensor& x,const at::Tensor& ids,
                        const at::Tensor& scores,at::Tensor plan,at::Tensor mid,at::Tensor parts,at::Tensor out,at::Tensor xq,at::Tensor hq,
                        int64_t gu_fmt,int64_t down_fmt,int64_t tile,bool group32,int64_t fused_subwarp,bool tiled,bool prequantized) {
    TORCH_CHECK(!tiled||fused_subwarp==64||fused_subwarp==128||fused_subwarp==256,"Tiled experts require native Q81 mode");
    const auto dev=raw.device();
    check(raw,dev,at::kByte);check(x,dev,at::kFloat);check(ids,dev,at::kLong);
    check(scores,dev,at::kFloat);check(plan,dev,at::kInt);check(mid,dev,at::kFloat);
    check(parts,dev,at::kFloat);check(out,dev,at::kFloat);check(xq,dev,at::kByte);check(hq,dev,at::kByte);
    TORCH_CHECK(gu_fmt>=0&&gu_fmt<=3&&down_fmt>=0&&down_fmt<=3&&(tile==1||tile==4),"Invalid packed formats or tile");
    TORCH_CHECK((fused_subwarp==0||fused_subwarp==8||fused_subwarp==16||fused_subwarp==32||fused_subwarp==64||fused_subwarp==128||fused_subwarp==256)&&(!fused_subwarp||group32),"Fused quantization requires group32 and subwarp 8 or 16");
    TORCH_CHECK(raw.dim()==2&&x.dim()==2&&ids.dim()==2&&scores.dim()==2&&plan.dim()==1&&mid.dim()==3&&parts.dim()==3&&out.dim()==2,
                "Invalid routed dimensions");
    const int64_t e=raw.size(0),t=x.size(0),h=x.size(1),k=ids.size(1),f=mid.size(2);
    TORCH_CHECK(e>0&&e<=256&&t>0&&t<=4096&&k>0&&k<=15&&t*k<=4096&&
                h>0&&h<=65536&&h%256==0&&f>0&&f<=65536&&f%256==0&&ids.size(0)==t&&
                scores.sizes()==ids.sizes()&&plan.numel()==2*e+2+t*k&&mid.size(0)==t&&mid.size(1)==k&&
                parts.size(0)==t&&parts.size(1)==k&&parts.size(2)==h&&out.size(0)==t&&out.size(1)==h,
                "Invalid routed geometry");
    const int64_t gb=gu_fmt==0?144:gu_fmt==1?136:gu_fmt==2?110:144,db=down_fmt==0?144:down_fmt==1?136:down_fmt==2?110:144;
    const int64_t off=2*f*(h/256)*gb,stride=off+h*(f/256)*db;
    TORCH_CHECK(raw.size(1)==stride,"Invalid packed expert stride");
    TORCH_CHECK(xq.dim()==2&&hq.dim()==2&&xq.size(0)==t&&xq.size(1)==h/32*36&&hq.size(0)==t*k&&hq.size(1)==f/32*36,"Invalid Q8_1 scratch geometry");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(xq.data_ptr())%alignof(__half2)==0&&reinterpret_cast<uintptr_t>(hq.data_ptr())%alignof(__half2)==0,"Q8_1 scratch header alignment");
    const at::Tensor writes[]={plan,mid,parts,out,xq,hq};
    const at::Tensor reads[]={raw,x,ids,scores};
    for(int i=0;i<6;++i) {
        for(const auto& in:reads) TORCH_CHECK(!overlaps(writes[i],in),"Writable tensor overlaps input");
        for(int j=i+1;j<6;++j) TORCH_CHECK(!overlaps(writes[i],writes[j]),"Writable tensors overlap");
    }
    const c10::cuda::CUDAGuard guard(dev);
    const auto* prop=at::cuda::getDeviceProperties(raw.get_device());
    TORCH_CHECK(prop->major==8&&prop->minor==9,"SM89 required");
    const auto stream=c10::cuda::getCurrentCUDAStream(raw.get_device()).stream();
    const unsigned cap=static_cast<unsigned>(std::min(e,t*k));
    const dim3 ggrid(static_cast<unsigned>((f+3)/4),cap),dgrid(static_cast<unsigned>((h+3)/4),cap);
    build_groups<<<1,256,0,stream>>>(ids.data_ptr<int64_t>(),plan.data_ptr<int32_t>(),int(e),int(t*k),fused_subwarp?hq.data_ptr<uint8_t>():nullptr,int(f/32*36));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if(!prequantized)launch_q81(x.data_ptr<float>(),xq.data_ptr<uint8_t>(),t,h,nullptr,0,stream);
    #define GU(F,B,TILE,GROUP32) grouped_q81<F,B,TILE,true,GROUP32><<<ggrid,128,0,stream>>>(raw.data_ptr<uint8_t>(),xq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),mid.data_ptr<float>(),int(e),int(k),h,f,stride,off)
    #define DOWN(F,B,TILE,GROUP32) grouped_q81<F,B,TILE,false,GROUP32><<<dgrid,128,0,stream>>>(raw.data_ptr<uint8_t>(),hq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),parts.data_ptr<float>(),int(e),int(k),h,f,stride,off)
    #define RUN(TILE,GROUP32) if(gu_fmt==0) {GU(0,144,TILE,GROUP32);} else if(gu_fmt==1) {GU(1,136,TILE,GROUP32);} else if(gu_fmt==2) {GU(2,110,TILE,GROUP32);} else {GU(3,144,TILE,GROUP32);} \
        C10_CUDA_KERNEL_LAUNCH_CHECK(); \
        launch_q81(mid.data_ptr<float>(),hq.data_ptr<uint8_t>(),t*k,f,ids.data_ptr<int64_t>(),int(e),stream); \
        if(down_fmt==0) {DOWN(0,144,TILE,GROUP32);} else if(down_fmt==1) {DOWN(1,136,TILE,GROUP32);} else if(down_fmt==2) {DOWN(2,110,TILE,GROUP32);} else {DOWN(3,144,TILE,GROUP32);}
    #define FGU(F,B,TILE,SUB) grouped_gu_quant<F,B,TILE,SUB><<<dim3(static_cast<unsigned>(f/32),cap),32*SUB,0,stream>>>(raw.data_ptr<uint8_t>(),xq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),mid.data_ptr<float>(),hq.data_ptr<uint8_t>(),int(e),int(k),h,f,stride)
    #define FRUN(TILE,SUB) if(gu_fmt==0) {FGU(0,144,TILE,SUB);} else if(gu_fmt==1) {FGU(1,136,TILE,SUB);} else if(gu_fmt==2) {FGU(2,110,TILE,SUB);} else {FGU(3,144,TILE,SUB);} \
        C10_CUDA_KERNEL_LAUNCH_CHECK(); \
        if(down_fmt==0) {DOWN(0,144,TILE,true);} else if(down_fmt==1) {DOWN(1,136,TILE,true);} else if(down_fmt==2) {DOWN(2,110,TILE,true);} else {DOWN(3,144,TILE,true);}
    #define WGU(F,B,TILE) grouped_gu_quant_warp<F,B,TILE><<<dim3(static_cast<unsigned>(f/32),cap),256,0,stream>>>(raw.data_ptr<uint8_t>(),xq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),mid.data_ptr<float>(),hq.data_ptr<uint8_t>(),int(e),int(k),h,f,stride)
    #define WRUN(TILE) if(gu_fmt==0) {WGU(0,144,TILE);} else if(gu_fmt==1) {WGU(1,136,TILE);} else if(gu_fmt==2) {WGU(2,110,TILE);} else {WGU(3,144,TILE);} \
        C10_CUDA_KERNEL_LAUNCH_CHECK(); \
        if(down_fmt==0) {DOWN(0,144,TILE,true);} else if(down_fmt==1) {DOWN(1,136,TILE,true);} else if(down_fmt==2) {DOWN(2,110,TILE,true);} else {DOWN(3,144,TILE,true);}
    if(fused_subwarp==256){
        // Native fused gate/up + SwiGLU + Q8_1. Small groups use the
        // exact DP4A warp order; large groups use the qualified MMA order.
        // No global readback/requantization of the intermediate matrix.
        TORCH_CHECK((gu_fmt==1||gu_fmt==3)&&(down_fmt==1||down_fmt==3),"Native Q81 supports IQ4_XS/Q4_0");
        #define FUSED_NATIVE_GU(F,B,SM) grouped_gu_quant_warp<F,B,4,true,SM><<<dim3(f/32,cap),256,0,stream>>>(raw.data_ptr<uint8_t>(),xq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),mid.data_ptr<float>(),hq.data_ptr<uint8_t>(),int(e),int(k),h,f,stride,tiled)
        #define FUSED_NATIVE_DN(F,B,SM) grouped_q81<F,B,4,false,true,true,SM><<<dgrid,128,0,stream>>>(raw.data_ptr<uint8_t>(),hq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),parts.data_ptr<float>(),int(e),int(k),h,f,stride,off,tiled)
        #define FUSED_MMA_GU(F,B) grouped_i8_mma<F,B,true,true><<<dim3(f/64,cap),128,0,stream>>>(raw.data_ptr<uint8_t>(),xq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),mid.data_ptr<float>(),int(e),int(k),h,f,stride,off,hq.data_ptr<uint8_t>(),tiled)
        #define FUSED_MMA_DN(F,B) grouped_i8_mma<F,B,false><<<dim3(h/64,cap),128,0,stream>>>(raw.data_ptr<uint8_t>(),hq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),parts.data_ptr<float>(),int(e),int(k),h,f,stride,off,nullptr,tiled)
        if(t<4){
            // Actual router emits distinct IDs per token. This path also
            // handles repeated external IDs through the all-group DP4A loop.
            if(gu_fmt==1){FUSED_NATIVE_GU(1,136,false);}else{FUSED_NATIVE_GU(3,144,false);}
            if(down_fmt==1){FUSED_NATIVE_DN(1,136,false);}else{FUSED_NATIVE_DN(3,144,false);}
        }else{
            if(gu_fmt==1){FUSED_NATIVE_GU(1,136,true);FUSED_MMA_GU(1,136);}else{FUSED_NATIVE_GU(3,144,true);FUSED_MMA_GU(3,144);}
            if(down_fmt==1){FUSED_NATIVE_DN(1,136,true);FUSED_MMA_DN(1,136);}else{FUSED_NATIVE_DN(3,144,true);FUSED_MMA_DN(3,144);}
        }
        #undef FUSED_NATIVE_GU
        #undef FUSED_NATIVE_DN
        #undef FUSED_MMA_GU
        #undef FUSED_MMA_DN
    }else if(fused_subwarp>=64){
        // 64: native Q81 integer-scale DP4A; 128: same small-group path
        // plus INT8 tensor-core groups. Other formats retain old path.
        TORCH_CHECK((gu_fmt==1||gu_fmt==3)&&(down_fmt==1||down_fmt==3),"Native Q81 supports IQ4_XS/Q4_0");
        #define NATIVE_GU(F,B,SM) grouped_q81<F,B,4,true,true,true,SM><<<ggrid,128,0,stream>>>(raw.data_ptr<uint8_t>(),xq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),mid.data_ptr<float>(),int(e),int(k),h,f,stride,off,tiled)
        #define NATIVE_DN(F,B,SM) grouped_q81<F,B,4,false,true,true,SM><<<dgrid,128,0,stream>>>(raw.data_ptr<uint8_t>(),hq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),parts.data_ptr<float>(),int(e),int(k),h,f,stride,off,tiled)
        #define MMA_GU(F,B) grouped_i8_mma<F,B,true><<<dim3(f/64,cap),128,0,stream>>>(raw.data_ptr<uint8_t>(),xq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),mid.data_ptr<float>(),int(e),int(k),h,f,stride,off,nullptr,tiled)
        #define MMA_DN(F,B) grouped_i8_mma<F,B,false><<<dim3(h/64,cap),128,0,stream>>>(raw.data_ptr<uint8_t>(),hq.data_ptr<uint8_t>(),plan.data_ptr<int32_t>(),parts.data_ptr<float>(),int(e),int(k),h,f,stride,off,nullptr,tiled)
        if(fused_subwarp==128){
            if(gu_fmt==1){NATIVE_GU(1,136,true);MMA_GU(1,136);}else{NATIVE_GU(3,144,true);MMA_GU(3,144);}
        }else{if(gu_fmt==1){NATIVE_GU(1,136,false);}else{NATIVE_GU(3,144,false);}}
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        launch_q81(mid.data_ptr<float>(),hq.data_ptr<uint8_t>(),t*k,f,ids.data_ptr<int64_t>(),int(e),stream);
        if(fused_subwarp==128){
            if(down_fmt==1){NATIVE_DN(1,136,true);MMA_DN(1,136);}else{NATIVE_DN(3,144,true);MMA_DN(3,144);}
        }else{if(down_fmt==1){NATIVE_DN(1,136,false);}else{NATIVE_DN(3,144,false);}}
        #undef NATIVE_GU
        #undef NATIVE_DN
        #undef MMA_GU
        #undef MMA_DN
    }else if(fused_subwarp==32) {if(tile==1) {WRUN(1)} else {WRUN(4)}}
    else if(fused_subwarp==8) {if(tile==1) {FRUN(1,8)} else {FRUN(4,8)}}
    else if(fused_subwarp==16) {if(tile==1) {FRUN(1,16)} else {FRUN(4,16)}}
    else if(group32) {if(tile==1) {RUN(1,true)} else {RUN(4,true)}}
    else {if(tile==1) {RUN(1,false)} else {RUN(4,false)}}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    #undef WRUN
    #undef WGU
    #undef FRUN
    #undef FGU
    #undef RUN
    #undef GU
    #undef DOWN
    const unsigned rb=static_cast<unsigned>(std::min<int64_t>(65535,1+(out.numel()-1)/256));
    grouped_reduce<<<rb,256,0,stream>>>(parts.data_ptr<float>(),scores.data_ptr<float>(),ids.data_ptr<int64_t>(),out.data_ptr<float>(),int(e),t,int(k),h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


template<int F> __device__ __forceinline__ int dense32_code(const uint8_t* p,int j) {
    if constexpr(F==0) return int(int8_t(p[2+j]));
    const int c=(p[2+(j&15)]>>(4*(j/16)))&15;
    if constexpr(F==1) return c-8;
    return iq4[c];
}
template<int F> __device__ __forceinline__ int dense32_code4(const uint8_t* p,int j) {
    if constexpr(F==0) return int(bytes4(p+2+j));
    uint32_t c=(bytes4(p+2+(j&15))>>(4*(j/16)))&0x0f0f0f0f;
    if constexpr(F==1) return int(__vsub4(c,0x08080808u));
    return iq4_perm(c);
}
template<int F,int B,bool QUANT>
__global__ void dense32_kernel(const uint8_t* raw,const float* x,const uint8_t* q,float* out,
                              int64_t rows,int64_t cols,int64_t tokens) {
    const int lane=threadIdx.x&31;
    const int64_t ng=cols/32,rb=ng*B;
    for(int64_t work=int64_t(blockIdx.x)*4+(threadIdx.x>>5);work<rows*tokens;work+=int64_t(gridDim.x)*4) {
        const int64_t row=work%rows,t=work/rows;
        const uint8_t* p=raw+row*rb;
        float v=0;
        if constexpr(QUANT) {
            const uint8_t* a=q+t*ng*36;
            for(int64_t g=lane;g<ng;g+=32) {
                const uint8_t* w=p+g*B;
                const uint8_t* y=a+g*36;
                int acc=0;
                #pragma unroll
                for(int j=0;j<32;j+=4)acc=__dp4a(dense32_code4<F>(w,j),int(bytes4(y+4+j)),acc);
                v+=half_at(w)*half_at(y)*acc;
            }
        } else {
            const float* a=x+t*cols;
            for(int64_t g=0;g<ng;++g) {
                const uint8_t* w=p+g*B;
                v=fmaf(half_at(w)*dense32_code<F>(w,lane),a[g*32+lane],v);
            }
        }
        for(int d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffff,v,d);
        if(lane==0)out[work]=v;
    }
}

/* Reuse a packed weight row for up to TILE input rows. Keep each lane's
 * accumulation order identical to dense32_kernel. Inspired by Strata
 * grouped multi-entry packed dot products, without changing GGUF layout. */
template<int F,int B,bool QUANT,int TILE>
__global__ void dense32_tiled_kernel(const uint8_t* raw,const float* x,const uint8_t* q,float* out,
                                     int64_t rows,int64_t cols,int64_t tokens) {
    const int lane=threadIdx.x&31;
    const int64_t ng=cols/32,rb=ng*B,tiles=(tokens+TILE-1)/TILE;
    for(int64_t work=int64_t(blockIdx.x)*4+(threadIdx.x>>5);work<rows*tiles;work+=int64_t(gridDim.x)*4) {
        const int64_t row=work%rows,t0=(work/rows)*TILE;
        const uint8_t* p=raw+row*rb;
        float acc[TILE]={};
        if constexpr(QUANT) {
            for(int64_t g=lane;g<ng;g+=32) {
                const uint8_t* w=p+g*B;
                int codes[8];
                #pragma unroll
                for(int j=0;j<8;++j)codes[j]=dense32_code4<F>(w,j*4);
                float wd=half_at(w);
                #pragma unroll
                for(int z=0;z<TILE;++z)if(t0+z<tokens) {
                    const uint8_t* y=q+((t0+z)*ng+g)*36;
                    int dot=0;
                    #pragma unroll
                    for(int j=0;j<8;++j)dot=__dp4a(codes[j],int(bytes4(y+4+j*4)),dot);
                    acc[z]+=wd*half_at(y)*dot;
                }
            }
        } else {
            for(int64_t g=0;g<ng;++g) {
                const uint8_t* w=p+g*B;
                const float weight=half_at(w)*dense32_code<F>(w,lane);
                #pragma unroll
                for(int z=0;z<TILE;++z)if(t0+z<tokens)
                    acc[z]=fmaf(weight,x[(t0+z)*cols+g*32+lane],acc[z]);
            }
        }
        #pragma unroll
        for(int z=0;z<TILE;++z) {
            for(int d=16;d;d>>=1)acc[z]+=__shfl_down_sync(0xffffffff,acc[z],d);
            if(lane==0&&t0+z<tokens)out[(t0+z)*rows+row]=acc[z];
        }
    }
}

// Strata dense_i8_tc.cu SM80 m16n8k32 layout (MIT, Niko1221 and
// contributors, 68d642db54d4e41054f74ff09d9d173dbcaa446d).
// Local exact-reduction variant: the original DP4A warp owns K groups
// g=lane+32*i. Visit its 32 logical lanes in bit-reversed order so
// the five-level reduction tree matches shfl_down(16,8,4,2,1).
// A small binary stack avoids retaining 32 partials for every output.
// Read packed GGUF directly; no expanded matrix or persistent copy.
// 16-row tiled code and scale planes, with aligned K32 code loads.
// A tile occupies 16*ng*32 code bytes and 16*ng*2 scale bytes.
// Same byte count as Q8_0, no extra device allocation.
__device__ __forceinline__ int64_t q8_plane_block(int row,int k,int ng){
    return (int64_t(row/16)*ng+k)*16+(row&15);
}
template<bool PLANES=false>
__global__ void dense_i8_exact(const uint8_t* raw,const uint8_t* q,float* out,
                               int rows,int cols,int tokens){
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,tig=lane&3;
    int r0=blockIdx.x*64+warp*16+g,r1=r0+8,t0=blockIdx.y*8;
    int ng=cols/32,tt=t0+g;
    float tree[5][4]={},result[4]={};
    for(int order=0;order<32;++order){
        int start=int(__brev(unsigned(order))>>27);
        float partial[4]={};
        for(int k=start;k<ng;k+=32){
            int rr0=min(r0,rows-1),rr1=min(r1,rows-1);
            int64_t b0idx=PLANES?q8_plane_block(rr0,k,ng):int64_t(rr0)*ng+k;
            int64_t b1idx=PLANES?q8_plane_block(rr1,k,ng):int64_t(rr1)*ng+k;
            const uint8_t* w0=raw+b0idx*(PLANES?32:34)+(PLANES?0:2);
            const uint8_t* w1=raw+b1idx*(PLANES?32:34)+(PLANES?0:2);
            const uint8_t* a=q+(int64_t(min(tt,tokens-1))*ng+k)*36;
            uint32_t b0=tt<tokens?bytes4(a+4+tig*4):0u;
            uint32_t b1=tt<tokens?bytes4(a+20+tig*4):0u;
            float dx=tt<tokens?half_at(a):0.f;
            float d0=__shfl_sync(0xffffffff,dx,2*tig*4);
            float d1=__shfl_sync(0xffffffff,dx,(2*tig+1)*4);
            int d[4]={};
            uint32_t a0,a1,a2,a3;
            if constexpr(PLANES){
                a0=*reinterpret_cast<const uint32_t*>(w0+tig*4);
                a1=*reinterpret_cast<const uint32_t*>(w1+tig*4);
                a2=*reinterpret_cast<const uint32_t*>(w0+16+tig*4);
                a3=*reinterpret_cast<const uint32_t*>(w1+16+tig*4);
            }else{
                a0=bytes4(w0+tig*4);a1=bytes4(w1+tig*4);
                a2=bytes4(w0+16+tig*4);a3=bytes4(w1+16+tig*4);
            }
            expert_mma(d,a0,a1,a2,a3,b0,b1);
            float dw0=PLANES?half_at(raw+int64_t(rows)*cols+b0idx*2):half_at(w0-2);
            float dw1=PLANES?half_at(raw+int64_t(rows)*cols+b1idx*2):half_at(w1-2);
            partial[0]=fmaf(dw0*d0,float(d[0]),partial[0]);
            partial[1]=fmaf(dw0*d1,float(d[1]),partial[1]);
            partial[2]=fmaf(dw1*d0,float(d[2]),partial[2]);
            partial[3]=fmaf(dw1*d1,float(d[3]),partial[3]);
        }
        int level=0;
        while(level<5&&(order&(1<<level))){
            #pragma unroll
            for(int j=0;j<4;++j)partial[j]=__fadd_rn(tree[level][j],partial[j]);
            ++level;
        }
        #pragma unroll
        for(int j=0;j<4;++j){
            if(level<5)tree[level][j]=partial[j];
            else result[j]=partial[j];
        }
    }
    #pragma unroll
    for(int j=0;j<4;++j){
        int r=j<2?r0:r1,t=t0+2*tig+(j&1);
        if(r<rows&&t<tokens)out[int64_t(t)*rows+r]=result[j];
    }
}
void dense_i8_exact_cuda(const at::Tensor& raw,const at::Tensor& q,at::Tensor out){
    auto dev=raw.device();check(raw,dev,at::kByte);check(q,dev,at::kByte);check(out,dev,at::kFloat);
    TORCH_CHECK(raw.dim()==2&&q.dim()==2&&out.dim()==2&&raw.size(0)>0&&raw.size(1)>0&&raw.size(1)%34==0&&q.size(1)%36==0&&raw.size(1)/34==q.size(1)/36&&q.size(0)>0&&q.size(0)<=512&&out.size(0)==q.size(0)&&out.size(1)==raw.size(0),"Invalid exact dense INT8 geometry");
    TORCH_CHECK(!overlaps(out,raw)&&!overlaps(out,q),"Exact dense INT8 output overlap");
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(raw.get_device());
    dense_i8_exact<false><<<dim3((raw.size(0)+63)/64,(q.size(0)+7)/8),128,0,st.stream()>>>(raw.data_ptr<uint8_t>(),q.data_ptr<uint8_t>(),out.data_ptr<float>(),int(raw.size(0)),int(raw.size(1)/34*32),int(q.size(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Exact original DP4A or FP32 reduction, reading the native planes.
// Every lane visits the same logical K blocks as the original GGUF path.
template<bool QUANT,int TILE>
__global__ void q8_planes_kernel(const uint8_t* raw,const float* x,const uint8_t* q,float* out,int rows,int cols,int tokens){
    int lane=threadIdx.x&31,ng=cols/32;
    int64_t row=int64_t(blockIdx.x)*4+(threadIdx.x>>5);
    int t0=blockIdx.y*TILE;
    if(row>=rows)return;
    const uint8_t* scales=raw+int64_t(rows)*cols;
    float acc[TILE]={};
    if constexpr(QUANT){
        for(int k=lane;k<ng;k+=32){
            int64_t b=q8_plane_block(int(row),k,ng);
            const uint32_t* w=reinterpret_cast<const uint32_t*>(raw+b*32);
            float d=half_at(scales+b*2);
            uint32_t codes[8];
            #pragma unroll
            for(int j=0;j<8;++j)codes[j]=w[j];
            #pragma unroll
            for(int t=0;t<TILE;++t)if(t0+t<tokens){
                const uint8_t* y=q+(int64_t(t0+t)*ng+k)*36;
                int dot=0;
                #pragma unroll
                for(int j=0;j<8;++j)dot=__dp4a(int(codes[j]),int(bytes4(y+4+j*4)),dot);
                acc[t]+=d*half_at(y)*dot;
            }
        }
    }else{
        for(int k=0;k<ng;++k){
            int64_t b=q8_plane_block(int(row),k,ng);
            float w=half_at(scales+b*2)*float(int8_t(raw[b*32+lane]));
            #pragma unroll
            for(int t=0;t<TILE;++t)if(t0+t<tokens)acc[t]=fmaf(w,x[int64_t(t0+t)*cols+k*32+lane],acc[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<TILE;++t){
        for(int d=16;d;d>>=1)acc[t]+=__shfl_down_sync(0xffffffff,acc[t],d);
        if(lane==0&&t0+t<tokens)out[int64_t(t0+t)*rows+row]=acc[t];
    }
}
void q8_planes_cuda(const at::Tensor& raw,const at::Tensor& x,at::Tensor out,const c10::optional<at::Tensor>& q,int64_t tile,bool mma){
    auto dev=raw.device();check(raw,dev,at::kByte);check(x,dev,at::kFloat);check(out,dev,at::kFloat);
    TORCH_CHECK(raw.dim()==2&&x.dim()==2&&out.dim()==2&&raw.size(0)>0&&raw.size(0)%16==0&&x.size(0)>0&&x.size(0)<=512&&x.size(1)>0&&x.size(1)%32==0&&raw.size(1)==x.size(1)/32*34&&out.size(0)==x.size(0)&&out.size(1)==raw.size(0)&&(tile==1||tile==2||tile==4||tile==8),"Invalid Q8 plane geometry");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(raw.data_ptr())%4==0&&!overlaps(out,raw)&&!overlaps(out,x),"Invalid Q8 plane storage");
    if(q.has_value()){
        check(*q,dev,at::kByte);
        TORCH_CHECK(q->dim()==2&&q->size(0)==x.size(0)&&q->size(1)==x.size(1)/32*36&&!overlaps(out,*q),"Invalid Q8 plane Q81 input");
    }
    TORCH_CHECK(!mma||q.has_value(),"INT8 MMA requires Q81 activations");
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(raw.get_device());
    int r=raw.size(0),c=x.size(1),n=x.size(0);
    if(mma){
        dense_i8_exact<true><<<dim3((r+63)/64,(n+7)/8),128,0,st.stream()>>>(raw.data_ptr<uint8_t>(),q->data_ptr<uint8_t>(),out.data_ptr<float>(),r,c,n);
    }else{
        #define PLANE(Q,T) q8_planes_kernel<Q,T><<<dim3((r+3)/4,(n+T-1)/T),128,0,st.stream()>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),q.has_value()?q->data_ptr<uint8_t>():nullptr,out.data_ptr<float>(),r,c,n)
        #define TILES(Q) if(tile==1){PLANE(Q,1);}else if(tile==2){PLANE(Q,2);}else if(tile==4){PLANE(Q,4);}else{PLANE(Q,8);}
        if(q.has_value()){TILES(true);}else{TILES(false);}
        #undef TILES
        #undef PLANE
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Paired shared-expert gate/up. Preserve the exact two independent
// dense32 reductions, but share the activation fetch and launch.
// Strata shared_expert.cu paired GU structure; local GGUF DP4A adapter.
template<int TILE>
__global__ void shared_gu_pair(const uint8_t* gate,const uint8_t* up,const uint8_t* q,
                               float* a,float* b,int rows,int cols,int tokens){
    int lane=threadIdx.x&31,ng=cols/32;
    int64_t row=int64_t(blockIdx.x)*4+(threadIdx.x>>5);
    int t0=blockIdx.y*TILE;
    if(row>=rows)return;
    float ag[TILE]={},au[TILE]={};
    for(int k=lane;k<ng;k+=32){
        const uint8_t* wg=gate+(row*ng+k)*34;
        const uint8_t* wu=up+(row*ng+k)*34;
        int gc[8],uc[8];
        #pragma unroll
        for(int j=0;j<8;++j){gc[j]=int(bytes4(wg+2+4*j));uc[j]=int(bytes4(wu+2+4*j));}
        float dg=half_at(wg),du=half_at(wu);
        #pragma unroll
        for(int t=0;t<TILE;++t)if(t0+t<tokens){
            const uint8_t* x=q+(int64_t(t0+t)*ng+k)*36;
            int ig=0,iu=0;
            #pragma unroll
            for(int j=0;j<8;++j){int v=int(bytes4(x+4+4*j));ig=__dp4a(gc[j],v,ig);iu=__dp4a(uc[j],v,iu);}
            ag[t]+=dg*half_at(x)*ig;au[t]+=du*half_at(x)*iu;
        }
    }
    #pragma unroll
    for(int t=0;t<TILE;++t){
        for(int d=16;d;d>>=1){ag[t]+=__shfl_down_sync(0xffffffff,ag[t],d);au[t]+=__shfl_down_sync(0xffffffff,au[t],d);}
        if(lane==0&&t0+t<tokens){a[int64_t(t0+t)*rows+row]=ag[t];b[int64_t(t0+t)*rows+row]=au[t];}
    }
}
void shared_gu_pair_cuda(const at::Tensor& gate,const at::Tensor& up,const at::Tensor& q,at::Tensor a,at::Tensor b){
    auto dev=gate.device();check(gate,dev,at::kByte);check(up,dev,at::kByte);check(q,dev,at::kByte);check(a,dev,at::kFloat);check(b,dev,at::kFloat);
    TORCH_CHECK(gate.dim()==2&&gate.sizes()==up.sizes()&&gate.size(0)>0&&gate.size(1)>0&&gate.size(1)%34==0&&q.dim()==2&&q.size(1)==gate.size(1)/34*36&&q.size(0)>0&&q.size(0)<=512&&a.dim()==2&&a.size(0)==q.size(0)&&a.size(1)==gate.size(0)&&a.sizes()==b.sizes(),"Invalid shared GU geometry");
    for(const auto* in:{&gate,&up,&q})TORCH_CHECK(!overlaps(a,*in)&&!overlaps(b,*in),"Shared GU output alias");
    TORCH_CHECK(!overlaps(a,b),"Shared GU outputs alias");
    c10::cuda::CUDAGuard guard(dev);auto st=c10::cuda::getCurrentCUDAStream(gate.get_device());
    int rows=gate.size(0),cols=gate.size(1)/34*32,t=q.size(0);
    #define PAIR(T) shared_gu_pair<T><<<dim3((rows+3)/4,(t+T-1)/T),128,0,st.stream()>>>(gate.data_ptr<uint8_t>(),up.data_ptr<uint8_t>(),q.data_ptr<uint8_t>(),a.data_ptr<float>(),b.data_ptr<float>(),rows,cols,t)
    if(t==1){PAIR(1);}else if(t<=8){PAIR(8);}else{PAIR(4);}
    #undef PAIR
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Ada-compatible tensor-core projection for Q8_0 x Q8_1.
// One warp computes a 16x16 tile; each K32 group has independent scales.
// Codes are exact in FP16 and integer dot sums are exact in FP32.
// No expanded weight matrix, and no scratch outside the CTA.
__global__ void dense_q8_tc(const uint8_t* raw,const uint8_t* q,float* out,
                             int rows,int cols,int tokens) {
    using namespace nvcuda;
    const int lane=threadIdx.x, r0=blockIdx.x*16,t0=blockIdx.y*16;
    const int ng=cols/32;
    __shared__ __align__(32) half aw[16*32], ax[16*32];
    __shared__ __align__(32) float dots[16*16], scales_w[16],scales_x[16];
    float acc[8]={};
    for(int g=0;g<ng;++g){
        for(int i=lane;i<16*32;i+=32){
            int r=i/32,c=i%32;
            const uint8_t* w=r0+r<rows?raw+(int64_t(r0+r)*ng+g)*34:nullptr;
            const uint8_t* x=t0+r<tokens?q+(int64_t(t0+r)*ng+g)*36:nullptr;
            aw[i]=__int2half_rn(w?int(int8_t(w[c+2])):0);
            ax[i]=__int2half_rn(x?int(int8_t(x[c+4])):0);
        }
        if(lane<16){
            scales_w[lane]=r0+lane<rows?half_at(raw+(int64_t(r0+lane)*ng+g)*34):0.f;
            scales_x[lane]=t0+lane<tokens?half_at(q+(int64_t(t0+lane)*ng+g)*36):0.f;
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
        wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
        wmma::fragment<wmma::accumulator,16,16,16,float> c;
        wmma::fill_fragment(c,0.f);
        #pragma unroll
        for(int k=0;k<32;k+=16){
            wmma::load_matrix_sync(a,aw+k,32);
            wmma::load_matrix_sync(b,ax+k,32);
            wmma::mma_sync(c,a,b,c);
        }
        wmma::store_matrix_sync(dots,c,16,wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for(int j=0;j<8;++j){
            int i=lane+j*32;
            acc[j]+=dots[i]*scales_w[i/16]*scales_x[i%16];
        }
        __syncwarp();
    }
    #pragma unroll
    for(int j=0;j<8;++j){
        int i=lane+j*32,r=r0+i/16,t=t0+i%16;
        if(r<rows&&t<tokens)out[int64_t(t)*rows+r]=acc[j];
    }
}
void dense_q8_tc_cuda(const at::Tensor& raw,const at::Tensor& q,at::Tensor out) {
    auto dev=raw.device();check(raw,dev,at::kByte);check(q,dev,at::kByte);check(out,dev,at::kFloat);
    TORCH_CHECK(raw.dim()==2&&q.dim()==2&&out.dim()==2&&raw.size(1)%34==0&&q.size(1)%36==0&&raw.size(1)/34==q.size(1)/36&&raw.size(0)>0&&q.size(0)>=2&&q.size(0)<=512&&out.size(0)==q.size(0)&&out.size(1)==raw.size(0),"Invalid Q8 tensor-core geometry");
    TORCH_CHECK(!overlaps(out,raw)&&!overlaps(out,q),"Q8 tensor-core output overlap");
    c10::cuda::CUDAGuard guard(dev);
    auto stream=c10::cuda::getCurrentCUDAStream(raw.get_device());
    dense_q8_tc<<<dim3((raw.size(0)+15)/16,(q.size(0)+15)/16),32,0,stream.stream()>>>(raw.data_ptr<uint8_t>(),q.data_ptr<uint8_t>(),out.data_ptr<float>(),int(raw.size(0)),int(raw.size(1)/34*32),int(q.size(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dense32_out_cuda(const at::Tensor& raw,const at::Tensor& x,at::Tensor out,
                      const c10::optional<at::Tensor>& q,int64_t fmt,int64_t tile) {
    const auto dev=raw.device();
    check(raw,dev,at::kByte);check(x,dev,at::kFloat);check(out,dev,at::kFloat);
    TORCH_CHECK(fmt>=0&&fmt<=2&&(tile==1||tile==2||tile==4||tile==8),"Invalid dense32 format/tile");
    TORCH_CHECK(raw.dim()==2&&x.dim()==2&&out.dim()==2,"Invalid dense32 dimensions");
    const int64_t r=raw.size(0),t=x.size(0),c=x.size(1),b=fmt==0?34:18;
    TORCH_CHECK(r>0&&t>0&&c>0&&c%32==0&&raw.size(1)==c/32*b&&out.size(0)==t&&out.size(1)==r,
                "Invalid dense32 geometry");
    TORCH_CHECK(!overlaps(out,raw)&&!overlaps(out,x),"dense32 output overlaps input");
    if(q.has_value()) {
        check(*q,dev,at::kByte);
        TORCH_CHECK(q->dim()==2&&q->size(0)==t&&q->size(1)==c/32*36,"Invalid dense32 Q8_1 geometry");
        TORCH_CHECK(!overlaps(out,*q),"dense32 output overlaps Q8_1");
    }
    const c10::cuda::CUDAGuard guard(dev);
    const auto* prop=at::cuda::getDeviceProperties(raw.get_device());
    TORCH_CHECK(prop->major==8&&prop->minor==9,"SM89 required");
    const auto stream=c10::cuda::getCurrentCUDAStream(raw.get_device()).stream();
    unsigned n=static_cast<unsigned>(std::min<int64_t>(65535,1+(r*((t+tile-1)/tile)-1)/4));
    #define ARGS raw.data_ptr<uint8_t>(),x.data_ptr<float>(),q.has_value()?q->data_ptr<uint8_t>():nullptr,out.data_ptr<float>(),r,c,t
    #define D32(F,B,Q) if(tile==1){dense32_kernel<F,B,Q><<<n,128,0,stream>>>(ARGS);}else if(tile==2){dense32_tiled_kernel<F,B,Q,2><<<n,128,0,stream>>>(ARGS);}else if(tile==4){dense32_tiled_kernel<F,B,Q,4><<<n,128,0,stream>>>(ARGS);}else{dense32_tiled_kernel<F,B,Q,8><<<n,128,0,stream>>>(ARGS);}
    #define D32_RUN(Q) if(fmt==0){D32(0,34,Q);}else if(fmt==1){D32(1,18,Q);}else{D32(2,18,Q);}
    if(q.has_value()){D32_RUN(true)}else{D32_RUN(false)}
    #undef D32_RUN
    #undef D32
    #undef ARGS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}
TORCH_LIBRARY_FRAGMENT(strata_kitchen,m) {
    m.def("dense_q8_tc_out(Tensor raw, Tensor q, Tensor(a!) out) -> ()");
    m.def("dense_i8_exact_out(Tensor raw, Tensor q, Tensor(a!) out) -> ()");
    m.def("dense_q8_planes_out(Tensor raw, Tensor x, Tensor(a!) out, Tensor? q, int tile=1, bool mma=False) -> ()");
    m.def("shared_gu_pair_out(Tensor gate, Tensor up, Tensor q, Tensor(a!) a, Tensor(b!) b) -> ()");
    m.def("dense32_out(Tensor raw, Tensor x, Tensor(a!) out, Tensor? q, int fmt, int tile=1) -> ()");
    m.def("packed_gemv_out(Tensor raw, Tensor x, Tensor(a!) out, int format) -> ()");
    m.def("q81_out(Tensor x, Tensor(a!) q) -> ()");
    m.def("packed_q81_moe_out(Tensor raw, Tensor x, Tensor ids, Tensor scores, Tensor(a!) plan, Tensor(b!) mid, Tensor(c!) parts, Tensor(d!) out, Tensor(e!) xq, Tensor(f!) hq, int gu_fmt, int down_fmt, int tile, bool group32=False, int fused_subwarp=0, bool tiled=False, bool prequantized=False) -> ()");
    m.def("packed_grouped_moe_out(Tensor raw, Tensor x, Tensor ids, Tensor scores, Tensor(a!) plan, Tensor(b!) mid, Tensor(c!) parts, Tensor(d!) out, int gu_fmt, int down_fmt, int tile, bool tiled=False) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen,CUDA,m) {
    m.impl("packed_gemv_out",&packed_gemv_out_cuda);
    m.impl("dense_q8_tc_out",&dense_q8_tc_cuda);
    m.impl("dense_i8_exact_out",&dense_i8_exact_cuda);
    m.impl("dense_q8_planes_out",&q8_planes_cuda);
    m.impl("shared_gu_pair_out",&shared_gu_pair_cuda);
    m.impl("dense32_out",&dense32_out_cuda);
    m.impl("packed_grouped_moe_out",&packed_grouped_moe_out_cuda);
    m.impl("q81_out",&q81_out_cuda);
    m.impl("packed_q81_moe_out",&packed_q81_moe_out_cuda);
}
