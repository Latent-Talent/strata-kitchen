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

template<int F> __device__ __forceinline__ float weight_at(const uint8_t* p, int g, int j) {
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
        return (d * (scale - 32)) * iq4[q];
    } else {
        const unsigned index = p[2 + g*8 + j/4] | (((p[66+g] >> (j/4)) & 1) << 8);
        const int magnitude = (iq3[index] >> (8*(j&3))) & 255;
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
    TORCH_CHECK(format>=0 && format<=2, "Invalid packed format");
    TORCH_CHECK(raw.dim()==2 && x.dim()==2 && out.dim()==2, "Invalid packed GEMV dimensions");
    const int64_t rows=raw.size(0), tokens=x.size(0), cols=x.size(1);
    const int64_t bytes = format==0 ? 144 : format==1 ? 136 : 110;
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
    else gemv<2,110><<<blocks,128,0,stream.stream()>>>(raw.data_ptr<uint8_t>(),x.data_ptr<float>(),out.data_ptr<float>(),rows,cols,tokens);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY_FRAGMENT(strata_kitchen,m) {
    m.def("packed_gemv_out(Tensor raw, Tensor x, Tensor(a!) out, int format) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen,CUDA,m) {
    m.impl("packed_gemv_out",&packed_gemv_out_cuda);
}
