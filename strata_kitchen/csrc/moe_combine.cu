// Strata-derived ordered weighted expert reduction. See third_party/NOTICE.md.
// Adapted from native_moe.cu at Strata 68d642db54d4e41054f74ff09d9d173dbcaa446d.
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2023-2026 The ggml authors
// Distributed under the MIT license; full notice in third_party/STRATA-MIT.txt.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <optional>

namespace {
__global__ void combine(const float* parts, const float* weights,
                        const float* shared, float* out,
                        int64_t total, int64_t k, int64_t h) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int64_t t = i / h;
        const int64_t col = i - t * h;
        const float* p = parts + t * k * h + col;
        const float* w = weights + t * k;
        float sum = __fmul_rn(p[0], w[0]);
        for (int64_t e = 1; e < k; ++e)
            sum = __fmaf_rn(p[e * h], w[e], sum);
        if (shared) sum = __fadd_rn(sum, shared[i]);
        out[i] = sum;
    }
}

void check_tensor(const at::Tensor& t, const at::Device& device) {
    TORCH_CHECK(t.defined() && t.device() == device && t.is_cuda(),
                "Expected tensors on the same CUDA device");
    TORCH_CHECK(t.layout() == at::kStrided && t.scalar_type() == at::kFloat &&
                t.is_contiguous() && !t.is_neg() && !t.is_conj(),
                "Expected contiguous ordinary FP32 tensors");
    TORCH_CHECK(!t.requires_grad(), "Inference only");
}

bool overlaps(const at::Tensor& a, const at::Tensor& b) {
    const auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return pa <= pb ? pb - pa < a.nbytes() : pa - pb < b.nbytes();
}

void moe_combine_out_cuda(const at::Tensor& parts, const at::Tensor& weights,
                          const std::optional<at::Tensor>& shared, at::Tensor out) {
    const auto device = parts.device();
    check_tensor(parts, device);
    check_tensor(weights, device);
    check_tensor(out, device);
    if (shared) check_tensor(*shared, device);
    TORCH_CHECK(parts.dim() == 3, "parts must be [tokens, experts, hidden]");
    const auto t = parts.size(0), k = parts.size(1), h = parts.size(2);
    TORCH_CHECK(t > 0 && k >= 1 && k <= 15 && h > 0, "Invalid geometry");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == t && weights.size(1) == k,
                "Incorrect weights shape");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == t && out.size(1) == h,
                "Incorrect out shape");
    TORCH_CHECK(!shared || shared->sizes() == out.sizes(), "Incorrect shared shape");
    TORCH_CHECK(!overlaps(out, parts) && !overlaps(out, weights) &&
                (!shared || !overlaps(out, *shared)), "out overlaps input");
    const c10::cuda::CUDAGuard guard(device);
    const auto* prop = at::cuda::getDeviceProperties(parts.get_device());
    TORCH_CHECK(prop->major == 8 && prop->minor == 9, "Phase 1 supports SM89 only");
    const auto stream = c10::cuda::getCurrentCUDAStream(parts.get_device());
    const int64_t total = out.numel();
    constexpr int threads = 256;
    const auto blocks = static_cast<unsigned>(std::min<int64_t>(
        65535, 1 + (total - 1) / threads));
    combine<<<blocks, threads, 0, stream.stream()>>>(
        parts.data_ptr<float>(), weights.data_ptr<float>(),
        shared ? shared->data_ptr<float>() : nullptr, out.data_ptr<float>(),
        total, k, h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(strata_kitchen, m) {
    m.def("moe_combine_out(Tensor parts, Tensor weights, Tensor? shared, Tensor(a!) out) -> ()");
}
TORCH_LIBRARY_IMPL(strata_kitchen, CUDA, m) {
    m.impl("moe_combine_out", &moe_combine_out_cuda);
}
