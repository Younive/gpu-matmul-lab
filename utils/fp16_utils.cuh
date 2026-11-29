
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>

namespace cuda_utils {

// ============================================================
// FP32 -> FP16 conversion kernel
// ============================================================

template<int BLOCK_SIZE = 256>
__global__ void fp32_to_fp16_kernel(
    const float* src,
    __half* dst,
    size_t n
) {
    size_t idx =
        static_cast<size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    size_t stride =
        static_cast<size_t>(blockDim.x) * gridDim.x;

    // Grid-stride loop.
    for (; idx < n; idx += stride) {
        dst[idx] = __float2half_rn(src[idx]);
    }
}


// ============================================================
// Host utility function
// Converts device FP32 array to device FP16 array.
//
// Returns cudaError_t.
// Conversion is asynchronous with respect to the host.
// ============================================================

inline cudaError_t fp32_to_fp16(
    const float* d_src,
    __half* d_dst,
    size_t n,
    cudaStream_t stream = nullptr
) {
    if (n == 0) {
        return cudaSuccess;
    }

    if (d_src == nullptr || d_dst == nullptr) {
        return cudaErrorInvalidDevicePointer;
    }

    constexpr int BLOCK_SIZE = 256;
    constexpr size_t MAX_BLOCKS = 65535;

    size_t blocks_needed =
        n / BLOCK_SIZE + (n % BLOCK_SIZE != 0);

    unsigned int blocks = static_cast<unsigned int>(
        blocks_needed < MAX_BLOCKS
            ? blocks_needed
            : MAX_BLOCKS
    );

    fp32_to_fp16_kernel<BLOCK_SIZE>
        <<<blocks, BLOCK_SIZE, 0, stream>>>(
            d_src,
            d_dst,
            n
        );

    return cudaGetLastError();
}

} // namespace cuda_utils
