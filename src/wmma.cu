#include <mma.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

#include "../utils/cuda_utils.cuh"

// WMMA namespace alias.
namespace wmma = nvcuda::wmma;

// WMMA tile configuration.
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
constexpr int WARP_SIZE = 32;


// ============================================================
// WMMA GEMM kernel
// Each CUDA block contains one warp.
// Each warp computes one 16x16 output tile.
// ============================================================

__global__ void wmma_gemm_kernel(
    const half* A,
    const half* B,
    float* C,
    int M,
    int N,
    int K,
    int lda,
    int ldb,
    int ldc
) {
    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x / WARP_SIZE;

    int tiles_n = N / WMMA_N;
    int total_tiles = (M / WMMA_M) * tiles_n;

    // Each warp gets a different output tile.
    int tile_id =
        blockIdx.x * WARPS_PER_BLOCK + warp_id;

    if (tile_id >= total_tiles) {
        return;
    }

    int tile_row = tile_id / tiles_n;
    int tile_col = tile_id % tiles_n;

    int row = tile_row * WMMA_M;
    int col = tile_col * WMMA_N;

    // Declare matrix fragments.
    wmma::fragment<
        wmma::matrix_a,
        WMMA_M, WMMA_N, WMMA_K,
        half,
        wmma::row_major
    > a_frag;

    wmma::fragment<
        wmma::matrix_b,
        WMMA_M, WMMA_N, WMMA_K,
        half,
        wmma::row_major
    > b_frag;

    wmma::fragment<
        wmma::accumulator,
        WMMA_M, WMMA_N, WMMA_K,
        float
    > acc_frag;

    // Initialize accumulator.
    wmma::fill_fragment(acc_frag, 0.0f);

    // Iterate over K dimension.
    for (int k = 0; k < K; k += WMMA_K) {

        // Load A: 16x16 tile.
        wmma::load_matrix_sync(
            a_frag,
            A + row * lda + k,
            lda
        );

        // Load B: 16x16 tile.
        wmma::load_matrix_sync(
            b_frag,
            B + k * ldb + col,
            ldb
        );

        // Tensor Core matrix multiplication:
        // acc = A * B + acc
        wmma::mma_sync(
            acc_frag,
            a_frag,
            b_frag,
            acc_frag
        );
    }

    // Store 16x16 output tile.
    wmma::store_matrix_sync(
        C + row * ldc + col,
        acc_frag,
        ldc,
        wmma::mem_row_major
    );
}

// Host launcher: fixed WMMA 16x16x16 configuration
void launch_wmma(
    const half* A,
    const half* B,
    float* C,
    int M,
    int N,
    int K,
    int lda,
    int ldb,
    int ldc
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int WARP_SIZE = 32;
    int total_tiles = (M / 16) * (N / 16);

    dim3 block(WARP_SIZE * WARPS_PER_BLOCK);

    dim3 grid((total_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

    wmma_gemm_kernel<<<grid, block>>>(
        A, B, C,
        M, N, K,
        lda, ldb, ldc
    );

    CUDA_CHECK(cudaGetLastError());
}


// Public launcher: runtime configuration
void wmma_launcher(
    const half* A,
    const half* B,
    float* C,
    int M,
    int N,
    int K,
    int lda,
    int ldb,
    int ldc,
    int TILE,
    int WARP_SIZE
) {
    if (TILE != 16) {
        throw std::invalid_argument(
            "Only WMMA 16x16x16 is supported"
        );
    }

    if (WARP_SIZE != 32) {
        throw std::invalid_argument(
            "WARP_SIZE must be 32"
        );
    }

    if (M % 16 != 0 ||
        N % 16 != 0 ||
        K % 16 != 0) {
        throw std::invalid_argument(
            "M, N, K must be divisible by 16"
        );
    }

    launch_wmma(
        A, B, C,
        M, N, K,
        lda, ldb, ldc
    );
}