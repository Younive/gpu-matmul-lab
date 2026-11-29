
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <functional>
#include <vector>

#include "../src/matmul_kernel.cuh"
#include "../utils/cuda_utils.cuh"
#include "../utils/fp16_utils.cuh"


void benchmark(
    const std::string& name,
    const std::function<void()>& kernel_func,
    int M, int N, int K,
    int repeat = 1000
) {
    // Warmup
    for (int i = 0; i < 10; i++) {
        kernel_func();
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Timing
    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < repeat; i++) {
        kernel_func();
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(&milliseconds, start, stop)
    );

    float avg_ms = milliseconds / repeat;

    double gflops =
        (2.0 * M * N * K) /
        (avg_ms / 1000.0) / 1e9;

    printf("%s - Average execution time: %.6f ms\n",
           name.c_str(), avg_ms);

    printf("%s - GFLOP/s: %.3f\n",
           name.c_str(), gflops);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}


int main(int argc, char** argv) {

    if (argc != 4) {
        fprintf(stderr, "Usage: %s <M> <K> <N>\n", argv[0]);
        return EXIT_FAILURE;
    }

    int M = atoi(argv[1]);
    int K = atoi(argv[2]);
    int N = atoi(argv[3]);

    if (M <= 0 || N <= 0 || K <= 0) {
        fprintf(stderr, "Matrix dimensions must be positive\n");
        return EXIT_FAILURE;
    }

    // ========================================================
    // 1. Allocate and initialize CPU matrices (FP32)
    // ========================================================

    size_t size_A = static_cast<size_t>(M) * K;
    size_t size_B = static_cast<size_t>(K) * N;
    size_t size_C = static_cast<size_t>(M) * N;

    size_t bytes_A = size_A * sizeof(float);
    size_t bytes_B = size_B * sizeof(float);
    size_t bytes_C = size_C * sizeof(float);

    float* h_A = (float*)malloc(bytes_A);
    float* h_B = (float*)malloc(bytes_B);
    float* h_C = (float*)malloc(bytes_C);

    if (!h_A || !h_B || !h_C) {
        fprintf(stderr, "Host memory allocation failed\n");
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < size_A; i++)
        h_A[i] = static_cast<float>(rand()) / RAND_MAX;

    for (size_t i = 0; i < size_B; i++)
        h_B[i] = static_cast<float>(rand()) / RAND_MAX;


    // ========================================================
    // 2. Allocate GPU matrices
    // ========================================================

    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;

    // FP16 buffers for WMMA
    half *d_A_half = nullptr;
    half *d_B_half = nullptr;

    // FP32 allocations
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_A), bytes_A
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_B), bytes_B
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_C), bytes_C
    ));

    // FP16 allocations
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_A_half),
        size_A * sizeof(half)
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_B_half),
        size_B * sizeof(half)
    ));


    // ========================================================
    // 3. Copy input matrices from CPU to GPU
    // ========================================================

    CUDA_CHECK(cudaMemcpy(
        d_A, h_A, bytes_A, cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B, bytes_B, cudaMemcpyHostToDevice
    ));


    // ========================================================
    // 4. Benchmark naive matrix multiplication
    // ========================================================

    benchmark("Naive MatMul", [&]() {

        dim3 block(16, 16);

        dim3 grid(
            (N + block.x - 1) / block.x,
            (M + block.y - 1) / block.y
        );

        naive_matmul<<<grid, block>>>(
            d_A, d_B, d_C, M, N, K
        );

        CUDA_CHECK(cudaGetLastError());

    }, M, N, K);


    // ========================================================
    // 5. Benchmark tiled matrix multiplication
    // ========================================================

    benchmark("Tiled MatMul", [&]() {

        int TILE = 32;

        tiled_matmul_launcher(
            d_A, d_B, d_C,
            M, N, K, TILE
        );

    }, M, N, K);


    // ========================================================
    // 6. Benchmark register tiled matrix multiplication
    // ========================================================

    benchmark("Register Tiled MatMul", [&]() {

        int TILE = 32;
        int ROWS_PER_THREAD = 2;
        int COLS_PER_THREAD = 2;

        regtile_matmul_launcher(
            d_A, d_B, d_C,
            M, N, K,
            TILE,
            ROWS_PER_THREAD,
            COLS_PER_THREAD
        );

    }, M, N, K);


    // ========================================================
    // 7. Convert FP32 matrices to FP16 for WMMA
    // ========================================================

    if (M % 16 == 0 &&
        N % 16 == 0 &&
        K % 16 == 0) {

        printf("\nConverting FP32 matrices to FP16...\n");

        CUDA_CHECK(cuda_utils::fp32_to_fp16(
            d_A,
            d_A_half,
            size_A
        ));

        CUDA_CHECK(cuda_utils::fp32_to_fp16(
            d_B,
            d_B_half,
            size_B
        ));

        // Ensure conversion is completed before benchmarking.
        CUDA_CHECK(cudaDeviceSynchronize());


        // ====================================================
        // 8. Benchmark WMMA
        // ====================================================

        benchmark("WMMA", [&]() {

            int lda = K;
            int ldb = N;
            int ldc = N;

            int TILE = 16;
            int WARP_SIZE = 32;

            wmma_launcher(
                d_A_half,
                d_B_half,
                d_C,
                M, N, K,
                lda, ldb, ldc,
                TILE, WARP_SIZE
            );

        }, M, N, K);

    } else {

        printf(
            "\nSkipping WMMA: M, N, K must be divisible by 16\n"
        );

    }


    // ========================================================
    // 9. Free GPU memory
    // ========================================================

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    CUDA_CHECK(cudaFree(d_A_half));
    CUDA_CHECK(cudaFree(d_B_half));


    // ========================================================
    // 10. Free CPU memory
    // ========================================================

    free(h_A);
    free(h_B);
    free(h_C);

    return EXIT_SUCCESS;
}
