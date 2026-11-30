# gpu-matmul-lab

CUDA matrix multiplication optimization experiments on NVIDIA GPUs.

This project explores GPU performance optimization through progressively more advanced CUDA matrix multiplication kernels. It investigates global memory access, shared-memory tiling, register tiling, warp-level programming, and GPU profiling.

The main goal is to understand how GPU architecture and resource utilization influence kernel performance.

## 1. Project Objectives

- Implement a baseline CUDA matrix multiplication kernel.

- Improve memory reuse using shared-memory tiling.

- Explore register tiling and per-thread output accumulation.

- Investigate warp-level data sharing and communication.

- Profile CUDA kernels using NVIDIA Nsight Compute.

- Compare custom implementations against NVIDIA cuBLAS.

## 2. Hardware and Software Environment

### Hardware

| Component |  Specification |
| :--- | ---: |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU |
| Architecture | NVIDIA Ampere |
| Compute Capability | 8.6 |
| Streaming Multiprocessors | 20 |
| Warp Size | 32 threads |
| CUDA |NVIDIA CUDA platform |

### Software

| Component | Version / Environment |
| :--- | ---: |
| Operating System | Ubuntu on WSL2 |
| CUDA Toolkit | cuda_11.5.r11.5 | 
| Host Compiler | GCC 10 |
| Nsight Compute | 2026.4| 
| NVIDIA Driver | CUDA 13.5 |

## 3. Implemented Kernels

The project currently contains four matrix multiplication implementations.

### 3.1 Naive Matrix Multiplication

Each CUDA thread computes one output element:

### $ C_{ij} = \sum_{k=0}^{K-1} A_{ik}B_{kj} $

This implementation serves as the performance baseline.

Characteristics:
- One thread calculates one output element.

- Direct global-memory access.

- No explicit shared-memory reuse.

- Simple thread-to-output mapping.

### 3.2 Shared-Memory Tiled Matrix Multiplication

This implementation divides the input matrices into smaller tiles and loads them into shared memory.

Characteristics:

- Uses shared memory to reuse matrix elements.

- Reduces repeated global-memory accesses.

- Each thread computes one output element.

- Supports boundary handling for incomplete tiles.

Tested tile sizes:

- 16 × 16
- 32 × 32

### 3.3 Register-Tiled Matrix Multiplication

This implementation assigns multiple output elements to each CUDA thread.

Each thread maintains multiple accumulators in registers, improving data reuse and reducing redundant computation.

Current best configuration:

#### regtile_matmul<32, 2, 2>

Characteristics:

- Shared-memory input tiles.

- Multiple output accumulators per thread.

- Reduced redundant memory operations.

- Better reuse of loaded matrix elements.

### 3.4 Warp Matrix Multiplication Accumulation (WMMA)

This implementation explores warp-level data sharing using CUDA warp shuffle instructions.

Each warp distributes work across multiple output rows, and each lane calculates output elements using register accumulators.

The implementation investigates:



The current implementation does not outperform register tiling. Profiling indicates that high register usage and insufficient latency hiding limit its performance.

## 4. Benchmark Methodology

### Matrix dimensions

Initial performance comparison:

#### $M = N = K = 1024$

The benchmark uses CUDA events to measure GPU execution time.

#### Measurement procedure

- Warm up each kernel before measurement.

- Execute repeated kernel launches.

- Use CUDA events to measure elapsed GPU time.

- Calculate average execution time per launch.

- Calculate floating-point throughput.
    - The number of floating-point operations is:

    $ FLOPs = 2MNK $

    - Throughput is calculated as:

    $ GFLOP/s = \frac{2MNK}{t \times 10^9} $
    
    where (t) is the average execution time in seconds.

The benchmark uses the same matrix dimensions for all implementations.

Profiling runs under Nsight Compute are excluded from normal performance comparisons because profiling introduces additional overhead.

## 5. Performance Results

Initial benchmark results

Matrix dimensions: 1024 × 1024


| Implementation | Average Time (ms) | Throughput (GFLOP/s) |
| :--- | --- | ---: |
| Naive | TBA | TBA |
| Shared-Memory Tiled | TBA | TBA | 
| Register Tiled | TBA | TBA |
| WMMA | TBA | TBA | 

These values represent a benchmark snapshot. More repeated measurements and median-based results will be collected before establishing final performance claims.

### Performance observations

#### Shared-memory tiling

The tiled implementation improves performance by approximately 1.25× compared with the naive implementation.

This demonstrates the benefit of reusing matrix elements in shared memory.

#### Register tiling

The register-tiled implementation achieves approximately 2.77× the performance of the naive implementation and 2.22× that of shared-memory tiling.

This is currently the best custom kernel.

#### Warp-level optimization (WMMA)

TBA

## 6. Nsight Compute Profiling

Nsight Compute is used to investigate kernel performance beyond execution time.

The profiling analysis focuses on:

- Launch Statistics

- Occupancy

- GPU Speed of Light

- Memory Workload Analysis

- Scheduler Statistics

- Warp State Statistics

- Instruction Statistics

### 6.1 Shared-memory Kernel

Configuration:

#### TBA

### Profiling results:

| Metric | Result |
| :--- | ---: |
| Threads per block | TBA |
| Registers per thread | TBA | 
| Shared memory per block | TBA |
| Achieved occupancy | TBA| 
| Active warps per SM | TBA |
| SM throughput | TBA |
| Memory throughput | TBA |
| L1/TEX throughput | TBA |
| DRAM throughput | TBA |

### 6.2 Register-Tiled Kernel

Configuration:

#### regtile_matmul<32, 2, 2>

### Profiling results:

| Metric | Result |
| :--- | ---: |
| Threads per block | TBA |
| Registers per thread | TBA | 
| Shared memory per block | TBA |
| Achieved occupancy | TBA| 
| Active warps per SM | TBA |
| SM throughput | TBA |
| Memory throughput | TBA |
| L1/TEX throughput | TBA |
| DRAM throughput | TBA |

### Observations:

- High achieved occupancy.

- Efficient use of SM execution resources.

- Substantial L1/TEX utilization.

- No obvious occupancy limitation from the current configuration.

This kernel achieves a good balance between shared-memory reuse, register usage, and available parallelism.

### 6.3 WMMA Kernel

Configuration:

TBA

### Profiling results:

| Metric | Result |
| :--- | ---: |
| Threads per block | TBA |
| Registers per thread | TBA | 
| Shared memory per block | TBA |
| Achieved occupancy | TBA| 
| Active warps per SM | TBA |
| SM throughput | TBA |
| Memory throughput | TBA |
| L1/TEX throughput | TBA |
| DRAM throughput | TBA |

### Scheduler statistics:

| Metric | Result |
| :--- | ---: |
| Active warps per scheduler | TBA |
| Eligible warps per scheduler | TBA | 
| One or more eligible | TBA |
| No eligible | TBA| 
| Warp cycles per issued instruction | TBA |

### Observations:

- TBA

### Analysis

TBA

### Profiling Conclusion

TBA

## 7. Future Works

#### Planned development:

- Improve benchmark reliability using repeated independent measurements and median execution times.

- Validate all kernels using non-square matrices and dimensions that are not multiples of tile sizes.

- Explore different register tile configurations.

- Investigate smaller warp sizes per block and alternative row mappings.

- Develop a hybrid shared-memory and register-tiled matrix multiplication kernel.

- Compare custom kernels against cuBLAS SGEMM.

- Investigate Tensor Core acceleration using appropriate precision modes.

- Profile different matrix dimensions to understand how performance changes with workload size.

## 8. Conclusion

This project investigates how different CUDA programming techniques affect matrix multiplication performance on an NVIDIA RTX 3050 Ti Laptop GPU.

The experiments show that register tiling currently provides the best performance among the custom implementations.

Nsight Compute profiling reveals that resource usage and warp scheduling have an important influence on performance, particularly for the experimental warp-optimized kernel.

The next development stage focuses on combining shared-memory tiling and register-level computation, improving benchmark reliability, and comparing custom implementations against highly optimized GPU libraries such as cuBLAS.