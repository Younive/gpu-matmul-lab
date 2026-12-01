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

#### $$ C_{ij} = \sum_{k=0}^{K-1} A_{ik}B_{kj} $$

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

#### regtile_matmul

Characteristics:

- Shared-memory input tiles.

- Multiple output accumulators per thread.

- Reduced redundant memory operations.

- Better reuse of loaded matrix elements.

### 3.4 Warp Matrix Multiplication Accumulation (WMMA) (direct global memory)

This implementation explores warp-level data sharing using CUDA warp shuffle instructions.

Each warp distributes work across multiple output rows, and each lane calculates output elements using register accumulators.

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
| Naive | 8.188661 | 262.251 |
| Shared-Memory Tiled | 7.248800 | 296.254 | 
| Register Tiled | 2.826918 | 759.655 |
| WMMA | 3.605 | 595.769 | 

These values represent a benchmark snapshot. More repeated measurements and median-based results will be collected before establishing final performance claims.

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

### Profiling results:

| Metric | Result |
| :--- | ---: |
| Threads per block | 1024 threads |
| Registers per thread | 37 registers | 
| Shared memory per block | 8.19 KB (static) |
| Achieved occupancy | 66.92% | 
| Active warps per SM | 32.12 warps |
| SM throughput | 58.12% |
| Memory throughput | 74.62% |
| L1/TEX throughput | 59.20% |
| DRAM throughput | 74.62% |

### Observations:

Observations:
- The kernel uses 1,024 threads per block, with 37 registers per thread and 8.19 KB of static shared memory per block.
- The achieved occupancy is 66.92%, with approximately 32 active warps per SM.
- Memory throughput and DRAM throughput both reach 74.62%, while SM throughput reaches 58.12%.
- L1/TEX cache throughput reaches 59.20%.
- Nsight Compute identifies memory utilization as higher than compute utilization, suggesting that memory operations are a significant performance bottleneck.
- The profiler reports shared-memory bank conflicts affecting 13.51% of shared-store wavefronts.

### Analysis:

The tiled matrix multiplication kernel achieves 66.92% occupancy, indicating that approximately two-thirds of the GPU's theoretical warp capacity is being utilized. However, its performance is limited by both memory access efficiency and insufficient instruction scheduling.

Memory throughput and DRAM throughput reach 74.62%, compared with SM throughput of 58.12%. This indicates that the kernel relies heavily on memory operations rather than fully utilizing the GPU's computational resources. The profiler also reports that the kernel achieves only 5% of the GPU's peak FP32 performance.

To improve performance, shared-memory access patterns should be optimized to reduce bank conflicts. Increasing data reuse, improving memory coalescing, and using techniques such as loop unrolling and instruction pipelining could also help reduce memory stalls and improve instruction scheduling.

### 6.2 Register-Tiled Kernel

### Profiling results:

| Metric | Result |
| :--- | ---: |
| Threads per block | 256 threads |
| Registers per thread | 40 registers | 
| Shared memory per block | 8.19 KB (static) |
| Achieved occupancy | 95.84% | 
| Active warps per SM | 46 warps |
| SM throughput | 74.41% |
| Memory throughput | 82.36% |
| L1/TEX throughput | 74.86% |
| DRAM throughput | 82.36% |

### Observations:

- The register-tiled matrix multiplication kernel uses 256 threads per block, with 40 registers per thread and 8.19 KB of static shared memory per block.

- Achieved occupancy is 95.84%, with approximately 46 active warps per SM, indicating very high GPU occupancy.

- Memory and DRAM throughput both reach 82.36%, while SM throughput reaches 74.41%.

- L1/TEX cache throughput reaches 74.86%, indicating substantial cache activity.

- The profiler identifies uncoalesced global memory accesses, resulting in 50% excessive memory sectors.

- Shared-memory bank conflicts account for 50% of shared-store wavefronts.

This kernel achieves a good balance between shared-memory reuse, register usage, and available parallelism.

### Analysis:

The register-tiled matrix multiplication kernel achieves a high occupancy of 95.84%, meaning that it utilizes nearly all of the theoretical warp capacity of the GPU. This indicates that register and shared memory resource usage does not significantly limit occupancy.

However, despite its high occupancy, the kernel still experiences memory access inefficiencies. Memory and DRAM throughput reach 82.36%, which is higher than SM throughput at 74.41%. This suggests that memory operations are a major factor affecting kernel performance.

The profiler also identifies uncoalesced global memory accesses, resulting in 50% excessive memory sectors. Additionally, shared-memory bank conflicts affect 50% of shared-store wavefronts, reducing memory access efficiency.

Another performance limitation is memory latency. Approximately 61.8% of the average warp instruction issue interval is spent waiting for L1TEX memory dependencies. Furthermore, only 0.85 warps per scheduler are eligible to execute instructions on average, despite having 11.39 active warps per scheduler. This indicates that many active warps are stalled and unable to execute instructions.

To improve performance, global memory accesses should be optimized to achieve better memory coalescing. Shared-memory layouts can also be modified using techniques such as padding or changing access patterns to reduce bank conflicts. Additionally, loop unrolling, instruction-level parallelism, and pipelining may help hide memory latency and improve GPU utilization.

### 6.3 WMMA Kernel (direct global memory)

### Profiling results:

| Metric | Result |
| :--- | ---: |
| Threads per block | 128 |
| Registers per thread | 40 | 
| Shared memory per block | 0 B|
| Achieved occupancy | 88.31%| 
| Active warps per SM | 9.99 warps/scheduler |
| SM throughput | 30.45% (Compute throughput) |
| Memory throughput | 86.30% |
| L1/TEX throughput | 89.47% |
| DRAM throughput | 68.00% |

### Scheduler statistics:

| Metric | Result |
| :--- | ---: |
| Active warps per scheduler | 9.99 |
| Eligible warps per scheduler | 0.13 | 
| One or more eligible | 8.57% of cycles |
| No eligible | 91.43% of cycles| 
| Warp cycles per issued instruction | 116.6 cycles |

### Observations:

- Each thread block contains 128 threads, equivalent to four warps.

- The kernel uses 40 registers per thread and no shared memory.

- Achieved occupancy is relatively high at 88.31%, with approximately 9.99 active warps per scheduler.

- Despite the high occupancy, only 0.13 eligible warps per scheduler are available on average. The scheduler has no eligible warp to issue in 91.43% of cycles.

- L1/TEX throughput is high at 89.47%, while compute throughput is only 30.45%.

- The L1/TEX scoreboard stall accounts for approximately 100.6 cycles, or 86.2% of the 116.6 cycles between issued instructions.

- Global load transactions are inefficient: the profiling data reports approximately 50% excessive sectors, indicating that only about half of the transferred sector capacity is utilized.

### Analysis

The WMMA kernel achieves relatively high occupancy, but this does not translate into high compute utilization. The scheduler statistics show that the GPU frequently has no eligible warp to issue, suggesting that the kernel is spending substantial time waiting for data rather than performing Tensor Core computations.

The main bottleneck appears to be global-memory operand loading. L1/TEX throughput is relatively high, and the L1/TEX scoreboard stall dominates the scheduler stall cycles. In addition, the global load instructions exhibit inefficient memory-sector utilization, resulting in more memory transactions than ideally required.

Since this kernel does not use shared memory, shared-memory bank conflicts are not a factor in this profile. The results instead point toward inefficient global-memory access and operand-loading latency as the main limitations.

### Profiling Conclusion

The WMMA kernel benefits from Tensor Core acceleration and achieves relatively high occupancy, but its performance is limited by operand-loading efficiency and memory-access latency. The low number of eligible warps and high L1/TEX scoreboard stall indicate that the GPU frequently waits for global-memory data instead of continuously executing computations.

Further optimization should therefore focus on improving global-memory access efficiency and reducing operand-loading overhead. In particular, testing alternative operand layouts, such as transposing matrix B and loading it using a column-major WMMA fragment, may help improve memory transaction efficiency.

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
