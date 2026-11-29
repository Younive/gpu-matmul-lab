#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 <kernel-name> <output-path> [full|scheduler]"
    exit 1
fi

NAME="$1"
OUTPUT="$2"
PROFILE_MODE="${3:-scheduler}"

echo "======================================"
echo "Compiling CUDA benchmark..."
echo "======================================"

nvcc -std=c++17 -O3 -lineinfo -arch=sm_86 \
    -ccbin /usr/bin/g++-10 \
    benchmarks/benchmark.cu \
    src/naive.cu \
    src/tiled_matmul.cu \
    src/regtile_matmul.cu \
    src/wmma.cu \
    -o benchmarks/benchmark

echo "Compilation successful!"

mkdir -p "$(dirname "$OUTPUT")"

# Select profiling configuration
NCU_OPTIONS=()

case "$PROFILE_MODE" in
    full)
        NCU_OPTIONS+=(--set full)
        ;;
    scheduler)
        NCU_OPTIONS+=(
            --section SchedulerStats
            --section WarpStateStats
            --section InstructionStats
            --section MemoryWorkloadAnalysis_Tables \
            --section SourceCounters \
            --section WarpStateStats \
        )
        ;;
    *)
        echo "Error: Invalid profiling mode '$PROFILE_MODE'"
        echo "Available modes: full, scheduler"
        exit 1
        ;;
esac

echo "======================================"
echo "Profiling kernel: $NAME"
echo "Profiling mode: $PROFILE_MODE"
echo "Output: $OUTPUT"
echo "======================================"

ncu \
    "${NCU_OPTIONS[@]}" \
    --kernel-name-base function \
    --kernel-name "regex:${NAME}" \
    --launch-skip 10 \
    --launch-count 1 \
    --import-source on \
    --force-overwrite \
    -o "$OUTPUT" \
    ./benchmarks/benchmark 1024 1024 1024

echo "======================================"
echo "Profiling completed!"
echo "======================================"

echo "======================================"
echo "Displaying profiling report..."
echo "======================================"

REPORT="$OUTPUT"

# Detect the generated report filename
if [[ -f "${OUTPUT}.ncu-rep" ]]; then
    REPORT="${OUTPUT}.ncu-rep"
elif [[ -f "${OUTPUT}.ncu-repz" ]]; then
    REPORT="${OUTPUT}.ncu-repz"
elif [[ ! -f "$REPORT" ]]; then
    echo "Error: Profiling report not found: $OUTPUT"
    exit 1
fi

ncu --import "$REPORT" --page details