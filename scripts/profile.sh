#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 <kernel-name> <output-path>"
    echo "Example: $0 warp_optimized_async_matmul profiling/reports/warp_optimized_async_detailed"
    exit 1
fi

NAME="$1"
OUTPUT="$2"

# Create the output directory if it doesn't exist
mkdir -p "$(dirname "$OUTPUT")"

ncu \
    --set full \
    --kernel-name-base function \
    --kernel-name "regex:${NAME}" \
    --launch-skip 10 \
    --launch-count 1 \
    --import-source on \
    --force-overwrite \
    -o "$OUTPUT" \
    ./benchmarks/benchmark 1024 1024 1024