#!/usr/bin/env bash
set -euo pipefail

mkdir -p results

for BM in 16 32 64 128; do
for BN in 32 64 128; do
for BK in 16 32 64; do
for WM in 1 2 4; do
for WN in 1 2; do

    (( BM % (WM*8) == 0 )) || continue
    (( BN % (WN*32) == 0 )) || continue

    THREADS=$((32*(BM/(WM*8))*(BN/(WN*32))))
    (( THREADS <= 1024 )) || continue

    SMEM=$(((BM+BN)*BK*2))
    (( SMEM <= 49152 )) || continue

    TAG="${BM}_${BN}_${BK}_${WM}_${WN}"

    echo "===== $TAG ====="

    make -B DEFS="\
-DBM=$BM -DBN=$BN -DBK=$BK -DWM=$WM -DWN=$WN" \
        > "results/${TAG}_build.log" 2>&1 || continue

    ./bench 1024 4096 4096 20 \
        > "results/${TAG}.log" 2>&1 || continue

    grep -E 'TFLOPS|throughput' "results/${TAG}.log"

done
done
done
done
done
