#!/usr/bin/env bash
set -euo pipefail

mkdir -p raster_results

for SHAPE in "64 128 64 2" "64 64 32 4"; do
read -r BM BN BK KU <<< "$SHAPE"

THREADS=$((32*(BM/16)*(BN/64)))

if (( THREADS == 256 )); then
    BOUNDS="0 3 4"
else
    BOUNDS="0 5 6"
fi

for G in 1 2 4 8; do
for PF in 0 1; do
for LB in $BOUNDS; do

    TAG="${BM}_${BN}_${BK}_g${G}_pf${PF}_lb${LB}"

    D="raster_results/$TAG"
    mkdir -p "$D"

    echo "===== $TAG ====="

    nvcc -O3 -std=c++17 -lineinfo \
        -arch=sm_70 -Xptxas=-v \
        -DBM=$BM -DBN=$BN -DBK=$BK \
        -DWM=2 -DWN=2 \
        -DGROUP_M=$G \
        -DGLOBAL_PF=$PF \
        -DMIN_BLOCKS=$LB \
        -DKU=$KU \
        bench_raster.cu -o "$D/bench" \
        > "$D/build.log" 2>&1 || continue

    for M in 1024 4096; do

        "$D/bench" "$M" 4096 4096 40 \
            > "$D/m${M}.log" 2>&1 || continue

        grep -E 'resident|TFLOPS|throughput' \
            "$D/m${M}.log"

    done

done
done
done
done

python3 - <<'PY'
from pathlib import Path
import re

for M in (1024, 4096):
    rows = []

    for p in Path("raster_results").glob(f"*/m{M}.log"):
        s = p.read_text()

        if "GEMM correctness: PASS" not in s:
            continue

        a = re.search(
            r"Fused FP8\s*:.*?\|\s*([\d.]+)", s)

        b = re.search(
            r"Actual FP16\s*:.*?\|\s*([\d.]+)", s)

        if not a or not b:
            continue

        a, b = float(a[1]), float(b[1])

        build = (p.parent/"build.log").read_text()

        reg = re.search(
            r"Function properties for _Z4gemmILi0.*?"
            r"Used (\d+) registers",
            build, re.S)

        occ = re.search(r"FP8 resident CTA: (\d+)", s)

        rows.append((
            a, b, a/b,
            reg[1] if reg else "?",
            occ[1] if occ else "?",
            p.parent.name
        ))

    print(f"\n===== M={M} =====")
    print(f"{'FP8 TF':>10} {'FP16 TF':>10} "
          f"{'Ratio':>10} {'REG':>5} {'CTA':>5} Config")

    for a,b,r,reg,occ,p in sorted(
        rows, reverse=True
    )[:20]:
        print(f"{a:10.3f} {b:10.3f} "
              f"{r:9.2%} {reg:>5} {occ:>5} {p}")
PY
