#!/usr/bin/env bash
set -euo pipefail

mkdir -p vec8_results

for SHAPE in \
    "32 64 32 2 2" \
    "64 64 32 2 2" \
    "64 64 64 2 2" \
    "64 128 32 2 2" \
    "64 128 64 2 2" \
    "64 64 32 4 1" \
    "128 64 32 4 2"
do

read -r BM BN BK WM WN <<< "$SHAPE"

for STAGE in 0 1; do
for KU in 1 2 4 8; do

    TAG="${BM}_${BN}_${BK}_${WM}_${WN}_s${STAGE}_u${KU}"
    D="vec8_results/$TAG"
    mkdir -p "$D"

    echo "===== $TAG ====="

    nvcc -O3 -std=c++17 -arch=sm_70 \
        -lineinfo -Xptxas=-v \
        -DBM=$BM -DBN=$BN -DBK=$BK \
        -DWM=$WM -DWN=$WN \
        -DSTAGE=$STAGE -DKU=$KU \
        bench_vec8.cu -o "$D/bench" \
        > "$D/build.log" 2>&1 || continue

    "$D/bench" 24 96 84 3 \
        > "$D/check.log" 2>&1 || continue

    for M in 1024 4096; do

        "$D/bench" "$M" 4096 4096 40 \
            > "$D/m${M}.log" 2>&1 || continue

        grep -E 'resident|TFLOPS|throughput' \
            "$D/m${M}.log"

    done

done
done
done

python3 - <<'PY'
from pathlib import Path
import re

for M in (1024,4096):
    for stage in (0,1):
        rows = []

        for p in Path("vec8_results").glob(
            f"*/m{M}.log"
        ):
            s = p.read_text()

            if f"_s{stage}_" not in p.parent.name:
                continue

            if "GEMM correctness: PASS" not in s:
                continue

            a = re.search(
                r"Fused FP8\s*:.*?\|\s*([\d.]+)",s)

            b = re.search(
                r"Actual FP16\s*:.*?\|\s*([\d.]+)",s)

            if not a or not b:
                continue

            a,b = float(a[1]),float(b[1])

            build = (p.parent/"build.log").read_text()

            reg = re.search(
                r"Function properties for _Z4gemmILi0.*?"
                r"Used (\d+) registers",build,re.S)

            occ = re.search(
                r"FP8 resident CTA: (\d+)",s)

            rows.append((
                a,b,a/b,
                reg[1] if reg else "?",
                occ[1] if occ else "?",
                p.parent.name
            ))

        print(f"\n===== M={M} STAGE={stage} =====")

        print(f"{'FP8 TF':>10} {'FP16 TF':>10} "
              f"{'Ratio':>10} {'REG':>5} {'CTA':>5} Config")

        for a,b,r,reg,occ,p in sorted(
            rows,reverse=True
        )[:10]:
            print(f"{a:10.3f} {b:10.3f} "
                  f"{r:9.2%} {reg:>5} {occ:>5} {p}")
PY
