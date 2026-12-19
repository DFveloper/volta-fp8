#!/usr/bin/env bash
set -euo pipefail

mkdir -p hybrid_results

for BN in 64 128; do
for SA in 0 1; do
for SB in 0 1; do
for P8 in 0 1; do
for SW in 0 1; do

    TAG="n${BN}_a${SA}_b${SB}_p${P8}_sw${SW}"
    D="hybrid_results/$TAG"

    mkdir -p "$D"

    echo "===== $TAG ====="

    nvcc -O3 -std=c++17 -arch=sm_70 \
        -lineinfo -Xptxas=-v \
        -DBM=64 -DBN=$BN -DBK=32 \
        -DWM=2 -DWN=2 -DKU=4 \
        -DSTAGE_A=$SA -DSTAGE_B=$SB \
        -DPACK8=$P8 -DBSW=$SW \
        bench_hybrid.cu -o "$D/bench" \
        > "$D/build.log" 2>&1 || continue

    "$D/bench" 24 96 84 3 \
        > "$D/check.log" 2>&1 || continue

    for M in 1024 4096; do
    for REP in 1 2 3; do

        "$D/bench" "$M" 4096 4096 50 \
            > "$D/m${M}_r${REP}.log" 2>&1 \
            || continue

        grep -E 'TFLOPS|throughput' \
            "$D/m${M}_r${REP}.log"

    done
    done

done
done
done
done
done

python3 - <<'PY'
from pathlib import Path
from statistics import median
import re

for M in (1024,4096):
    rows = []

    for d in Path("hybrid_results").iterdir():
        if not d.is_dir():
            continue

        a,b,e = [],[],[]

        for p in d.glob(f"m{M}_r*.log"):
            s = p.read_text()

            if "GEMM correctness: PASS" not in s:
                continue

            vals = []

            for name in (
                "Fused FP8",
                "Actual FP16",
                "Embedded FP16"
            ):
                m = re.search(
                    rf"{name}\s*:.*?\|\s*([\d.]+)",s)

                if m:
                    vals.append(float(m[1]))

            if len(vals) == 3:
                a.append(vals[0])
                b.append(vals[1])
                e.append(vals[2])

        if len(a) != 3:
            continue

        build = (d/"build.log").read_text()

        reg = re.search(
            r"Function properties for _Z4gemmILi0.*?"
            r"Used (\d+) registers",build,re.S)

        a,b,e = median(a),median(b),median(e)

        rows.append((
            a,b,e,a/b,
            reg[1] if reg else "?",
            d.name
        ))

    print(f"\n===== M={M} =====")

    print(f"{'FP8 TF':>9} {'FP16 TF':>9} "
          f"{'EMBED TF':>9} {'Ratio':>9} "
          f"{'REG':>5} Config")

    for a,b,e,r,reg,d in sorted(
        rows,reverse=True
    ):
        print(f"{a:9.3f} {b:9.3f} {e:9.3f} "
              f"{r:8.2%} {reg:>5} {d}")
PY
