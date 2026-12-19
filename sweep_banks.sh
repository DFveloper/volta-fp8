#!/usr/bin/env bash
set -euo pipefail

mkdir -p bank_results

for BN in 64 128; do
for STAGE in 0 1; do
for BSW in 0 1 2; do

    TAG="n${BN}_s${STAGE}_sw${BSW}"
    D="bank_results/$TAG"
    mkdir -p "$D"

    echo "===== $TAG ====="

    nvcc -O3 -std=c++17 -arch=sm_70 \
        -lineinfo -Xptxas=-v \
        -DBM=64 -DBN=$BN -DBK=32 \
        -DWM=2 -DWN=2 \
        -DSTAGE=$STAGE -DKU=4 \
        -DBSW=$BSW \
        bench_banks.cu -o "$D/bench" \
        > "$D/build.log" 2>&1 || continue

    "$D/bench" 24 96 84 3 \
        > "$D/check.log" 2>&1 || continue

    for M in 1024 4096; do
    for REP in 1 2 3; do

        "$D/bench" "$M" 4096 4096 50 \
            > "$D/m${M}_r${REP}.log" 2>&1 || continue

        grep -E 'TFLOPS|throughput' \
            "$D/m${M}_r${REP}.log"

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

    for d in Path("bank_results").iterdir():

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
                    rf"{name}\s*:.*?\|\s*([\d.]+)",s
                )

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
            r"Used (\d+) registers", build,re.S
        )

        fp8 = median(a)
        fp16 = median(b)
        emb = median(e)

        rows.append((
            fp8,fp16,emb,
            fp8/fp16,
            reg[1] if reg else "?",
            d.name
        ))

    print(f"\n===== M={M} =====")

    print(
        f"{'FP8 TF':>9} {'FP16 TF':>9} "
        f"{'EMBED TF':>9} {'Ratio':>9} "
        f"{'REG':>5} Config"
    )

    for a,b,e,r,reg,d in sorted(rows,reverse=True):
        print(
            f"{a:9.3f} {b:9.3f} "
            f"{e:9.3f} {r:8.2%} "
            f"{reg:>5} {d}"
        )
PY
