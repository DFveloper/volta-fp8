#!/usr/bin/env bash
set -euo pipefail

mkdir -p opt_results

for KU in 2 4 8 16; do
for PF in 0 1; do
for SW in 0 1; do

    TAG="ku${KU}_pf${PF}_sw${SW}"

    echo "===== ${TAG} ====="

    nvcc -O3 -std=c++17 -lineinfo \
        -arch=sm_70 -Xptxas=-v \
        -DBM=64 -DBN=128 -DBK=64 \
        -DWM=2 -DWN=2 \
        -DKU=$KU \
        -DPREFETCH=$PF \
        -DSWIZZLE=$SW \
        bench_opt.cu -o bench_opt \
        > "opt_results/${TAG}.build" 2>&1 || continue

    ./bench_opt 1024 4096 4096 50 \
        > "opt_results/${TAG}.log" 2>&1 || continue

    grep -E 'occupancy|PASS|TFLOPS|throughput' \
        "opt_results/${TAG}.log"

done
done
done

python3 - <<'PY'
import glob
import re
from pathlib import Path

results = []

for p in glob.glob("opt_results/*.log"):
    s = Path(p).read_text()

    if "GEMM correctness: PASS" not in s:
        continue

    a = re.search(
        r"Fused FP8\s*:.*?\|\s*([\d.]+)", s)
    b = re.search(
        r"Actual FP16\s*:.*?\|\s*([\d.]+)", s)

    if not a or not b:
        continue

    fp8, fp16 = float(a[1]), float(b[1])

    build = Path(p).with_suffix(".build").read_text()

    reg = re.search(
        r"Function properties for _Z4gemmILi0.*?"
        r"Used (\d+) registers",
        build, re.S
    )

    results.append((
        fp8, fp16, fp8/fp16,
        reg[1] if reg else "?",
        Path(p).stem
    ))

print()
print(f"{'FP8 TF':>10} {'FP16 TF':>10} "
      f"{'Ratio':>10} {'REG':>5} Config")

for a,b,r,reg,p in sorted(results, reverse=True):
    print(f"{a:10.3f} {b:10.3f} "
          f"{r:9.2%} {reg:>5} {p}")
PY
