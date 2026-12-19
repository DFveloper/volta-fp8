from pathlib import Path
from collections import Counter
import re

def analyze(path):
    text = path.read_text()

    ins = []

    for line in text.splitlines():
        m = re.match(
            r"\s*/\*([0-9a-fA-F]+)\*/"
            r"\s+(.*?)\s*;",
            line
        )

        if m:
            addr = int(m[1],16)
            code = m[2].strip()
            ins.append((addr,code))

    candidates = []

    for i,(addr,code) in enumerate(ins):
        m = re.search(
            r"\bBRA(?:\.\w+)*\s+0x([0-9a-fA-F]+)",
            code
        )

        if not m:
            continue

        target = int(m[1],16)

        if target >= addr:
            continue

        for j in range(i-1,-1,-1):
            if ins[j][0] == target:
                loop = ins[j:i+1]
                hmma = sum(
                    "HMMA." in c for _,c in loop
                )

                if hmma:
                    candidates.append((hmma,loop))
                break

    if not candidates:
        print(path, "NO LOOP FOUND")
        return None

    _,loop = max(candidates,key=lambda x:x[0])

    ops = Counter()

    for _,code in loop:
        code = re.sub(r"^@!?P\w+\s+","",code)
        op = code.split()[0]
        ops[op] += 1

    result = {"TOTAL":len(loop)}

    for key in (
        "HMMA","R2P","P2R","LEA",
        "IMAD","IMAD.WIDE","IADD3",
        "SHF","LOP3","ISETP",
        "LDG","LDS","STS","BAR"
    ):
        result[key] = sum(
            n for op,n in ops.items()
            if op == key or op.startswith(key+".")
        )

    path.with_name("mainloop.sass").write_text(
        "\n".join(
            f"{addr:04x}: {code}"
            for addr,code in loop
        )+"\n"
    )

    return result

for kind in ("coop","packed"):
    for mode in range(4):

        cfg=f"{kind}_{mode}"

        a=Path("r2p_results")/cfg/"kernel.sass"
        b=Path("addr_results")/cfg/"kernel.sass"

        if not a.exists() or not b.exists():
            continue

        x,y=analyze(a),analyze(b)

        if x is None or y is None:
            continue

        print(f"\n===== {cfg} =====")
        print(f"{'OP':12} {'OLD':>6} {'NEW':>6} {'DIFF':>6}")

        for op in x:
            print(
                f"{op:12} {x[op]:6} "
                f"{y[op]:6} {y[op]-x[op]:+6}"
            )
