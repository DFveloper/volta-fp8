from pathlib import Path
import re

def replace(s, a, b):
    assert a in s, f"Missing anchor: {a}"
    return s.replace(a,b,1)

for ver in ("3.5.1","4.9.0"):

    root = Path(f"cutlass-{ver}/include")
    overlay = Path(f"packed-overlay-{ver}")

    def read(f):
        return (root/f).read_text()

    def write(f,s):
        p=overlay/f
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(s)
        print("Generated",p)

    # ---------------------------------
    # 1. Packed shared-memory allocation
    # ---------------------------------

    f="cutlass/gemm/threadblock/mma_base.h"
    s=read(f)

    for op in ("A","B"):
        s=replace(
            s,
            f"AlignedBuffer<typename Operator::Element{op}, "
            f"Shape{op}::kCount>",
            f"AlignedBuffer<uint8_t, Shape{op}::kCount>"
        )

        s=replace(
            s,
            f"operand_{op}.data(), Layout{op}()",
            f"reinterpret_cast<typename Operator::Element{op}*>("
            f"operand_{op}.data()), Layout{op}()"
        )

    write(f,s)

    # ---------------------------------
    # 2. Packed threadblock SMEM stores
    # ---------------------------------

    f=("cutlass/transform/threadblock/"
       "regular_tile_iterator_tensor_op_sm70.h")

    s=read(f)

    start=s.index(
        "class RegularTileIterator<",
        s.index(
            "/// Tile Iterator specialized",
            s.index("VoltaTensorOpMultiplicandCrosswise")
        )
    ) if False else s.index(
        "class RegularTileIterator<\n"
        "    Shape_, Element_,\n"
        "    layout::VoltaTensorOpMultiplicandCrosswise"
    )

    end=s.index(
        "\n};",start
    )+3

    block=s[start:end]

    block=replace(
        block,
        "using AccessType = Array<Element,",
        "using AccessType = Array<uint8_t,"
    )

    block=replace(
        block,
        "Array<Element, ThreadMap::Iterations::kCount",
        "Array<uint8_t, ThreadMap::Iterations::kCount"
    )

    block=replace(
        block,
        "ref.data() + ref.offset(",
        "reinterpret_cast<uint8_t*>(ref.data()) + ref.offset("
    )

    block=block.replace(
        "sizeof(Element)",
        "sizeof(uint8_t)"
    )

    s=s[:start]+block+s[end:]

    # Matrix-layout wrappers must expose packed
    # fragments from the underlying iterator.

    start=s.index(
        "class RegularTileIterator<Shape_, Element_,",
        s.index(block)+len(block)
    )

    tail=s[start:]

    old=("using Fragment = "
         "Array<Element, UnderlyingIterator::Fragment::kElements>;")

    assert tail.count(old)==2

    tail=tail.replace(
        old,
        "using Fragment = typename UnderlyingIterator::Fragment;"
    )

    s=s[:start]+tail

    write(f,s)

    # ---------------------------------
    # 3. Warp-level LDS + embed4
    # ---------------------------------

    f=("cutlass/gemm/warp/"
       "mma_tensor_op_tile_iterator_sm70.h")

    s=read(f)

    start=s.index(
        "class MmaVoltaTensorOpMultiplicandTileIterator<\n"
        "    Shape_, Operand_, Element_,\n"
        "    cutlass::layout::VoltaTensorOpMultiplicandCrosswise"
    )

    end=s.index("\n};",start)+3

    block=s[start:end]

    block=replace(
        block,
        "using AccessType = AlignedArray<Element,",
        "using AccessType = AlignedArray<uint8_t,"
    )

    # Keep original half-precision Fragment type.
    # Only the physical memory access is compressed.

    block=block.replace(
        "sizeof(Element)",
        "sizeof(uint8_t)"
    )

    block=replace(
        block,
        "AccessType * fetch_ptr = "
        "reinterpret_cast<AccessType *>(&frag);",
        "uint32_t* fetch_ptr = "
        "reinterpret_cast<uint32_t*>(&frag);"
    )

    pattern=(
        r"fetch_ptr\[access_idx\]\s*=\s*"
        r"\*\(reinterpret_cast<AccessType const\*>\s*"
        r"\(source_byte_ptr\)\);"
    )

    replacement=r'''
        // Load eight packed E4M3FN values.
        uint2 packed = *reinterpret_cast<
            uint2 const*>(source_byte_ptr);

        uint32_t e0,e1,e2,e3;

        ::embed4(packed.x,e0,e1);
        ::embed4(packed.y,e2,e3);

        fetch_ptr[access_idx*4+0]=e0;
        fetch_ptr[access_idx*4+1]=e1;
        fetch_ptr[access_idx*4+2]=e2;
        fetch_ptr[access_idx*4+3]=e3;
'''

    block,n=re.subn(pattern,replacement,block)
    assert n==1, "Warp load anchor mismatch"

    # Original k-group fragment swap is preserved.
    s=s[:start]+block+s[end:]

    s='#include "e4m3.cuh"\n'+s

    write(f,s)

# ---------------------------------
# 4. Bypass cooperative unpack.
# ---------------------------------

s=Path("cutlass_fp8_sm70.cuh").read_text()

start=s.index("template<int N>")
end=s.index("} // namespace volta_fp8",start)

s=s[:start]+r'''
template<int N>
struct EmbedFragment {

    using Input=cutlass::Array<uint8_t,N>;
    using Output=Input;

    CUTLASS_DEVICE
    Output operator()(Input const& src) const {
        return src;
    }
};

'''+s[end:]

Path("cutlass_fp8_packed_sm70.cuh").write_text(s)

s=Path("bench_cutlass_fp8.cu").read_text()

s=replace(
    s,
    '#include "cutlass_fp8_sm70.cuh"',
    '#include "cutlass_fp8_packed_sm70.cuh"'
)

Path("bench_cutlass_packed.cu").write_text(s)

print("Packed CUTLASS sources generated")
