import math
import struct

def decode(x):
    e,m = (x >> 3) & 15, x & 7
    v = math.ldexp(8+m if e else m, e-10 if e else -9)
    return math.copysign(v, -1 if x & 128 else 1)

def embed(x):
    return ((x & 128) << 8) | ((x & 127) << 7)

def half(x):
    return struct.unpack("<e", struct.pack("<H",x))[0]

def prmt(x, sel):
    b = x.to_bytes(4,"little") + bytes(4)
    out = 0
    for j in range(4):
        s = (sel >> (4*j)) & 15
        v = b[s & 7]
        if s & 8:
            v = 255 if v & 128 else 0
        out |= v << (8*j)
    return out

def convert(x):
    return tuple(
        (prmt(x,s) << 7) & 0xBF80BF80
        for s in (0x9180,0xB3A2)
    )

finite = [x for x in range(256) if (x & 127) != 127]

for x in finite:
    assert struct.pack("<d",half(embed(x))*256) == \
           struct.pack("<d",decode(x))

for i in range(65536):
    y = i ^ 65535
    a,b = convert(i | (y << 16))
    assert a == (embed(i&255) | (embed(i>>8)<<16))
    assert b == (embed(y&255) | (embed(y>>8)<<16))

for a in finite:
    for b in finite:
        assert half(embed(a))*half(embed(b))*65536 \
            == decode(a)*decode(b)

print("CPU embedding: PASS (254/254)")
print("CPU packed pairs: PASS (65536/65536)")
print("CPU product pairs: PASS (64516/64516)")
