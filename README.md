# Volta FP8

Register-fused E4M3FN inference using native Volta
FP16 Tensor Cores.

- Packed FP8 global and shared memory
- Register-only FP16 expansion
- PRMT + SHL + AND
- FP32 accumulation
- Exact power-of-two scale compensation
- Finite E4M3FN inputs only
- No native FP8 hardware required

## Build

    make test
    make
    ./bench 128 4096 4096 30

## Status

CPU embedding verified. GPU performance and correctness
must be validated on actual SM70 hardware.
