NVCC ?= nvcc
ARCH ?= sm_70
FLAGS ?= -O3 -std=c++17 -lineinfo -Xptxas=-v
DEFS ?=

.PHONY: all test sass clean

all: bench

bench: bench.cu e4m3.cuh
	$(NVCC) $(FLAGS) -arch=$(ARCH) $(DEFS) bench.cu -o bench

test:
	python3 test_embed.py

sass: bench
	cuobjdump --dump-sass bench > bench.sass

clean:
	rm -f bench bench.sass
