#include "e4m3.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <type_traits>

#define CUDA(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s\n", \
            __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#ifndef BM
#define BM 32
#endif
#ifndef BN
#define BN 64
#endif
#ifndef BK
#define BK 32
#endif
#ifndef WM
#define WM 2
#endif
#ifndef WN
#define WN 2
#endif

constexpr int WARP_M = WM * 8;
constexpr int WARP_N = WN * 32;
constexpr int THREADS =
    32 * (BM / WARP_M) * (BN / WARP_N);

static_assert(BM % WARP_M == 0);
static_assert(BN % WARP_N == 0);
static_assert(BK % 4 == 0);
static_assert(THREADS > 0 && THREADS <= 1024);


#ifndef GROUP_M
#define GROUP_M 4
#endif

#ifndef GLOBAL_PF
#define GLOBAL_PF 1
#endif

#ifndef MIN_BLOCKS
#define MIN_BLOCKS 0
#endif

#ifndef KU
#define KU 2
#endif

#define STR_IMPL(x) #x
#define STR(x) STR_IMPL(x)
#define PRAGMA(x) _Pragma(STR(x))

static_assert(GROUP_M > 0);
static_assert((GROUP_M & (GROUP_M - 1)) == 0);

template<int MODE, int ROWS>
struct TilePrefetch {
    using Word = typename std::conditional<
        MODE == 0, uint32_t, uint2>::type;

    static constexpr int COUNT = BK/4 * ROWS;
    static constexpr int SLOTS =
        (COUNT + THREADS - 1) / THREADS;

    Word data[SLOTS];
};

template<int MODE, int ROWS>
__device__ __forceinline__
void prefetch_tile(
    const uint32_t* packed,
    const uint2* expanded,
    TilePrefetch<MODE, ROWS>& pf,
    int r0, int k0, int R, int K
) {
    using P = TilePrefetch<MODE, ROWS>;
    using Word = typename P::Word;

    #pragma unroll
    for (int slot = 0; slot < P::SLOTS; ++slot) {
        int i = threadIdx.x + slot*THREADS;
        int r = i % ROWS;
        int w = i / ROWS;

        int gr = r0 + r;
        int gk = k0/4 + w;

        Word v = {};

        if (i < P::COUNT &&
            gr < R && gk < K/4) {

            size_t p = size_t(gk)*R + gr;

            if constexpr (MODE == 0)
                v = packed[p];
            else
                v = expanded[p];
        }

        pf.data[slot] = v;
    }
}

template<int MODE, int ROWS, class Word>
__device__ __forceinline__
void commit_tile(
    const TilePrefetch<MODE, ROWS>& pf,
    Word (&tile)[BK/4][ROWS]
) {
    using P = TilePrefetch<MODE, ROWS>;

    #pragma unroll
    for (int slot = 0; slot < P::SLOTS; ++slot) {
        int i = threadIdx.x + slot*THREADS;

        if (i < P::COUNT)
            tile[i/ROWS][i%ROWS] = pf.data[slot];
    }
}

// MODE 0: Packed FP8
// MODE 1: Pre-embedded FP16
// MODE 2: Actual FP16

template<int MODE>
__global__
#if MIN_BLOCKS > 0
__launch_bounds__(THREADS, MIN_BLOCKS)
#endif
void gemm(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    const uint2* __restrict__ A16,
    const uint2* __restrict__ B16,
    float* __restrict__ C,
    int M, int N, int K
) {
    using Word = typename std::conditional<
        MODE == 0, uint32_t, uint2>::type;

    __shared__ Word as[BK / 4][BM];
    __shared__ Word bs[BK / 4][BN];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = (lane >> 2) & 3;
    const int idx = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int wm =
        (warp / (BN / WARP_N)) * WARP_M;
    const int wn =
        (warp % (BN / WARP_N)) * WARP_N;

    const int mtile =
        blockIdx.y * GROUP_M +
        (blockIdx.x & (GROUP_M - 1));

    const int ntile = blockIdx.x / GROUP_M;

    const int m0 = mtile * BM;
    const int n0 = ntile * BN;

    if (m0 >= M || n0 >= N)
        return;

    float acc[WM][WN][8] = {};


#if GLOBAL_PF

    TilePrefetch<MODE, BM> pa;
    TilePrefetch<MODE, BN> pb;

    prefetch_tile<MODE, BM>(
        A, A16, pa, m0, 0, M, K);

    prefetch_tile<MODE, BN>(
        B, B16, pb, n0, 0, N, K);

    commit_tile<MODE, BM>(pa, as);
    commit_tile<MODE, BN>(pb, bs);

    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {

        const bool has_next = k0 + BK < K;

        if (has_next) {

            prefetch_tile<MODE, BM>(
                A, A16, pa,
                m0, k0+BK, M, K);

            prefetch_tile<MODE, BN>(
                B, B16, pb,
                n0, k0+BK, N, K);
        }

#else
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = threadIdx.x;
             i < (BK / 4) * BM;
             i += blockDim.x) {

            int w = i / BM;
            int r = i % BM;
            int gr = m0 + r;
            int gk = k0 / 4 + w;

            Word v = {};

            if (gk < K / 4 && gr < M) {
                size_t p = size_t(gk) * M + gr;
                if constexpr (MODE == 0)
                    v = A[p];
                else
                    v = A16[p];
            }

            as[w][r] = v;
        }

        for (int i = threadIdx.x;
             i < (BK / 4) * BN;
             i += blockDim.x) {

            int w = i / BN;
            int r = i % BN;
            int gr = n0 + r;
            int gk = k0 / 4 + w;

            Word v = {};

            if (gk < K / 4 && gr < N) {
                size_t p = size_t(gk) * N + gr;
                if constexpr (MODE == 0)
                    v = B[p];
                else
                    v = B16[p];
            }

            bs[w][r] = v;
        }

        __syncthreads();


#endif

        PRAGMA(unroll KU)
        for (int w = 0; w < BK / 4; ++w) {
            uint32_t ar[WM][2];
            uint32_t br[WN][2];

            #pragma unroll
            for (int i = 0; i < WM; ++i) {
                auto v = as[w][wm + i * 8 + idx];

                if constexpr (MODE == 0) {
                    embed4(v, ar[i][0], ar[i][1]);
                } else {
                    ar[i][0] = v.x;
                    ar[i][1] = v.y;
                }
            }

            #pragma unroll
            for (int j = 0; j < WN; ++j) {
                auto v = bs[w][
                    wn + j * 32 + group * 8 + idx];

                if constexpr (MODE == 0) {
                    embed4(v, br[j][0], br[j][1]);
                } else {
                    br[j][0] = v.x;
                    br[j][1] = v.y;
                }
            }

            #pragma unroll
            for (int i = 0; i < WM; ++i) {
                #pragma unroll
                for (int j = 0; j < WN; ++j) {
                    mma884(
                        acc[i][j],
                        ar[i][0], ar[i][1],
                        br[j][0], br[j][1]
                    );
                }
            }
        }

#if GLOBAL_PF

        if (has_next) {

            __syncthreads();

            commit_tile<MODE, BM>(pa, as);
            commit_tile<MODE, BN>(pb, bs);

            __syncthreads();
        }

#else
        __syncthreads();
#endif
    }

    constexpr float scale =
        MODE == 2 ? 1.0f : 65536.0f;

    #pragma unroll
    for (int i = 0; i < WM; ++i) {
        #pragma unroll
        for (int j = 0; j < WN; ++j) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                int row = m0 + wm + i * 8
                        + (lane & 1) + (s & 2)
                        + ((lane & 16) ? 4 : 0);

                int col = n0 + wn + j * 32
                        + group * 8 + (lane & 2)
                        + (s & 1) + (s & 4);

                if (row < M && col < N)
                    C[size_t(row) * N + col] =
                        acc[i][j][s] * scale;
            }
        }
    }
}

float decode(uint8_t x) {
    int e = (x >> 3) & 15;
    int m = x & 7;

    if ((x & 127) == 127)
        return NAN;

    float v = std::ldexp(
        float(e ? 8 + m : m),
        e ? e - 10 : -9
    );

    return (x & 128) ? -v : v;
}

uint32_t pack2(uint16_t a, uint16_t b) {
    return uint32_t(a) | (uint32_t(b) << 16);
}

__global__ void verify_unpack(uint2* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536) return;

    uint32_t x = i | ((i ^ 65535u) << 16);
    uint32_t a, b;

    embed4(x, a, b);
    out[i] = make_uint2(a, b);
}

__global__ void verify_mma(float* out) {
    unsigned i =
        (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    unsigned lane = threadIdx.x & 31;

    if (i >= 65536) return;

    unsigned a = i & 255;
    unsigned b = i >> 8;

    if ((a & 127) == 127 || (b & 127) == 127)
        return;

    uint32_t a0, a1, b0, b1;

    embed4(a * 0x01010101u, a0, a1);
    embed4(b * 0x01010101u, b0, b1);

    float c[8] = {};
    mma884(c, a0, a1, b0, b1);

    float leader = __shfl_sync(0xffffffffu, c[0], 0);

    bool ok = true;

    for (int j = 0; j < 8; ++j)
        ok = ok && (c[j] == leader);

    unsigned mask = __ballot_sync(0xffffffffu, ok);

    if (lane == 0)
        out[i] = mask == 0xffffffffu
               ? leader * 65536.0f : nanf("");
}

template<class T>
T* upload(const std::vector<T>& v) {
    T* p;
    CUDA(cudaMalloc(&p, v.size() * sizeof(T)));
    CUDA(cudaMemcpy(
        p, v.data(), v.size() * sizeof(T),
        cudaMemcpyHostToDevice));
    return p;
}

struct Matrix {
    std::vector<uint8_t> q;
    std::vector<uint32_t> packed;
    std::vector<uint2> embedded;
    std::vector<uint2> actual;

    Matrix(int R, int K, std::mt19937& rng)
        : q(size_t(R) * K),
          packed(size_t(R) * K / 4),
          embedded(packed.size()),
          actual(packed.size()) {

        for (auto& x : q) {
            do {
                x = uint8_t(rng());
            } while ((x & 127) == 127);
        }

        for (int w = 0; w < K / 4; ++w) {
            for (int r = 0; r < R; ++r) {
                size_t p = size_t(w) * R + r;

                uint16_t h[4], f[4];
                uint32_t x = 0;

                for (int j = 0; j < 4; ++j) {
                    uint8_t z = q[size_t(r)*K+w*4+j];

                    x |= uint32_t(z) << (8*j);
                    h[j] = embed_ref(z);

                    int e = (z >> 3) & 15;
                    int m = z & 7;

                    if (e) {
                        f[j] = ((z & 128) << 8)
                             | ((e + 8) << 10)
                             | (m << 7);
                    } else if (!m) {
                        f[j] = (z & 128) << 8;
                    } else {
                        int top = m >= 4 ? 2 : (m >= 2 ? 1 : 0);
                        f[j] = ((z & 128) << 8)
                             | ((top + 6) << 10)
                             | ((m - (1 << top)) << (10 - top));
                    }
                }

                packed[p] = x;

                embedded[p] = make_uint2(
                    pack2(h[0], h[1]),
                    pack2(h[2], h[3]));

                actual[p] = make_uint2(
                    pack2(f[0], f[1]),
                    pack2(f[2], f[3]));
            }
        }
    }
};

template<class F>
float time_ms(F fn, int reps) {
    for (int i = 0; i < 5; ++i) fn();

    CUDA(cudaDeviceSynchronize());

    cudaEvent_t a, b;
    CUDA(cudaEventCreate(&a));
    CUDA(cudaEventCreate(&b));
    CUDA(cudaEventRecord(a));

    for (int i = 0; i < reps; ++i) fn();

    CUDA(cudaEventRecord(b));
    CUDA(cudaEventSynchronize(b));

    float t;
    CUDA(cudaEventElapsedTime(&t, a, b));
    CUDA(cudaEventDestroy(a));
    CUDA(cudaEventDestroy(b));

    return t / reps;
}

int main(int argc, char** argv) {
    int M = argc > 1 ? atoi(argv[1]) : 128;
    int N = argc > 2 ? atoi(argv[2]) : 4096;
    int K = argc > 3 ? atoi(argv[3]) : 4096;
    int reps = argc > 4 ? atoi(argv[4]) : 30;

    if (M <= 0 || N <= 0 || K <= 0 || K % 4 || reps <= 0)
        return 1;

    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, 0));

    printf("GPU: %s SM%d%d\n",
           prop.name, prop.major, prop.minor);

    // Exhaustive register conversion test.
    uint2* du;
    CUDA(cudaMalloc(&du, 65536 * sizeof(uint2)));

    verify_unpack<<<256, 256>>>(du);
    CUDA(cudaGetLastError());

    std::vector<uint2> u(65536);

    CUDA(cudaMemcpy(
        u.data(), du, u.size() * sizeof(uint2),
        cudaMemcpyDeviceToHost));

    CUDA(cudaFree(du));

    for (unsigned i = 0; i < 65536; ++i) {
        unsigned v = i ^ 65535u;

        if (u[i].x != pack2(
                embed_ref(i & 255), embed_ref(i >> 8))
            || u[i].y != pack2(
                embed_ref(v & 255), embed_ref(v >> 8))) {

            fprintf(stderr, "Unpack FAIL: %u\n", i);
            return 2;
        }
    }

    printf("GPU unpack: PASS (65536 pairs/register)\n");

    // Exhaustive Tensor Core test, including subnormals.
    float* dm;
    CUDA(cudaMalloc(&dm, 65536 * sizeof(float)));

    verify_mma<<<8192, 256>>>(dm);
    CUDA(cudaGetLastError());

    std::vector<float> mv(65536);

    CUDA(cudaMemcpy(
        mv.data(), dm, mv.size() * sizeof(float),
        cudaMemcpyDeviceToHost));

    CUDA(cudaFree(dm));

    for (unsigned i = 0; i < 65536; ++i) {
        float a = decode(i & 255);
        float b = decode(i >> 8);

        if (std::isnan(a) || std::isnan(b))
            continue;

        if (mv[i] != 4 * a * b) {
            fprintf(stderr,
                "HMMA FAIL: %u got=%g ref=%g\n",
                i, mv[i], 4*a*b);
            return 3;
        }
    }

    printf("GPU HMMA: PASS (64516 finite pairs)\n");

    std::mt19937 rng(42);

    Matrix a(M, K, rng);
    Matrix b(N, K, rng);

    auto da = upload(a.packed);
    auto db = upload(b.packed);
    auto ae = upload(a.embedded);
    auto be = upload(b.embedded);
    auto af = upload(a.actual);
    auto bf = upload(b.actual);

    size_t count = size_t(M) * N;

    float* dc;
    CUDA(cudaMalloc(&dc, count * sizeof(float)));

    
dim3 grid(
    ((N+BN-1)/BN)*GROUP_M,
    (((M+BM-1)/BM)+GROUP_M-1)/GROUP_M
);

printf("GROUP_M=%d GLOBAL_PF=%d MIN_BLOCKS=%d KU=%d\n",
       GROUP_M, GLOBAL_PF, MIN_BLOCKS, KU);

int occ8 = 0, occ16 = 0;

CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &occ8, gemm<0>, THREADS, 0));

CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &occ16, gemm<2>, THREADS, 0));

printf("FP8 resident CTA: %d\n", occ8);
printf("FP16 resident CTA: %d\n", occ16);


    auto f8 = [&] {
        gemm<0><<<grid, THREADS>>>(
            da, db, nullptr, nullptr, dc, M,N,K);
    };

    auto f16e = [&] {
        gemm<1><<<grid, THREADS>>>(
            nullptr,nullptr,ae,be,dc,M,N,K);
    };

    auto f16 = [&] {
        gemm<2><<<grid, THREADS>>>(
            nullptr,nullptr,af,bf,dc,M,N,K);
    };

    std::vector<float> c8(count), ce(count), cf(count);

    float t8 = time_ms(f8, reps);
    CUDA(cudaMemcpy(c8.data(), dc, count*sizeof(float),
                    cudaMemcpyDeviceToHost));

    float te = time_ms(f16e, reps);
    CUDA(cudaMemcpy(ce.data(), dc, count*sizeof(float),
                    cudaMemcpyDeviceToHost));

    float tf = time_ms(f16, reps);
    CUDA(cudaMemcpy(cf.data(), dc, count*sizeof(float),
                    cudaMemcpyDeviceToHost));

    double maxerr = 0;

    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(c8[i]) || c8[i] != ce[i]) {
            fprintf(stderr,
                "Embedded baseline FAIL: %zu\n", i);
            return 4;
        }

        maxerr = std::max(maxerr,
            std::fabs(double(c8[i]) - cf[i]));
    }

    size_t checks = std::min(count, size_t(2048));
    double maxnorm = 0;

    for (size_t j = 0; j < checks; ++j) {
        size_t i = count <= checks
                 ? j : size_t(rng()) % count;

        int m = i / N;
        int n = i % N;

        double ref = 0;
        double mag = 0;

        for (int k = 0; k < K; ++k) {
            double z =
                double(decode(a.q[size_t(m)*K+k]))
                * decode(b.q[size_t(n)*K+k]);

            ref += z;
            mag += std::abs(z);
        }

        double err =
            std::abs(c8[i] - ref) / std::max(1.0, mag);

        double ef =
            std::abs(cf[i] - ref) / std::max(1.0, mag);

        maxnorm = std::max(maxnorm, std::max(err,ef));

        if (!std::isfinite(ef) || err > 2e-4 || ef > 2e-4) {
            fprintf(stderr,
                "CPU reference FAIL: %zu got=%g ref=%g\n",
                i, c8[i], ref);
            return 5;
        }
    }

    double ops = 2.0 * M * N * K;

    printf("GEMM correctness: PASS\n");
    printf("Max abs delta: %g\n", maxerr);
    printf("Max normalized error: %g\n", maxnorm);

    printf("M=%d N=%d K=%d\n", M,N,K);
    printf("CTA: %dx%dx%d, Warp: %dx%d, Threads: %d\n",
           BM,BN,BK,WARP_M,WARP_N,THREADS);

    printf("FP8 SMEM : %.2f KiB\n",
           (BM+BN)*BK/1024.0);
    printf("FP16 SMEM: %.2f KiB\n",
           (BM+BN)*BK*2/1024.0);

    printf("Fused FP8     : %.6f ms | %.3f TFLOPS\n",
           t8, ops/(t8*1e9));

    printf("Embedded FP16 : %.6f ms | %.3f TFLOPS\n",
           te, ops/(te*1e9));

    printf("Actual FP16   : %.6f ms | %.3f TFLOPS\n",
           tf, ops/(tf*1e9));

    printf("FP8/FP16 throughput: %.4fx\n", tf/t8);

    CUDA(cudaFree(da));
    CUDA(cudaFree(db));
    CUDA(cudaFree(ae));
    CUDA(cudaFree(be));
    CUDA(cudaFree(af));
    CUDA(cudaFree(bf));
    CUDA(cudaFree(dc));
}
