
#ifndef FULL_TILE
#define FULL_TILE 0
#endif

#ifndef FIXED_K
#define FIXED_K 0
#endif

#include <climits>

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


#ifndef STAGE
#define STAGE 0
#endif

#ifndef KU
#define KU 2
#endif

#define STR_IMPL(x) #x
#define STR(x) STR_IMPL(x)
#define PRAGMA(x) _Pragma(STR(x))

static_assert(BK % 8 == 0);


#ifndef STAGE_A
#define STAGE_A STAGE
#endif

#ifndef STAGE_B
#define STAGE_B STAGE
#endif

#ifndef PACK8
#define PACK8 0
#endif

template<int MODE, bool IS_B = false>
using VecWord = typename std::conditional<
    MODE == 0 && !(IS_B ? STAGE_B : STAGE_A),
    uint2, uint4
>::type;


#ifndef BSW
#define BSW 1
#endif

template<int MODE>
__device__ __forceinline__
int bank_row(int r) {

#if BSW == 0

    return r;

#else

    constexpr int bit =
        sizeof(VecWord<MODE, true>) == 8 ? 4 : 3;

#if BSW == 1

    // XOR swizzle
    return r ^ (((r >> bit) & 1) << 2);

#elif BSW == 2

    // Bit permutation
    const int t =
        ((r >> bit) ^ (r >> 2)) & 1;

    return r ^ ((t << bit) | (t << 2));

#else
#error Invalid BSW
#endif

#endif
}

template<int MODE, int ROWS, bool SW_B = false>
__device__ __forceinline__
void stage8(
    const uint32_t* packed,
    const uint2* expanded,
    VecWord<MODE, SW_B> (&tile)[BK/8][ROWS],
    int r0, int k0,
    int R, int K
) {
    constexpr int COUNT = BK/8 * ROWS;

    #pragma unroll
    for (int slot = 0;
         slot < (COUNT+THREADS-1)/THREADS;
         ++slot) {

        int i = threadIdx.x + slot*THREADS;

        if (i >= COUNT)
            continue;

        int w = i / ROWS;
        int r = i % ROWS;

        const int sr =
            SW_B ? bank_row<MODE>(r) : r;

        int gr = r0 + r;
        int gk = k0/4 + w*2;

        
#if PACK8
        int p = (gk/2)*R + gr;
#else
        int p = gk*R + gr;
#endif


        bool v0 = FULL_TILE || (gr < R && gk < K/4);
        bool v1 = FULL_TILE || (gr < R && gk+1 < K/4);

        if constexpr (MODE == 0) {

            
#if PACK8
            uint2 xy = v0
                ? reinterpret_cast<const uint2*>(
                    packed)[p]
                : make_uint2(0,0);

            uint32_t x = xy.x;
            uint32_t y = v1 ? xy.y : 0;
#else
            uint32_t x = v0 ? packed[p] : 0;
            uint32_t y = v1 ? packed[p+R] : 0;
#endif


            if constexpr (!(SW_B ? STAGE_B : STAGE_A)) {
                tile[w][sr] = make_uint2(x,y);
            } else {
                uint4 v;

                embed4(x,v.x,v.y);
                embed4(y,v.z,v.w);

                tile[w][sr] = v;
            }

        } else {

            
#if PACK8
            uint4 xy = v0
                ? reinterpret_cast<const uint4*>(
                    expanded)[p]
                : make_uint4(0,0,0,0);

            uint2 x = make_uint2(xy.x,xy.y);

            uint2 y = v1
                ? make_uint2(xy.z,xy.w)
                : make_uint2(0,0);
#else
            uint2 x = v0 ? expanded[p]
                         : make_uint2(0,0);

            uint2 y = v1 ? expanded[p+R]
                         : make_uint2(0,0);
#endif


            tile[w][sr] =
                make_uint4(x.x,x.y,y.x,y.y);
        }
    }
}

template<int MODE, bool IS_B = false>
__device__ __forceinline__
uint4 load8(const VecWord<MODE, IS_B>* p) {

    if constexpr (MODE == 0 && !(IS_B ? STAGE_B : STAGE_A)) {
        uint2 x = *p;
        uint4 v;

        embed4(x.x,v.x,v.y);
        embed4(x.y,v.z,v.w);

        return v;
    } else {
        return *p;
    }
}

// MODE 0: Packed FP8
// MODE 1: Pre-embedded FP16
// MODE 2: Actual FP16
template<int MODE>
__global__ void gemm(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    const uint2* __restrict__ A16,
    const uint2* __restrict__ B16,
    float* __restrict__ C,
    int M, int N, int K
) {

    __shared__ VecWord<MODE> as[BK/8][BM];
    __shared__ VecWord<MODE, true> bs[BK/8][BN];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = (lane >> 2) & 3;
    const int idx = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int bidx =
        bank_row<MODE>(group*8 + idx);


    const int wm =
        (warp / (BN / WARP_N)) * WARP_M;
    const int wn =
        (warp % (BN / WARP_N)) * WARP_N;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    float acc[WM][WN][8] = {};

    for (int k0 = 0; k0 < (FIXED_K ? FIXED_K : K); k0 += BK) {

        stage8<MODE,BM>(
            A,A16,as,m0,k0,M,K);

        stage8<MODE,BN,true>(
            B,B16,bs,n0,k0,N,K);


        __syncthreads();


        PRAGMA(unroll KU)
        for (int w = 0; w < BK/8; ++w) {

            uint4 ar[WM];
            uint4 br[WN];

            #pragma unroll
            for (int i = 0; i < WM; ++i) {
                ar[i] = load8<MODE>(
                    &as[w][wm+i*8+idx]
                );
            }

            #pragma unroll
            for (int j = 0; j < WN; ++j) {
                br[j] = load8<MODE,true>(
                    &bs[w][wn+j*32+bidx]
                );
            }

            #pragma unroll
            for (int h = 0; h < 2; ++h) {

                #pragma unroll
                for (int i = 0; i < WM; ++i) {

                    #pragma unroll
                    for (int j = 0; j < WN; ++j) {

                        mma884(
                            acc[i][j],
                            h ? ar[i].z : ar[i].x,
                            h ? ar[i].w : ar[i].y,
                            h ? br[j].z : br[j].x,
                            h ? br[j].w : br[j].y
                        );
                    }
                }
            }
        }


        __syncthreads();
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

                if (FULL_TILE || (row < M && col < N))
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
          packed(PACK8
              ? size_t(R)*((K+7)/8)*2
              : size_t(R)*K/4),
          embedded(packed.size()),
          actual(packed.size()) {

        for (auto& x : q) {
            do {
                x = uint8_t(rng());
            } while ((x & 127) == 127);
        }

        for (int w = 0; w < K / 4; ++w) {
            for (int r = 0; r < R; ++r) {
                size_t p = PACK8
                    ? (size_t(w/2)*R+r)*2+(w&1)
                    : size_t(w)*R+r;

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


    if (size_t(M)*K > INT_MAX ||
        size_t(N)*K > INT_MAX ||
        size_t(M)*N > INT_MAX) {
        fprintf(stderr, "Index range exceeded\n");
        return 10;
    }

    if (FULL_TILE && (M%BM || N%BN || K%BK)) {
        fprintf(stderr, "Full-tile alignment required\n");
        return 11;
    }

    if (FIXED_K && K != FIXED_K) {
        fprintf(stderr, "Fixed K mismatch\n");
        return 12;
    }

    printf("FULL_TILE=%d FIXED_K=%d\n",
           FULL_TILE, FIXED_K);

    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, 0));

    printf("GPU: %s SM%d%d\n",
           prop.name, prop.major, prop.minor);


    printf("STAGE_A=%d STAGE_B=%d "
           "PACK8=%d KU=%d\n",
           STAGE_A, STAGE_B, PACK8, KU);

    int occ8 = 0, occ16 = 0;

    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ8, gemm<0>, THREADS, 0));

    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ16, gemm<2>, THREADS, 0));

    printf("FP8 resident CTA: %d\n",occ8);
    printf("FP16 resident CTA: %d\n",occ16);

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

    dim3 grid((N+BN-1)/BN, (M+BM-1)/BM);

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
           (BM*(1+STAGE_A)+BN*(1+STAGE_B))*BK/1024.0);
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
