#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstring>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>


static void print_memory(const char * label) {
    size_t free_b = 0, total_b = 0;

    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);

    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMemGetInfo: %s\n",
                cudaGetErrorString(err));
        exit(10);
    }

    printf("VRAM %-20s used=%.3f MiB free=%.3f MiB\n",
           label,
           double(total_b - free_b) / 1048576.0,
           double(free_b) / 1048576.0);

    fflush(stdout);
}

int main(int argc, char **argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 1024;
    const int N = argc > 2 ? atoi(argv[2]) : 4096;
    const int K = argc > 3 ? atoi(argv[3]) : 4096;
    const int reps = argc > 4 ? atoi(argv[4]) : 50;

    
    const char * libdir = std::getenv("BENCH_LIBDIR");

    if (libdir) {
        ggml_backend_load_all_from_path(libdir);
    }

    auto dev = ggml_backend_dev_by_type(
        GGML_BACKEND_DEVICE_TYPE_GPU);

    if (!dev) {
        fprintf(stderr, "No GPU backend found\n");
        return 1;
    }

    auto backend = ggml_backend_dev_init(dev, nullptr);

    if (!backend) return 1;

    printf("Backend: %s\n",
           ggml_backend_name(backend));

    if (!strstr(ggml_backend_name(backend), "CUDA")) {
        fprintf(stderr, "Not a CUDA backend\n");
        return 1;
    }

    if (!backend) return 1;

    print_memory("backend_initialized");
    ggml_init_params params = {
        16 * 1024 * 1024,
        nullptr,
        true
    };

    auto ctx = ggml_init(params);

    auto W = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F8_E4M3, K, N);

    auto A = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, K, M);

    
    auto scale = ggml_new_tensor_1d(
        ctx, GGML_TYPE_F32, 1);

    auto C = ggml_mul_mat_ext(
        ctx, W, A, scale, nullptr);


    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, C);

    auto buffer = ggml_backend_alloc_ctx_tensors(
        ctx, backend);

    
    if (!buffer) return 2;
    print_memory("tensors_allocated");

    const float weight_scale = 1.0f;

    ggml_backend_tensor_set(
        scale, &weight_scale, 0, sizeof(float));


    // Finite E4M3 values, exactly representable in FP16.
    const uint8_t codes[] = {
        0x38, 0xb8, 0x30, 0xb0,
        0x40, 0xc0, 0x28, 0xa8
    };

    const float values[] = {
        1.f, -1.f, 0.5f, -0.5f,
        2.f, -2.f, 0.25f, -0.25f
    };

    std::vector<uint8_t> w(size_t(N) * K);
    std::vector<float> a(size_t(M) * K);

    uint32_t state = 123456789;

    auto rng = [&]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };

    for (auto &x : w) x = codes[rng() & 7];
    for (auto &x : a) x = values[rng() & 7];

    ggml_backend_tensor_set(W, w.data(), 0, w.size());
    ggml_backend_tensor_set(
        A, a.data(), 0, a.size() * sizeof(float));

    auto run = [&]() {
        if (ggml_backend_graph_compute(
                backend, graph) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "Graph compute failed\n");
            exit(3);
        }
    };

    for (int i = 0; i < 10; ++i) run();
    ggml_backend_synchronize(backend);

    // Check the first output element against CPU.
    float expected = 0.f;
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < 8; ++j) {
            if (w[k] == codes[j]) {
                expected += values[j] * a[k];
                break;
            }
        }
    }

    float actual = 0.f;
    ggml_backend_tensor_get(
        C, &actual, 0, sizeof(float));

    printf("Reference: %.6f | CUDA: %.6f\n",
           expected, actual);

    if (!std::isfinite(actual) ||
        std::fabs(expected - actual) > 0.1f) {
        fprintf(stderr, "Correctness check failed\n");
        return 4;
    }

    
    print_memory("after_warmup");

    if (std::getenv("PROFILE_ONE")) {

        ggml_backend_synchronize(backend);

        if (cudaProfilerStart() != cudaSuccess)
            return 11;

        run();
        ggml_backend_synchronize(backend);

        if (cudaProfilerStop() != cudaSuccess)
            return 12;

        print_memory("after_profiled_op");

        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);

        return 0;
    }

    std::vector<double> times;


    for (int trial = 0; trial < 5; ++trial) {
        ggml_backend_synchronize(backend);

        auto t0 = std::chrono::steady_clock::now();

        for (int i = 0; i < reps; ++i) run();

        ggml_backend_synchronize(backend);

        auto t1 = std::chrono::steady_clock::now();

        double ms =
            std::chrono::duration<double, std::milli>(
                t1 - t0).count() / reps;

        times.push_back(ms);
    }

    std::sort(times.begin(), times.end());

    const double ms = times[times.size() / 2];
    const double tf = 2.0 * M * N * K / (ms * 1e9);

    printf("llama.cpp FP8 MUL_MAT\n");
    printf("M=%d N=%d K=%d\n", M, N, K);
    printf("llama.cpp : %.6f ms | %.3f TFLOPS\n", ms, tf);
    printf("Correctness: PASS (sample)\n");

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);

    return 0;
}
