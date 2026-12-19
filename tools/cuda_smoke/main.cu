#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(x)                                                          \
    do {                                                                  \
        cudaError_t err = (x);                                            \
        if (err != cudaSuccess) {                                         \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x,   \
                    cudaGetErrorString(err));                             \
            return 1;                                                     \
        }                                                                 \
    } while (0)

__global__ void threshold_kernel(const uint8_t* in, uint8_t* out, int n,
                                 uint8_t t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] > t ? 255 : 0;
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (sm_%d%d), %d SMs\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount);

    const int W = 1280;
    const int H = 800;
    const int N = W * H;
    const uint8_t T = 128;

    std::vector<uint8_t> in(N);
    std::vector<uint8_t> ref(N);
    for (int i = 0; i < N; i++) {
        in[i] = static_cast<uint8_t>(i % 251);
        ref[i] = in[i] > T ? 255 : 0;
    }

    uint8_t *d_in = nullptr;
    uint8_t *d_out = nullptr;
    CHECK(cudaMalloc(&d_in, N));
    CHECK(cudaMalloc(&d_out, N));
    CHECK(cudaMemcpy(d_in, in.data(), N, cudaMemcpyHostToDevice));

    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;

    threshold_kernel<<<blocks, threads>>>(d_in, d_out, N, T);
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(start));
    threshold_kernel<<<blocks, threads>>>(d_in, d_out, N, T);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    std::vector<uint8_t> out(N);
    CHECK(cudaMemcpy(out.data(), d_out, N, cudaMemcpyDeviceToHost));

    const bool ok = std::equal(out.begin(), out.end(), ref.begin());
    printf("1280x800 threshold: %.3f ms, %s\n", ms, ok ? "PASS" : "FAIL");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
    return ok ? 0 : 1;
}
