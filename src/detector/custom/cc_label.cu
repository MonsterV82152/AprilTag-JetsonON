#include "cc_label.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace {

__global__ void init_kernel(const uint8_t* __restrict__ binary, int n,
                            uint32_t* __restrict__ labels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) labels[i] = binary[i] ? (uint32_t)(i + 1) : 0u;
}

__global__ void propagate_kernel(const uint32_t* __restrict__ src,
                                 uint32_t* __restrict__ dst, int w, int h,
                                 int n, unsigned int* __restrict__ changed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t l = src[idx];
    if (l == 0) {
        dst[idx] = 0;
        return;
    }
    int x = idx % w;
    int y = idx / w;
    uint32_t m = l;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int xx = x + dx;
            if (xx < 0 || xx >= w) continue;
            uint32_t nl = src[yy * w + xx];
            if (nl != 0 && nl < m) m = nl;
        }
    }
    // Pointer jumping: follow the label stored at pixel (m - 1).
    if (m > 0) {
        uint32_t c = src[m - 1];
        if (c != 0 && c < m) m = c;
    }
    dst[idx] = m;
    if (m != l) atomicOr(changed, 1u);
}

struct GpuBuf {
    uint8_t* bin = nullptr;
    uint32_t* a = nullptr;
    uint32_t* b = nullptr;
    unsigned int* flag = nullptr;
    size_t cap = 0;
};

GpuBuf& gpu_buf() {
    static thread_local GpuBuf buf;
    return buf;
}

}  // namespace

namespace atj_custom {

int label_components_gpu(const uint8_t* binary, int width, int height,
                         uint32_t* labels) {
    if (!binary || !labels || width <= 0 || height <= 0)
        throw std::runtime_error("label_components_gpu: invalid arguments");
    const int n = width * height;
    const size_t nb = (size_t)n;

    GpuBuf& b = gpu_buf();
    if (b.cap < nb) {
        cudaFree(b.bin);
        cudaFree(b.a);
        cudaFree(b.b);
        cudaFree(b.flag);
        b = GpuBuf{};
        cudaError_t e = cudaMalloc(&b.bin, nb);
        if (e == cudaSuccess) e = cudaMalloc(&b.a, nb * sizeof(uint32_t));
        if (e == cudaSuccess) e = cudaMalloc(&b.b, nb * sizeof(uint32_t));
        if (e == cudaSuccess) e = cudaMalloc(&b.flag, sizeof(unsigned int));
        if (e != cudaSuccess) {
            cudaFree(b.bin);
            cudaFree(b.a);
            cudaFree(b.b);
            cudaFree(b.flag);
            b = GpuBuf{};
            throw std::runtime_error(
                std::string("label_components_gpu cudaMalloc: ") +
                cudaGetErrorString(e));
        }
        b.cap = nb;
    }

    cudaError_t err = cudaMemcpy(b.bin, binary, nb, cudaMemcpyHostToDevice);
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    if (err == cudaSuccess) {
        init_kernel<<<blocks, threads>>>(b.bin, n, b.a);
        err = cudaGetLastError();
    }

    uint32_t* cur = b.a;
    uint32_t* nxt = b.b;
    const int max_iters = 64;
    bool converged = false;
    for (int it = 0; it < max_iters && err == cudaSuccess; ++it) {
        err = cudaMemset(b.flag, 0, sizeof(unsigned int));
        if (err != cudaSuccess) break;
        propagate_kernel<<<blocks, threads>>>(cur, nxt, width, height, n, b.flag);
        err = cudaGetLastError();
        if (err != cudaSuccess) break;
        unsigned int changed = 0;
        err = cudaMemcpy(&changed, b.flag, sizeof(unsigned int),
                         cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) break;
        std::swap(cur, nxt);
        if (changed == 0) {
            converged = true;
            break;
        }
    }
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("label_components_gpu: ") +
                                 cudaGetErrorString(err));
    if (!converged) return -1;
    err = cudaMemcpy(labels, cur, nb * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("label_components_gpu: ") +
                                 cudaGetErrorString(err));

    int count = 0;
    // Labels are canonical (min index + 1): count roots on the host.
    for (size_t i = 0; i < nb; ++i) {
        uint32_t l = labels[i];
        if (l == (uint32_t)(i + 1)) ++count;
    }
    return count;
}

}  // namespace atj_custom
