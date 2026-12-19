#include "binarize.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace {

__global__ void hsum_kernel(const uint8_t* __restrict__ gray, int width,
                            int height, int radius, int32_t* __restrict__ out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const uint8_t* row = gray + (size_t)y * width;
    int32_t s = 0;
    for (int dx = -radius; dx <= radius; ++dx) {
        int xx = x + dx;
        xx = xx < 0 ? 0 : (xx >= width ? width - 1 : xx);
        s += row[xx];
    }
    out[(size_t)y * width + x] = s;
}

__global__ void vsum_thresh_kernel(const uint8_t* __restrict__ gray,
                                   const int32_t* __restrict__ hsum, int width,
                                   int height, int radius, int c,
                                   uint8_t* __restrict__ binary) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int32_t s = 0;
    for (int dy = -radius; dy <= radius; ++dy) {
        int yy = y + dy;
        yy = yy < 0 ? 0 : (yy >= height ? height - 1 : yy);
        s += hsum[(size_t)yy * width + x];
    }
    int area = (2 * radius + 1) * (2 * radius + 1);
    int32_t lhs = (int32_t)gray[(size_t)y * width + x] * area;
    int32_t rhs = s - c * area;
    binary[(size_t)y * width + x] = lhs < rhs ? 1 : 0;
}

}  // namespace

namespace atj_custom {

namespace {
struct DeviceBuf {
    uint8_t* gray = nullptr;
    int32_t* hsum = nullptr;
    uint8_t* bin = nullptr;
    size_t cap = 0;
};

DeviceBuf& device_buf() {
    static thread_local DeviceBuf b;
    return b;
}
}  // namespace

void adaptive_binarize(const uint8_t* gray, int width, int height, int radius,
                       int c, uint8_t* binary) {
    if (!gray || !binary || width <= 0 || height <= 0 || radius < 0)
        throw std::runtime_error("adaptive_binarize: invalid arguments");

    const size_t n = (size_t)width * height;
    DeviceBuf& b = device_buf();
    if (b.cap < n) {
        cudaFree(b.gray);
        cudaFree(b.hsum);
        cudaFree(b.bin);
        b.gray = nullptr;
        b.hsum = nullptr;
        b.bin = nullptr;
        b.cap = 0;
        cudaError_t e = cudaMalloc(&b.gray, n);
        if (e == cudaSuccess) e = cudaMalloc(&b.hsum, n * sizeof(int32_t));
        if (e == cudaSuccess) e = cudaMalloc(&b.bin, n);
        if (e != cudaSuccess) {
            cudaFree(b.gray);
            cudaFree(b.hsum);
            cudaFree(b.bin);
            b.gray = nullptr;
            b.hsum = nullptr;
            b.bin = nullptr;
            throw std::runtime_error(
                std::string("adaptive_binarize cudaMalloc: ") +
                cudaGetErrorString(e));
        }
        b.cap = n;
    }
    uint8_t* d_gray = b.gray;
    int32_t* d_hsum = b.hsum;
    uint8_t* d_bin = b.bin;

    cudaError_t err = cudaMemcpy(d_gray, gray, n, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        dim3 block(32, 8);
        dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
        hsum_kernel<<<grid, block>>>(d_gray, width, height, radius, d_hsum);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            vsum_thresh_kernel<<<grid, block>>>(d_gray, d_hsum, width, height,
                                                radius, c, d_bin);
            err = cudaGetLastError();
        }
    }
    if (err == cudaSuccess)
        err = cudaMemcpy(binary, d_bin, n, cudaMemcpyDeviceToHost);

    if (err != cudaSuccess)
        throw std::runtime_error(std::string("adaptive_binarize: ") +
                                 cudaGetErrorString(err));
}

}  // namespace atj_custom
