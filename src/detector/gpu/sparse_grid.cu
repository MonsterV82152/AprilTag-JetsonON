#include "sparse_grid.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace {

__global__ void tile_contrast_kernel(const uint8_t* __restrict__ gray, int width,
                                     int height, int tile, int tiles_x,
                                     int tiles_y, uint8_t* __restrict__ active,
                                     int threshold) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= tiles_x || ty >= tiles_y) return;

    int x0 = tx * tile;
    int y0 = ty * tile;
    int x1 = x0 + tile < width ? x0 + tile : width;
    int y1 = y0 + tile < height ? y0 + tile : height;

    unsigned int lo = 255;
    unsigned int hi = 0;
    for (int y = y0; y < y1; ++y) {
        const uint8_t* row = gray + y * width;
        for (int x = x0; x < x1; ++x) {
            unsigned int v = row[x];
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
    }
    active[ty * tiles_x + tx] = (hi - lo) >= (unsigned int)threshold ? 1 : 0;
}

}  // namespace

namespace atj_gpu {

TileContrastResult tile_contrast(const uint8_t* gray, int width, int height,
                                 int tile, int threshold) {
    if (!gray || width <= 0 || height <= 0 || tile <= 0)
        throw std::runtime_error("tile_contrast: invalid arguments");

    TileContrastResult out;
    out.tiles_x = (width + tile - 1) / tile;
    out.tiles_y = (height + tile - 1) / tile;
    const size_t n_tiles = (size_t)out.tiles_x * out.tiles_y;

    uint8_t* d_gray = nullptr;
    uint8_t* d_active = nullptr;
    cudaError_t err = cudaMalloc(&d_gray, (size_t)width * height);
    if (err == cudaSuccess) err = cudaMalloc(&d_active, n_tiles);
    if (err != cudaSuccess) {
        cudaFree(d_gray);
        cudaFree(d_active);
        throw std::runtime_error(std::string("cudaMalloc: ") +
                                 cudaGetErrorString(err));
    }

    err = cudaMemcpy(d_gray, gray, (size_t)width * height,
                     cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        dim3 block(16, 16);
        dim3 grid((out.tiles_x + block.x - 1) / block.x,
                  (out.tiles_y + block.y - 1) / block.y);
        tile_contrast_kernel<<<grid, block>>>(d_gray, width, height, tile,
                                              out.tiles_x, out.tiles_y, d_active,
                                              threshold);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        out.active.resize(n_tiles);
        err = cudaMemcpy(out.active.data(), d_active, n_tiles,
                         cudaMemcpyDeviceToHost);
    }

    cudaFree(d_gray);
    cudaFree(d_active);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("tile_contrast: ") +
                                 cudaGetErrorString(err));
    return out;
}

}  // namespace atj_gpu
