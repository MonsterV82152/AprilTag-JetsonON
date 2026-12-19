#pragma once

#include <cstdint>
#include <vector>

namespace atj_gpu {

// Stage 1 of the sparse-grid detector: tile-level contrast.
// A tile is "active" (candidate region) if max - min >= threshold.
struct TileContrastResult {
    int tiles_x = 0;
    int tiles_y = 0;
    std::vector<uint8_t> active;  // tiles_x * tiles_y, 0/1
};

TileContrastResult tile_contrast(const uint8_t* gray, int width, int height,
                                 int tile, int threshold);

}  // namespace atj_gpu
