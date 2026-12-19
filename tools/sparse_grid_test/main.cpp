#include "sparse_grid.h"

#include <cstdio>
#include <cstdint>
#include <vector>

int main() {
    const int W = 1280;
    const int H = 800;
    const int TILE = 16;
    const int T = 32;

    std::vector<uint8_t> gray((size_t)W * H, 128);
    auto rect = [&](int x0, int y0, int w, int h, uint8_t v) {
        for (int y = y0; y < y0 + h; ++y)
            for (int x = x0; x < x0 + w; ++x) gray[(size_t)y * W + x] = v;
    };
    rect(100, 100, 80, 80, 20);
    rect(500, 300, 48, 48, 240);
    rect(900, 500, 64, 32, 10);

    const int tx = (W + TILE - 1) / TILE;
    const int ty = (H + TILE - 1) / TILE;
    std::vector<uint8_t> expected((size_t)tx * ty, 0);
    for (int j = 0; j < ty; ++j) {
        for (int i = 0; i < tx; ++i) {
            int x0 = i * TILE, y0 = j * TILE;
            int x1 = x0 + TILE < W ? x0 + TILE : W;
            int y1 = y0 + TILE < H ? y0 + TILE : H;
            unsigned lo = 255, hi = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    unsigned v = gray[(size_t)y * W + x];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
            expected[(size_t)j * tx + i] = (hi - lo) >= (unsigned)T ? 1 : 0;
        }
    }

    try {
        auto r = atj_gpu::tile_contrast(gray.data(), W, H, TILE, T);
        bool ok = r.tiles_x == tx && r.tiles_y == ty && r.active == expected;
        int active = 0;
        for (auto v : r.active) active += v;
        printf("tiles: %dx%d, active: %d, %s\n", r.tiles_x, r.tiles_y, active,
               ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        printf("error: %s\n", e.what());
        return 1;
    }
}
