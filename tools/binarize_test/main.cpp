#include "binarize.h"

#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    const int W = 1280;
    const int H = 800;
    const int R = 7;
    const int C = 5;

    std::vector<uint8_t> gray((size_t)W * H, 128);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int v = 128 + (x * 40) / W - (y * 30) / H;
            gray[(size_t)y * W + x] = (uint8_t)v;
        }
    }
    for (int y = 200; y < 260; ++y)
        for (int x = 300; x < 360; ++x) gray[(size_t)y * W + x] = 20;
    for (int y = 500; y < 540; ++y)
        for (int x = 800; x < 840; ++x) gray[(size_t)y * W + x] = 240;

    std::vector<uint8_t> got((size_t)W * H, 99);
    try {
        atj_custom::adaptive_binarize(gray.data(), W, H, R, C, got.data());
    } catch (const std::exception& e) {
        printf("error: %s\n", e.what());
        return 1;
    }

    std::vector<int32_t> hsum((size_t)W * H);
    const int area = (2 * R + 1) * (2 * R + 1);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int32_t s = 0;
            for (int dx = -R; dx <= R; ++dx) {
                int xx = x + dx;
                if (xx < 0) xx = 0;
                if (xx >= W) xx = W - 1;
                s += gray[(size_t)y * W + xx];
            }
            hsum[(size_t)y * W + x] = s;
        }
    }
    size_t mismatches = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int32_t s = 0;
            for (int dy = -R; dy <= R; ++dy) {
                int yy = y + dy;
                if (yy < 0) yy = 0;
                if (yy >= H) yy = H - 1;
                s += hsum[(size_t)yy * W + x];
            }
            int32_t lhs = (int32_t)gray[(size_t)y * W + x] * area;
            int32_t rhs = s - C * area;
            uint8_t ref = lhs < rhs ? 1 : 0;
            if (ref != got[(size_t)y * W + x]) ++mismatches;
        }
    }
    printf("adaptive binarize 1280x800: mismatches=%zu, %s\n", mismatches,
           mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0 ? 0 : 1;
}
