#include "cc_label.h"

#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    const int W = 640;
    const int H = 480;
    std::vector<uint8_t> binary((size_t)W * H, 0);
    auto fill = [&](int x0, int y0, int x1, int y1, uint8_t v) {
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) binary[(size_t)y * W + x] = v;
    };
    fill(100, 100, 160, 160, 1);
    fill(110, 110, 150, 150, 0);  // ring with hole
    fill(300, 200, 380, 280, 1);
    for (int i = 0; i < 40; ++i) binary[(size_t)(50 + i) * W + (500 + i)] = 1;
    fill(10, 400, 14, 404, 1);
    for (int i = 0; i < 20; ++i) binary[(size_t)(300 + i) * W + 600] = 1;
    binary[(size_t)300 * W + 601] = 1;  // diagonal touch (8-connectivity)

    std::vector<uint32_t> cpu((size_t)W * H);
    std::vector<uint32_t> gpu((size_t)W * H);
    int ncpu = atj_custom::label_components_cpu(binary.data(), W, H, cpu.data());
    int ngpu;
    try {
        ngpu = atj_custom::label_components_gpu(binary.data(), W, H, gpu.data());
    } catch (const std::exception& e) {
        printf("error: %s\n", e.what());
        return 1;
    }
    size_t mismatches = 0;
    for (size_t i = 0; i < cpu.size(); ++i)
        if (cpu[i] != gpu[i]) ++mismatches;
    bool ok = (ncpu == ngpu) && (mismatches == 0);
    printf("label components: cpu=%d gpu=%d mismatches=%zu, %s\n", ncpu, ngpu,
           mismatches, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
