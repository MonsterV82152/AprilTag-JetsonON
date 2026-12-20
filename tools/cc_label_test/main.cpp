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
    printf("small components: cpu=%d gpu=%d mismatches=%zu, %s\n", ncpu, ngpu,
           mismatches, ok ? "PASS" : "FAIL");

    // Large connected region: GPU iteration cap triggers the CPU fallback.
    std::vector<uint8_t> big((size_t)W * H, 0);
    for (int y = 20; y < 420; ++y)
        for (int x = 20; x < 620; ++x) big[(size_t)y * W + x] = 1;
    std::vector<uint32_t> big_cpu((size_t)W * H);
    std::vector<uint32_t> big_mix((size_t)W * H);
    int b_cpu = atj_custom::label_components_cpu(big.data(), W, H, big_cpu.data());
    int b_mix = atj_custom::label_components(big.data(), W, H, big_mix.data());
    size_t big_mis = 0;
    for (size_t i = 0; i < big_cpu.size(); ++i)
        if (big_cpu[i] != big_mix[i]) ++big_mis;
    bool big_ok = (b_cpu == b_mix) && (big_mis == 0) && (b_mix == 1);
    printf("large component fallback: cpu=%d mix=%d mismatches=%zu, %s\n",
           b_cpu, b_mix, big_mis, big_ok ? "PASS" : "FAIL");

    return (ok && big_ok) ? 0 : 1;
}
