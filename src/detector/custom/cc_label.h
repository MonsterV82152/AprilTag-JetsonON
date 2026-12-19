#pragma once

#include <cstdint>

namespace atj_custom {

// 8-connected component labeling of a binary image (1 = foreground).
// Canonical labels: each foreground pixel stores (min pixel index in its
// component + 1); background = 0. Returns the number of components.
int label_components_gpu(const uint8_t* binary, int width, int height,
                         uint32_t* labels);
int label_components_cpu(const uint8_t* binary, int width, int height,
                         uint32_t* labels);

}  // namespace atj_custom
