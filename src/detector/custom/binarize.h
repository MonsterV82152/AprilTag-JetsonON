#pragma once

#include <cstdint>

namespace atj_custom {

// Adaptive threshold with a box window of (2*radius+1)^2.
// binary: width*height, 1 = dark (gray < local mean - c), 0 = bright.
void adaptive_binarize(const uint8_t* gray, int width, int height, int radius,
                       int c, uint8_t* binary);

}  // namespace atj_custom
