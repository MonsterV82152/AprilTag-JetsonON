#pragma once

#include <cstdint>
#include <vector>

namespace atj_custom {

struct QuadCandidate {
    float corners[8];         // 4 (x, y) image points in cyclic order (refined)
    float approx_corners[8];  // corners before sub-pixel refinement
    float area;
};

// Extract convex 4-gon candidates from a labeled component image (labels from
// label_components_gpu/cpu; 0 = background). Corners are the unrefined hull
// quad; call refine_quad_corners for sub-pixel edge-fit corners.
std::vector<QuadCandidate> extract_quads(const uint32_t* labels,
                                         const uint8_t* gray, int width,
                                         int height, double min_area,
                                         double max_area);

// Sub-pixel refinement: fit the four edge lines to image gradients and
// intersect adjacent lines.
void refine_quad_corners(const uint8_t* gray, int width, int height,
                         float corners[8]);

}  // namespace atj_custom
