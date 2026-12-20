#include "cc_label.h"

#include <cstdint>
#include <vector>

namespace atj_custom {

int label_components_cpu(const uint8_t* binary, int width, int height,
                         uint32_t* labels) {
    const int n = width * height;
    for (int i = 0; i < n; ++i) labels[i] = 0;
    std::vector<int> stack;
    std::vector<int> comp;
    int count = 0;
    for (int start = 0; start < n; ++start) {
        if (!binary[start] || labels[start] != 0) continue;
        comp.clear();
        stack.clear();
        stack.push_back(start);
        labels[start] = 1;  // mark visited
        uint32_t min_idx = (uint32_t)start;
        while (!stack.empty()) {
            int cur = stack.back();
            stack.pop_back();
            comp.push_back(cur);
            if ((uint32_t)cur < min_idx) min_idx = (uint32_t)cur;
            int x = cur % width;
            int y = cur / width;
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = y + dy;
                if (yy < 0 || yy >= height) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int xx = x + dx;
                    if (xx < 0 || xx >= width) continue;
                    int q = yy * width + xx;
                    if (binary[q] && labels[q] == 0) {
                        labels[q] = 1;
                        stack.push_back(q);
                    }
                }
            }
        }
        uint32_t canon = min_idx + 1;
        for (int idx : comp) labels[idx] = canon;
        ++count;
    }
    return count;
}

int label_components(const uint8_t* binary, int width, int height,
                     uint32_t* labels) {
    int n = label_components_gpu(binary, width, height, labels);
    if (n >= 0) return n;
    return label_components_cpu(binary, width, height, labels);
}

}  // namespace atj_custom
