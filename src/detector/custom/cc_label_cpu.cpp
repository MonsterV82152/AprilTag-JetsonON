#include "cc_label.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace atj_custom {

int label_components_cpu(const uint8_t* binary, int width, int height,
                         uint32_t* labels) {
    const int n = width * height;
    for (int i = 0; i < n; ++i) labels[i] = 0;

    // Two-pass 8-connected labeling with union-find. Provisional labels start
    // at 1 (index 0 unused). min_idx tracks the smallest pixel index per root
    // so output labels match the GPU path's canonical labeling.
    std::vector<uint32_t> parent;
    std::vector<uint32_t> min_idx;
    size_t cap = (size_t)n / 4 + 16;
    parent.reserve(cap);
    min_idx.reserve(cap);
    parent.push_back(0);
    min_idx.push_back(0);

    auto find = [&](uint32_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return a;
        if (a > b) std::swap(a, b);
        parent[b] = a;
        if (min_idx[b] < min_idx[a]) min_idx[a] = min_idx[b];
        return a;
    };

    for (int y = 0; y < height; ++y) {
        const int row = y * width;
        const int prow = row - width;
        for (int x = 0; x < width; ++x) {
            int idx = row + x;
            if (!binary[idx]) continue;
            uint32_t nb[4];
            int cnt = 0;
            if (x > 0 && labels[idx - 1]) nb[cnt++] = labels[idx - 1];
            if (y > 0) {
                if (x > 0 && labels[prow + x - 1]) nb[cnt++] = labels[prow + x - 1];
                if (labels[prow + x]) nb[cnt++] = labels[prow + x];
                if (x + 1 < width && labels[prow + x + 1])
                    nb[cnt++] = labels[prow + x + 1];
            }
            if (cnt == 0) {
                uint32_t lab = (uint32_t)parent.size();
                parent.push_back(lab);
                min_idx.push_back((uint32_t)idx);
                labels[idx] = lab;
            } else {
                uint32_t root = nb[0];
                for (int k = 1; k < cnt; ++k) root = unite(root, nb[k]);
                root = find(root);
                if ((uint32_t)idx < min_idx[root]) min_idx[root] = (uint32_t)idx;
                labels[idx] = root;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        if (!binary[i]) continue;
        uint32_t root = find(labels[i]);
        labels[i] = min_idx[root] + 1;
    }
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (labels[i] == (uint32_t)(i + 1)) ++count;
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
