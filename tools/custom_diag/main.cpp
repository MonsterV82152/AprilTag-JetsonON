// Diagnostic: run binarize -> CCL -> quad extraction -> decode on an image
// and print every candidate quad and its decode result.
#include "binarize.h"
#include "cc_label.h"
#include "quad_extract.h"
#include "tag_decoder.h"

#include <opencv2/imgcodecs.hpp>

#include <cstdio>
#include <cstdint>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: custom_diag <image.png>\n");
        return 2;
    }
    cv::Mat img = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 2;
    }
    const int w = img.cols, h = img.rows;
    std::vector<uint8_t> binary((size_t)w * h);
    std::vector<uint32_t> labels((size_t)w * h);
    atj_custom::adaptive_binarize(img.data, w, h, 7, 5, binary.data());
    int ncomp = atj_custom::label_components_gpu(binary.data(), w, h, labels.data());
    auto cands = atj_custom::extract_quads(labels.data(), img.data, w, h, 81.0,
                                           0.5 * (double)w * h);
    printf("components=%d candidates=%zu\n", ncomp, cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        const auto& c = cands[i];
        bool decoded = false;
        atj_decode_result dr{};
        for (int winding = 0; winding < 2 && !decoded; ++winding) {
            float in[8];
            for (int k = 0; k < 4; ++k) {
                int j = winding == 0 ? k : (4 - k) & 3;
                in[2 * k] = c.corners[2 * j];
                in[2 * k + 1] = c.corners[2 * j + 1];
            }
            if (atj_decode_tag(img.data, w, h, in, 1, &dr)) decoded = true;
        }
        printf("cand %zu area=%.1f %s", i, c.area, decoded ? "DECODED" : "no");
        if (decoded) printf(" id=%d hamming=%d shift=%d", dr.id, dr.hamming, dr.corner_shift);
        printf(" corners=");
        for (int k = 0; k < 4; ++k)
            printf("(%.1f,%.1f)%s", c.corners[2 * k], c.corners[2 * k + 1],
                   k == 3 ? "\n" : " ");
    }
    return 0;
}
