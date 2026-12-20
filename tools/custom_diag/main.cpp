// Diagnostic: run binarize -> CCL -> quad extraction -> decode on an image,
// print per-stage timings and every candidate quad with its decode result.
#include "binarize.h"
#include "cc_label.h"
#include "quad_extract.h"
#include "tag_decoder.h"

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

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
    double t0 = now_ms();
    atj_custom::adaptive_binarize(img.data, w, h, 7, 5, binary.data());
    double t1 = now_ms();
    int ncomp = atj_custom::label_components(binary.data(), w, h, labels.data());
    double t2 = now_ms();
    auto cands = atj_custom::extract_quads(labels.data(), img.data, w, h, 81.0,
                                           0.5 * (double)w * h);
    double t3 = now_ms();
    printf("components=%d candidates=%zu\n", ncomp, cands.size());
    printf("timing ms: binarize=%.2f ccl=%.2f quads=%.2f\n", t1 - t0, t2 - t1,
           t3 - t2);
    double t_decode = 0.0;
    int decoded_count = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const auto& c = cands[i];
        bool decoded = false;
        atj_decode_result dr{};
        double td0 = now_ms();
        float refined[8];
        std::memcpy(refined, c.corners, sizeof(refined));
        atj_custom::refine_quad_corners(img.data, w, h, refined);
        const float* corner_sets[2] = {refined, c.corners};
        for (int cs = 0; cs < 2 && !decoded; ++cs) {
            for (int winding = 0; winding < 2 && !decoded; ++winding) {
                const float* src_c = corner_sets[cs];
                float in[8];
                for (int k = 0; k < 4; ++k) {
                    int j = winding == 0 ? k : (4 - k) & 3;
                    in[2 * k] = src_c[2 * j];
                    in[2 * k + 1] = src_c[2 * j + 1];
                }
                if (atj_decode_tag(img.data, w, h, in, 1, &dr)) decoded = true;
            }
        }
        t_decode += now_ms() - td0;
        if (decoded) ++decoded_count;
        printf("cand %zu area=%.1f %s", i, c.area, decoded ? "DECODED" : "no");
        if (decoded) printf(" id=%d hamming=%d shift=%d", dr.id, dr.hamming, dr.corner_shift);
        printf("\n");
    }
    printf("timing ms: decode+refine=%.2f decoded=%d\n", t_decode, decoded_count);
    return 0;
}
