#include <atj/atj.h>

#include "binarize.h"
#include "cc_label.h"
#include "quad_extract.h"
#include "tag_decoder.h"

#include <cstring>
#include <map>
#include <new>
#include <vector>

struct atj_detector {
    int max_detections;
    int radius;
    int thresh_c;
    int max_hamming;
};

namespace {

struct Hit {
    int id;
    float corners[8];
    float margin;
    uint8_t hamming;
};

}  // namespace

extern "C" atj_detector* atj_create(const atj_config* cfg) {
    auto* d = new (std::nothrow) atj_detector();
    if (!d) return nullptr;
    d->max_detections = (cfg && cfg->max_detections > 0) ? cfg->max_detections : 64;
    d->radius = 7;
    d->thresh_c = 5;
    d->max_hamming = 1;
    return d;
}

extern "C" void atj_detect(atj_detector* d, const atj_frame* frame,
                           atj_result* result) {
    if (!result) return;
    result->count = 0;
    if (!d || !frame || !result->dets || !frame->gray || frame->width == 0 ||
        frame->height == 0)
        return;

    const int w = frame->width;
    const int h = frame->height;
    std::vector<uint8_t> binary((size_t)w * h);
    std::vector<uint32_t> labels((size_t)w * h);
    int ncomp = 0;
    try {
        atj_custom::adaptive_binarize(frame->gray, w, h, d->radius, d->thresh_c,
                                      binary.data());
        ncomp = atj_custom::label_components_gpu(binary.data(), w, h,
                                                 labels.data());
    } catch (...) {
        return;
    }
    if (ncomp <= 0) return;

    const double min_area = 81.0;
    const double max_area = 0.5 * (double)w * h;
    const std::vector<atj_custom::QuadCandidate> candidates =
        atj_custom::extract_quads(labels.data(), frame->gray, w, h, min_area,
                                  max_area);
    std::map<int, Hit> best_by_id;

    for (const auto& cand : candidates) {
        bool decoded = false;
        const float* corner_sets[2] = {cand.corners, cand.approx_corners};
        for (int cs = 0; cs < 2 && !decoded; ++cs) {
            for (int winding = 0; winding < 2 && !decoded; ++winding) {
                const float* src_c = corner_sets[cs];
                float in_corners[8];
                for (int i = 0; i < 4; ++i) {
                    int j = winding == 0 ? i : (4 - i) & 3;
                    in_corners[2 * i] = src_c[2 * j];
                    in_corners[2 * i + 1] = src_c[2 * j + 1];
                }
                atj_decode_result dr;
                if (!atj_decode_tag(frame->gray, w, h, in_corners, d->max_hamming,
                                    &dr))
                    continue;
                Hit hit{};
                hit.id = dr.id;
                hit.margin = dr.decision_margin;
                hit.hamming = (uint8_t)dr.hamming;
                for (int i = 0; i < 4; ++i) {
                    int j = (i + dr.corner_shift) & 3;
                    hit.corners[2 * i] = in_corners[2 * j];
                    hit.corners[2 * i + 1] = in_corners[2 * j + 1];
                }
                auto it = best_by_id.find(hit.id);
                if (it == best_by_id.end() ||
                    hit.hamming < it->second.hamming ||
                    (hit.hamming == it->second.hamming &&
                     hit.margin > it->second.margin)) {
                    best_by_id[hit.id] = hit;
                }
                decoded = true;
            }
        }
    }

    uint32_t n = 0;
    for (const auto& kv : best_by_id) {
        if (n >= result->capacity || n >= (uint32_t)d->max_detections) break;
        const Hit& hit = kv.second;
        atj_detection& det = result->dets[n++];
        det.id = (int16_t)hit.id;
        std::memcpy(det.corners, hit.corners, sizeof(det.corners));
        det.decision_margin = hit.margin;
        det.hamming = hit.hamming;
    }
    result->count = n;
}

extern "C" void atj_destroy(atj_detector* d) { delete d; }
