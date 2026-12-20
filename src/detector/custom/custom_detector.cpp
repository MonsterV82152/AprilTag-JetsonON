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

bool try_decode_quad(const uint8_t* gray, int w, int h, const float corners[8],
                     int max_hamming, atj_decode_result* dr, float canonical[8]) {
    for (int winding = 0; winding < 2; ++winding) {
        float in_corners[8];
        for (int i = 0; i < 4; ++i) {
            int j = winding == 0 ? i : (4 - i) & 3;
            in_corners[2 * i] = corners[2 * j];
            in_corners[2 * i + 1] = corners[2 * j + 1];
        }
        if (!atj_decode_tag(gray, w, h, in_corners, max_hamming, dr)) continue;
        for (int i = 0; i < 4; ++i) {
            int j = (i + dr->corner_shift) & 3;
            canonical[2 * i] = in_corners[2 * j];
            canonical[2 * i + 1] = in_corners[2 * j + 1];
        }
        return true;
    }
    return false;
}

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
        ncomp = atj_custom::label_components(binary.data(), w, h,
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

    // Sub-pixel refinement is comparatively expensive, so decode the hull
    // quad first; only refine decoded candidates and small quads (where
    // refinement can rescue a marginal decode).
    const float kRefineMaxArea = 4096.0f;
    std::map<int, Hit> best_by_id;

    for (const auto& cand : candidates) {
        atj_decode_result dr_a{};
        float canon_a[8];
        const bool ok_a = try_decode_quad(frame->gray, w, h, cand.corners,
                                          d->max_hamming, &dr_a, canon_a);
        atj_decode_result dr_r{};
        float canon_r[8];
        bool ok_r = false;
        if (ok_a || cand.area <= kRefineMaxArea) {
            float refined[8];
            std::memcpy(refined, cand.corners, sizeof(refined));
            atj_custom::refine_quad_corners(frame->gray, w, h, refined);
            ok_r = try_decode_quad(frame->gray, w, h, refined, d->max_hamming,
                                   &dr_r, canon_r);
        }
        const atj_decode_result* dr = nullptr;
        const float* canon = nullptr;
        if (ok_r && (!ok_a || dr_r.hamming <= dr_a.hamming)) {
            dr = &dr_r;
            canon = canon_r;
        } else if (ok_a) {
            dr = &dr_a;
            canon = canon_a;
        } else {
            continue;
        }
        Hit hit{};
        hit.id = dr->id;
        hit.margin = dr->decision_margin;
        hit.hamming = (uint8_t)dr->hamming;
        std::memcpy(hit.corners, canon, sizeof(hit.corners));
        auto it = best_by_id.find(hit.id);
        if (it == best_by_id.end() || hit.hamming < it->second.hamming ||
            (hit.hamming == it->second.hamming &&
             hit.margin > it->second.margin)) {
            best_by_id[hit.id] = hit;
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
