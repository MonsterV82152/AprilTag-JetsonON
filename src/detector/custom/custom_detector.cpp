#include <atj/atj.h>

#include "binarize.h"
#include "tag_decoder.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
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
    try {
        atj_custom::adaptive_binarize(frame->gray, w, h, d->radius, d->thresh_c,
                                      binary.data());
    } catch (...) {
        return;
    }

    cv::Mat bin(h, w, CV_8UC1, binary.data());
    std::vector<std::vector<cv::Point>> contours;
    try {
        cv::findContours(bin, contours, cv::RETR_LIST,
                         cv::CHAIN_APPROX_SIMPLE);
    } catch (...) {
        return;
    }

    cv::Mat gray(h, w, CV_8UC1, const_cast<uint8_t*>(frame->gray));
    const double min_area = 81.0;
    const double max_area = 0.5 * (double)w * h;
    std::map<int, Hit> best_by_id;

    for (const auto& contour : contours) {
        double area = cv::contourArea(contour);
        if (area < min_area || area > max_area) continue;
        double peri = cv::arcLength(contour, true);
        std::vector<cv::Point> approx;
        cv::approxPolyDP(contour, approx, 0.03 * peri, true);
        if (approx.size() != 4) continue;
        if (!cv::isContourConvex(approx)) continue;

        std::vector<cv::Point2f> pts(4);
        for (int i = 0; i < 4; ++i) {
            pts[i] = cv::Point2f((float)approx[i].x, (float)approx[i].y);
        }
        try {
            cv::cornerSubPix(gray, pts, cv::Size(3, 3), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::EPS +
                                                  cv::TermCriteria::COUNT,
                                              20, 0.01));
        } catch (...) {
            // keep approximate corners
        }

        bool decoded = false;
        for (int winding = 0; winding < 2 && !decoded; ++winding) {
            float in_corners[8];
            for (int i = 0; i < 4; ++i) {
                int j = winding == 0 ? i : (4 - i) & 3;
                in_corners[2 * i] = pts[j].x;
                in_corners[2 * i + 1] = pts[j].y;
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
