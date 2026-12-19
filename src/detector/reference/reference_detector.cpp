#include <atj/atj.h>

#include <opencv2/aruco.hpp>
#include <opencv2/core.hpp>

#include <new>
#include <vector>

struct atj_detector {
    cv::Ptr<cv::aruco::Dictionary> dict;
    cv::Ptr<cv::aruco::DetectorParameters> params;
    int max_detections;
};

extern "C" atj_detector* atj_create(const atj_config* cfg) {
    auto* d = new (std::nothrow) atj_detector();
    if (!d) return nullptr;
    d->dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    d->params = cv::aruco::DetectorParameters::create();
    d->max_detections = (cfg && cfg->max_detections > 0) ? cfg->max_detections : 64;
    return d;
}

extern "C" void atj_detect(atj_detector* d, const atj_frame* frame,
                           atj_result* result) {
    if (!result) return;
    result->count = 0;
    if (!d || !frame || !result->dets || !frame->gray || frame->width == 0 ||
        frame->height == 0)
        return;

    cv::Mat img(frame->height, frame->width, CV_8UC1,
                const_cast<uint8_t*>(frame->gray));
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    try {
        cv::aruco::detectMarkers(img, d->dict, corners, ids, d->params);
    } catch (...) {
        return;
    }

    uint32_t n = 0;
    const uint32_t cap = result->capacity;
    for (size_t i = 0; i < ids.size() && n < cap && n < (uint32_t)d->max_detections; ++i) {
        if (corners[i].size() != 4) continue;
        atj_detection& det = result->dets[n++];
        det.id = static_cast<int16_t>(ids[i]);
        for (int c = 0; c < 4; ++c) {
            det.corners[2 * c] = corners[i][c].x;
            det.corners[2 * c + 1] = corners[i][c].y;
        }
        det.decision_margin = 0.0f;
        det.hamming = 0;
    }
    result->count = n;
}

extern "C" void atj_destroy(atj_detector* d) { delete d; }
