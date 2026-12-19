#ifndef ATJ_H
#define ATJ_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATJ_ABI_VERSION 0

typedef struct atj_detector atj_detector;

typedef struct {
    uint64_t frame_id;
    int64_t timestamp_ns;
    uint16_t width;
    uint16_t height;
    const uint8_t* gray;
} atj_frame;

typedef struct {
    int16_t id;
    float corners[8];
    float decision_margin;
    uint8_t hamming;
} atj_detection;

typedef struct {
    atj_detection* dets;
    uint32_t capacity;
    uint32_t count;
} atj_result;

typedef struct {
    uint32_t struct_size;
    int max_detections;
} atj_config;

atj_detector* atj_create(const atj_config* cfg);
void atj_detect(atj_detector* detector, const atj_frame* frame, atj_result* result);
void atj_destroy(atj_detector* detector);

#ifdef __cplusplus
}
#endif

#endif
