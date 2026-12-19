#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int ok;
    int id;
    int hamming;
    int corner_shift; /* canonical corners = input corners rotated left by corner_shift */
    float decision_margin;
} atj_decode_result;

/* Decode a tag36h11 candidate quad.
 * corners8: 4 (x, y) image points in cyclic order, any starting corner.
 * Returns 1 on success and fills *out, 0 otherwise. */
int atj_decode_tag(const uint8_t* gray, int width, int height,
                   const float* corners8, int max_hamming,
                   atj_decode_result* out);

#ifdef __cplusplus
}
#endif
