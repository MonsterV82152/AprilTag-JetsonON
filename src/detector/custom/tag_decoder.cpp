#include "tag_decoder.h"

#include "tag36h11_codes.h"

#include <cmath>
#include <utility>

namespace {

bool solve_homography(const double src[4][2], const double dst[4][2],
                      double H[3][3]) {
    // Solve for H mapping src (grid) -> dst (image).
    double a[8][9] = {};
    for (int i = 0; i < 4; ++i) {
        double x = src[i][0], y = src[i][1];
        double u = dst[i][0], v = dst[i][1];
        int r = 2 * i;
        a[r][0] = x;
        a[r][1] = y;
        a[r][2] = 1.0;
        a[r][6] = -x * u;
        a[r][7] = -y * u;
        a[r][8] = u;
        a[r + 1][3] = x;
        a[r + 1][4] = y;
        a[r + 1][5] = 1.0;
        a[r + 1][6] = -x * v;
        a[r + 1][7] = -y * v;
        a[r + 1][8] = v;
    }
    for (int col = 0; col < 8; ++col) {
        int piv = col;
        for (int r = col + 1; r < 8; ++r) {
            if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
        }
        if (std::fabs(a[piv][col]) < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 9; ++c) std::swap(a[col][c], a[piv][c]);
        }
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            double f = a[r][col] / a[col][col];
            if (f == 0.0) continue;
            for (int c = col; c < 9; ++c) a[r][c] -= f * a[col][c];
        }
    }
    double h[8];
    for (int i = 0; i < 8; ++i) h[i] = a[i][8] / a[i][i];
    H[0][0] = h[0];
    H[0][1] = h[1];
    H[0][2] = h[2];
    H[1][0] = h[3];
    H[1][1] = h[4];
    H[1][2] = h[5];
    H[2][0] = h[6];
    H[2][1] = h[7];
    H[2][2] = 1.0;
    return true;
}

float sample_bilinear(const uint8_t* gray, int w, int h, double x, double y) {
    if (x < 0.0) x = 0.0;
    if (y < 0.0) y = 0.0;
    if (x > w - 1) x = w - 1;
    if (y > h - 1) y = h - 1;
    int x0 = static_cast<int>(std::floor(x));
    int y0 = static_cast<int>(std::floor(y));
    int x1 = x0 + 1 < w ? x0 + 1 : x0;
    int y1 = y0 + 1 < h ? y0 + 1 : y0;
    double fx = x - x0;
    double fy = y - y0;
    double v00 = gray[y0 * w + x0];
    double v10 = gray[y0 * w + x1];
    double v01 = gray[y1 * w + x0];
    double v11 = gray[y1 * w + x1];
    return static_cast<float>((v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) +
                              (v01 * (1.0 - fx) + v11 * fx) * fy);
}

bool sample_grid(const uint8_t* gray, int w, int h, const double H[3][3],
                 float val[8][8]) {
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            double gx = c + 0.5;
            double gy = r + 0.5;
            double denom = H[2][0] * gx + H[2][1] * gy + H[2][2];
            if (std::fabs(denom) < 1e-12) return false;
            double px = (H[0][0] * gx + H[0][1] * gy + H[0][2]) / denom;
            double py = (H[1][0] * gx + H[1][1] * gy + H[1][2]) / denom;
            val[r][c] = sample_bilinear(gray, w, h, px, py);
        }
    }
    return true;
}

bool decode_grid(const float base[8][8], int shift, int max_hamming,
                 atj_decode_result* out) {
    // Reordering the quad corners by `shift` is equivalent to rotating the
    // sampled 8x8 grid: val_shift[r][c] = base[src_r][src_c].
    float val[8][8];
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            int sr, sc;
            if (shift == 0) {
                sr = r;
                sc = c;
            } else if (shift == 1) {
                sr = c;
                sc = 7 - r;
            } else if (shift == 2) {
                sr = 7 - r;
                sc = 7 - c;
            } else {
                sr = 7 - c;
                sc = r;
            }
            val[r][c] = base[sr][sc];
        }
    }
    float lo = 1e9f, hi = -1e9f;
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            if (val[r][c] < lo) lo = val[r][c];
            if (val[r][c] > hi) hi = val[r][c];
        }
    }
    if (hi - lo < 8.0f) return false;
    float thresh = 0.5f * (lo + hi);

    int border_dark = 0, border_total = 0;
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            if (r == 0 || r == 7 || c == 0 || c == 7) {
                ++border_total;
                if (val[r][c] < thresh) ++border_dark;
            }
        }
    }
    if (border_dark < border_total - 3) return false;

    uint64_t bits = 0;
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            if (val[r + 1][c + 1] > thresh) bits |= 1ULL << (r * 6 + c);
        }
    }
    int best_h = 99, best_id = -1;
    for (int id = 0; id < ATJ_TAG36H11_COUNT; ++id) {
        int d = __builtin_popcountll(bits ^ ATJ_TAG36H11_CODES[id]);
        if (d < best_h) {
            best_h = d;
            best_id = id;
            if (d == 0) break;
        }
    }
    if (best_id < 0 || best_h > max_hamming) return false;

    out->ok = 1;
    out->id = best_id;
    out->hamming = best_h;
    out->corner_shift = shift;
    out->decision_margin = (hi - lo) / 255.0f;
    return true;
}

}  // namespace

extern "C" int atj_decode_tag(const uint8_t* gray, int width, int height,
                              const float* corners8, int max_hamming,
                              atj_decode_result* out) {
    if (!out) return 0;
    out->ok = 0;
    out->id = -1;
    out->hamming = 99;
    out->corner_shift = 0;
    out->decision_margin = 0.0f;
    if (!gray || !corners8 || width <= 0 || height <= 0) return 0;

    double dst[4][2];
    for (int i = 0; i < 4; ++i) {
        dst[i][0] = corners8[2 * i];
        dst[i][1] = corners8[2 * i + 1];
    }
    static const double src[4][2] = {{0, 0}, {8, 0}, {8, 8}, {0, 8}};
    double H[3][3];
    if (!solve_homography(src, dst, H)) return 0;
    float base[8][8];
    if (!sample_grid(gray, width, height, H, base)) return 0;

    atj_decode_result best;
    best.ok = 0;
    best.id = -1;
    best.hamming = 1000;
    best.corner_shift = 0;
    best.decision_margin = 0.0f;
    for (int s = 0; s < 4; ++s) {
        atj_decode_result r;
        if (!decode_grid(base, s, max_hamming, &r)) continue;
        if (r.hamming < best.hamming) best = r;
    }
    if (best.hamming > max_hamming) return 0;
    *out = best;
    return 1;
}
