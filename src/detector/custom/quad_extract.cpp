#include "quad_extract.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace atj_custom {

namespace {

struct Pt {
    int x;
    int y;
};

inline long long cross(const Pt& o, const Pt& a, const Pt& b) {
    return (long long)(a.x - o.x) * (b.y - o.y) -
           (long long)(a.y - o.y) * (b.x - o.x);
}

std::vector<Pt> convex_hull(std::vector<Pt> pts) {
    std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) {
        return a.x != b.x ? a.x < b.x : a.y < b.y;
    });
    pts.erase(std::unique(pts.begin(), pts.end(),
                          [](const Pt& a, const Pt& b) {
                              return a.x == b.x && a.y == b.y;
                          }),
              pts.end());
    if (pts.size() < 3) return {};
    std::vector<Pt> hull;
    hull.reserve(pts.size() * 2);
    for (const Pt& p : pts) {
        while (hull.size() >= 2 &&
               cross(hull[hull.size() - 2], hull[hull.size() - 1], p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    }
    size_t lower = hull.size();
    for (int i = (int)pts.size() - 2; i >= 0; --i) {
        while (hull.size() > lower &&
               cross(hull[hull.size() - 2], hull[hull.size() - 1], pts[i]) <= 0)
            hull.pop_back();
        hull.push_back(pts[i]);
    }
    hull.pop_back();
    return hull;
}

double polygon_area_pts(const std::vector<Pt>& p) {
    long long s = 0;
    const size_t n = p.size();
    for (size_t i = 0; i < n; ++i) {
        const Pt& a = p[i];
        const Pt& b = p[(i + 1) % n];
        s += (long long)a.x * b.y - (long long)b.x * a.y;
    }
    return std::fabs((double)s) * 0.5;
}

double polygon_area(const float* c, int n) {
    double a = 0.0;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        a += (double)c[2 * i] * c[2 * j + 1] - (double)c[2 * j] * c[2 * i + 1];
    }
    return std::fabs(a) * 0.5;
}

float sample_gray(const uint8_t* gray, int w, int h, double x, double y) {
    if (x < 0.0) x = 0.0;
    if (y < 0.0) y = 0.0;
    if (x > w - 1) x = w - 1;
    if (y > h - 1) y = h - 1;
    int x0 = (int)std::floor(x);
    int y0 = (int)std::floor(y);
    int x1 = x0 + 1 < w ? x0 + 1 : x0;
    int y1 = y0 + 1 < h ? y0 + 1 : y0;
    double fx = x - x0;
    double fy = y - y0;
    double v00 = gray[y0 * w + x0];
    double v10 = gray[y0 * w + x1];
    double v01 = gray[y1 * w + x0];
    double v11 = gray[y1 * w + x1];
    return (float)((v00 * (1 - fx) + v10 * fx) * (1 - fy) +
                   (v01 * (1 - fx) + v11 * fx) * fy);
}

struct Line {
    bool valid = false;
    double nx = 0.0, ny = 0.0, d = 0.0;  // unit normal, n . x = d
};

Line fit_edge(const uint8_t* gray, int w, int h, float x0, float y0, float x1,
              float y1) {
    Line line;
    double dx = (double)x1 - x0;
    double dy = (double)y1 - y0;
    double len = std::sqrt(dx * dx + dy * dy);
    if (len < 4.0) return line;
    double ux = dx / len, uy = dy / len;
    double nx = -uy, ny = ux;

    const int N = 7;
    double sum_w = 0.0, cx = 0.0, cy = 0.0;
    double pxx = 0.0, pxy = 0.0, pyy = 0.0;
    int used = 0;
    for (int j = 0; j < N; ++j) {
        double t = 0.2 + 0.6 * (double)j / (N - 1);
        double qx = x0 + t * dx;
        double qy = y0 + t * dy;

        double best_s = 0.0, best_g = -1.0;
        double gm[7];  // s = -1.5 .. 1.5 step 0.5
        for (int k = 0; k < 7; ++k) {
            double s = -1.5 + 0.5 * k;
            double sx = qx + nx * s;
            double sy = qy + ny * s;
            double gx = 0.5 * (sample_gray(gray, w, h, sx + 1.0, sy) -
                               sample_gray(gray, w, h, sx - 1.0, sy));
            double gy = 0.5 * (sample_gray(gray, w, h, sx, sy + 1.0) -
                               sample_gray(gray, w, h, sx, sy - 1.0));
            double g = std::sqrt(gx * gx + gy * gy);
            gm[k] = g;
            if (g > best_g) {
                best_g = g;
                best_s = s;
            }
        }
        if (best_g < 6.0) continue;
        int kbest = (int)std::lround((best_s + 1.5) / 0.5);
        double off = 0.0;
        if (kbest > 0 && kbest < 6) {
            double g0 = gm[kbest - 1], g1 = gm[kbest], g2 = gm[kbest + 1];
            double denom = g0 - 2.0 * g1 + g2;
            if (std::fabs(denom) > 1e-9) {
                off = 0.5 * (g0 - g2) / denom;
                if (off > 0.5) off = 0.5;
                if (off < -0.5) off = -0.5;
            }
        }
        double s_ref = best_s + 0.5 * off;
        double px = qx + nx * s_ref;
        double py = qy + ny * s_ref;
        double wgt = best_g;
        sum_w += wgt;
        cx += wgt * px;
        cy += wgt * py;
        pxx += wgt * px * px;
        pxy += wgt * px * py;
        pyy += wgt * py * py;
        ++used;
    }
    if (used < 3 || sum_w <= 0.0) return line;
    cx /= sum_w;
    cy /= sum_w;
    double cxx = pxx / sum_w - cx * cx;
    double cxy = pxy / sum_w - cx * cy;
    double cyy = pyy / sum_w - cy * cy;
    double theta = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
    double dirx = std::cos(theta), diry = std::sin(theta);
    line.nx = -diry;
    line.ny = dirx;
    line.d = line.nx * cx + line.ny * cy;
    line.valid = std::isfinite(line.d);
    return line;
}

bool intersect(const Line& a, const Line& b, double& x, double& y) {
    if (!a.valid || !b.valid) return false;
    double det = a.nx * b.ny - a.ny * b.nx;
    if (std::fabs(det) < 0.1) return false;
    x = (a.d * b.ny - b.d * a.ny) / det;
    y = (a.nx * b.d - b.nx * a.d) / det;
    return std::isfinite(x) && std::isfinite(y);
}

double quad_area(const Pt& a, const Pt& b, const Pt& c, const Pt& d) {
    long long s = (long long)a.x * b.y - (long long)b.x * a.y +
                  (long long)b.x * c.y - (long long)c.x * b.y +
                  (long long)c.x * d.y - (long long)d.x * c.y +
                  (long long)d.x * a.y - (long long)a.x * d.y;
    return std::fabs((double)s) * 0.5;
}

// Pick the 4 hull vertices forming the largest-area quadrilateral. For small
// hulls (typical for a marker) brute force over 4-subsets; fall back to
// least-ear-area removal for large hulls.
std::vector<Pt> quad_from_hull(const std::vector<Pt>& hull) {
    const size_t n = hull.size();
    if (n == 4) return hull;
    if (n <= 20) {
        size_t bi = 0, bj = 1, bk = 2, bl = 3;
        double best = -1.0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j)
                for (size_t k = j + 1; k < n; ++k)
                    for (size_t l = k + 1; l < n; ++l) {
                        double a = quad_area(hull[i], hull[j], hull[k], hull[l]);
                        if (a > best) {
                            best = a;
                            bi = i;
                            bj = j;
                            bk = k;
                            bl = l;
                        }
                    }
        return {hull[bi], hull[bj], hull[bk], hull[bl]};
    }
    std::vector<Pt> h = hull;
    while (h.size() > 4) {
        size_t best_i = 0;
        long long best_a = -1;
        for (size_t i = 0; i < h.size(); ++i) {
            const Pt& a = h[(i + h.size() - 1) % h.size()];
            const Pt& b = h[i];
            const Pt& c = h[(i + 1) % h.size()];
            long long ar = std::llabs(cross(a, b, c));
            if (best_a < 0 || ar < best_a) {
                best_a = ar;
                best_i = i;
            }
        }
        h.erase(h.begin() + best_i);
    }
    return h;
}

}  // namespace

void refine_quad_corners(const uint8_t* gray, int width, int height,
                         float corners[8]) {
    if (!gray) return;
    Line edges[4];
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        edges[i] = fit_edge(gray, width, height, corners[2 * i],
                            corners[2 * i + 1], corners[2 * j],
                            corners[2 * j + 1]);
    }
    float out[8];
    for (int i = 0; i < 8; ++i) out[i] = corners[i];
    for (int i = 0; i < 4; ++i) {
        int prev = (i + 3) % 4;
        double x, y;
        if (!intersect(edges[prev], edges[i], x, y)) continue;
        double dx = x - corners[2 * i];
        double dy = y - corners[2 * i + 1];
        if (dx * dx + dy * dy > 9.0) continue;
        out[2 * i] = (float)x;
        out[2 * i + 1] = (float)y;
    }
    for (int i = 0; i < 8; ++i) corners[i] = out[i];
}

std::vector<QuadCandidate> extract_quads(const uint32_t* labels,
                                         const uint8_t* gray, int width,
                                         int height, double min_area,
                                         double max_area) {
    std::vector<QuadCandidate> out;
    if (!labels || width <= 0 || height <= 0) return out;
    const size_t n = (size_t)width * height;
    const int32_t kUnassigned = -1;

    // Group pixels by label. Labels are sparse canonical ids in [1, n].
    // First count pixels per label so tiny noise blobs are ignored without
    // allocating a vector per component.
    const int32_t kMinPixels = 12;
    std::vector<int32_t> count(n + 1, 0);
    for (size_t idx = 0; idx < n; ++idx) {
        uint32_t lb = labels[idx];
        if (lb != 0 && lb <= n) ++count[lb];
    }
    std::vector<int32_t> slot(n + 1, kUnassigned);
    std::vector<std::vector<Pt>> comps;
    std::vector<int> bb_minx, bb_maxx, bb_miny, bb_maxy;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = (size_t)y * width + x;
            uint32_t lb = labels[idx];
            if (lb == 0 || lb > n || count[lb] < kMinPixels) continue;
            // Only boundary pixels matter for the convex hull.
            bool boundary =
                (x == 0 || y == 0 || x == width - 1 || y == height - 1);
            if (!boundary) {
                boundary = labels[idx - 1] != lb || labels[idx + 1] != lb ||
                           labels[idx - width] != lb ||
                           labels[idx + width] != lb;
            }
            if (!boundary) continue;
            int32_t& s = slot[lb];
            if (s == kUnassigned) {
                s = (int32_t)comps.size();
                comps.emplace_back();
                bb_minx.push_back(x);
                bb_maxx.push_back(x);
                bb_miny.push_back(y);
                bb_maxy.push_back(y);
            } else {
                if (x < bb_minx[s]) bb_minx[s] = x;
                if (x > bb_maxx[s]) bb_maxx[s] = x;
                if (y < bb_miny[s]) bb_miny[s] = y;
                if (y > bb_maxy[s]) bb_maxy[s] = y;
            }
            comps[s].push_back({x, y});
        }
    }

    for (size_t ci = 0; ci < comps.size(); ++ci) {
        double bbox_area =
            (double)(bb_maxx[ci] - bb_minx[ci] + 1) *
            (double)(bb_maxy[ci] - bb_miny[ci] + 1);
        if (bbox_area < min_area) continue;
        const auto& pts = comps[ci];
        std::vector<Pt> hull = convex_hull(pts);
        if (hull.size() < 4) continue;
        if (hull.size() > 64) continue;
        if (polygon_area_pts(hull) < min_area) continue;
        std::vector<Pt> quad = quad_from_hull(hull);
        QuadCandidate q{};
        for (int i = 0; i < 4; ++i) {
            q.corners[2 * i] = (float)quad[i].x;
            q.corners[2 * i + 1] = (float)quad[i].y;
        }
        double area0 = polygon_area(q.corners, 4);
        if (area0 < min_area || area0 > max_area) continue;
        for (int i = 0; i < 8; ++i) q.approx_corners[i] = q.corners[i];
        q.area = (float)area0;
        out.push_back(q);
    }
    return out;
}

}  // namespace atj_custom
