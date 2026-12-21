// Mogu C++17 Native Numerical & Calligraphic Geometry Kernel Accelerator
// Build: g++ -O3 -march=native -shared -fPIC -std=c++17 scripts/mogu_native.cpp -o scripts/libmogu_native.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

inline void normalize_vec(double dx, double dy, double& tx, double& ty) {
    const double n = std::hypot(dx, dy);
    if (n < 1e-9) {
        tx = 1.0;
        ty = 0.0;
    } else {
        tx = dx / n;
        ty = dy / n;
    }
}

// 1D exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher, O(N))
void edt_1d(const double* f, int n, double* d, int* v, double* z) {
    int k = 0;
    v[0] = 0;
    z[0] = -1e20;
    z[1] = 1e20;
    for (int q = 1; q < n; ++q) {
        double s = ((f[q] + static_cast<double>(q) * q) - (f[v[k]] + static_cast<double>(v[k]) * v[k])) /
                   (2.0 * (q - v[k]));
        while (s <= z[k]) {
            --k;
            s = ((f[q] + static_cast<double>(q) * q) - (f[v[k]] + static_cast<double>(v[k]) * v[k])) /
                (2.0 * (q - v[k]));
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e20;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        const double diff = q - v[k];
        d[q] = diff * diff + f[v[k]];
    }
}

}  // namespace

extern "C" {

// 1. Bidirectional Chamfer distance between two 2D polylines A (na x 2) and B (nb x 2)
double mogu_chamfer_pair(const double* A, int na, const double* B, int nb) {
    if (na <= 0 || nb <= 0) return 1e9;
    double sum_ab = 0.0;
    for (int i = 0; i < na; ++i) {
        const double ax = A[2 * i], ay = A[2 * i + 1];
        double best = 1e30;
        for (int j = 0; j < nb; ++j) {
            const double dx = ax - B[2 * j];
            const double dy = ay - B[2 * j + 1];
            const double d2 = dx * dx + dy * dy;
            if (d2 < best) best = d2;
        }
        sum_ab += std::sqrt(best);
    }
    double sum_ba = 0.0;
    for (int j = 0; j < nb; ++j) {
        const double bx = B[2 * j], by = B[2 * j + 1];
        double best = 1e30;
        for (int i = 0; i < na; ++i) {
            const double dx = bx - A[2 * i];
            const double dy = by - A[2 * i + 1];
            const double d2 = dx * dx + dy * dy;
            if (d2 < best) best = d2;
        }
        sum_ba += std::sqrt(best);
    }
    return 0.5 * (sum_ab / na + sum_ba / nb);
}

// 2. Batch pairwise bidirectional Chamfer matrix for fixed-K resampled strokes:
//    A: (n_a, K, 2), B: (n_b, K, 2) -> out: (n_a, n_b)
void mogu_chamfer_matrix(const double* A, int n_a, const double* B, int n_b, int K, double* out) {
    const int stride = 2 * K;
    for (int i = 0; i < n_a; ++i) {
        const double* ai = A + i * stride;
        double* row = out + i * n_b;
        for (int j = 0; j < n_b; ++j) {
            row[j] = mogu_chamfer_pair(ai, K, B + j * stride, K);
        }
    }
}

// 3. Arc-length uniform resampling of a 2D polyline (n_in x 2) -> (k_out x 2)
void mogu_resample_polyline(const double* in_pts, int n_in, int k_out, double* out_pts) {
    if (n_in <= 0 || k_out <= 0) return;
    if (n_in == 1) {
        for (int k = 0; k < k_out; ++k) {
            out_pts[2 * k] = in_pts[0];
            out_pts[2 * k + 1] = in_pts[1];
        }
        return;
    }
    std::vector<double> cum(n_in, 0.0);
    for (int i = 1; i < n_in; ++i) {
        const double dx = in_pts[2 * i] - in_pts[2 * (i - 1)];
        const double dy = in_pts[2 * i + 1] - in_pts[2 * (i - 1) + 1];
        cum[i] = cum[i - 1] + std::sqrt(dx * dx + dy * dy);
    }
    const double total = cum[n_in - 1];
    if (total < 1e-12) {
        for (int k = 0; k < k_out; ++k) {
            out_pts[2 * k] = in_pts[0];
            out_pts[2 * k + 1] = in_pts[1];
        }
        return;
    }
    int seg = 0;
    for (int k = 0; k < k_out; ++k) {
        const double target = (k_out == 1) ? 0.0 : (total * static_cast<double>(k) / static_cast<double>(k_out - 1));
        while (seg + 1 < n_in - 1 && cum[seg + 1] < target) ++seg;
        const double s0 = cum[seg], s1 = cum[seg + 1];
        const double t = (s1 - s0 > 1e-12) ? (target - s0) / (s1 - s0) : 0.0;
        out_pts[2 * k]     = in_pts[2 * seg]     + t * (in_pts[2 * (seg + 1)]     - in_pts[2 * seg]);
        out_pts[2 * k + 1] = in_pts[2 * seg + 1] + t * (in_pts[2 * (seg + 1) + 1] - in_pts[2 * seg + 1]);
    }
}

// 4. Variable-width ribbon left/right contour generator (legacy fast path):
void mogu_ribbon_polygon(const double* pts, const double* rl, const double* rr, int n, double* out_poly) {
    if (n < 2) return;
    for (int i = 0; i < n; ++i) {
        const double x = pts[2 * i], y = pts[2 * i + 1];
        double dx, dy;
        if (i == 0) {
            dx = pts[2] - x;
            dy = pts[3] - y;
        } else if (i == n - 1) {
            dx = x - pts[2 * (n - 2)];
            dy = y - pts[2 * (n - 2) + 1];
        } else {
            dx = pts[2 * (i + 1)] - pts[2 * (i - 1)];
            dy = pts[2 * (i + 1) + 1] - pts[2 * (i - 1) + 1];
        }
        const double norm = std::sqrt(dx * dx + dy * dy);
        const double nx = (norm < 1e-6) ? 0.0 : (-dy / norm);
        const double ny = (norm < 1e-6) ? -1.0 : (dx / norm);
        out_poly[2 * i]     = x + nx * rl[i];
        out_poly[2 * i + 1] = y + ny * rl[i];
        const int ri = 2 * n - 1 - i;
        out_poly[2 * ri]     = x - nx * rr[i];
        out_poly[2 * ri + 1] = y - ny * rr[i];
    }
}

// 5. True 2D Multi-Configuration Calligraphic Brush-Tip & Corner Sculpting Kernel (Y-up TTF coordinates)
//    entry_code: 0=round_hidden, 1=square_chisel, 2=silkworm_head, 3=sharp_tip
//    exit_code:  0=round_stop,   1=heavy_dunbi,   2=swallow_tail,  3=needle_tip, 4=hook_flick
//    Returns actual number of vertices written to out_poly (max capacity = max_out).
int mogu_sculpt_stroke_polygon(
    const double* pts, const double* rl, const double* rr, int n,
    int entry_code, int exit_code,
    double corner_bevel, double chisel_angle_deg,
    double* out_poly, int max_out
) {
    if (n < 2 || max_out < 8) return 0;

    std::vector<double> lx, ly, rx, ry;
    lx.reserve(n + 16);
    ly.reserve(n + 16);
    rx.reserve(n + 16);
    ry.reserve(n + 16);

    // Precompute unit segment tangents
    std::vector<double> stx(n - 1), sty(n - 1);
    for (int i = 0; i < n - 1; ++i) {
        normalize_vec(pts[2 * (i + 1)] - pts[2 * i], pts[2 * (i + 1) + 1] - pts[2 * i + 1], stx[i], sty[i]);
    }

    // Build left and right ribbons with outer-square / inner-round corner carving
    for (int i = 0; i < n; ++i) {
        const double x = pts[2 * i], y = pts[2 * i + 1];
        double tx, ty;
        bool is_corner = false;
        double cross_turn = 0.0;
        if (i == 0) {
            tx = stx[0]; ty = sty[0];
        } else if (i == n - 1) {
            tx = stx[n - 2]; ty = sty[n - 2];
        } else {
            const double t0x = stx[i - 1], t0y = sty[i - 1];
            const double t1x = stx[i],     t1y = sty[i];
            const double dot_t = t0x * t1x + t0y * t1y;
            cross_turn = t0x * t1y - t0y * t1x;
            if (dot_t < 0.55 && corner_bevel > 0.01) {
                is_corner = true;
            }
            normalize_vec(t0x + t1x, t0y + t1y, tx, ty);
        }
        const double nx = -ty;
        const double ny = tx;

        if (is_corner) {
            const double t0x = stx[i - 1], t0y = sty[i - 1];
            const double t1x = stx[i],     t1y = sty[i];
            const double n0x = -t0y, n0y = t0x;
            const double n1x = -t1y, n1y = t1x;
            const double bevel_lift = 1.0 + std::min(0.45, corner_bevel);
            // In Y-up coords: clockwise turn (cross_turn < 0, e.g. heng -> shu) has LEFT as outer shoulder
            if (cross_turn < 0.0) {
                // Outer side (left): crisp beveled square shoulder (外方)
                const double r_out = rl[i];
                const double miter_x = x + (n0x + n1x) * 0.56 * r_out * bevel_lift + (t0x - t1x) * 0.20 * r_out * corner_bevel;
                const double miter_y = y + (n0y + n1y) * 0.56 * r_out * bevel_lift + (t0y - t1y) * 0.20 * r_out * corner_bevel;
                lx.push_back(x + n0x * r_out * 1.02);
                ly.push_back(y + n0y * r_out * 1.02);
                lx.push_back(miter_x);
                ly.push_back(miter_y);
                lx.push_back(x + n1x * r_out * 1.02);
                ly.push_back(y + n1y * r_out * 1.02);
                // Inner side (right): smooth clamped inner fillet (内圆)
                rx.push_back(x - nx * rr[i] * 0.82);
                ry.push_back(y - ny * rr[i] * 0.82);
            } else {
                // Outer side (right): crisp beveled square shoulder
                const double r_out = rr[i];
                const double miter_x = x - (n0x + n1x) * 0.56 * r_out * bevel_lift + (t0x - t1x) * 0.20 * r_out * corner_bevel;
                const double miter_y = y - (n0y + n1y) * 0.56 * r_out * bevel_lift + (t0y - t1y) * 0.20 * r_out * corner_bevel;
                rx.push_back(x - n0x * r_out * 1.02);
                ry.push_back(y - n0y * r_out * 1.02);
                rx.push_back(miter_x);
                ry.push_back(miter_y);
                rx.push_back(x - n1x * r_out * 1.02);
                ry.push_back(y - n1y * r_out * 1.02);
                // Inner side (left): smooth clamped inner fillet
                lx.push_back(x + nx * rl[i] * 0.82);
                ly.push_back(y + ny * rl[i] * 0.82);
            }
        } else {
            lx.push_back(x + nx * rl[i]);
            ly.push_back(y + ny * rl[i]);
            rx.push_back(x - nx * rr[i]);
            ry.push_back(y - ny * rr[i]);
        }
    }

    // Build Entry Cap (transitions from right[0] -> entry geometry -> left[0])
    std::vector<double> cap_entry_x, cap_entry_y;
    {
        const double x0 = pts[0], y0 = pts[1];
        const double tx = stx[0], ty = sty[0];
        const double nx = -ty, ny = tx;
        const double r0 = 0.5 * (rl[0] + rr[0]);
        if (entry_code == 1) {
            // square_chisel: 45-degree oblique brush blade cut (Shoujin / Ouyang Kai)
            const double ang = chisel_angle_deg * kPi / 180.0;
            const double back_l = std::max(0.25, std::sin(ang)) * r0 * 0.78;
            const double back_r = std::max(0.15, std::cos(ang)) * r0 * 0.32;
            // Lower-right bevel corner -> sharp upper-left chisel blade -> shoulder press
            cap_entry_x.push_back(x0 - tx * back_r - nx * rr[0] * 0.92);
            cap_entry_y.push_back(y0 - ty * back_r - ny * rr[0] * 0.92);
            cap_entry_x.push_back(x0 - tx * back_l + nx * rl[0] * 1.11);
            cap_entry_y.push_back(y0 - ty * back_l + ny * rl[0] * 1.11);
            cap_entry_x.push_back(x0 + tx * (r0 * 0.12) + nx * rl[0] * 1.07);
            cap_entry_y.push_back(y0 + ty * (r0 * 0.12) + ny * rl[0] * 1.07);
        } else if (entry_code == 2) {
            // silkworm_head (蚕头): rounded reverse-entry teardrop head
            for (int k = 1; k <= 5; ++k) {
                const double a = -0.5 * kPi - kPi * (static_cast<double>(k) / 6.0);
                const double ct = std::cos(a), st = std::sin(a);
                const double rx_e = r0 * 0.72;
                const double ry_e = r0 * 1.18;
                cap_entry_x.push_back(x0 + tx * (ct * rx_e) + nx * (st * ry_e));
                cap_entry_y.push_back(y0 + ty * (ct * rx_e) + ny * (st * ry_e));
            }
        } else if (entry_code == 3) {
            // sharp_tip (露锋尖入): sleek tapered entry point
            cap_entry_x.push_back(x0 - tx * (r0 * 0.75) + nx * (r0 * 0.08));
            cap_entry_y.push_back(y0 - ty * (r0 * 0.75) + ny * (r0 * 0.08));
        } else {
            // round_hidden (藏锋圆起): 4-point smooth semicircular cap
            for (int k = 1; k <= 4; ++k) {
                const double a = -0.5 * kPi - kPi * (static_cast<double>(k) / 5.0);
                const double ct = std::cos(a), st = std::sin(a);
                const double rr_cap = r0 * 0.86;
                cap_entry_x.push_back(x0 + tx * (ct * rr_cap) + nx * (st * rr_cap));
                cap_entry_y.push_back(y0 + ty * (ct * rr_cap) + ny * (st * rr_cap));
            }
        }
    }

    // Build Exit Cap (transitions from left[-1] -> exit geometry -> right[-1])
    std::vector<double> cap_exit_x, cap_exit_y;
    {
        const double xn = pts[2 * (n - 1)], yn = pts[2 * (n - 1) + 1];
        const double tx = stx[n - 2], ty = sty[n - 2];
        const double nx = -ty, ny = tx;
        const double rn = 0.5 * (rl[n - 1] + rr[n - 1]);
        if (exit_code == 1) {
            // heavy_dunbi (重顿回锋): asymmetric raised press shoulder + beveled heel
            cap_exit_x.push_back(xn + tx * (rn * 0.42) + nx * rl[n - 1] * 1.18);
            cap_exit_y.push_back(yn + ty * (rn * 0.42) + ny * rl[n - 1] * 1.18);
            cap_exit_x.push_back(xn + tx * (rn * 0.85) + nx * (rn * 0.18));
            cap_exit_y.push_back(yn + ty * (rn * 0.85) + ny * (rn * 0.18));
            cap_exit_x.push_back(xn + tx * (rn * 0.48) - nx * rr[n - 1] * 1.12);
            cap_exit_y.push_back(yn + ty * (rn * 0.48) - ny * rr[n - 1] * 1.12);
        } else if (exit_code == 2) {
            // swallow_tail (汉隶燕尾): upward-flared wave crest tapering to flat-swept blade tip
            cap_exit_x.push_back(xn + tx * (rn * 0.55) + nx * rl[n - 1] * 1.28);
            cap_exit_y.push_back(yn + ty * (rn * 0.55) + ny * rl[n - 1] * 1.28);
            cap_exit_x.push_back(xn + tx * (rn * 1.65) + nx * (rn * 0.48));
            cap_exit_y.push_back(yn + ty * (rn * 1.65) + ny * (rn * 0.48));
            cap_exit_x.push_back(xn + tx * (rn * 0.70) - nx * rr[n - 1] * 0.72);
            cap_exit_y.push_back(yn + ty * (rn * 0.70) - ny * rr[n - 1] * 0.72);
        } else if (exit_code == 3) {
            // needle_tip (悬针尖收): smooth 3-point tapered needle exit
            cap_exit_x.push_back(xn + tx * (rn * 0.55) + nx * rl[n - 1] * 0.48);
            cap_exit_y.push_back(yn + ty * (rn * 0.55) + ny * rl[n - 1] * 0.48);
            cap_exit_x.push_back(xn + tx * (rn * 1.45));
            cap_exit_y.push_back(yn + ty * (rn * 1.45));
            cap_exit_x.push_back(xn + tx * (rn * 0.55) - nx * rr[n - 1] * 0.48);
            cap_exit_y.push_back(yn + ty * (rn * 0.55) - ny * rr[n - 1] * 0.48);
        } else if (exit_code == 4) {
            // hook_flick (锐钩出锋): crisp triangular barb flicking perpendicular-inward
            cap_exit_x.push_back(xn + tx * (rn * 0.50) + nx * rl[n - 1] * 0.90);
            cap_exit_y.push_back(yn + ty * (rn * 0.50) + ny * rl[n - 1] * 0.90);
            cap_exit_x.push_back(xn + tx * (rn * 1.25) - nx * (rn * 0.25));
            cap_exit_y.push_back(yn + ty * (rn * 1.25) - ny * (rn * 0.25));
            cap_exit_x.push_back(xn + tx * (rn * 0.35) - nx * rr[n - 1] * 1.05);
            cap_exit_y.push_back(yn + ty * (rn * 0.35) - ny * rr[n - 1] * 1.05);
        } else {
            // round_stop: 4-point smooth semicircular stop
            for (int k = 1; k <= 4; ++k) {
                const double a = 0.5 * kPi - kPi * (static_cast<double>(k) / 5.0);
                const double ct = std::cos(a), st = std::sin(a);
                const double rr_cap = rn * 0.86;
                cap_exit_x.push_back(xn + tx * (ct * rr_cap) + nx * (st * rr_cap));
                cap_exit_y.push_back(yn + ty * (ct * rr_cap) + ny * (st * rr_cap));
            }
        }
    }

    // Assemble closed contour: left[0..nl-1] -> cap_exit -> right[nr-1..0] -> cap_entry
    int out_n = 0;
    auto push = [&](double px, double py) {
        if (out_n < max_out) {
            out_poly[2 * out_n] = px;
            out_poly[2 * out_n + 1] = py;
            ++out_n;
        }
    };
    for (size_t i = 0; i < lx.size(); ++i) push(lx[i], ly[i]);
    for (size_t i = 0; i < cap_exit_x.size(); ++i) push(cap_exit_x[i], cap_exit_y[i]);
    for (size_t i = rx.size(); i-- > 0;) push(rx[i], ry[i]);
    for (size_t i = 0; i < cap_entry_x.size(); ++i) push(cap_entry_x[i], cap_entry_y[i]);
    return out_n;
}

// 6. Exact 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher O(H*W))
//    mask: (H x W, uint8, nonzero = foreground ink), out_edt: (H x W, float64 Euclidean distance)
void mogu_exact_edt_2d(const uint8_t* mask, int H, int W, double* out_edt) {
    if (H <= 0 || W <= 0) return;
    const double kInf = 1e12;
    const int N = H * W;
    std::vector<double> tmp(N, kInf);
    const int max_dim = std::max(H, W);
    std::vector<double> f(max_dim), d(max_dim), z(max_dim + 1);
    std::vector<int> v(max_dim);

    // Pass 1: columns
    for (int x = 0; x < W; ++x) {
        for (int y = 0; y < H; ++y) {
            f[y] = mask[y * W + x] ? kInf : 0.0;
        }
        edt_1d(f.data(), H, d.data(), v.data(), z.data());
        for (int y = 0; y < H; ++y) {
            tmp[y * W + x] = d[y];
        }
    }
    // Pass 2: rows
    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) f[x] = tmp[row + x];
        edt_1d(f.data(), W, d.data(), v.data(), z.data());
        for (int x = 0; x < W; ++x) {
            out_edt[row + x] = (mask[row + x] && d[x] < kInf * 0.5) ? std::sqrt(d[x]) : 0.0;
        }
    }
}

// 7. Fast native stroke-mask rasterizer + exact EDT 72nd-percentile ridge half-width
//    segs: (n_segs x 5) = [x0, y0, x1, y1, r_px] in [0, size) pixel coordinates
double mogu_strokes_edt_halfwidth(const double* segs, int n_segs, int size) {
    if (n_segs <= 0 || size <= 4) return 0.0;
    const int N = size * size;
    std::vector<uint8_t> mask(N, 0);
    for (int s = 0; s < n_segs; ++s) {
        const double x0 = segs[5 * s + 0];
        const double y0 = segs[5 * s + 1];
        const double x1 = segs[5 * s + 2];
        const double y1 = segs[5 * s + 3];
        const double r  = std::max(0.8, segs[5 * s + 4]);
        const double r2 = r * r;
        const int xmin = std::max(0, static_cast<int>(std::floor(std::min(x0, x1) - r)));
        const int xmax = std::min(size - 1, static_cast<int>(std::ceil(std::max(x0, x1) + r)));
        const int ymin = std::max(0, static_cast<int>(std::floor(std::min(y0, y1) - r)));
        const int ymax = std::min(size - 1, static_cast<int>(std::ceil(std::max(y0, y1) + r)));
        const double vx = x1 - x0, vy = y1 - y0;
        const double v2 = vx * vx + vy * vy;
        for (int y = ymin; y <= ymax; ++y) {
            uint8_t* row = mask.data() + y * size;
            const double py = static_cast<double>(y) + 0.5;
            for (int x = xmin; x <= xmax; ++x) {
                if (row[x]) continue;
                const double px = static_cast<double>(x) + 0.5;
                double t = (v2 > 1e-9) ? ((px - x0) * vx + (py - y0) * vy) / v2 : 0.0;
                if (t < 0.0) t = 0.0;
                else if (t > 1.0) t = 1.0;
                const double dx = px - (x0 + t * vx);
                const double dy = py - (y0 + t * vy);
                if (dx * dx + dy * dy <= r2) row[x] = 1;
            }
        }
    }
    std::vector<double> edt(N, 0.0);
    mogu_exact_edt_2d(mask.data(), size, size, edt.data());
    std::vector<double> vals;
    vals.reserve(N / 4);
    for (int i = 0; i < N; ++i) {
        if (mask[i] && edt[i] > 0.0) vals.push_back(edt[i]);
    }
    if (vals.empty()) return 0.0;
    const size_t idx = static_cast<size_t>(0.72 * static_cast<double>(vals.size() - 1));
    std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
    return vals[idx];
}

// 8. Fast 8-connected components statistics on binary mask (H x W, uint8, nonzero = ink)
//    out_stats[0] = total_components, [1] = islands (area >= 25), [2] = micro_specks (1 <= area <= 10)
void mogu_ccl_stats(const uint8_t* mask, int H, int W, int* out_stats) {
    const int N = H * W;
    std::vector<int> parent(N + 1, 0);
    std::vector<int> labels(N, 0);
    auto find_root = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](int a, int b) {
        int ra = find_root(a), rb = find_root(b);
        if (ra != rb) {
            if (ra < rb) parent[rb] = ra;
            else parent[ra] = rb;
        }
    };
    int next_label = 1;
    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            if (!mask[idx]) continue;
            int nbs[4];
            int n_nb = 0;
            if (x > 0 && labels[idx - 1]) nbs[n_nb++] = labels[idx - 1];
            if (y > 0) {
                if (x > 0 && labels[idx - W - 1]) nbs[n_nb++] = labels[idx - W - 1];
                if (labels[idx - W]) nbs[n_nb++] = labels[idx - W];
                if (x + 1 < W && labels[idx - W + 1]) nbs[n_nb++] = labels[idx - W + 1];
            }
            if (n_nb == 0) {
                int lb = next_label++;
                if (lb >= static_cast<int>(parent.size())) parent.resize(parent.size() * 2, 0);
                parent[lb] = lb;
                labels[idx] = lb;
            } else {
                int min_lb = nbs[0];
                for (int k = 1; k < n_nb; ++k) if (nbs[k] < min_lb) min_lb = nbs[k];
                labels[idx] = min_lb;
                for (int k = 0; k < n_nb; ++k) unite(min_lb, nbs[k]);
            }
        }
    }
    std::vector<int> area(next_label, 0);
    for (int i = 0; i < N; ++i) {
        if (labels[i]) area[find_root(labels[i])]++;
    }
    int total = 0, islands = 0, specks = 0;
    for (int lb = 1; lb < next_label; ++lb) {
        const int a = area[lb];
        if (a <= 0) continue;
        total++;
        if (a >= 25) islands++;
        if (a <= 10) specks++;
    }
    out_stats[0] = total;
    out_stats[1] = islands;
    out_stats[2] = specks;
}


// === STAGE 1-3 HIGH-PERFORMANCE BATCH KERNELS ===
namespace {

inline double rad2deg(double r) { return r * (180.0 / kPi); }

// Resample a single stroke (len points, stride 5: x,y,r,rl,rr) into k points
static bool resample_stroke_5(
    const double* p5, int n, int k,
    double* ox, double* oy, double* orr, double* orl, double* orrr, double& out_arc) {
    if (n < 2 || k < 2) return false;
    double cum_buf[256];
    std::vector<double> cum_vec;
    double* cum = (n <= 256) ? cum_buf : (cum_vec.resize(n), cum_vec.data());
    cum[0] = 0.0;
    for (int i = 1; i < n; ++i) {
        double dx = p5[5 * i] - p5[5 * (i - 1)];
        double dy = p5[5 * i + 1] - p5[5 * (i - 1) + 1];
        cum[i] = cum[i - 1] + std::hypot(dx, dy);
    }
    double tot = cum[n - 1];
    out_arc = tot;
    if (tot < 1e-6) return false;
    int j = 0;
    for (int i = 0; i < k; ++i) {
        double t = (i == k - 1) ? tot : (tot * i) / (k - 1);
        while (j + 1 < n - 1 && cum[j + 1] < t) ++j;
        double seg = cum[j + 1] - cum[j];
        double f = (seg > 1e-12) ? (t - cum[j]) / seg : 0.0;
        if (f < 0.0) f = 0.0;
        if (f > 1.0) f = 1.0;
        const double* a = p5 + 5 * j;
        const double* b = p5 + 5 * (j + 1);
        ox[i] = a[0] + f * (b[0] - a[0]);
        oy[i] = a[1] + f * (b[1] - a[1]);
        orr[i] = a[2] + f * (b[2] - a[2]);
        orl[i] = a[3] + f * (b[3] - a[3]);
        orrr[i] = a[4] + f * (b[4] - a[4]);
    }
    return true;
}

static int detect_turns_32(
    const double* xs, const double* ys, const double* rs, int n, int cat_id,
    int* out_idx, double& out_pause_idx) {
    out_pause_idx = 1.0;
    if (n < 9) return 0;
    const int win = std::max(2, n / 10);
    const double angle_thresh = (cat_id == 3 || cat_id == 4) ? 50.0 : (cat_id == 2 ? 48.0 : 42.0);
    double angles[64];
    for (int i = 0; i < n; ++i) angles[i] = 0.0;
    for (int i = win; i < n - win; ++i) {
        double v1x = xs[i] - xs[i - win], v1y = ys[i] - ys[i - win];
        double v2x = xs[i + win] - xs[i], v2y = ys[i + win] - ys[i];
        double l1 = std::hypot(v1x, v1y);
        double l2 = std::hypot(v2x, v2y);
        if (l1 < 22.0 || l2 < 22.0) continue;
        double c = (v1x * v2x + v1y * v2y) / (l1 * l2);
        if (c < -1.0) c = -1.0;
        if (c > 1.0) c = 1.0;
        angles[i] = rad2deg(std::acos(c));
    }
    struct Cand { double ang; int idx; };
    Cand cands[64];
    int nc = 0;
    for (int i = win; i < n - win; ++i) {
        if (angles[i] < angle_thresh) continue;
        int lo = std::max(win, i - win);
        int hi = std::min(n - win, i + win + 1);
        double mx = angles[i];
        for (int j = lo; j < hi; ++j) if (angles[j] > mx) mx = angles[j];
        if (angles[i] >= mx - 1e-6) {
            cands[nc++] = {angles[i], i};
        }
    }
    std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
        if (a.ang != b.ang) return a.ang > b.ang;
        return a.idx < b.idx;
    });
    int n_sel = 0;
    for (int i = 0; i < nc && n_sel < 4; ++i) {
        bool ok = true;
        for (int j = 0; j < n_sel; ++j) {
            if (std::abs(cands[i].idx - out_idx[j]) < win * 2) { ok = false; break; }
        }
        if (ok) out_idx[n_sel++] = cands[i].idx;
    }
    std::sort(out_idx, out_idx + n_sel);
    if (n_sel > 0) {
        double mr = 0.0;
        for (int i = 0; i < n; ++i) mr += rs[i];
        mr = std::max(1.0, mr / n);
        double bs = 0.0;
        for (int i = 0; i < n_sel; ++i) bs += rs[out_idx[i]] / mr;
        out_pause_idx = bs / n_sel;
    }
    return n_sel;
}

static int is_reversed_32(
    const double* xs, const double* ys, const double* rs, int n, int n_turns, bool strict_adaptive, int cat_id = 0) {
    if (n_turns > 0 || n < 3) return 0;
    double dx = xs[n - 1] - xs[0], dy = ys[n - 1] - ys[0];
    double chord = std::hypot(dx, dy);
    if (chord < 75.0) return 0;
    double arc = 0.0;
    for (int i = 1; i < n; ++i) arc += std::hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
    double max_ratio = strict_adaptive ? 1.12 : 1.24;
    if (arc / std::max(1.0, chord) > max_ratio) return 0;
    double ang = rad2deg(std::atan2(dy, dx));
    if (dx < -70.0 && std::abs(dy) / std::abs(dx) < 0.24) {
        bool tapers_left = false;
        if (rs && n >= 6) {
            double r0 = (rs[0] + rs[1] + rs[2]) / 3.0;
            double r1 = (rs[n - 3] + rs[n - 2] + rs[n - 1]) / 3.0;
            tapers_left = (r0 > r1 * 1.10);
        }
        if (dy > 8.0 && (chord < 310.0 || tapers_left)) return 0;
        return 1; // rev_h
    }
    if (dy < -80.0 && std::abs(dx) / std::abs(dy) < 0.25) return 2; // rev_v
    // rev_pie: Seal script has no rising ti; bottom-left -> top-right arcs are reversed left-descending arcs.
    if (cat_id == 2 && -68.0 <= ang && ang < -18.0 && chord >= 80.0) {
        return 3; // rev_pie (seal)
    }
    // Orthodox Kai/Clerical: long steep upward-right stroke that thickens toward top-right exit is a reversed pie.
    if ((cat_id == 0 || cat_id == 1) && -68.0 <= ang && ang < -30.0 && chord >= 150.0 && rs && n >= 6) {
        double r0 = (rs[0] + rs[1] + rs[2]) / 3.0;
        double r1 = (rs[n - 3] + rs[n - 2] + rs[n - 1]) / 3.0;
        if (r1 > r0 * 1.15) return 3; // rev_pie (backwards taper)
    }
    return 0;
}

static double end_tangent_bend_deg(const double* xs, const double* ys, int n) {
    if (n < 6) return 0.0;
    int k = std::max(2, n / 3);
    double a1 = rad2deg(std::atan2(ys[k] - ys[0], xs[k] - xs[0]));
    double a2 = rad2deg(std::atan2(ys[n - 1] - ys[n - 1 - k], xs[n - 1] - xs[n - 1 - k]));
    double diff = std::fmod(a2 - a1 + 180.0, 360.0);
    if (diff < 0.0) diff += 360.0;
    return diff - 180.0;
}

static double compute_wobble_rms_xy(const double* xs, const double* ys, int n) {
    if (n < 6) return 0.0;
    double dx = xs[n - 1] - xs[0], dy = ys[n - 1] - ys[0];
    double chord = std::hypot(dx, dy);
    if (chord < 60.0) return 0.0;
    double ux = dx / chord, uy = dy / chord;
    double nx = -uy, ny = ux;
    double num = 0.0, denom = 0.0;
    for (int i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / (n - 1);
        double b = t * (1.0 - t);
        double p = (xs[i] - xs[0]) * nx + (ys[i] - ys[0]) * ny;
        num += p * b;
        denom += b * b;
    }
    double a = (denom > 1e-9) ? (num / denom) : 0.0;
    double cap = 0.22 * chord;
    if (a < -cap) a = -cap;
    if (a > cap) a = cap;
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / (n - 1);
        double b = t * (1.0 - t);
        double p = (xs[i] - xs[0]) * nx + (ys[i] - ys[0]) * ny;
        double r = p - a * b;
        sq += r * r;
    }
    return std::sqrt(sq / n);
}

static void stabilize_straight_xy(double* xs, double* ys, int n, double damp) {
    if (n < 5) return;
    double dx = xs[n - 1] - xs[0], dy = ys[n - 1] - ys[0];
    double chord = std::hypot(dx, dy);
    if (chord < 65.0) return;
    double ux = dx / chord, uy = dy / chord;
    double nx = -uy, ny = ux;
    std::vector<double> along(n), perp(n), sm_along(n);
    double num = 0.0, denom = 0.0;
    for (int i = 0; i < n; ++i) {
        double rx = xs[i] - xs[0], ry = ys[i] - ys[0];
        along[i] = rx * ux + ry * uy;
        perp[i] = rx * nx + ry * ny;
        double t = static_cast<double>(i) / (n - 1);
        double b = t * (1.0 - t);
        num += perp[i] * b;
        denom += b * b;
    }
    double a = (denom > 1e-9) ? (num / denom) : 0.0;
    double cap = 0.14 * chord;
    if (a < -cap) a = -cap;
    if (a > cap) a = cap;
    sm_along[0] = along[0];
    sm_along[n - 1] = along[n - 1];
    for (int i = 1; i < n - 1; ++i) {
        sm_along[i] = 0.25 * along[i - 1] + 0.50 * along[i] + 0.25 * along[i + 1];
    }
    double x0 = xs[0], y0 = ys[0];
    for (int i = 1; i < n - 1; ++i) {
        double t = static_cast<double>(i) / (n - 1);
        double arch = a * t * (1.0 - t);
        double new_p = arch + (perp[i] - arch) * (1.0 - damp);
        xs[i] = std::round((x0 + sm_along[i] * ux + new_p * nx) * 100.0) / 100.0;
        ys[i] = std::round((y0 + sm_along[i] * uy + new_p * ny) * 100.0) / 100.0;
    }
}

// Detect tail hook (last 18% of stroke bending > 30 deg from body tangent)
static int find_tail_hook_split(const double* xs, const double* ys, int n) {
    if (n < 10) return -1;
    int body_end = static_cast<int>(n * 0.78);
    if (body_end < 5 || body_end >= n - 2) return -1;
    double bdx = xs[body_end] - xs[0], bdy = ys[body_end] - ys[0];
    double bl = std::hypot(bdx, bdy);
    if (bl < 65.0) return -1;
    double barc = 0.0;
    for (int i = 1; i <= body_end; ++i) barc += std::hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
    if (barc / bl > 1.07) return -1;
    double bang = rad2deg(std::atan2(bdy, bdx));
    double tdx = xs[n - 1] - xs[body_end], tdy = ys[n - 1] - ys[body_end];
    double tl = std::hypot(tdx, tdy);
    if (tl < 14.0) return -1;
    double tang = rad2deg(std::atan2(tdy, tdx));
    double diff = std::fmod(tang - bang + 180.0, 360.0);
    if (diff < 0.0) diff += 360.0;
    diff = std::abs(diff - 180.0);
    if (diff > 30.0) return body_end;
    return -1;
}

static int classify_stroke_id(const double* xs, const double* ys, int n, int n_turns) {
    // 0=heng, 1=shu, 2=pie, 3=na, 4=dian, 5=ti, 6=zhe, 7=gou, 8=complex
    double dx = xs[n - 1] - xs[0], dy = ys[n - 1] - ys[0];
    double chord = std::hypot(dx, dy);
    if (chord < 14.0) return 4;
    double arc = 0.0;
    for (int i = 1; i < n; ++i) arc += std::hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
    double ac = arc / std::max(1.0, chord);
    double ang = rad2deg(std::atan2(dy, dx));
    double bend = end_tangent_bend_deg(xs, ys, n);
    if (n_turns >= 1 && ac > 1.22) {
        return (-35.0 <= ang && ang <= 135.0) ? 6 : 7;
    }
    if (chord < 105.0 && 15.0 <= ang && ang <= 80.0 && ac < 1.35) return 4;
    // Long horizontal beams with strong Shoujin kangjian (-25..-18 deg, chord >= 220px) are heng, not ti!
    if (ac < 1.22 && std::abs(bend) <= 30.0 &&
        ((-25.0 <= ang && ang <= 16.0 && chord >= 220.0) || (-18.0 <= ang && ang <= 16.0 && chord >= 75.0))) {
        return 0;
    }
    if (ac < 1.28 && ((-68.0 <= ang && ang < -14.0 && chord < 145.0) ||
                      (-68.0 <= ang && ang < -18.0 && chord >= 45.0 && chord < 220.0) ||
                      (-68.0 <= ang && ang < -25.0 && chord >= 220.0))) {
        return 5;
    }
    if (94.0 <= ang && ang <= 114.0 && bend > 20.0 && dx < -25.0 && chord >= 75.0) return 2;
    if (78.0 <= ang && ang <= 102.0 && ac < 1.22 && std::abs(bend) <= 24.0 && chord >= 75.0) return 1;
    if (102.0 < ang && ang <= 168.0 && chord >= 68.0) return 2;
    if (16.0 < ang && ang < 78.0 && chord >= 95.0) return 3;
    return 8;
}

} // namespace

// 8. Batch Stage 2 Script-Specific Prior Optimization (OpenMP parallel across glyphs)
void mogu_stage2_prior_batch(
    double* pts,
    const int* stroke_offsets,
    const int* glyph_st_offsets,
    const int* glyph_cat_id,
    const int* glyph_ref_sc,
    int n_glyphs,
    int* stroke_active,
    int* stroke_new_len,
    int* glyph_stats_int,
    double* glyph_stats_dbl) {

    #pragma omp parallel for schedule(dynamic, 16)
    for (int g = 0; g < n_glyphs; ++g) {
        const int s0 = glyph_st_offsets[g];
        const int s1 = glyph_st_offsets[g + 1];
        const int n_st = s1 - s0;
        const int cat_id = glyph_cat_id[g];
        const bool is_orthodox = (cat_id == 0 || cat_id == 1 || cat_id == 2);
        const double damp = (cat_id == 0) ? 0.76 : (cat_id == 1 ? 0.68 : (cat_id == 2 ? 0.62 : 0.0));
        const int ref_sc = glyph_ref_sc[g];

        int rev_fixed = 0, hv_stab = 0, subseg_stab = 0, frags_pruned = 0, lig_pres = 0, hairpin_fixed = 0;
        double wob_b_sum = 0.0, wob_a_sum = 0.0;
        int wob_cnt = 0;

        // Rule D: micro-fragment pruning on orthodox excess-stroke glyphs
        for (int s = s0; s < s1; ++s) {
            int p0 = stroke_offsets[s];
            int len = stroke_offsets[s + 1] - p0;
            stroke_active[s] = 1;
            stroke_new_len[s] = len;
            if (is_orthodox && ref_sc > 0 && (n_st - frags_pruned) > ref_sc) {
                double arc = 0.0;
                const double* p5 = pts + 5 * p0;
                for (int i = 1; i < len; ++i) {
                    arc += std::hypot(p5[5 * i] - p5[5 * (i - 1)], p5[5 * i + 1] - p5[5 * (i - 1) + 1]);
                }
                if (arc < 20.0) {
                    stroke_active[s] = 0;
                    frags_pruned++;
                }
            }
        }

        bool has_prev = false;
        double prev_ex = 0.0, prev_ey = 0.0;
        std::vector<double> xs, ys, cum_l;

        for (int s = s0; s < s1; ++s) {
            if (!stroke_active[s]) continue;
            int p0 = stroke_offsets[s];
            int len = stroke_new_len[s];
            if (len < 3) continue;
            double* p5 = pts + 5 * p0;

            // Rule E: Hairpin backtrack spike removal (eliminates 180-deg skeleton fold-backs in seal/rubbings)
            if (len >= 5) {
                int out_n = 1;
                for (int i = 1; i < len - 1; ++i) {
                    double x0 = p5[5 * (out_n - 1)], y0 = p5[5 * (out_n - 1) + 1];
                    double x1 = p5[5 * i], y1 = p5[5 * i + 1];
                    double x2 = p5[5 * (i + 1)], y2 = p5[5 * (i + 1) + 1];
                    double v1x = x1 - x0, v1y = y1 - y0;
                    double v2x = x2 - x1, v2y = y2 - y1;
                    double l1 = std::hypot(v1x, v1y), l2 = std::hypot(v2x, v2y);
                    bool is_spike = false;
                    if (l1 > 1e-3 && l2 > 1e-3) {
                        double dot = (v1x * v2x + v1y * v2y) / (l1 * l2);
                        // Sharp 180-deg fold-back spike (dot < -0.82) that returns near previous point
                        if (dot < -0.82 && std::hypot(x2 - x0, y2 - y0) < std::max(l1, l2) * 0.65) {
                            is_spike = true;
                            hairpin_fixed++;
                        }
                    }
                    if (!is_spike) {
                        if (out_n != i) std::memcpy(p5 + 5 * out_n, p5 + 5 * i, 5 * sizeof(double));
                        out_n++;
                    }
                }
                if (out_n != len - 1) std::memcpy(p5 + 5 * out_n, p5 + 5 * (len - 1), 5 * sizeof(double));
                out_n++;
                len = out_n;
                stroke_new_len[s] = len;
            }

            double xs32[32], ys32[32], rs32[32], rl32[32], rr32[32], arc32 = 0.0;
            if (!resample_stroke_5(p5, len, 32, xs32, ys32, rs32, rl32, rr32, arc32)) continue;
            int turn_idx[4];
            double pause_idx = 1.0;
            int n_turns = detect_turns_32(xs32, ys32, rs32, 32, cat_id, turn_idx, pause_idx);

            // Rule A: Reversed writing direction normalization
            int rev_kind = is_reversed_32(xs32, ys32, rs32, 32, n_turns, !is_orthodox, cat_id);
            if (rev_kind != 0) {
                for (int i = 0; i < len / 2; ++i) {
                    int j = len - 1 - i;
                    for (int c = 0; c < 5; ++c) std::swap(p5[5 * i + c], p5[5 * j + c]);
                }
                for (int i = 0; i < len; ++i) std::swap(p5[5 * i + 3], p5[5 * i + 4]);
                rev_fixed++;
                resample_stroke_5(p5, len, 32, xs32, ys32, rs32, rl32, rr32, arc32);
                n_turns = detect_turns_32(xs32, ys32, rs32, 32, cat_id, turn_idx, pause_idx);
            }

            xs.resize(len);
            ys.resize(len);
            for (int i = 0; i < len; ++i) { xs[i] = p5[5 * i]; ys[i] = p5[5 * i + 1]; }
            double dx = xs[len - 1] - xs[0], dy = ys[len - 1] - ys[0];
            double chord = std::hypot(dx, dy);
            double ang = (chord > 1e-3) ? rad2deg(std::atan2(dy, dx)) : 0.0;
            double arc = 0.0;
            for (int i = 1; i < len; ++i) arc += std::hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);

            if (has_prev && std::hypot(xs[0] - prev_ex, ys[0] - prev_ey) < 88.0) lig_pres++;
            prev_ex = xs[len - 1];
            prev_ey = ys[len - 1];
            has_prev = true;

            // Rule B: Orthodox waviness damping (with tail-hook protection!)
            if (is_orthodox) {
                double bend = std::abs(end_tangent_bend_deg(xs32, ys32, 32));
                double max_ac = (cat_id == 2) ? 1.055 : 1.115;
                double max_bend = (cat_id == 2) ? 18.5 : 22.0;
                double eff_damp = (cat_id == 2) ? 0.50 : damp;
                bool is_true_hv = (-18.0 <= ang && ang <= 16.0) ||
                                  (cat_id == 0 && chord >= 220.0 && -25.0 <= ang && ang <= 16.0) ||
                                  (79.0 <= ang && ang <= 101.0);

                // Check for unprotected tail hook (e.g. 竖钩 in Kai)
                int hook_split = (cat_id != 2 && n_turns == 0) ? find_tail_hook_split(xs.data(), ys.data(), len) : -1;
                if (hook_split >= 5 && is_true_hv && chord >= 75.0 && arc / std::max(1.0, chord) < (max_ac + 0.04) && bend <= 36.0) {
                    // Stabilize only the straight body [0..hook_split], preserving the bottom hook!
                    double wb = compute_wobble_rms_xy(xs.data(), ys.data(), hook_split + 1);
                    if (wb >= 1.5) {
                        double use_damp = eff_damp * 0.90;
                        if (wb > 6.5) use_damp = std::max(use_damp, std::min(0.90, 1.0 - 2.2 / wb));
                        wob_b_sum += wb;
                        stabilize_straight_xy(xs.data(), ys.data(), hook_split + 1, use_damp);
                        double wa = compute_wobble_rms_xy(xs.data(), ys.data(), hook_split + 1);
                        wob_a_sum += wa;
                        wob_cnt++;
                        for (int i = 1; i < hook_split; ++i) { p5[5 * i] = xs[i]; p5[5 * i + 1] = ys[i]; }
                        hv_stab++;
                    }
                } else if (n_turns == 0 && chord >= 75.0 && arc / std::max(1.0, chord) < max_ac && is_true_hv && bend <= max_bend) {
                    double wb = compute_wobble_rms_xy(xs.data(), ys.data(), len);
                    if (wb >= 1.5) {
                        double use_damp = eff_damp;
                        if (wb > 6.5 && arc / std::max(1.0, chord) < 1.06 && bend <= 18.5) {
                            use_damp = std::max(use_damp, std::min(0.90, 1.0 - 2.2 / wb));
                        }
                        wob_b_sum += wb;
                        stabilize_straight_xy(xs.data(), ys.data(), len, use_damp);
                        double wa = compute_wobble_rms_xy(xs.data(), ys.data(), len);
                        wob_a_sum += wa;
                        wob_cnt++;
                        for (int i = 1; i < len - 1; ++i) { p5[5 * i] = xs[i]; p5[5 * i + 1] = ys[i]; }
                        hv_stab++;
                    }
                } else if ((cat_id == 0 || cat_id == 1) && n_turns >= 1 && n_turns <= 2 && len >= 8) {
                    cum_l.resize(len);
                    cum_l[0] = 0.0;
                    for (int i = 1; i < len; ++i) cum_l[i] = cum_l[i - 1] + std::hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
                    double tot_l = std::max(1e-6, cum_l[len - 1]);
                    int splits[6];
                    int n_sp = 0;
                    splits[n_sp++] = 0;
                    for (int t = 0; t < n_turns; ++t) {
                        double target = (turn_idx[t] / 31.0) * tot_l;
                        int best_i = 0;
                        double best_d = 1e30;
                        for (int i = 0; i < len; ++i) {
                            double d = std::abs(cum_l[i] - target);
                            if (d < best_d) { best_d = d; best_i = i; }
                        }
                        best_i = std::max(2, std::min(len - 3, best_i));
                        if (best_i > splits[n_sp - 1]) splits[n_sp++] = best_i;
                    }
                    splits[n_sp++] = len - 1;
                    bool changed = false;
                    for (int k = 0; k < n_sp - 1; ++k) {
                        int ai = splits[k], bi = splits[k + 1];
                        int slen = bi - ai + 1;
                        if (slen < 5) continue;
                        double sdx = xs[bi] - xs[ai], sdy = ys[bi] - ys[ai];
                        double sch = std::hypot(sdx, sdy);
                        double sarc = cum_l[bi] - cum_l[ai];
                        double sang = (sch > 1e-3) ? rad2deg(std::atan2(sdy, sdx)) : 0.0;
                        double sbend = std::abs(end_tangent_bend_deg(xs.data() + ai, ys.data() + ai, slen));
                        if (sch >= 75.0 && sarc / std::max(1.0, sch) < 1.09 && sbend <= 20.0 &&
                            ((-18.0 <= sang && sang <= 16.0) || (79.0 <= sang && sang <= 101.0))) {
                            double wb = compute_wobble_rms_xy(xs.data() + ai, ys.data() + ai, slen);
                            if (wb >= 1.8) {
                                wob_b_sum += wb;
                                stabilize_straight_xy(xs.data() + ai, ys.data() + ai, slen, eff_damp * 0.82);
                                double wa = compute_wobble_rms_xy(xs.data() + ai, ys.data() + ai, slen);
                                wob_a_sum += wa;
                                wob_cnt++;
                                for (int i = 1; i < slen - 1; ++i) {
                                    p5[5 * (ai + i)] = xs[ai + i];
                                    p5[5 * (ai + i) + 1] = ys[ai + i];
                                }
                                changed = true;
                            }
                        }
                    }
                    if (changed) subseg_stab++;
                }
            }
        }

        glyph_stats_int[6 * g + 0] = rev_fixed;
        glyph_stats_int[6 * g + 1] = hv_stab;
        glyph_stats_int[6 * g + 2] = subseg_stab;
        glyph_stats_int[6 * g + 3] = frags_pruned;
        glyph_stats_int[6 * g + 4] = lig_pres;
        glyph_stats_int[6 * g + 5] = hairpin_fixed;
        glyph_stats_dbl[2 * g + 0] = (wob_cnt > 0) ? (wob_b_sum / wob_cnt) : 0.0;
        glyph_stats_dbl[2 * g + 1] = (wob_cnt > 0) ? (wob_a_sum / wob_cnt) : 0.0;
    }
}

// 9. Batch Stage 1 Feature-Point Extraction (OpenMP parallel across glyphs)
void mogu_stage1_features_batch(
    const double* pts,
    const int* stroke_offsets,
    const int* stroke_len,
    const int* stroke_active,
    const int* glyph_st_offsets,
    const int* glyph_cat_id,
    int n_glyphs,
    int* st_class_id,
    int* st_flags,
    double* st_scalars,
    double* st_turns_xy,
    double* st_spine12,
    double* st_bank16,
    double* glyph_macro) {

    #pragma omp parallel for schedule(dynamic, 16)
    for (int g = 0; g < n_glyphs; ++g) {
        const int s0 = glyph_st_offsets[g];
        const int s1 = glyph_st_offsets[g + 1];
        const int cat_id = glyph_cat_id[g];
        const bool is_orthodox = (cat_id == 0 || cat_id == 1 || cat_id == 2);

        double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
        double sum_x = 0.0, sum_y = 0.0;
        int tot_pts = 0;
        std::vector<double> all_rs, heng_angs;
        all_rs.reserve(256);
        heng_angs.reserve(16);

        int active_cnt = 0, rev_cnt = 0, wavy_cnt = 0, lig_cnt = 0;
        bool has_prev = false;
        double prev_ex = 0.0, prev_ey = 0.0;

        for (int s = s0; s < s1; ++s) {
            st_class_id[s] = -1;
            st_flags[3 * s] = 0; st_flags[3 * s + 1] = 0; st_flags[3 * s + 2] = 0;
            if (!stroke_active[s]) continue;
            int len = stroke_len[s];
            if (len < 2) continue;
            const double* p5 = pts + 5 * stroke_offsets[s];

            for (int i = 0; i < len; ++i) {
                double x = p5[5 * i], y = p5[5 * i + 1], r = p5[5 * i + 2];
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
                sum_x += x; sum_y += y; tot_pts++;
                all_rs.push_back(r);
            }

            double xs32[32], ys32[32], rs32[32], rl32[32], rr32[32], arc32 = 0.0;
            if (!resample_stroke_5(p5, len, 32, xs32, ys32, rs32, rl32, rr32, arc32)) continue;
            int turn_idx[4];
            double pause_idx = 1.0;
            int n_turns = detect_turns_32(xs32, ys32, rs32, 32, cat_id, turn_idx, pause_idx);
            int cls = classify_stroke_id(xs32, ys32, 32, n_turns);
            int rev = is_reversed_32(xs32, ys32, rs32, 32, n_turns, !is_orthodox, cat_id) != 0 ? 1 : 0;

            double dx = xs32[31] - xs32[0], dy = ys32[31] - ys32[0];
            double chord = std::hypot(dx, dy);
            double ang = (chord > 1e-3) ? rad2deg(std::atan2(dy, dx)) : 0.0;
            double bend = end_tangent_bend_deg(xs32, ys32, 32);
            double wob = compute_wobble_rms_xy(xs32, ys32, 32);
            int is_wavy = (is_orthodox && n_turns == 0 && (cls == 0 || cls == 1) && chord >= 75.0 && (arc32 / std::max(1.0, chord)) < 1.12 && std::abs(bend) <= 22.0 && wob > 6.5) ? 1 : 0;

            if (rev) rev_cnt++;
            if (is_wavy) wavy_cnt++;
            if (cls == 0 && n_turns == 0 && chord >= 75.0 && ang >= -25.0 && ang <= 16.0) heng_angs.push_back(ang);

            if (has_prev && std::hypot(xs32[0] - prev_ex, ys32[0] - prev_ey) < 88.0) lig_cnt++;
            prev_ex = xs32[31]; prev_ey = ys32[31]; has_prev = true;
            active_cnt++;

            double r_mean = 0.0;
            for (int i = 0; i < 32; ++i) r_mean += rs32[i];
            r_mean /= 32.0;

            st_class_id[s] = cls;
            st_flags[3 * s + 0] = n_turns;
            st_flags[3 * s + 1] = rev;
            st_flags[3 * s + 2] = is_wavy;
            st_scalars[7 * s + 0] = chord;
            st_scalars[7 * s + 1] = arc32;
            st_scalars[7 * s + 2] = ang;
            st_scalars[7 * s + 3] = r_mean;
            st_scalars[7 * s + 4] = pause_idx;
            st_scalars[7 * s + 5] = wob;
            st_scalars[7 * s + 6] = bend;

            for (int t = 0; t < 4; ++t) {
                if (t < n_turns) {
                    st_turns_xy[8 * s + 2 * t + 0] = xs32[turn_idx[t]];
                    st_turns_xy[8 * s + 2 * t + 1] = ys32[turn_idx[t]];
                } else {
                    st_turns_xy[8 * s + 2 * t + 0] = 0.0;
                    st_turns_xy[8 * s + 2 * t + 1] = 0.0;
                }
            }

            // 12-pt true spine
            double xs12[12], ys12[12], rs12[12], rl12[12], rr12[12], a12 = 0.0;
            resample_stroke_5(p5, len, 12, xs12, ys12, rs12, rl12, rr12, a12);
            for (int k = 0; k < 12; ++k) {
                st_spine12[36 * s + 3 * k + 0] = xs12[k];
                st_spine12[36 * s + 3 * k + 1] = ys12[k];
                st_spine12[36 * s + 3 * k + 2] = rs12[k];
            }

            // 16-pt master stroke bank profile
            double xs16[16], ys16[16], rs16[16], rl16[16], rr16[16], a16 = 0.0;
            resample_stroke_5(p5, len, 16, xs16, ys16, rs16, rl16, rr16, a16);
            double ux = (chord > 1e-6) ? (dx / chord) : 1.0;
            double uy = (chord > 1e-6) ? (dy / chord) : 0.0;
            double nx = -uy, ny = ux;
            double rm16 = 0.0;
            for (int k = 0; k < 16; ++k) rm16 += rs16[k];
            rm16 = std::max(1.0, rm16 / 16.0);
            double* b16 = st_bank16 + 64 * s;
            for (int k = 0; k < 16; ++k) {
                b16[k]      = ((xs16[k] - xs16[0]) * nx + (ys16[k] - ys16[0]) * ny) / std::max(1.0, chord);
                b16[16 + k] = rs16[k] / rm16;
                b16[32 + k] = rl16[k] / rm16;
                b16[48 + k] = rr16[k] / rm16;
            }
        }

        double bw = std::max(1.0, max_x - min_x);
        double bh = std::max(1.0, max_y - min_y);
        double cx = (tot_pts > 0) ? (sum_x / tot_pts) : 500.0;
        double cy = (tot_pts > 0) ? (sum_y / tot_pts) : 500.0;
        // Zhonggong: ratio of inner 70% radial mass to bbox diag
        double zhonggong = 0.70;
        if (tot_pts > 0) {
            double core_area = 0.0, tot_area = 0.0;
            for (int s = s0; s < s1; ++s) {
                if (!stroke_active[s]) continue;
                int len = stroke_len[s];
                if (len < 2) continue;
                const double* p5 = pts + 5 * stroke_offsets[s];
                double arc_s = st_scalars[7 * s + 1];
                double seg_l = arc_s / std::max(1, len - 1);
                for (int i = 0; i < len; ++i) {
                    double px = p5[5 * i], py = p5[5 * i + 1], pr = p5[5 * i + 2];
                    double wm = seg_l * std::max(2.0, pr * 2.0);
                    tot_area += wm;
                    if (px >= 250.0 && px <= 750.0 && py >= 250.0 && py <= 750.0) core_area += wm;
                }
            }
            zhonggong = (tot_area > 1e-6) ? (core_area / tot_area) : 0.70;
        }
        double kangjian = 0.0;
        if (!heng_angs.empty()) {
            std::sort(heng_angs.begin(), heng_angs.end());
            kangjian = heng_angs[heng_angs.size() / 2];
        }
        double thick_thin = 1.5;
        if (all_rs.size() >= 4) {
            std::sort(all_rs.begin(), all_rs.end());
            double p15 = all_rs[all_rs.size() * 15 / 100];
            double p85 = all_rs[all_rs.size() * 85 / 100];
            thick_thin = std::min(5.0, std::max(1.0, p85 / std::max(1.5, p15)));
        }
        double lig_rate = (active_cnt > 1) ? static_cast<double>(lig_cnt) / (active_cnt - 1) : 0.0;

        double* gm = glyph_macro + 10 * g;
        gm[0] = (tot_pts > 0) ? min_x : 0.0;
        gm[1] = (tot_pts > 0) ? min_y : 0.0;
        gm[2] = (tot_pts > 0) ? max_x : 1000.0;
        gm[3] = (tot_pts > 0) ? max_y : 1000.0;
        gm[4] = zhonggong;
        gm[5] = kangjian;
        gm[6] = thick_thin;
        gm[7] = lig_rate;
        gm[8] = static_cast<double>(rev_cnt);
        gm[9] = static_cast<double>(wavy_cnt);
    }
}

// 10. Batch Stage 3 Work-Balanced 24-pt Atom Extraction (6 canonical stroke types)
void mogu_stage3_atoms_batch(
    const double* pts,
    const int* stroke_offsets,
    const int* stroke_len,
    const int* stroke_active,
    const int* stroke_work_id,
    int n_strokes,
    int n_works,
    double* out_dperp_mean, // [6 * 24]
    double* out_dperp_var,  // [6 * 24]
    double* out_rnorm_mean, // [6 * 24]
    double* out_rnorm_var,  // [6 * 24]
    double* out_ang_mean,   // [6]
    double* out_ang_var,    // [6]
    int* out_counts,        // [6]
    int* out_work_counts) { // [6]

    // Per (type, work) storage
    struct Sample { double dp[24]; double rn[24]; double ang; int wid; };
    std::vector<Sample> buckets[6];
    std::vector<int> work_cnt(6 * std::max(1, n_works), 0);

    for (int s = 0; s < n_strokes; ++s) {
        if (!stroke_active[s]) continue;
        int len = stroke_len[s];
        if (len < 3) continue;
        const double* p5 = pts + 5 * stroke_offsets[s];
        double dx = p5[5 * (len - 1)] - p5[0];
        double dy = p5[5 * (len - 1) + 1] - p5[1];
        double chord = std::hypot(dx, dy);
        double arc = 0.0;
        for (int i = 1; i < len; ++i) arc += std::hypot(p5[5 * i] - p5[5 * (i - 1)], p5[5 * i + 1] - p5[5 * (i - 1) + 1]);
        if (chord < 18.0 || arc / std::max(chord, 1e-6) > 1.34) continue;
        double ang = rad2deg(std::atan2(dy, dx));
        int tid = -1;
        double ac = arc / std::max(chord, 1e-6);
        if (chord < 115.0 && 15.0 <= ang && ang <= 75.0) tid = 4;       // dian
        else if (ac < 1.22 && ((-25.0 <= ang && ang <= 18.0 && chord >= 220.0) || (-20.0 <= ang && ang <= 18.0 && chord >= 90.0))) tid = 0; // heng
        else if (ac < 1.22 && 78.0 <= ang && ang <= 102.0 && chord >= 90.0) tid = 1; // shu
        else if (102.0 < ang && ang <= 165.0 && chord >= 85.0) tid = 2; // pie
        else if (22.0 < ang && ang < 68.0 && chord >= 115.0) tid = 3;   // na
        else if (ac < 1.28 && ((-65.0 <= ang && ang < -25.0 && chord >= 55.0) || (-25.0 <= ang && ang < -20.0 && chord >= 55.0 && chord < 220.0))) tid = 5; // ti
        if (tid < 0) continue;

        double xs[24], ys[24], rs[24], rl[24], rr[24], a24 = 0.0;
        if (!resample_stroke_5(p5, len, 24, xs, ys, rs, rl, rr, a24)) continue;
        double ux = (xs[23] - xs[0]) / chord, uy = (ys[23] - ys[0]) / chord;
        double nx = -uy, ny = ux;
        double rm = 0.0;
        for (int k = 0; k < 24; ++k) rm += rs[k];
        rm = std::max(1.0, rm / 24.0);
        Sample sm;
        for (int k = 0; k < 24; ++k) {
            sm.dp[k] = ((xs[k] - xs[0]) * nx + (ys[k] - ys[0]) * ny) / chord;
            sm.rn[k] = rs[k] / rm;
        }
        sm.ang = ang;
        sm.wid = stroke_work_id[s];
        buckets[tid].push_back(sm);
        work_cnt[tid * std::max(1, n_works) + sm.wid]++;
    }

    for (int t = 0; t < 6; ++t) {
        const auto& B = buckets[t];
        out_counts[t] = static_cast<int>(B.size());
        int wc = 0;
        for (int w = 0; w < n_works; ++w) if (work_cnt[t * std::max(1, n_works) + w] > 0) wc++;
        out_work_counts[t] = wc;
        if (B.empty()) {
            for (int k = 0; k < 24; ++k) {
                out_dperp_mean[24 * t + k] = 0.0;
                out_dperp_var[24 * t + k] = 0.0;
                out_rnorm_mean[24 * t + k] = 1.0;
                out_rnorm_var[24 * t + k] = 0.0;
            }
            out_ang_mean[t] = 0.0;
            out_ang_var[t] = 0.0;
            continue;
        }
        double w_sum = static_cast<double>(wc);
        double dp_m[24] = {0}, rn_m[24] = {0}, ang_m = 0.0;
        for (const auto& sm : B) {
            double wt = (1.0 / work_cnt[t * std::max(1, n_works) + sm.wid]) / w_sum;
            for (int k = 0; k < 24; ++k) {
                dp_m[k] += wt * sm.dp[k];
                rn_m[k] += wt * sm.rn[k];
            }
            ang_m += wt * sm.ang;
        }
        double dp_v[24] = {0}, rn_v[24] = {0}, ang_v = 0.0;
        for (const auto& sm : B) {
            double wt = (1.0 / work_cnt[t * std::max(1, n_works) + sm.wid]) / w_sum;
            for (int k = 0; k < 24; ++k) {
                double d1 = sm.dp[k] - dp_m[k];
                double d2 = sm.rn[k] - rn_m[k];
                dp_v[k] += wt * d1 * d1;
                rn_v[k] += wt * d2 * d2;
            }
            double da = sm.ang - ang_m;
            ang_v += wt * da * da;
        }
        for (int k = 0; k < 24; ++k) {
            out_dperp_mean[24 * t + k] = dp_m[k];
            out_dperp_var[24 * t + k] = dp_v[k];
            out_rnorm_mean[24 * t + k] = rn_m[k];
            out_rnorm_var[24 * t + k] = rn_v[k];
        }
        out_ang_mean[t] = ang_m;
        out_ang_var[t] = ang_v;
    }
}

// 11. Ultra-fast C++17 buffered JSONL writer for Stage 3 5x10,200 full-charset statistical banks
int mogu_write_full_charset_jsonl(
    const char* out_path,
    const char* cat_name,
    const char* const* prebuilt_prefixes, // pre-serialized static prefix per char: {"char":"...","script_category":"...","in_gb2312":...,"ids":...,"components":...,"component_slots":...
    const int* raw_stroke_counts,
    const int* exemplar_support,
    int n_chars,
    double scale, double min_r, double max_r, double var_base,
    double aspect_m, double aspect_v, double kj_m, double kj_v, double zg_m, double zg_v,
    double base_conf) {

    FILE* fp = std::fopen(out_path, "wb");
    if (!fp) return -1;
    std::vector<char> io_buf(1 << 20);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    char tail[512];
    for (int i = 0; i < n_chars; ++i) {
        int raw_n = raw_stroke_counts[i];
        int sup = exemplar_support[i];
        double sc_mean = std::max(1.0, std::round(raw_n * scale * 100.0) / 100.0);
        int sc_min = std::max(1, static_cast<int>(std::floor(raw_n * min_r)));
        int sc_max = std::max(sc_min, static_cast<int>(std::ceil(raw_n * max_r)));
        double sc_var = std::round((var_base + 0.04 * raw_n) * 1000.0) / 1000.0;
        double conf = std::min(0.98, base_conf + (sup > 0 ? 0.12 : 0.0));
        conf = std::round(conf * 1000.0) / 1000.0;

        const char* pref = prebuilt_prefixes[i];
        std::fwrite(pref, 1, std::strlen(pref), fp);
        int n = std::snprintf(
            tail, sizeof(tail),
            ",\"script_category\":\"%s\",\"stroke_count_prior\":{\"mean\":%.2f,\"var\":%.3f,\"min_allowed\":%d,\"max_allowed\":%d},"
            "\"proportion_stats\":{\"aspect_mean\":%.4f,\"aspect_var\":%.4f,\"kangjian_mean\":%.4f,\"kangjian_var\":%.4f,\"zhonggong_mean\":%.4f,\"zhonggong_var\":%.4f},"
            "\"exemplar_support_count\":%d,\"confidence\":%.3f}\n",
            cat_name, sc_mean, sc_var, sc_min, sc_max,
            aspect_m, aspect_v, kj_m, kj_v, zg_m, zg_v,
            sup, conf);
        if (n > 0) std::fwrite(tail, 1, static_cast<size_t>(n), fp);
    }
    std::fclose(fp);
    return 0;
}


// 12. Zero-copy flat-blob C++17 buffered JSONL writer (zero ctypes char** marshaling!)
int mogu_write_full_charset_jsonl_flat(
    const char* out_path,
    const char* cat_name,
    const char* prefix_blob,
    const int* prefix_offsets,
    const int* prefix_lens,
    const int* raw_stroke_counts,
    const int* exemplar_support,
    int n_chars,
    double scale, double min_r, double max_r, double var_base,
    double aspect_m, double aspect_v, double kj_m, double kj_v, double zg_m, double zg_v,
    double base_conf) {

    FILE* fp = std::fopen(out_path, "wb");
    if (!fp) return -1;
    std::vector<char> io_buf(2 << 20);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    // Pre-format the constant category + proportion_stats fragment ONCE outside the 10,200-char loop!
    char prop_const[256];
    int prop_len = std::snprintf(
        prop_const, sizeof(prop_const),
        "},\"proportion_stats\":{\"aspect_mean\":%.4f,\"aspect_var\":%.4f,\"kangjian_mean\":%.4f,\"kangjian_var\":%.4f,\"zhonggong_mean\":%.4f,\"zhonggong_var\":%.4f},\"exemplar_support_count\":",
        aspect_m, aspect_v, kj_m, kj_v, zg_m, zg_v);

    char head_mid[160];
    char end_mid[64];
    for (int i = 0; i < n_chars; ++i) {
        int raw_n = raw_stroke_counts[i];
        int sup = exemplar_support[i];
        double sc_mean = std::max(1.0, std::round(raw_n * scale * 100.0) / 100.0);
        int sc_min = std::max(1, static_cast<int>(std::floor(raw_n * min_r)));
        int sc_max = std::max(sc_min, static_cast<int>(std::ceil(raw_n * max_r)));
        double sc_var = std::round((var_base + 0.04 * raw_n) * 1000.0) / 1000.0;
        double conf = std::min(0.98, base_conf + (sup > 0 ? 0.12 : 0.0));
        conf = std::round(conf * 1000.0) / 1000.0;

        std::fwrite(prefix_blob + prefix_offsets[i], 1, static_cast<size_t>(prefix_lens[i]), fp);
        int n1 = std::snprintf(
            head_mid, sizeof(head_mid),
            ",\"script_category\":\"%s\",\"stroke_count_prior\":{\"mean\":%.2f,\"var\":%.3f,\"min_allowed\":%d,\"max_allowed\":%d",
            cat_name, sc_mean, sc_var, sc_min, sc_max);
        std::fwrite(head_mid, 1, static_cast<size_t>(n1), fp);
        std::fwrite(prop_const, 1, static_cast<size_t>(prop_len), fp);
        int n2 = std::snprintf(end_mid, sizeof(end_mid), "%d,\"confidence\":%.3f}\n", sup, conf);
        std::fwrite(end_mid, 1, static_cast<size_t>(n2), fp);
    }
    std::fclose(fp);
    return 0;
}


// 13. Stage 4 C++17 OpenMP batch pairwise candidate scorer
void mogu_stage4_score_candidates_batch(
    int n_cands,
    const int* n_strokes,
    const double* cx,
    const double* cy,
    const double* bw,
    const double* bh,
    const double* zg,
    const double* kj,
    const double* r_min,
    const double* r_max,
    const double* prov_bonus,
    const double* tgt_kj,
    const double* tgt_zg,
    double* out_struct,
    double* out_brush,
    double* out_style,
    double* out_read,
    double* out_total) {

    #pragma omp parallel for schedule(static) if(n_cands >= 64)
    for (int i = 0; i < n_cands; ++i) {
        if (n_strokes[i] <= 0) {
            out_struct[i] = 0.0;
            out_brush[i] = 0.0;
            out_style[i] = 0.0;
            out_read[i] = 0.0;
            out_total[i] = 0.0;
            continue;
        }
        double dist_c = std::hypot(cx[i] - 500.0, cy[i] - 500.0);
        double max_dim = std::max(bw[i], bh[i]);
        double struct_sc = std::max(55.0, 98.0 - 0.10 * dist_c - (max_dim < 420.0 ? 12.0 : 0.0));
        double brush_sc = std::max(55.0, 96.0 - (r_max[i] > 45.0 ? 14.0 : 0.0) - (r_min[i] < 3.5 ? 10.0 : 0.0));
        double style_sc = std::max(55.0, 97.0 - 2.4 * std::abs(kj[i] - tgt_kj[i]) - 45.0 * std::abs(zg[i] - tgt_zg[i]));
        double read_sc = std::max(60.0, 96.0 - (n_strokes[i] < 2 ? 15.0 : 0.0));
        double total = std::min(99.2, 0.28 * struct_sc + 0.26 * brush_sc + 0.28 * style_sc + 0.18 * read_sc + prov_bonus[i]);
        out_struct[i] = struct_sc;
        out_brush[i] = brush_sc;
        out_style[i] = style_sc;
        out_read[i] = read_sc;
        out_total[i] = total;
    }
}

// 14. Stage 5 C++17 OpenMP batch raster bitmap defect auditor
// Bitmask flags: 1=BLANK, 2=CLOG_HIGH_INK, 4=SPARSE, 8=CLIP_EDGE, 16=OFF_CENTER
void mogu_stage5_bitmap_audit_batch(
    const unsigned char* bitmaps,
    int n_glyphs,
    int height,
    int width,
    unsigned char ink_thr,
    double* out_ink_frac,
    int* out_bbox,         // length 4*n_glyphs: x0, y0, x1, y1 (-1 if blank)
    double* out_centroid,  // length 2*n_glyphs: cx, cy
    int* out_flags) {

    const int stride = height * width;
    const double inv_area = 1.0 / std::max(1, stride);
    const double half_w = 0.5 * width;
    const double half_h = 0.5 * height;
    const double off_thr = 0.22 * std::min(width, height);

    #pragma omp parallel for schedule(static) if(n_glyphs >= 16)
    for (int g = 0; g < n_glyphs; ++g) {
        const unsigned char* img = bitmaps + static_cast<size_t>(g) * static_cast<size_t>(stride);
        int ink_cnt = 0;
        int x0 = width, y0 = height, x1 = -1, y1 = -1;
        double sx = 0.0, sy = 0.0;
        bool clip = false;

        for (int y = 0; y < height; ++y) {
            const unsigned char* row = img + y * width;
            for (int x = 0; x < width; ++x) {
                if (row[x] < ink_thr) {
                    ++ink_cnt;
                    sx += x;
                    sy += y;
                    if (x < x0) x0 = x;
                    if (x > x1) x1 = x;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) clip = true;
                }
            }
        }

        double frac = ink_cnt * inv_area;
        out_ink_frac[g] = frac;
        int flags = 0;
        if (ink_cnt == 0 || frac < 0.012) {
            flags |= 1;  // BLANK
            out_bbox[4 * g + 0] = -1;
            out_bbox[4 * g + 1] = -1;
            out_bbox[4 * g + 2] = -1;
            out_bbox[4 * g + 3] = -1;
            out_centroid[2 * g + 0] = half_w;
            out_centroid[2 * g + 1] = half_h;
        } else {
            double cx = sx / ink_cnt;
            double cy = sy / ink_cnt;
            out_bbox[4 * g + 0] = x0;
            out_bbox[4 * g + 1] = y0;
            out_bbox[4 * g + 2] = x1;
            out_bbox[4 * g + 3] = y1;
            out_centroid[2 * g + 0] = cx;
            out_centroid[2 * g + 1] = cy;
            if (frac > 0.44) flags |= 2;          // CLOG_HIGH_INK
            else if (frac < 0.035) flags |= 4;    // SPARSE
            if (clip) flags |= 8;                 // CLIP_EDGE
            if (std::hypot(cx - half_w, cy - half_h) > off_thr) flags |= 16;  // OFF_CENTER
        }
        out_flags[g] = flags;
    }
}

}  // extern "C"
