// Mogu C++17 Native Numerical & Calligraphic Geometry Kernel Accelerator
// Build: g++ -O3 -march=native -shared -fPIC -std=c++17 scripts/mogu_native.cpp -o scripts/libmogu_native.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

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
                const double miter_x = x + (n0x + n1x) * 0.65 * r_out * bevel_lift + (t0x - t1x) * 0.28 * r_out * corner_bevel;
                const double miter_y = y + (n0y + n1y) * 0.65 * r_out * bevel_lift + (t0y - t1y) * 0.28 * r_out * corner_bevel;
                lx.push_back(x + n0x * r_out * 1.05);
                ly.push_back(y + n0y * r_out * 1.05);
                lx.push_back(miter_x);
                ly.push_back(miter_y);
                lx.push_back(x + n1x * r_out * 1.05);
                ly.push_back(y + n1y * r_out * 1.05);
                // Inner side (right): smooth clamped inner fillet (内圆)
                rx.push_back(x - nx * rr[i] * 0.82);
                ry.push_back(y - ny * rr[i] * 0.82);
            } else {
                // Outer side (right): crisp beveled square shoulder
                const double r_out = rr[i];
                const double miter_x = x - (n0x + n1x) * 0.65 * r_out * bevel_lift + (t0x - t1x) * 0.28 * r_out * corner_bevel;
                const double miter_y = y - (n0y + n1y) * 0.65 * r_out * bevel_lift + (t0y - t1y) * 0.28 * r_out * corner_bevel;
                rx.push_back(x - n0x * r_out * 1.05);
                ry.push_back(y - n0y * r_out * 1.05);
                rx.push_back(miter_x);
                ry.push_back(miter_y);
                rx.push_back(x - n1x * r_out * 1.05);
                ry.push_back(y - n1y * r_out * 1.05);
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
            cap_entry_x.push_back(x0 - tx * back_l + nx * rl[0] * 1.18);
            cap_entry_y.push_back(y0 - ty * back_l + ny * rl[0] * 1.18);
            cap_entry_x.push_back(x0 + tx * (r0 * 0.12) + nx * rl[0] * 1.14);
            cap_entry_y.push_back(y0 + ty * (r0 * 0.12) + ny * rl[0] * 1.14);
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

}  // extern "C"
