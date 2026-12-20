// Mogu C++17 Native Numerical Kernel Accelerator
// Build: g++ -O3 -march=native -shared -fPIC -std=c++17 scripts/mogu_native.cpp -o scripts/libmogu_native.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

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

// 4. Variable-width ribbon left/right contour generator:
//    pts (n x 2), rl (n), rr (n) -> out_poly (2n x 2) closed CCW/CW order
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
        // left side forward
        out_poly[2 * i]     = x + nx * rl[i];
        out_poly[2 * i + 1] = y + ny * rl[i];
        // right side reversed
        const int ri = 2 * n - 1 - i;
        out_poly[2 * ri]     = x - nx * rr[i];
        out_poly[2 * ri + 1] = y - ny * rr[i];
    }
}

// 5. Fast 8-connected components statistics on binary mask (H x W, uint8, nonzero = ink)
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
