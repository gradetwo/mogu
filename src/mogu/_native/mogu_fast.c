/*
 * mogu_fast.c — Zero-dependency C99 acceleration kernels for Mogu calligraphy pipelines.
 * Kernels:
 *   1. curve_dtw_c: 2D Curve-DTW with pen-down mask penalty + backtracking
 *   2. tps_eval_c: 2D Thin-Plate Spline evaluation from precomputed weights
 *   3. robust_summary_c: Single-pass weighted median, MAD, q10, q90, n_eff
 *   4. fit_quad_bezier_ring_c: Cusp-preserving quadratic Bezier contour fitting
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* 1. 2D Curve-DTW with pen-down mask penalty */
int curve_dtw_c(
    const double *ga, const double *ma, int na,
    const double *gb, const double *mb, int nb,
    double pen_penalty,
    int *out_i, int *out_j, int max_path,
    double *out_total_cost
) {
    if (na <= 0 || nb <= 0) {
        *out_total_cost = INFINITY;
        return 0;
    }
    int stride = nb + 1;
    size_t ncells = (size_t)(na + 1) * (size_t)stride;
    double *dp = (double *)malloc(ncells * sizeof(double));
    if (!dp) {
        *out_total_cost = INFINITY;
        return -1;
    }
    for (size_t idx = 0; idx < ncells; ++idx) {
        dp[idx] = INFINITY;
    }
    dp[0] = 0.0;

    for (int i = 1; i <= na; ++i) {
        double ax = ga[(i - 1) * 2];
        double ay = ga[(i - 1) * 2 + 1];
        double am = ma[i - 1];
        double *row = dp + (size_t)i * stride;
        const double *prev = dp + (size_t)(i - 1) * stride;
        for (int j = 1; j <= nb; ++j) {
            double dx = ax - gb[(j - 1) * 2];
            double dy = ay - gb[(j - 1) * 2 + 1];
            double d_xy = hypot(dx, dy);
            double d_pen = pen_penalty * fabs(am - mb[j - 1]);
            double m1 = prev[j - 1];
            double m2 = prev[j];
            double m3 = row[j - 1];
            double best = m1 < m2 ? m1 : m2;
            if (m3 < best) best = m3;
            row[j] = d_xy + d_pen + best;
        }
    }

    *out_total_cost = dp[(size_t)na * stride + nb];

    /* Backtrack */
    int cap = na + nb + 2;
    int *ti = (int *)malloc((size_t)cap * sizeof(int));
    int *tj = (int *)malloc((size_t)cap * sizeof(int));
    if (!ti || !tj) {
        free(dp);
        free(ti);
        free(tj);
        return -1;
    }
    int plen = 0;
    int i = na, j = nb;
    while (i > 0 && j > 0 && plen < cap) {
        ti[plen] = i - 1;
        tj[plen] = j - 1;
        plen++;
        double d_diag = dp[(size_t)(i - 1) * stride + (j - 1)];
        double d_up   = dp[(size_t)(i - 1) * stride + j];
        double d_left = dp[(size_t)i * stride + (j - 1)];
        if (d_diag <= d_up && d_diag <= d_left) {
            i--; j--;
        } else if (d_up <= d_left) {
            i--;
        } else {
            j--;
        }
    }

    int emit = plen < max_path ? plen : max_path;
    for (int k = 0; k < emit; ++k) {
        out_i[k] = ti[plen - 1 - k];
        out_j[k] = tj[plen - 1 - k];
    }

    free(ti);
    free(tj);
    free(dp);
    return emit;
}

/* 2. 2D TPS batch evaluation */
void tps_eval_c(
    const double *pts, int n_pts,
    const double *ctrl, int k,
    const double *W, /* shape (k+3, 2) row-major */
    double *out_pts
) {
    double a0x = W[k * 2 + 0],       a0y = W[k * 2 + 1];
    double a1x = W[(k + 1) * 2 + 0], a1y = W[(k + 1) * 2 + 1];
    double a2x = W[(k + 2) * 2 + 0], a2y = W[(k + 2) * 2 + 1];

    for (int i = 0; i < n_pts; ++i) {
        double qx = pts[i * 2 + 0];
        double qy = pts[i * 2 + 1];
        double ox = a0x + a1x * qx + a2x * qy;
        double oy = a0y + a1y * qx + a2y * qy;
        for (int c = 0; c < k; ++c) {
            double dx = qx - ctrl[c * 2 + 0];
            double dy = qy - ctrl[c * 2 + 1];
            double r2 = dx * dx + dy * dy;
            if (r2 > 1e-18) {
                double u = r2 * log(r2);
                ox += u * W[c * 2 + 0];
                oy += u * W[c * 2 + 1];
            }
        }
        out_pts[i * 2 + 0] = ox;
        out_pts[i * 2 + 1] = oy;
    }
}

/* 3. Fast weighted robust summary */
typedef struct {
    double v;
    double w;
} ValWeight;

static int cmp_vw(const void *a, const void *b) {
    double va = ((const ValWeight *)a)->v;
    double vb = ((const ValWeight *)b)->v;
    return (va > vb) - (va < vb);
}

static double interp_cdf(const ValWeight *arr, int n, double w_sum, double q) {
    if (n <= 0 || w_sum <= 0.0) return 0.0;
    double prev_c = 0.0;
    double prev_v = arr[0].v;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += arr[i].w;
        double cur_c = acc / w_sum;
        if (i == 0 && q <= cur_c) return arr[0].v;
        if (q <= cur_c) {
            double span = cur_c - prev_c;
            if (span <= 1e-15) return arr[i].v;
            double frac = (q - prev_c) / span;
            return prev_v + frac * (arr[i].v - prev_v);
        }
        prev_c = cur_c;
        prev_v = arr[i].v;
    }
    return arr[n - 1].v;
}

void robust_summary_c(
    const double *vals, const double *wts, int n,
    double *out_med, double *out_mad, double *out_q10, double *out_q90, double *out_neff
) {
    if (n <= 0) {
        *out_med = *out_mad = *out_q10 = *out_q90 = *out_neff = 0.0;
        return;
    }
    ValWeight stack_buf[256];
    ValWeight *buf = (n <= 256) ? stack_buf : (ValWeight *)malloc((size_t)n * sizeof(ValWeight));
    if (!buf) {
        *out_med = *out_mad = *out_q10 = *out_q90 = *out_neff = 0.0;
        return;
    }
    int m = 0;
    double w_sum = 0.0;
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double rw = wts ? wts[i] : 1.0;
        double pw = rw > 0.0 ? rw : 0.0;
        s1 += pw;
        s2 += pw * pw;
        if (isfinite(vals[i]) && isfinite(rw) && rw > 0.0) {
            buf[m].v = vals[i];
            buf[m].w = rw;
            w_sum += rw;
            m++;
        }
    }
    *out_neff = (s1 > 0.0 && s2 > 0.0) ? ((s1 * s1) / s2) : 0.0;
    if (m == 0) {
        *out_med = *out_mad = *out_q10 = *out_q90 = 0.0;
        if (buf != stack_buf) free(buf);
        return;
    }
    qsort(buf, (size_t)m, sizeof(ValWeight), cmp_vw);
    double q10 = interp_cdf(buf, m, w_sum, 0.10);
    double med = interp_cdf(buf, m, w_sum, 0.50);
    double q90 = interp_cdf(buf, m, w_sum, 0.90);
    for (int i = 0; i < m; ++i) {
        buf[i].v = fabs(buf[i].v - med);
    }
    qsort(buf, (size_t)m, sizeof(ValWeight), cmp_vw);
    double mad = interp_cdf(buf, m, w_sum, 0.50);

    *out_med = med;
    *out_mad = mad;
    *out_q10 = q10;
    *out_q90 = q90;
    if (buf != stack_buf) free(buf);
}

/* 4. Cusp-preserving quadratic Bezier contour fitting for a single ring */
static double pt_to_seg_dist_c(double px, double py, double ax, double ay, double bx, double by) {
    double dx = bx - ax, dy = by - ay;
    double l2 = dx * dx + dy * dy;
    if (l2 <= 1e-12) return hypot(px - ax, py - ay);
    double t = ((px - ax) * dx + (py - ay) * dy) / l2;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    return hypot(px - (ax + t * dx), py - (ay + t * dy));
}

int fit_quad_bezier_ring_c(
    const double *ring_xy, int n_in,
    double cusp_angle_deg, double max_err_upm,
    double *out_x, double *out_y, unsigned char *out_on, int max_out
) {
    if (n_in < 3 || max_out < 3) return 0;
    double *dx_arr = (double *)malloc((size_t)n_in * sizeof(double));
    double *dy_arr = (double *)malloc((size_t)n_in * sizeof(double));
    int *corners = (int *)malloc((size_t)(n_in + 4) * sizeof(int));
    if (!dx_arr || !dy_arr || !corners) {
        free(dx_arr); free(dy_arr); free(corners);
        return 0;
    }

    /* Dedup consecutive vertices <= 0.25 */
    int n = 0;
    dx_arr[n] = ring_xy[0];
    dy_arr[n] = ring_xy[1];
    n++;
    for (int i = 1; i < n_in; ++i) {
        double px = ring_xy[i * 2], py = ring_xy[i * 2 + 1];
        double ex = px - dx_arr[n - 1], ey = py - dy_arr[n - 1];
        if (ex * ex + ey * ey > 0.0625) {
            dx_arr[n] = px;
            dy_arr[n] = py;
            n++;
        }
    }
    if (n >= 2) {
        double ex = dx_arr[0] - dx_arr[n - 1], ey = dy_arr[0] - dy_arr[n - 1];
        if (ex * ex + ey * ey <= 0.0625) n--;
    }
    if (n < 3) {
        free(dx_arr); free(dy_arr); free(corners);
        return 0;
    }

    /* Detect cusps & X/Y extrema */
    double cos_thresh = cos(cusp_angle_deg * (M_PI / 180.0));
    int m = 0;
    for (int i = 0; i < n; ++i) {
        int ip = (i - 1 + n) % n;
        int inx = (i + 1) % n;
        double v1x = dx_arr[i] - dx_arr[ip], v1y = dy_arr[i] - dy_arr[ip];
        double v2x = dx_arr[inx] - dx_arr[i], v2y = dy_arr[inx] - dy_arr[i];
        double l1 = hypot(v1x, v1y), l2 = hypot(v2x, v2y);
        int is_cusp = 0;
        if (l1 > 1e-6 && l2 > 1e-6) {
            double ca = (v1x * v2x + v1y * v2y) / (l1 * l2);
            if (ca <= cos_thresh) is_cusp = 1;
        }
        int is_ext = (
            (dx_arr[i] > dx_arr[ip] && dx_arr[i] >= dx_arr[inx]) ||
            (dx_arr[i] < dx_arr[ip] && dx_arr[i] <= dx_arr[inx]) ||
            (dy_arr[i] > dy_arr[ip] && dy_arr[i] >= dy_arr[inx]) ||
            (dy_arr[i] < dy_arr[ip] && dy_arr[i] <= dy_arr[inx])
        );
        if (is_cusp || is_ext) {
            corners[m++] = i;
        }
    }
    if (m == 0) {
        corners[0] = 0;
        corners[1] = n / 3;
        corners[2] = (2 * n) / 3;
        m = 3;
    }

    /* Fit spans using iterative stack of (start, end) indices in span buffer */
    double *sx = (double *)malloc((size_t)(n + 2) * sizeof(double));
    double *sy = (double *)malloc((size_t)(n + 2) * sizeof(double));
    int stack_s[256], stack_e[256];
    int out_n = 0;

    for (int ci = 0; ci < m && out_n < max_out; ++ci) {
        int i0 = corners[ci];
        int i1 = corners[(ci + 1) % m];
        int slen = 0;
        sx[slen] = dx_arr[i0]; sy[slen] = dy_arr[i0]; slen++;
        int idx = (i0 + 1) % n;
        while (idx != i1 && slen < n + 1) {
            sx[slen] = dx_arr[idx]; sy[slen] = dy_arr[idx]; slen++;
            idx = (idx + 1) % n;
        }
        sx[slen] = dx_arr[i1]; sy[slen] = dy_arr[i1]; slen++;

        out_x[out_n] = sx[0]; out_y[out_n] = sy[0]; out_on[out_n] = 1; out_n++;
        if (slen <= 2) continue;

        int sp = 0;
        stack_s[sp] = 0; stack_e[sp] = slen - 1; sp++;
        while (sp > 0 && out_n < max_out - 2) {
            sp--;
            int a = stack_s[sp], b = stack_e[sp];
            int seg_len = b - a;
            if (seg_len <= 1) continue;
            double p0x = sx[a], p0y = sy[a];
            double p2x = sx[b], p2y = sy[b];
            int mid = (a + b) / 2;
            double cx = 2.0 * sx[mid] - 0.5 * (p0x + p2x);
            double cy = 2.0 * sy[mid] - 0.5 * (p0y + p2y);
            double max_err = 0.0;
            int worst_k = mid;
            double inv_len = 1.0 / (double)seg_len;
            for (int k = 1; k < seg_len; ++k) {
                double t = (double)k * inv_len;
                double u = 1.0 - t;
                double bx = u * u * p0x + 2.0 * u * t * cx + t * t * p2x;
                double by = u * u * p0y + 2.0 * u * t * cy + t * t * p2y;
                double err = hypot(sx[a + k] - bx, sy[a + k] - by);
                if (err > max_err) {
                    max_err = err;
                    worst_k = a + k;
                }
            }
            if (max_err <= max_err_upm || seg_len <= 2 || sp >= 254) {
                if (pt_to_seg_dist_c(cx, cy, p0x, p0y, p2x, p2y) > 0.35) {
                    out_x[out_n] = cx; out_y[out_n] = cy; out_on[out_n] = 0; out_n++;
                }
                if (b != slen - 1) {
                    out_x[out_n] = p2x; out_y[out_n] = p2y; out_on[out_n] = 1; out_n++;
                }
            } else {
                stack_s[sp] = worst_k; stack_e[sp] = b; sp++;
                stack_s[sp] = a;       stack_e[sp] = worst_k; sp++;
            }
        }
    }

    free(sx); free(sy);
    free(dx_arr); free(dy_arr); free(corners);
    return out_n >= 3 ? out_n : 0;
}
