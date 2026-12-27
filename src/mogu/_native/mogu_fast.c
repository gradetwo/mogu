/*
 * mogu_fast.c — Zero-dependency C99 acceleration kernels for Mogu calligraphy pipelines.
 * Kernels:
 *   1. curve_dtw_c: 2D Curve-DTW with pen-down mask penalty + backtracking
 *   2. tps_eval_c: 2D Thin-Plate Spline evaluation from precomputed weights
 *   3. robust_summary_c: Single-pass weighted median, MAD, q10, q90, n_eff
 *   4. fit_quad_bezier_ring_c: Cusp-preserving quadratic Bezier contour fitting
 */
#include <math.h>
#include <limits.h>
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
        if (isfinite(rw) && rw > 0.0 && isfinite(vals[i])) {
            s1 += rw;
            s2 += rw * rw;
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
    if (!sx || !sy) {
        free(sx); free(sy); free(dx_arr); free(dy_arr); free(corners);
        return 0;
    }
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


/* ------------------------------------------------------------------ *
 * 5. Exact disk-stamping ribbon rasterizer for _raster_topology_white
 * ------------------------------------------------------------------ */
void raster_ribbon_c(
    const double *pts_flat,   /* [total_pts, 2] */
    const int *offsets,       /* [n_strokes + 1] */
    const int *radii,         /* [n_strokes] */
    int n_strokes,
    double mid_x, double mid_y,
    double scale_to_px,       /* (size - 1) / (2 * canvas_half) */
    int size,
    unsigned char *grid       /* [size * size], zero-initialized by caller */
) {
    double half_sz = 0.5 * (double)(size - 1);
    for (int s = 0; s < n_strokes; ++s) {
        int a0 = offsets[s];
        int a1 = offsets[s + 1];
        if (a1 - a0 < 2) continue;
        int rad = radii[s];
        if (rad < 1) rad = 1;
        int r2 = rad * rad;
        for (int i = a0; i < a1 - 1; ++i) {
            double x0 = pts_flat[2 * i],     y0 = pts_flat[2 * i + 1];
            double x1 = pts_flat[2 * (i + 1)], y1 = pts_flat[2 * (i + 1) + 1];
            int px0 = (int)llrint((x0 - mid_x) * scale_to_px + half_sz);
            int py0 = (int)llrint((y0 - mid_y) * scale_to_px + half_sz);
            int px1 = (int)llrint((x1 - mid_x) * scale_to_px + half_sz);
            int py1 = (int)llrint((y1 - mid_y) * scale_to_px + half_sz);
            if (px0 < 0) px0 = 0; else if (px0 >= size) px0 = size - 1;
            if (py0 < 0) py0 = 0; else if (py0 >= size) py0 = size - 1;
            if (px1 < 0) px1 = 0; else if (px1 >= size) px1 = size - 1;
            if (py1 < 0) py1 = 0; else if (py1 >= size) py1 = size - 1;

            int dx = px1 - px0;
            int dy = py1 - py0;
            int adx = dx < 0 ? -dx : dx;
            int ady = dy < 0 ? -dy : dy;
            int steps = adx > ady ? adx : ady;
            if (steps < 1) steps = 1;

            for (int step = 0; step <= steps; ++step) {
                double t = (double)step / (double)steps;
                int cx = (int)llrint((double)px0 + (double)dx * t);
                int cy = (int)llrint((double)py0 + (double)dy * t);
                int ys0 = cy - rad; if (ys0 < 0) ys0 = 0;
                int ys1 = cy + rad; if (ys1 >= size) ys1 = size - 1;
                int xs0 = cx - rad; if (xs0 < 0) xs0 = 0;
                int xs1 = cx + rad; if (xs1 >= size) xs1 = size - 1;
                for (int yy = ys0; yy <= ys1; ++yy) {
                    int oy = yy - cy;
                    int oy2 = oy * oy;
                    unsigned char *row = grid + yy * size;
                    for (int xx = xs0; xx <= xs1; ++xx) {
                        int ox = xx - cx;
                        if (ox * ox + oy2 <= r2) {
                            row[xx] = 1;
                        }
                    }
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ *
 * 6. Equal arc-length polyline resampling (exact endpoints retained)
 * ------------------------------------------------------------------ */
int resample_polyline_c(
    const double *pts_in,   /* [n_in, 2] */
    int n_in,
    int n_out,
    double *pts_out         /* [n_out, 2] */
) {
    if (n_in <= 0 || n_out <= 0) return 0;
    if (n_in == 1 || n_out == 1) {
        for (int k = 0; k < n_out; ++k) {
            pts_out[2 * k]     = pts_in[0];
            pts_out[2 * k + 1] = pts_in[1];
        }
        return n_out;
    }
    double *cum = (double *)malloc((size_t)n_in * sizeof(double));
    if (!cum) return -1;
    cum[0] = 0.0;
    for (int i = 1; i < n_in; ++i) {
        double dx = pts_in[2 * i]     - pts_in[2 * (i - 1)];
        double dy = pts_in[2 * i + 1] - pts_in[2 * (i - 1) + 1];
        cum[i] = cum[i - 1] + hypot(dx, dy);
    }
    double total = cum[n_in - 1];
    if (total <= 1e-9) {
        for (int k = 0; k < n_out; ++k) {
            pts_out[2 * k]     = pts_in[0];
            pts_out[2 * k + 1] = pts_in[1];
        }
        free(cum);
        return n_out;
    }
    int j = 0;
    double denom = (double)(n_out - 1);
    for (int k = 0; k < n_out; ++k) {
        double target = total * (double)k / denom;
        while (j < n_in - 2 && cum[j + 1] < target) {
            ++j;
        }
        double span = cum[j + 1] - cum[j];
        double f = (span < 1e-12) ? 0.0 : (target - cum[j]) / span;
        if (f < 0.0) f = 0.0; else if (f > 1.0) f = 1.0;
        pts_out[2 * k]     = pts_in[2 * j]     + (pts_in[2 * (j + 1)]     - pts_in[2 * j])     * f;
        pts_out[2 * k + 1] = pts_in[2 * j + 1] + (pts_in[2 * (j + 1) + 1] - pts_in[2 * j + 1]) * f;
    }
    free(cum);
    return n_out;
}

/* ------------------------------------------------------------------ *
 * 7. Fused densify + tangent + corner-widen + ribbon edge sweep
 * ------------------------------------------------------------------ */
int stroke_ribbon_sweep_c(
    const double *pts_in,    /* [n_in, 2] */
    const double *wl_in,     /* [n_in] */
    const double *wr_in,     /* [n_in] */
    int n_in,
    double max_chord_em,
    int do_densify,          /* 1 = densify polyline, 0 = already sampled (e.g. Bezier) */
    int corner_widen,        /* 1 = apply asymmetric corner boost */
    double *pts_out,         /* [max_out, 2] */
    double *tang_out,        /* [max_out, 2] */
    double *left_out,        /* [max_out, 2] */
    double *right_out,       /* [max_out, 2] */
    int max_out
) {
    if (n_in < 2 || max_out < 2) return 0;
    double *wl = (double *)malloc((size_t)max_out * sizeof(double));
    double *wr = (double *)malloc((size_t)max_out * sizeof(double));
    if (!wl || !wr) { free(wl); free(wr); return -1; }

    int n = 0;
    if (!do_densify) {
        n = n_in < max_out ? n_in : max_out;
        memcpy(pts_out, pts_in, (size_t)(2 * n) * sizeof(double));
        memcpy(wl, wl_in, (size_t)n * sizeof(double));
        memcpy(wr, wr_in, (size_t)n * sizeof(double));
    } else {
        double denom_chord = max_chord_em > 1.0 ? max_chord_em : 1.0;
        pts_out[0] = pts_in[0];
        pts_out[1] = pts_in[1];
        wl[0] = wl_in[0];
        wr[0] = wr_in[0];
        n = 1;
        for (int i = 0; i < n_in - 1; ++i) {
            double x0 = pts_in[2 * i],     y0 = pts_in[2 * i + 1];
            double x1 = pts_in[2 * (i + 1)], y1 = pts_in[2 * (i + 1) + 1];
            double dist = hypot(x1 - x0, y1 - y0);
            int steps = (int)ceil(dist / denom_chord);
            if (steps < 1) steps = 1;
            double wl0 = wl_in[i], wl1 = wl_in[i + 1];
            double wr0 = wr_in[i], wr1 = wr_in[i + 1];
            for (int s = 1; s <= steps; ++s) {
                if (n >= max_out) break;
                double t = (double)s / (double)steps;
                double mt = 1.0 - t;
                pts_out[2 * n]     = x0 * mt + x1 * t;
                pts_out[2 * n + 1] = y0 * mt + y1 * t;
                wl[n] = wl0 * mt + wl1 * t;
                wr[n] = wr0 * mt + wr1 * t;
                ++n;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        double vx, vy;
        if (i == 0) {
            vx = pts_out[2] - pts_out[0];
            vy = pts_out[3] - pts_out[1];
        } else if (i == n - 1) {
            vx = pts_out[2 * (n - 1)]     - pts_out[2 * (n - 2)];
            vy = pts_out[2 * (n - 1) + 1] - pts_out[2 * (n - 2) + 1];
        } else {
            vx = pts_out[2 * (i + 1)]     - pts_out[2 * (i - 1)];
            vy = pts_out[2 * (i + 1) + 1] - pts_out[2 * (i - 1) + 1];
        }
        double norm = hypot(vx, vy);
        if (norm < 1e-6) {
            tang_out[2 * i]     = 1.0;
            tang_out[2 * i + 1] = 0.0;
        } else {
            tang_out[2 * i]     = vx / norm;
            tang_out[2 * i + 1] = vy / norm;
        }
    }

    if (corner_widen && n >= 3) {
        for (int i = 1; i < n - 1; ++i) {
            double tx0 = tang_out[2 * (i - 1)], ty0 = tang_out[2 * (i - 1) + 1];
            double tx1 = tang_out[2 * (i + 1)], ty1 = tang_out[2 * (i + 1) + 1];
            double cross = tx0 * ty1 - ty0 * tx1;
            double dot = tx0 * tx1 + ty0 * ty1;
            if (dot < -1.0) dot = -1.0; else if (dot > 1.0) dot = 1.0;
            double turn = acos(dot);
            if (turn > 0.45) {
                double boost = turn * 0.2;
                if (boost > 0.35) boost = 0.35;
                double shrink = 1.0 - boost * 0.5;
                if (shrink < 0.65) shrink = 0.65;
                if (cross > 0.0) {
                    wl[i] *= (1.0 + boost);
                    wr[i] *= shrink;
                } else {
                    wr[i] *= (1.0 + boost);
                    wl[i] *= shrink;
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        double tx = tang_out[2 * i], ty = tang_out[2 * i + 1];
        double nx = -ty, ny = tx;
        double px = pts_out[2 * i], py = pts_out[2 * i + 1];
        left_out[2 * i]      = px + nx * wl[i];
        left_out[2 * i + 1]  = py + ny * wl[i];
        right_out[2 * i]     = px - nx * wr[i];
        right_out[2 * i + 1] = py - ny * wr[i];
    }

    free(wl);
    free(wr);
    return n;
}

/* =========================================================================
 * 8. Polyline dedupe + endpoint-preserving [0.25, 0.5, 0.25] smoothing
 * ========================================================================= */
static int dedupe_points_c(const double *pts, int n, double eps, double *out) {
    int m = 0;
    for (int i = 0; i < n; ++i) {
        double x = pts[2 * i];
        double y = pts[2 * i + 1];
        if (!isfinite(x) || !isfinite(y)) continue;
        if (m == 0 || hypot(x - out[2 * (m - 1)], y - out[2 * (m - 1) + 1]) > eps) {
            out[2 * m] = x;
            out[2 * m + 1] = y;
            ++m;
        }
    }
    return m;
}

int smooth_polyline_c(
    const double *pts_in, int n_in,
    int passes,
    double *pts_out
) {
    if (n_in <= 0) return 0;
    int m = dedupe_points_c(pts_in, n_in, 1e-6, pts_out);
    if (m < 3 || passes <= 0) return m;

    double *tmp = (double *)malloc((size_t)(2 * m) * sizeof(double));
    if (!tmp) return m;
    double *src = pts_out;
    double *dst = tmp;

    for (int p = 0; p < passes; ++p) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2 * (m - 1)] = src[2 * (m - 1)];
        dst[2 * (m - 1) + 1] = src[2 * (m - 1) + 1];
        for (int i = 1; i < m - 1; ++i) {
            dst[2 * i]     = 0.25 * src[2 * (i - 1)]     + 0.5 * src[2 * i]     + 0.25 * src[2 * (i + 1)];
            dst[2 * i + 1] = 0.25 * src[2 * (i - 1) + 1] + 0.5 * src[2 * i + 1] + 0.25 * src[2 * (i + 1) + 1];
        }
        double *swap = src;
        src = dst;
        dst = swap;
    }
    if (src != pts_out) {
        memcpy(pts_out, src, (size_t)(2 * m) * sizeof(double));
    }
    free(tmp);
    return m;
}

/* =========================================================================
 * 9. Ramer-Douglas-Peucker polyline simplification (endpoint-preserving)
 * ========================================================================= */
int rdp_simplify_c(
    const double *pts_in, int n_in,
    double epsilon,
    double *pts_out
) {
    if (n_in <= 0) return 0;
    double *pts = (double *)malloc((size_t)(2 * n_in) * sizeof(double));
    if (!pts) return -1;
    int m = dedupe_points_c(pts_in, n_in, 1e-7, pts);
    if (m <= 2 || epsilon <= 0.0) {
        memcpy(pts_out, pts, (size_t)(2 * m) * sizeof(double));
        free(pts);
        return m;
    }

    unsigned char *keep = (unsigned char *)calloc((size_t)m, 1);
    int *stack_lo = (int *)malloc((size_t)(m + 4) * sizeof(int));
    int *stack_hi = (int *)malloc((size_t)(m + 4) * sizeof(int));
    if (!keep || !stack_lo || !stack_hi) {
        free(pts); free(keep); free(stack_lo); free(stack_hi);
        return -1;
    }

    keep[0] = 1;
    keep[m - 1] = 1;
    int sp = 0;
    stack_lo[sp] = 0;
    stack_hi[sp] = m - 1;
    ++sp;

    while (sp > 0) {
        --sp;
        int lo = stack_lo[sp];
        int hi = stack_hi[sp];
        if (hi <= lo + 1) continue;

        double ax = pts[2 * lo], ay = pts[2 * lo + 1];
        double bx = pts[2 * hi], by = pts[2 * hi + 1];
        double dx = bx - ax, dy = by - ay;
        double denom = hypot(dx, dy);

        int best_i = -1;
        double best_d = -1.0;
        if (denom < 1e-12) {
            for (int i = lo + 1; i < hi; ++i) {
                double d = hypot(pts[2 * i] - ax, pts[2 * i + 1] - ay);
                if (d > best_d) {
                    best_d = d;
                    best_i = i;
                }
            }
        } else {
            double inv_denom = 1.0 / denom;
            for (int i = lo + 1; i < hi; ++i) {
                double d = fabs((pts[2 * i] - ax) * dy - (pts[2 * i + 1] - ay) * dx) * inv_denom;
                if (d > best_d) {
                    best_d = d;
                    best_i = i;
                }
            }
        }
        if (best_d > epsilon && best_i > 0) {
            keep[best_i] = 1;
            stack_lo[sp] = lo;
            stack_hi[sp] = best_i;
            ++sp;
            stack_lo[sp] = best_i;
            stack_hi[sp] = hi;
            ++sp;
        }
    }

    int out_n = 0;
    for (int i = 0; i < m; ++i) {
        if (keep[i]) {
            pts_out[2 * out_n] = pts[2 * i];
            pts_out[2 * out_n + 1] = pts[2 * i + 1];
            ++out_n;
        }
    }
    free(pts);
    free(keep);
    free(stack_lo);
    free(stack_hi);
    return out_n;
}

/* =========================================================================
 * 10. Piecewise Cubic Bezier Fitting (Schneider + Newton-Raphson)
 * ========================================================================= */
typedef struct {
    double p0x, p0y, c1x, c1y, c2x, c2y, p3x, p3y;
} CubicSegC;

static void unit_vec_c(double vx, double vy, double fx, double fy, double *ox, double *oy) {
    double n = hypot(vx, vy);
    if (n < 1e-12) {
        *ox = fx;
        *oy = fy;
    } else {
        *ox = vx / n;
        *oy = vy / n;
    }
}

static void generate_cubic_c(
    const double *pts, int n,
    const double *u,
    double t1x, double t1y,
    double t2x, double t2y,
    CubicSegC *out
) {
    double p0x = pts[0], p0y = pts[1];
    double p3x = pts[2 * (n - 1)], p3y = pts[2 * (n - 1) + 1];
    double c00 = 0.0, c01 = 0.0, c11 = 0.0;
    double x0 = 0.0, x1 = 0.0;

    for (int i = 0; i < n; ++i) {
        double ui = u[i];
        double mt = 1.0 - ui;
        double mt2 = mt * mt;
        double ui2 = ui * ui;
        double b0 = mt2 * mt;
        double b1 = 3.0 * mt2 * ui;
        double b2 = 3.0 * mt * ui2;
        double b3 = ui2 * ui;

        double a1x = b1 * t1x, a1y = b1 * t1y;
        double a2x = b2 * t2x, a2y = b2 * t2y;
        c00 += a1x * a1x + a1y * a1y;
        c01 += a1x * a2x + a1y * a2y;
        c11 += a2x * a2x + a2y * a2y;

        double tmpx = pts[2 * i]     - (b0 * p0x + b3 * p3x);
        double tmpy = pts[2 * i + 1] - (b0 * p0y + b3 * p3y);
        x0 += a1x * tmpx + a1y * tmpy;
        x1 += a2x * tmpx + a2y * tmpy;
    }

    double det = c00 * c11 - c01 * c01;
    double alpha1 = 0.0, alpha2 = 0.0;
    if (fabs(det) >= 1e-12) {
        alpha1 = (x0 * c11 - x1 * c01) / det;
        alpha2 = (c00 * x1 - c01 * x0) / det;
    }
    double seg_len = hypot(p3x - p0x, p3y - p0y);
    double limit = seg_len * 1.5;
    if (limit < 1.0) limit = 1.0;
    if (alpha1 < 1e-6 || alpha2 < 1e-6 || alpha1 > limit || alpha2 > limit) {
        alpha1 = alpha2 = seg_len / 3.0;
    }
    out->p0x = p0x; out->p0y = p0y;
    out->c1x = p0x + t1x * alpha1; out->c1y = p0y + t1y * alpha1;
    out->c2x = p3x + t2x * alpha2; out->c2y = p3y + t2y * alpha2;
    out->p3x = p3x; out->p3y = p3y;
}

static double max_cubic_err_c(const double *pts, int n, const CubicSegC *c, const double *u, int *best_i) {
    double best = -1.0;
    int bi = 1;
    for (int i = 0; i < n; ++i) {
        double t = u[i];
        double mt = 1.0 - t;
        double mt2 = mt * mt;
        double t2 = t * t;
        double b0 = mt2 * mt, b1 = 3.0 * mt2 * t, b2 = 3.0 * mt * t2, b3 = t2 * t;
        double qx = b0 * c->p0x + b1 * c->c1x + b2 * c->c2x + b3 * c->p3x;
        double qy = b0 * c->p0y + b1 * c->c1y + b2 * c->c2y + b3 * c->p3y;
        double d = hypot(pts[2 * i] - qx, pts[2 * i + 1] - qy);
        if (d > best) {
            best = d;
            bi = i;
        }
    }
    *best_i = bi;
    return best;
}

static void reparameterize_cubic_c(
    const double *pts, int n,
    const CubicSegC *c,
    const double *u_in,
    double *u_out
) {
    for (int i = 0; i < n; ++i) {
        double t = u_in[i];
        double mt = 1.0 - t;
        double mt2 = mt * mt;
        double t2 = t * t;
        double b0 = mt2 * mt, b1 = 3.0 * mt2 * t, b2 = 3.0 * mt * t2, b3 = t2 * t;
        double qx = b0 * c->p0x + b1 * c->c1x + b2 * c->c2x + b3 * c->p3x;
        double qy = b0 * c->p0y + b1 * c->c1y + b2 * c->c2y + b3 * c->p3y;

        double d1x = 3.0 * mt2 * (c->c1x - c->p0x) + 6.0 * mt * t * (c->c2x - c->c1x) + 3.0 * t2 * (c->p3x - c->c2x);
        double d1y = 3.0 * mt2 * (c->c1y - c->p0y) + 6.0 * mt * t * (c->c2y - c->c1y) + 3.0 * t2 * (c->p3y - c->c2y);

        double d2x = 6.0 * mt * (c->c2x - 2.0 * c->c1x + c->p0x) + 6.0 * t * (c->p3x - 2.0 * c->c2x + c->c1x);
        double d2y = 6.0 * mt * (c->c2y - 2.0 * c->c1y + c->p0y) + 6.0 * t * (c->p3y - 2.0 * c->c2y + c->c1y);

        double dx = qx - pts[2 * i];
        double dy = qy - pts[2 * i + 1];
        double num = dx * d1x + dy * d1y;
        double den = d1x * d1x + d1y * d1y + dx * d2x + dy * d2y;
        double nt = (fabs(den) > 1e-12) ? (t - num / den) : t;
        if (nt < 0.0) nt = 0.0;
        else if (nt > 1.0) nt = 1.0;
        u_out[i] = nt;
    }
}

static void emit_cubic_seg_c(const CubicSegC *c, double *out_segs, int *n_segs, int max_segs) {
    if (*n_segs >= max_segs) return;
    double *dst = out_segs + 8 * (*n_segs);
    dst[0] = c->p0x; dst[1] = c->p0y;
    dst[2] = c->c1x; dst[3] = c->c1y;
    dst[4] = c->c2x; dst[5] = c->c2y;
    dst[6] = c->p3x; dst[7] = c->p3y;
    ++(*n_segs);
}

static void fit_cubic_rec_c(
    const double *pts, int n,
    double t1x, double t1y,
    double t2x, double t2y,
    double max_error,
    int depth,
    double *u_buf,
    double *u2_buf,
    double *out_segs, int *n_segs, int max_segs
) {
    if (*n_segs >= max_segs) return;
    if (n <= 2) {
        double p0x = pts[0], p0y = pts[1];
        double p3x = pts[2 * (n - 1)], p3y = pts[2 * (n - 1) + 1];
        double third = hypot(p3x - p0x, p3y - p0y) / 3.0;
        CubicSegC seg = {
            p0x, p0y,
            p0x + t1x * third, p0y + t1y * third,
            p3x + t2x * third, p3y + t2y * third,
            p3x, p3y
        };
        emit_cubic_seg_c(&seg, out_segs, n_segs, max_segs);
        return;
    }

    u_buf[0] = 0.0;
    for (int i = 1; i < n; ++i) {
        u_buf[i] = u_buf[i - 1] + hypot(pts[2 * i] - pts[2 * (i - 1)], pts[2 * i + 1] - pts[2 * (i - 1) + 1]);
    }
    double total = u_buf[n - 1];
    if (total < 1e-12) {
        for (int i = 0; i < n; ++i) u_buf[i] = (double)i / (double)(n - 1);
    } else {
        double inv = 1.0 / total;
        for (int i = 0; i < n; ++i) u_buf[i] *= inv;
    }

    CubicSegC ctrl;
    generate_cubic_c(pts, n, u_buf, t1x, t1y, t2x, t2y, &ctrl);
    int split_i = 1;
    double err = max_cubic_err_c(pts, n, &ctrl, u_buf, &split_i);
    if (err <= max_error) {
        emit_cubic_seg_c(&ctrl, out_segs, n_segs, max_segs);
        return;
    }

    if (err <= max_error * 4.0 && depth < 5) {
        for (int iter = 0; iter < 3; ++iter) {
            reparameterize_cubic_c(pts, n, &ctrl, u_buf, u2_buf);
            CubicSegC ctrl2;
            generate_cubic_c(pts, n, u2_buf, t1x, t1y, t2x, t2y, &ctrl2);
            int split_i2 = split_i;
            double err2 = max_cubic_err_c(pts, n, &ctrl2, u2_buf, &split_i2);
            if (err2 <= max_error) {
                emit_cubic_seg_c(&ctrl2, out_segs, n_segs, max_segs);
                return;
            }
            if (err2 < err) {
                memcpy(u_buf, u2_buf, (size_t)n * sizeof(double));
                ctrl = ctrl2;
                err = err2;
                split_i = split_i2;
            } else {
                break;
            }
        }
    }

    if (depth >= 12 || n < 3) {
        emit_cubic_seg_c(&ctrl, out_segs, n_segs, max_segs);
        return;
    }

    if (split_i < 1) split_i = 1;
    if (split_i > n - 2) split_i = n - 2;
    int ip = split_i > 0 ? split_i - 1 : 0;
    int inx = split_i + 1 < n ? split_i + 1 : n - 1;
    double tsx, tsy;
    unit_vec_c(pts[2 * inx] - pts[2 * ip], pts[2 * inx + 1] - pts[2 * ip + 1], t1x, t1y, &tsx, &tsy);

    fit_cubic_rec_c(pts, split_i + 1, t1x, t1y, -tsx, -tsy, max_error, depth + 1, u_buf, u2_buf, out_segs, n_segs, max_segs);
    fit_cubic_rec_c(pts + 2 * split_i, n - split_i, tsx, tsy, t2x, t2y, max_error, depth + 1, u_buf, u2_buf, out_segs, n_segs, max_segs);
}

int fit_cubic_beziers_c(
    const double *pts_in, int n_in,
    double max_error,
    double corner_angle_deg,
    double min_corner_leg,
    double *out_segs, int max_segs,
    int *out_corners, int max_corners,
    int *out_n_corners
) {
    *out_n_corners = 0;
    if (n_in < 2) return 0;

    double *pts = (double *)malloc((size_t)(2 * n_in) * sizeof(double));
    double *u_buf = (double *)malloc((size_t)n_in * sizeof(double));
    double *u2_buf = (double *)malloc((size_t)n_in * sizeof(double));
    int *corners = (int *)malloc((size_t)n_in * sizeof(int));
    if (!pts || !u_buf || !u2_buf || !corners) {
        free(pts); free(u_buf); free(u2_buf); free(corners);
        return -1;
    }

    int m = dedupe_points_c(pts_in, n_in, 1e-6, pts);
    if (m < 2) {
        free(pts); free(u_buf); free(u2_buf); free(corners);
        return 0;
    }

    const double rad2deg = 180.0 / 3.14159265358979323846;
    int nc = 0;
    for (int i = 1; i < m - 1; ++i) {
        double v1x = pts[2 * i]     - pts[2 * (i - 1)];
        double v1y = pts[2 * i + 1] - pts[2 * (i - 1) + 1];
        double v2x = pts[2 * (i + 1)]     - pts[2 * i];
        double v2y = pts[2 * (i + 1) + 1] - pts[2 * i + 1];
        double l1 = hypot(v1x, v1y);
        double l2 = hypot(v2x, v2y);
        if (l1 < min_corner_leg || l2 < min_corner_leg) continue;
        double cosang = (v1x * v2x + v1y * v2y) / (l1 * l2);
        if (cosang < -1.0) cosang = -1.0;
        else if (cosang > 1.0) cosang = 1.0;
        double turn = acos(cosang) * rad2deg;
        if (turn >= corner_angle_deg) {
            corners[nc++] = i;
        }
    }

    int copy_c = nc < max_corners ? nc : max_corners;
    for (int i = 0; i < copy_c; ++i) out_corners[i] = corners[i];
    *out_n_corners = copy_c;

    int n_segs = 0;
    int start = 0;
    for (int r = 0; r <= nc; ++r) {
        int end = (r < nc) ? corners[r] : (m - 1);
        int run_len = end - start + 1;
        if (run_len >= 2) {
            const double *run = pts + 2 * start;
            if (run_len == 2) {
                double p0x = run[0], p0y = run[1], p3x = run[2], p3y = run[3];
                double third = hypot(p3x - p0x, p3y - p0y) / 3.0;
                double t1x, t1y;
                unit_vec_c(p3x - p0x, p3y - p0y, 1.0, 0.0, &t1x, &t1y);
                CubicSegC seg = {
                    p0x, p0y,
                    p0x + t1x * third, p0y + t1y * third,
                    p3x - t1x * third, p3y - t1y * third,
                    p3x, p3y
                };
                emit_cubic_seg_c(&seg, out_segs, &n_segs, max_segs);
            } else {
                double t1x, t1y, t2x, t2y;
                unit_vec_c(run[2] - run[0], run[3] - run[1], 1.0, 0.0, &t1x, &t1y);
                unit_vec_c(
                    run[2 * (run_len - 1)]     - run[2 * (run_len - 2)],
                    run[2 * (run_len - 1) + 1] - run[2 * (run_len - 2) + 1],
                    1.0, 0.0, &t2x, &t2y
                );
                fit_cubic_rec_c(
                    run, run_len,
                    t1x, t1y, -t2x, -t2y,
                    max_error, 0,
                    u_buf, u2_buf,
                    out_segs, &n_segs, max_segs
                );
            }
        }
        start = end;
    }

    free(pts);
    free(u_buf);
    free(u2_buf);
    free(corners);
    return n_segs;
}

/* =========================================================================
 * 11. Fused simplify_and_fit_em (zero Python<->NumPy round-trip overhead)
 * ========================================================================= */
int simplify_and_fit_em_c(
    const double *pts_in, int n_in,
    double rdp_epsilon_em,
    double bezier_error_em,
    int min_points,
    double corner_angle_deg,
    double min_corner_leg_em,
    double *out_simp, int *out_n_simp,
    double *out_segs, int max_segs, int *out_n_segs,
    int *out_corners, int max_corners, int *out_n_corners,
    int *out_n_input,
    double *out_max_err
) {
    *out_n_simp = 0;
    *out_n_segs = 0;
    *out_n_corners = 0;
    *out_n_input = 0;
    *out_max_err = 0.0;
    if (n_in <= 0) return 0;

    int cap = n_in > min_points ? n_in : min_points;
    double *pts = (double *)malloc((size_t)(2 * cap) * sizeof(double));
    double *smooth = (double *)malloc((size_t)(2 * cap) * sizeof(double));
    double *simp = (double *)malloc((size_t)(2 * cap) * sizeof(double));
    if (!pts || !smooth || !simp) {
        free(pts); free(smooth); free(simp);
        return -1;
    }

    int m = dedupe_points_c(pts_in, n_in, 1e-5, pts);
    *out_n_input = m;
    if (m < 2) {
        if (m == 1) {
            out_simp[0] = pts[0];
            out_simp[1] = pts[1];
            *out_n_simp = 1;
        }
        free(pts); free(smooth); free(simp);
        return 0;
    }

    double length = 0.0;
    for (int i = 1; i < m; ++i) {
        length += hypot(pts[2 * i] - pts[2 * (i - 1)], pts[2 * i + 1] - pts[2 * (i - 1) + 1]);
    }

    int ms = smooth_polyline_c(pts, m, 2, smooth);
    int mr = rdp_simplify_c(smooth, ms, rdp_epsilon_em, simp);

    double thresh = min_corner_leg_em > 30.0 ? min_corner_leg_em : 30.0;
    int target_min = (length >= thresh) ? min_points : (min_points < 2 ? min_points : 2);
    if (mr == 2 && target_min > 2 && m > target_min) {
        int res = resample_polyline_c(smooth, ms, target_min, simp);
        if (res > 0) mr = res;
    }

    int mfinal = dedupe_points_c(simp, mr, 1e-5, out_simp);
    if (mfinal < 2) {
        out_simp[0] = pts[0]; out_simp[1] = pts[1];
        out_simp[2] = pts[2 * (m - 1)]; out_simp[3] = pts[2 * (m - 1) + 1];
        mfinal = 2;
    }
    *out_n_simp = mfinal;

    int nc = 0;
    int nsegs = fit_cubic_beziers_c(
        out_simp, mfinal,
        bezier_error_em, corner_angle_deg, min_corner_leg_em,
        out_segs, max_segs,
        out_corners, max_corners, &nc
    );
    if (nsegs < 0) nsegs = 0;
    *out_n_segs = nsegs;
    *out_n_corners = nc;

    /* Compute max residual error against simplified vertices using 13 samples/segment */
    double max_err = 0.0;
    if (nsegs > 0) {
        int n_curve = nsegs * 13;
        double *cpts = (double *)malloc((size_t)(2 * n_curve) * sizeof(double));
        if (cpts) {
            int idx = 0;
            for (int s = 0; s < nsegs; ++s) {
                const double *seg = out_segs + 8 * s;
                /* Match Python's rounded control points */
                double p0x = floor(seg[0] * 100.0 + 0.5) * 0.01;
                double p0y = floor(seg[1] * 100.0 + 0.5) * 0.01;
                double c1x = floor(seg[2] * 100.0 + 0.5) * 0.01;
                double c1y = floor(seg[3] * 100.0 + 0.5) * 0.01;
                double c2x = floor(seg[4] * 100.0 + 0.5) * 0.01;
                double c2y = floor(seg[5] * 100.0 + 0.5) * 0.01;
                double p3x = floor(seg[6] * 100.0 + 0.5) * 0.01;
                double p3y = floor(seg[7] * 100.0 + 0.5) * 0.01;
                for (int k = 0; k < 13; ++k) {
                    double t = (double)k / 12.0;
                    double mt = 1.0 - t;
                    double mt2 = mt * mt;
                    double t2 = t * t;
                    double b0 = mt2 * mt, b1 = 3.0 * mt2 * t, b2 = 3.0 * mt * t2, b3 = t2 * t;
                    cpts[2 * idx]     = b0 * p0x + b1 * c1x + b2 * c2x + b3 * p3x;
                    cpts[2 * idx + 1] = b0 * p0y + b1 * c1y + b2 * c2y + b3 * p3y;
                    ++idx;
                }
            }
            for (int i = 0; i < mfinal; ++i) {
                double px = out_simp[2 * i], py = out_simp[2 * i + 1];
                double best_d2 = 1e300;
                for (int j = 0; j < idx; ++j) {
                    double dx = px - cpts[2 * j];
                    double dy = py - cpts[2 * j + 1];
                    double d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) best_d2 = d2;
                }
                double d = sqrt(best_d2);
                if (d > max_err) max_err = d;
            }
            free(cpts);
        }
    }
    *out_max_err = max_err;

    free(pts);
    free(smooth);
    free(simp);
    return 0;
}


/* =========================================================================
 * 9. Normal-ray ink radius sampling (stage01._normal_radii_px)
 * ========================================================================= */
int normal_radii_px_c(
    const unsigned char *canvas, int h, int w,
    const float *dist,
    const double *pts_xy, int n,
    double step, double max_r, double max_dist_factor,
    double *out_left, double *out_right
) {
    if (!canvas || !pts_xy || !out_left || !out_right || h <= 0 || w <= 0 || n <= 0) {
        return -1;
    }
    if (step <= 1e-9) step = 0.5;
    for (int i = 0; i < n; ++i) {
        int j0 = i > 0 ? i - 1 : 0;
        int j1 = i + 1 < n ? i + 1 : n - 1;
        double x = pts_xy[2 * i];
        double y = pts_xy[2 * i + 1];
        double tx = pts_xy[2 * j1] - pts_xy[2 * j0];
        double ty = pts_xy[2 * j1 + 1] - pts_xy[2 * j0 + 1];
        double tlen = hypot(tx, ty);
        if (tlen < 1e-6) {
            tx = 1.0; ty = 0.0; tlen = 1.0;
        }
        double nx = -ty / tlen;
        double ny = tx / tlen;

        double cap = max_r;
        if (dist) {
            double cx = x < 0.0 ? 0.0 : (x > (double)(w - 1) ? (double)(w - 1) : x);
            double cy = y < 0.0 ? 0.0 : (y > (double)(h - 1) ? (double)(h - 1) : y);
            int xi0 = (int)llrint(cx);
            int yi0 = (int)llrint(cy);
            if (xi0 < 0) xi0 = 0; else if (xi0 >= w) xi0 = w - 1;
            if (yi0 < 0) yi0 = 0; else if (yi0 >= h) yi0 = h - 1;
            double dc = max_dist_factor * (double)dist[yi0 * w + xi0];
            if (dc < step) dc = step;
            if (dc < cap) cap = dc;
        }

        for (int s = 0; s < 2; ++s) {
            double sign = (s == 0) ? 1.0 : -1.0;
            double d = 0.0;
            double res = cap;
            while (d < cap) {
                d += step;
                int px = (int)llrint(x + sign * nx * d);
                int py = (int)llrint(y + sign * ny * d);
                if (px < 0 || px >= w || py < 0 || py >= h || canvas[py * w + px] == 0) {
                    double r = d - 0.5 * step;
                    res = r > step ? r : step;
                    break;
                }
            }
            if (s == 0) out_left[i] = res;
            else out_right[i] = res;
        }
    }
    return 0;
}

/* =========================================================================
 * 10. Skeleton pixel graph + node clustering + branch tracing
 *     (stroke_geometry._build_pixel_graph + _cluster_nodes + _trace_branches)
 * ========================================================================= */
static inline int skel_pixel_neighbors(const unsigned char *skel, int h, int w, int x, int y, int out_nbrs[8]) {
    static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    int c = 0;
    for (int d = 0; d < 8; ++d) {
        int nx = x + DX[d];
        int ny = y + DY[d];
        if ((unsigned)nx >= (unsigned)w || (unsigned)ny >= (unsigned)h) continue;
        int nidx = ny * w + nx;
        if (!skel[nidx]) continue;
        if (DX[d] != 0 && DY[d] != 0) {
            if (skel[y * w + nx] || skel[ny * w + x]) continue;
        }
        out_nbrs[c++] = nidx;
    }
    return c;
}

int trace_skeleton_branches_c(
    const unsigned char *skel, int h, int w,
    double *out_node_cx, double *out_node_cy, int *out_node_is_junc,
    int max_nodes, int *out_n_nodes,
    int *out_br_a, int *out_br_b, int *out_br_off, int *out_br_cnt, double *out_br_len,
    int max_branches, int *out_n_branches,
    double *out_pts_xy, int max_pts, int *out_n_pts
) {
    if (!skel || h <= 0 || w <= 0 || !out_n_nodes || !out_n_branches || !out_n_pts) return -1;
    size_t hw_sz = (size_t)h * (size_t)w;
    if (hw_sz > (size_t)INT_MAX / 2) return -1;
    int hw = (int)hw_sz;
    /* Compact L1-friendly working set: only active pixel list + flat pix_to_node/visited */
    long long req_cap = (long long)max_nodes + (long long)max_pts + 64LL;
    if (req_cap < 64LL) req_cap = 64LL;
    if (req_cap > (long long)hw) req_cap = (long long)hw;
    int active_cap = (int)req_cap;
    int *active = (int *)malloc((size_t)active_cap * sizeof(int));
    unsigned char *deg = (unsigned char *)calloc((size_t)hw, 1);
    int *pix_to_node = (int *)malloc((size_t)hw * sizeof(int));
    unsigned char *visited = (unsigned char *)calloc((size_t)hw, 1);
    if (!active || !deg || !pix_to_node || !visited) {
        free(active); free(deg); free(pix_to_node); free(visited);
        return -1;
    }

    int n_active = 0;
    int nbrs_tmp[8];
    /* Scan in (x, y) ascending order so active[] and node_pixels are already sorted! */
    for (int y = 0; y < h; ++y) {
        const unsigned char *row = skel + y * w;
        for (int x = 0; x < w; ++x) {
            if (!row[x]) continue;
            int idx = y * w + x;
            pix_to_node[idx] = -1;
            deg[idx] = (unsigned char)skel_pixel_neighbors(skel, h, w, x, y, nbrs_tmp);
            if (n_active < active_cap) active[n_active++] = idx;
        }
    }
    if (n_active == 0) {
        *out_n_nodes = 0; *out_n_branches = 0; *out_n_pts = 0;
        free(active); free(deg); free(pix_to_node); free(visited);
        return 0;
    }

    /* Sort active pixels by (x, y) ascending only for node pixels */
    int *node_pix = (int *)malloc((size_t)(n_active + 1) * sizeof(int));
    int *stack = (int *)malloc((size_t)(n_active + 1) * sizeof(int));
    int *chain = (int *)malloc((size_t)(n_active + 1) * sizeof(int));
    int *node_pix_off = (int *)malloc((size_t)(max_nodes + 1) * sizeof(int));
    int *node_pix_buf = (int *)malloc((size_t)(n_active + 1) * sizeof(int));
    double *tmp_x = (double *)malloc((size_t)(n_active + 4) * sizeof(double));
    double *tmp_y = (double *)malloc((size_t)(n_active + 4) * sizeof(double));
    if (!node_pix || !stack || !chain || !node_pix_off || !node_pix_buf || !tmp_x || !tmp_y) {
        free(active); free(deg); free(pix_to_node); free(visited);
        free(node_pix); free(stack); free(chain); free(node_pix_off); free(node_pix_buf);
        free(tmp_x); free(tmp_y);
        return -1;
    }

    /* Collect and insertion-sort node pixels by (x, y) */
    int n_npix = 0;
    for (int i = 0; i < n_active; ++i) {
        int idx = active[i];
        if (deg[idx] != 2) node_pix[n_npix++] = idx;
    }
    for (int i = 1; i < n_npix; ++i) {
        int key = node_pix[i];
        int kx = key % w, ky = key / w;
        int j = i - 1;
        while (j >= 0) {
            int jx = node_pix[j] % w, jy = node_pix[j] / w;
            if (jx > kx || (jx == kx && jy > ky)) {
                node_pix[j + 1] = node_pix[j];
                --j;
            } else break;
        }
        node_pix[j + 1] = key;
    }

    int n_nodes = 0;
    int npix_total = 0;
    for (int i = 0; i < n_npix; ++i) {
        int idx = node_pix[i];
        if (pix_to_node[idx] >= 0) continue;
        if (n_nodes >= max_nodes) {
            free(active); free(deg); free(pix_to_node); free(visited);
            free(node_pix); free(stack); free(chain); free(node_pix_off); free(node_pix_buf);
            free(tmp_x); free(tmp_y);
            return -2;
        }
        int nid = n_nodes++;
        node_pix_off[nid] = npix_total;
        int top = 0;
        stack[top++] = idx;
        pix_to_node[idx] = nid;
        double sx = 0.0, sy = 0.0;
        int cnt = 0, is_junc = 0;
        while (top > 0) {
            int q = stack[--top];
            node_pix_buf[npix_total++] = q;
            int qx = q % w, qy = q / w;
            sx += (double)qx; sy += (double)qy; ++cnt;
            if (deg[q] >= 3) is_junc = 1;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = qx + dx;
                if ((unsigned)nx >= (unsigned)w) continue;
                for (int dy = -1; dy <= 1; ++dy) {
                    if (dx == 0 && dy == 0) continue;
                    int ny = qy + dy;
                    if ((unsigned)ny >= (unsigned)h) continue;
                    int nidx = ny * w + nx;
                    if (skel[nidx] && deg[nidx] != 2 && pix_to_node[nidx] < 0) {
                        pix_to_node[nidx] = nid;
                        stack[top++] = nidx;
                    }
                }
            }
        }
        out_node_cx[nid] = sx / (double)cnt;
        out_node_cy[nid] = sy / (double)cnt;
        out_node_is_junc[nid] = is_junc;
    }
    node_pix_off[n_nodes] = npix_total;

    int n_br = 0, n_pts = 0;
    unsigned char *node_attached = (unsigned char *)calloc((size_t)(n_nodes > 0 ? n_nodes : 1), 1);
    if (!node_attached) {
        free(active); free(deg); free(pix_to_node); free(visited);
        free(node_pix); free(stack); free(chain); free(node_pix_off); free(node_pix_buf);
        free(tmp_x); free(tmp_y);
        return -1;
    }

    #define EMIT_BRANCH(ANODE, BNODE, BUF_X, BUF_Y, CNT) do { \
        if (n_br >= max_branches || n_pts + (CNT) > max_pts) { \
            free(active); free(deg); free(pix_to_node); free(visited); \
            free(node_pix); free(stack); free(chain); free(node_pix_off); free(node_pix_buf); \
            free(tmp_x); free(tmp_y); free(node_attached); \
            return -2; \
        } \
        int _off = n_pts; \
        double _len = 0.0; \
        for (int _k = 0; _k < (CNT); ++_k) { \
            out_pts_xy[2 * n_pts] = (BUF_X)[_k]; \
            out_pts_xy[2 * n_pts + 1] = (BUF_Y)[_k]; \
            if (_k > 0) _len += hypot((BUF_X)[_k] - (BUF_X)[_k - 1], (BUF_Y)[_k] - (BUF_Y)[_k - 1]); \
            ++n_pts; \
        } \
        out_br_a[n_br] = (ANODE); out_br_b[n_br] = (BNODE); \
        out_br_off[n_br] = _off; out_br_cnt[n_br] = (CNT); out_br_len[n_br] = _len; \
        if ((ANODE) >= 0) node_attached[(ANODE)] = 1; \
        if ((BNODE) >= 0) node_attached[(BNODE)] = 1; \
        ++n_br; \
    } while (0)

    for (int nid = 0; nid < n_nodes; ++nid) {
        for (int pi = node_pix_off[nid]; pi < node_pix_off[nid + 1]; ++pi) {
            int p = node_pix_buf[pi];
            int px = p % w, py = p / w;
            int dp = skel_pixel_neighbors(skel, h, w, px, py, nbrs_tmp);
            for (int k = 0; k < dp; ++k) {
                int q = nbrs_tmp[k];
                if (pix_to_node[q] >= 0) {
                    int other = pix_to_node[q];
                    if (other != nid) {
                        tmp_x[0] = (double)px; tmp_y[0] = (double)py;
                        tmp_x[1] = (double)(q % w); tmp_y[1] = (double)(q / w);
                        EMIT_BRANCH(nid, other, tmp_x, tmp_y, 2);
                    }
                    continue;
                }
                if (visited[q]) continue;
                int prev = p, cur = q, clen = 0;
                int cur_nbrs[8];
                while (pix_to_node[cur] < 0 && !visited[cur]) {
                    visited[cur] = 1;
                    chain[clen++] = cur;
                    int dc = skel_pixel_neighbors(skel, h, w, cur % w, cur / w, cur_nbrs);
                    if (dc != 2) break;
                    int nxt = (cur_nbrs[1] == prev) ? cur_nbrs[0] : cur_nbrs[1];
                    prev = cur;
                    cur = nxt;
                    if (pix_to_node[cur] >= 0) break;
                }
                int end_node = pix_to_node[cur];
                if (clen == 0 && end_node < 0) continue;
                int m = 0;
                tmp_x[m] = (double)px; tmp_y[m] = (double)py; ++m;
                for (int ci = 0; ci < clen; ++ci) {
                    double cx = (double)(chain[ci] % w), cy = (double)(chain[ci] / w);
                    if (hypot(cx - tmp_x[m - 1], cy - tmp_y[m - 1]) > 1e-4) {
                        tmp_x[m] = cx; tmp_y[m] = cy; ++m;
                    }
                }
                if (end_node >= 0) {
                    double ex = (double)(cur % w), ey = (double)(cur / w);
                    if (hypot(ex - tmp_x[m - 1], ey - tmp_y[m - 1]) > 1e-4) {
                        tmp_x[m] = ex; tmp_y[m] = ey; ++m;
                    }
                }
                if (m == 1) {
                    tmp_x[1] = tmp_x[0] + 0.25; tmp_y[1] = tmp_y[0] + 0.25; m = 2;
                }
                EMIT_BRANCH(nid, end_node, tmp_x, tmp_y, m);
            }
        }
    }

    /* Unvisited non-node closed loops */
    for (int i = 0; i < n_active; ++i) {
        int idx = active[i];
        if (pix_to_node[idx] >= 0 || visited[idx]) continue;
        int top = 0, clen = 0;
        stack[top++] = idx;
        visited[idx] = 1;
        while (top > 0) {
            int q = stack[--top];
            chain[clen++] = q;
            int dq = skel_pixel_neighbors(skel, h, w, q % w, q / w, nbrs_tmp);
            for (int k = 0; k < dq; ++k) {
                int n = nbrs_tmp[k];
                if (pix_to_node[n] < 0 && !visited[n]) {
                    visited[n] = 1;
                    stack[top++] = n;
                }
            }
        }
        if (clen >= 2) {
            for (int a = 1; a < clen; ++a) {
                int key = chain[a];
                int kx = key % w, ky = key / w;
                int j = a - 1;
                while (j >= 0) {
                    int jx = chain[j] % w, jy = chain[j] / w;
                    if (jx > kx || (jx == kx && jy > ky)) {
                        chain[j + 1] = chain[j]; --j;
                    } else break;
                }
                chain[j + 1] = key;
            }
            for (int a = 0; a < clen; ++a) {
                tmp_x[a] = (double)(chain[a] % w);
                tmp_y[a] = (double)(chain[a] / w);
            }
            EMIT_BRANCH(-1, -1, tmp_x, tmp_y, clen);
        }
    }

    for (int nid = 0; nid < n_nodes; ++nid) {
        if (!node_attached[nid] && !out_node_is_junc[nid]) {
            tmp_x[0] = out_node_cx[nid]; tmp_y[0] = out_node_cy[nid];
            tmp_x[1] = out_node_cx[nid] + 0.4; tmp_y[1] = out_node_cy[nid] + 0.4;
            EMIT_BRANCH(nid, -1, tmp_x, tmp_y, 2);
        }
    }

    #undef EMIT_BRANCH
    *out_n_nodes = n_nodes; *out_n_branches = n_br; *out_n_pts = n_pts;
    free(active); free(deg); free(pix_to_node); free(visited);
    free(node_pix); free(stack); free(chain); free(node_pix_off); free(node_pix_buf);
    free(tmp_x); free(tmp_y); free(node_attached);
    return 0;
}

/* =========================================================================
 * 11. Single-pass stroke morphology geometry & pressure metrics
 *     (morphology.extract_stroke_morphology inner loop)
 * ========================================================================= */
static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    int na = isnan(da), nb = isnan(db);
    if (na || nb) return na - nb;
    return (da > db) - (da < db);
}

int stroke_morphology_metrics_c(
    const double *pts_xy, int n_pts,
    const double *env, int n_env,
    double *out_metrics /* length 12 */
) {
    /* out_metrics:
     * [0]=poly_len, [1]=n20, [2]=n45, [3]=max_turn, [4]=mean_sharp_turn, [5]=curv,
     * [6]=e_ratio, [7]=x_ratio, [8]=peak_pos, [9]=peak_count, [10]=rise, [11]=asym
     */
    if (!out_metrics) return -1;
    for (int i = 0; i < 12; ++i) out_metrics[i] = 0.0;

    double poly_len = 0.0;
    double sum_turns = 0.0;
    double sum_sharp = 0.0;
    double max_turn = 0.0;
    int n20 = 0, n45 = 0;
    if (pts_xy && n_pts >= 2) {
        for (int i = 0; i + 1 < n_pts; ++i) {
            poly_len += hypot(pts_xy[2 * (i + 1)] - pts_xy[2 * i],
                              pts_xy[2 * (i + 1) + 1] - pts_xy[2 * i + 1]);
        }
        for (int i = 1; i + 1 < n_pts; ++i) {
            double ax = pts_xy[2 * i] - pts_xy[2 * (i - 1)];
            double ay = pts_xy[2 * i + 1] - pts_xy[2 * (i - 1) + 1];
            double bx = pts_xy[2 * (i + 1)] - pts_xy[2 * i];
            double by = pts_xy[2 * (i + 1) + 1] - pts_xy[2 * i + 1];
            double la = hypot(ax, ay);
            double lb = hypot(bx, by);
            if (la < 1e-6 || lb < 1e-6) continue;
            double cosv = (ax * bx + ay * by) / (la * lb);
            if (cosv > 1.0) cosv = 1.0;
            else if (cosv < -1.0) cosv = -1.0;
            double deg_t = acos(cosv) * (180.0 / 3.14159265358979323846);
            sum_turns += deg_t;
            if (deg_t > max_turn) max_turn = deg_t;
            if (deg_t >= 20.0) {
                ++n20;
                sum_sharp += deg_t;
                if (deg_t >= 45.0) ++n45;
            }
        }
    }
    out_metrics[0] = poly_len;
    out_metrics[1] = (double)n20;
    out_metrics[2] = (double)n45;
    out_metrics[3] = max_turn;
    out_metrics[4] = n20 > 0 ? (sum_sharp / (double)n20) : 0.0;
    out_metrics[5] = poly_len > 1e-9 ? (sum_turns / poly_len * 1000.0) : 0.0;

    if (env && n_env > 0) {
        double *srt = (double *)malloc((size_t)n_env * sizeof(double));
        if (!srt) return -1;
        double sum_e = 0.0;
        int peak_idx = 0;
        double peak_val = env[0];
        for (int i = 0; i < n_env; ++i) {
            double v = env[i];
            srt[i] = v;
            sum_e += v;
            if (v > peak_val) {
                peak_val = v;
                peak_idx = i;
            }
        }
        qsort(srt, (size_t)n_env, sizeof(double), cmp_double_asc);
        double med = srt[n_env / 2];
        free(srt);
        if (med <= 1e-9) med = 1.0;
        double mean_env = sum_e / (double)n_env;
        if (mean_env <= 1e-9) mean_env = 1.0;

        int peak_count = 0;
        for (int j = 1; j + 1 < n_env; ++j) {
            if (env[j] >= env[j - 1] && env[j] > env[j + 1] && env[j] > mean_env * 1.05) {
                ++peak_count;
            }
        }
        int half = n_env / 2;
        if (half < 1) half = 1;
        double first_s = 0.0, second_s = 0.0;
        for (int j = 0; j < half; ++j) first_s += env[j];
        int rem = n_env - half;
        for (int j = half; j < n_env; ++j) second_s += env[j];
        double first = first_s / (double)half;
        double second = second_s / (double)(rem > 0 ? rem : 1);
        double rise = first > 1e-9 ? (second / first) : 1.0;

        int k4 = n_env < 4 ? n_env : 4;
        double head4 = 0.0, tail4 = 0.0;
        for (int j = 0; j < k4; ++j) {
            head4 += env[j];
            tail4 += env[n_env - k4 + j];
        }
        double asym = ((tail4 / (double)k4) - (head4 / (double)k4)) / mean_env;

        out_metrics[6] = env[0] / med;
        out_metrics[7] = env[n_env - 1] / med;
        out_metrics[8] = (double)peak_idx / (double)(n_env > 1 ? (n_env - 1) : 1);
        out_metrics[9] = (double)peak_count;
        out_metrics[10] = rise;
        out_metrics[11] = asym;
    }
    return 0;
}


/* =========================================================================
 * 16. Fast simple-polygon validator & CCW orienter for font/union.py
 *
 * Checks whether a polygon ring is strictly simple (no self-intersections
 * or touching non-adjacent edges), has |area| >= min_area, and (when
 * cleanup_radius > 0) has no hairline spurs, thin necks, or sharp needle
 * spikes that morphological opening buffer(-r).buffer(+r) would trim.
 *
 * Returns:
 *   > 0 : cleaned CCW vertex count written to out_pts (safe to bypass Shapely)
 *     0 : degenerate / empty / area < min_area (safe to skip without Shapely)
 *    -1 : self-intersecting, thin-necked, spiky, or too large -> fallback to Shapely
 * ========================================================================= */
static inline double _orient2d_sign(double ax, double ay, double bx, double by, double cx, double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

static inline int _on_segment(double ax, double ay, double bx, double by, double px, double py) {
    double minx = ax < bx ? ax : bx, maxx = ax > bx ? ax : bx;
    double miny = ay < by ? ay : by, maxy = ay > by ? ay : by;
    return px >= minx - 1e-9 && px <= maxx + 1e-9 && py >= miny - 1e-9 && py <= maxy + 1e-9;
}

static inline int _segs_intersect(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy
) {
    double o1 = _orient2d_sign(ax, ay, bx, by, cx, cy);
    double o2 = _orient2d_sign(ax, ay, bx, by, dx, dy);
    double o3 = _orient2d_sign(cx, cy, dx, dy, ax, ay);
    double o4 = _orient2d_sign(cx, cy, dx, dy, bx, by);
    if (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
        ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))) {
        return 1;
    }
    if (fabs(o1) <= 1e-9 && _on_segment(ax, ay, bx, by, cx, cy)) return 1;
    if (fabs(o2) <= 1e-9 && _on_segment(ax, ay, bx, by, dx, dy)) return 1;
    if (fabs(o3) <= 1e-9 && _on_segment(cx, cy, dx, dy, ax, ay)) return 1;
    if (fabs(o4) <= 1e-9 && _on_segment(cx, cy, dx, dy, bx, by)) return 1;
    return 0;
}

static inline double _pt_seg_dist2(double px, double py, double ax, double ay, double bx, double by) {
    double vx = bx - ax, vy = by - ay;
    double l2 = vx * vx + vy * vy;
    if (l2 <= 1e-18) {
        double dx = px - ax, dy = py - ay;
        return dx * dx + dy * dy;
    }
    double t = ((px - ax) * vx + (py - ay) * vy) / l2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    double qx = ax + t * vx - px;
    double qy = ay + t * vy - py;
    return qx * qx + qy * qy;
}

int clean_simple_polygon_c(
    const double *pts_in,
    int n_in,
    double cleanup_radius,
    double min_area,
    int force_ccw,
    double *out_pts
) {
    if (n_in < 3 || n_in > 512) return (n_in < 3) ? 0 : -1;

    /* 1. Dedupe consecutive vertices and validate finiteness */
    int m = 0;
    for (int i = 0; i < n_in; ++i) {
        double x = pts_in[2 * i];
        double y = pts_in[2 * i + 1];
        if (!isfinite(x) || !isfinite(y)) return -1;
        if (m > 0) {
            double dx = x - out_pts[2 * (m - 1)];
            double dy = y - out_pts[2 * (m - 1) + 1];
            if (dx * dx + dy * dy <= 1e-12) continue;
        }
        out_pts[2 * m] = x;
        out_pts[2 * m + 1] = y;
        ++m;
    }
    while (m > 1) {
        double dx = out_pts[2 * (m - 1)] - out_pts[0];
        double dy = out_pts[2 * (m - 1) + 1] - out_pts[1];
        if (dx * dx + dy * dy <= 1e-12) --m;
        else break;
    }
    if (m < 3) return 0;

    /* 2. Signed area */
    double area2 = 0.0;
    for (int i = 0; i < m; ++i) {
        int ni = (i + 1 == m) ? 0 : i + 1;
        area2 += out_pts[2 * i] * out_pts[2 * ni + 1] - out_pts[2 * ni] * out_pts[2 * i + 1];
    }
    double area = 0.5 * area2;

    /* 3. Sharp needle-spike check when morphological opening is requested */
    double margin = (cleanup_radius > 0.0) ? (2.5 * cleanup_radius + 1e-6) : 0.0;
    double margin2 = margin * margin;
    if (cleanup_radius > 0.0) {
        for (int i = 0; i < m; ++i) {
            int pi = (i == 0) ? m - 1 : i - 1;
            int ni = (i + 1 == m) ? 0 : i + 1;
            double v1x = out_pts[2 * i] - out_pts[2 * pi];
            double v1y = out_pts[2 * i + 1] - out_pts[2 * pi + 1];
            double v2x = out_pts[2 * ni] - out_pts[2 * i];
            double v2y = out_pts[2 * ni + 1] - out_pts[2 * i + 1];
            double l1 = sqrt(v1x * v1x + v1y * v1y);
            double l2 = sqrt(v2x * v2x + v2y * v2y);
            if (l1 <= 1e-9 || l2 <= 1e-9) return -1;
            double cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2);
            /* Hairline foldback / needle tip (turn > ~145 deg -> interior < ~35 deg) */
            if (cos_a < -0.82) return -1;
        }
    }

    /* 4. Precompute edge AABBs (stack-allocated; m <= 512) */
    double exmin[512], exmax[512], eymin[512], eymax[512];
    for (int i = 0; i < m; ++i) {
        int ni = (i + 1 == m) ? 0 : i + 1;
        double x0 = out_pts[2 * i], y0 = out_pts[2 * i + 1];
        double x1 = out_pts[2 * ni], y1 = out_pts[2 * ni + 1];
        exmin[i] = (x0 < x1 ? x0 : x1) - margin;
        exmax[i] = (x0 > x1 ? x0 : x1) + margin;
        eymin[i] = (y0 < y1 ? y0 : y1) - margin;
        eymax[i] = (y0 > y1 ? y0 : y1) + margin;
    }

    /* 5. Non-adjacent edge pair intersection & thin-neck check */
    for (int i = 0; i < m; ++i) {
        int ni = (i + 1 == m) ? 0 : i + 1;
        double ax = out_pts[2 * i], ay = out_pts[2 * i + 1];
        double bx = out_pts[2 * ni], by = out_pts[2 * ni + 1];
        double iminx = exmin[i], imaxx = exmax[i], iminy = eymin[i], imaxy = eymax[i];
        int j_end = (i == 0) ? (m - 1) : m;
        for (int j = i + 2; j < j_end; ++j) {
            if (imaxx < exmin[j] || exmax[j] < iminx || imaxy < eymin[j] || eymax[j] < iminy) {
                continue;
            }
            int nj = (j + 1 == m) ? 0 : j + 1;
            double cx = out_pts[2 * j], cy = out_pts[2 * j + 1];
            double dx = out_pts[2 * nj], dy = out_pts[2 * nj + 1];
            if (_segs_intersect(ax, ay, bx, by, cx, cy, dx, dy)) {
                return -1;
            }
            if (margin2 > 0.0) {
                if (_pt_seg_dist2(ax, ay, cx, cy, dx, dy) <= margin2) return -1;
                if (_pt_seg_dist2(bx, by, cx, cy, dx, dy) <= margin2) return -1;
                if (_pt_seg_dist2(cx, cy, ax, ay, bx, by) <= margin2) return -1;
                if (_pt_seg_dist2(dx, dy, ax, ay, bx, by) <= margin2) return -1;
            }
        }
    }

    /* 6. Reject tiny simple polygons only after confirming no self-intersection (e.g. symmetric bowtie) */
    if (fabs(area) < min_area) return 0;

    /* 7. Enforce CCW orientation if requested */
    if (force_ccw && area < 0.0) {
        for (int i = 0; i < m / 2; ++i) {
            int j = m - 1 - i;
            double tx = out_pts[2 * i], ty = out_pts[2 * i + 1];
            out_pts[2 * i] = out_pts[2 * j];
            out_pts[2 * i + 1] = out_pts[2 * j + 1];
            out_pts[2 * j] = tx;
            out_pts[2 * j + 1] = ty;
        }
    }
    return m;
}


/* =========================================================================
 * 17. Active-frontier LUT Zhang-Suen thinning for stage01._skeletonize
 *
 * Bit-exact parity with stage01._skeletonize_fallback (128-iter Zhang-Suen),
 * using precomputed 256-entry 8-neighbor LUTs and a compact active-pixel
 * list so only foreground pixels are visited on each sub-iteration.
 * ========================================================================= */
int skeletonize_zhang_suen_c(
    const unsigned char *mask_in,
    int height,
    int width,
    unsigned char *mask_out
) {
    if (height <= 0 || width <= 0) return 0;
    int ph = height + 2;
    int pw = width + 2;
    size_t psize = (size_t)ph * (size_t)pw;
    unsigned char *pad = (unsigned char *)calloc(psize, 1);
    int *active = (int *)malloc((size_t)height * (size_t)width * sizeof(int));
    int *del_buf = (int *)malloc((size_t)height * (size_t)width * sizeof(int));
    if (!pad || !active || !del_buf) {
        free(pad); free(active); free(del_buf);
        return -1;
    }

    /* Build 256-entry LUTs for step 0 and step 1 */
    unsigned char lut0[256], lut1[256];
    for (int m = 0; m < 256; ++m) {
        int p2 = (m >> 0) & 1;
        int p3 = (m >> 1) & 1;
        int p4 = (m >> 2) & 1;
        int p5 = (m >> 3) & 1;
        int p6 = (m >> 4) & 1;
        int p7 = (m >> 5) & 1;
        int p8 = (m >> 6) & 1;
        int p9 = (m >> 7) & 1;
        int nbrs = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
        int trans = (!p2 && p3) + (!p3 && p4) + (!p4 && p5) + (!p5 && p6)
                  + (!p6 && p7) + (!p7 && p8) + (!p8 && p9) + (!p9 && p2);
        int base = (nbrs >= 2 && nbrs <= 6 && trans == 1);
        lut0[m] = (unsigned char)(base && ((p2 & p4 & p6) == 0) && ((p4 & p6 & p8) == 0));
        lut1[m] = (unsigned char)(base && ((p2 & p4 & p8) == 0) && ((p2 & p6 & p8) == 0));
    }

    int n_act = 0;
    for (int y = 0; y < height; ++y) {
        const unsigned char *src = mask_in + (size_t)y * (size_t)width;
        unsigned char *dst = pad + (size_t)(y + 1) * (size_t)pw + 1;
        int row_off = (y + 1) * pw + 1;
        for (int x = 0; x < width; ++x) {
            if (src[x]) {
                dst[x] = 1;
                active[n_act++] = row_off + x;
            }
        }
    }

    for (int iter = 0; iter < 128 && n_act > 0; ++iter) {
        int changed = 0;
        for (int step = 0; step < 2; ++step) {
            const unsigned char *lut = (step == 0) ? lut0 : lut1;
            int n_del = 0;
            int n_keep = 0;
            for (int k = 0; k < n_act; ++k) {
                int idx = active[k];
                int m = (pad[idx - pw]     << 0)
                      | (pad[idx - pw + 1] << 1)
                      | (pad[idx + 1]      << 2)
                      | (pad[idx + pw + 1] << 3)
                      | (pad[idx + pw]     << 4)
                      | (pad[idx + pw - 1] << 5)
                      | (pad[idx - 1]      << 6)
                      | (pad[idx - pw - 1] << 7);
                if (lut[m]) {
                    del_buf[n_del++] = idx;
                } else {
                    active[n_keep++] = idx;
                }
            }
            if (n_del > 0) {
                for (int d = 0; d < n_del; ++d) {
                    pad[del_buf[d]] = 0;
                }
                n_act = n_keep;
                changed = 1;
            }
        }
        if (!changed) break;
    }

    for (int y = 0; y < height; ++y) {
        memcpy(
            mask_out + (size_t)y * (size_t)width,
            pad + (size_t)(y + 1) * (size_t)pw + 1,
            (size_t)width
        );
    }

    free(pad); free(active); free(del_buf);
    return 0;
}


/* =========================================================================
 * 18. Closed-ring Douglas-Peucker simplification & multi-contour nesting
 *     depth for font/union.py
 * ========================================================================= */
static void _rdp_mark(
    const double *pts,
    int i0,
    int i1,
    double tol2,
    unsigned char *keep
) {
    /* Iterative stack-based RDP to avoid recursion depth issues */
    int sp = 0;
    int st_a[512], st_b[512];
    st_a[sp] = i0; st_b[sp] = i1; ++sp;
    while (sp > 0) {
        --sp;
        int a = st_a[sp], b = st_b[sp];
        if (b <= a + 1) continue;
        double ax = pts[2 * a], ay = pts[2 * a + 1];
        double bx = pts[2 * b], by = pts[2 * b + 1];
        double vx = bx - ax, vy = by - ay;
        double l2 = vx * vx + vy * vy;
        double max_d2 = -1.0;
        int best = -1;
        for (int k = a + 1; k < b; ++k) {
            double px = pts[2 * k], py = pts[2 * k + 1];
            double d2;
            if (l2 <= 1e-18) {
                double dx = px - ax, dy = py - ay;
                d2 = dx * dx + dy * dy;
            } else {
                double t = ((px - ax) * vx + (py - ay) * vy) / l2;
                if (t < 0.0) t = 0.0;
                else if (t > 1.0) t = 1.0;
                double qx = ax + t * vx - px;
                double qy = ay + t * vy - py;
                d2 = qx * qx + qy * qy;
            }
            if (d2 > max_d2) {
                max_d2 = d2;
                best = k;
            }
        }
        if (best >= 0 && max_d2 > tol2) {
            keep[best] = 1;
            if (sp + 2 <= 512) {
                st_a[sp] = a; st_b[sp] = best; ++sp;
                st_a[sp] = best; st_b[sp] = b; ++sp;
            }
        }
    }
}

/* Simplify a closed polygon ring with tolerance tol, verifying via
 * clean_simple_polygon_c that simplification preserved simplicity.
 * Returns simplified vertex count (>= 3) or -1 to fall back to Shapely. */
int simplify_closed_contour_c(
    const double *pts_in,
    int n_in,
    double tol,
    double *out_pts
) {
    if (n_in < 4 || n_in > 512 || tol <= 0.0) return -1;

    /* Find vertex farthest from vertex 0 to split the closed ring into 2 chains */
    double x0 = pts_in[0], y0 = pts_in[1];
    int far_idx = n_in / 2;
    double best_d2 = -1.0;
    for (int i = 1; i < n_in; ++i) {
        double dx = pts_in[2 * i] - x0;
        double dy = pts_in[2 * i + 1] - y0;
        double d2 = dx * dx + dy * dy;
        if (d2 > best_d2) {
            best_d2 = d2;
            far_idx = i;
        }
    }
    if (far_idx <= 0 || far_idx >= n_in) return -1;

    unsigned char keep[512];
    memset(keep, 0, (size_t)n_in);
    keep[0] = 1;
    keep[far_idx] = 1;

    double tol2 = tol * tol;
    /* Chain 1: 0 .. far_idx */
    _rdp_mark(pts_in, 0, far_idx, tol2, keep);

    /* Chain 2: far_idx .. n_in-1 .. 0 (copy into contiguous buffer) */
    double chain2[1026];
    int c2_len = (n_in - far_idx) + 1;
    for (int k = 0; k < n_in - far_idx; ++k) {
        chain2[2 * k]     = pts_in[2 * (far_idx + k)];
        chain2[2 * k + 1] = pts_in[2 * (far_idx + k) + 1];
    }
    chain2[2 * (c2_len - 1)]     = pts_in[0];
    chain2[2 * (c2_len - 1) + 1] = pts_in[1];

    unsigned char keep2[513];
    memset(keep2, 0, (size_t)c2_len);
    keep2[0] = 1;
    keep2[c2_len - 1] = 1;
    _rdp_mark(chain2, 0, c2_len - 1, tol2, keep2);
    for (int k = 1; k < n_in - far_idx; ++k) {
        if (keep2[k]) keep[far_idx + k] = 1;
    }

    double tmp[1024];
    int m = 0;
    for (int i = 0; i < n_in; ++i) {
        if (keep[i]) {
            tmp[2 * m]     = floor(pts_in[2 * i] * 100.0 + 0.5) * 0.01;
            tmp[2 * m + 1] = floor(pts_in[2 * i + 1] * 100.0 + 0.5) * 0.01;
            ++m;
        }
    }
    if (m < 3) return -1;

    /* Verify topology preservation (no self-intersections introduced) */
    int chk = clean_simple_polygon_c(tmp, m, 0.0, 1.0, 0, out_pts);
    if (chk < 3) return -1;
    return chk;
}

static inline int _point_in_ring(double px, double py, const double *pts, int n) {
    int inside = 0;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        double xi = pts[2 * i], yi = pts[2 * i + 1];
        double xj = pts[2 * j], yj = pts[2 * j + 1];
        if (((yi > py) != (yj > py)) &&
            (px < (xj - xi) * (py - yi) / (yj - yi) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

/* Compute nesting depth for K simple contours packed into flat_pts with offsets[0..K].
 * Uses AABB pre-filter + ray-casting on each contour's first vertex (since unioned
 * pathops contours are strictly disjoint, any vertex of an inner ring lies strictly
 * inside its enclosing ring). */
int contour_nesting_depths_c(
    const double *flat_pts,
    const int *offsets,
    int n_contours,
    int *out_depths
) {
    if (n_contours <= 0) return 0;
    double *xmin = (double *)malloc((size_t)n_contours * sizeof(double));
    double *xmax = (double *)malloc((size_t)n_contours * sizeof(double));
    double *ymin = (double *)malloc((size_t)n_contours * sizeof(double));
    double *ymax = (double *)malloc((size_t)n_contours * sizeof(double));
    double *areas = (double *)malloc((size_t)n_contours * sizeof(double));
    if (!xmin || !xmax || !ymin || !ymax || !areas) {
        free(xmin); free(xmax); free(ymin); free(ymax); free(areas);
        return -1;
    }

    for (int c = 0; c < n_contours; ++c) {
        int s = offsets[c], e = offsets[c + 1];
        int n = e - s;
        if (n < 3) {
            xmin[c] = xmax[c] = ymin[c] = ymax[c] = 0.0;
            areas[c] = 0.0;
            continue;
        }
        const double *p = flat_pts + 2 * s;
        double lx = p[0], hx = p[0], ly = p[1], hy = p[1];
        double a2 = 0.0;
        for (int i = 0; i < n; ++i) {
            double x = p[2 * i], y = p[2 * i + 1];
            if (x < lx) lx = x;
            if (x > hx) hx = x;
            if (y < ly) ly = y;
            if (y > hy) hy = y;
            int ni = (i + 1 == n) ? 0 : i + 1;
            a2 += x * p[2 * ni + 1] - p[2 * ni] * y;
        }
        xmin[c] = lx; xmax[c] = hx; ymin[c] = ly; ymax[c] = hy;
        areas[c] = fabs(0.5 * a2);
    }

    for (int i = 0; i < n_contours; ++i) {
        int si = offsets[i], ei = offsets[i + 1];
        if (ei - si < 3) {
            out_depths[i] = 0;
            continue;
        }
        /* Probe midpoint of first edge shifted slightly or vertex 0 (disjoint rings) */
        double px = flat_pts[2 * si];
        double py = flat_pts[2 * si + 1];
        int depth = 0;
        for (int j = 0; j < n_contours; ++j) {
            if (i == j) continue;
            /* Enclosing ring must have strictly larger area and enclosing AABB */
            if (areas[j] <= areas[i]) continue;
            if (px < xmin[j] || px > xmax[j] || py < ymin[j] || py > ymax[j]) continue;
            int sj = offsets[j], ej = offsets[j + 1];
            if (ej - sj < 3) continue;
            if (_point_in_ring(px, py, flat_pts + 2 * sj, ej - sj)) {
                ++depth;
            }
        }
        out_depths[i] = depth;
    }

    free(xmin); free(xmax); free(ymin); free(ymax); free(areas);
    return 0;
}
