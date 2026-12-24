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
            int px0 = (int)llround((x0 - mid_x) * scale_to_px + half_sz);
            int py0 = (int)llround((y0 - mid_y) * scale_to_px + half_sz);
            int px1 = (int)llround((x1 - mid_x) * scale_to_px + half_sz);
            int py1 = (int)llround((y1 - mid_y) * scale_to_px + half_sz);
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
                int cx = (int)llround((double)px0 + (double)dx * t);
                int cy = (int)llround((double)py0 + (double)dy * t);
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
