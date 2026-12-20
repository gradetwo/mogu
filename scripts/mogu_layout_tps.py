#!/usr/bin/env python3
"""
Mogu Empirical Bayes + Regularized TPS Component Layout Regression (`scripts/mogu_layout_tps.py`)

Learns calligrapher-specific component split ratios and bounding-box warp adjustments
from 30-100 verified Tier A exemplar glyphs without overfitting scarce samples:
  - Prior: Layer 1 Lineage Base component ratios (lr_split, tb_split)
  - Likelihood: Observed Tier A exemplar component ratios extracted via IDS + stroke counts
  - Shrinkage: Empirical Bayes weight w = n / (n + prior_strength)
  - Spatial Residual: Regularized Thin-Plate Spline (TPS) over component centroids (lambda=0.15)
    falling back smoothly to identity warp when n < 5 samples.
"""
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _tps_kernel(r):
    r = np.maximum(r, 1e-12)
    return (r ** 2) * np.log(r)


class EmpiricalBayesTPSLayout:
    """Regularized TPS + Empirical Bayes component layout regressor."""

    def __init__(self, prior_strength=12.0, tps_lambda=0.15):
        self.prior_strength = float(prior_strength)
        self.tps_lambda = float(tps_lambda)
        self.lr_prior = 0.42
        self.tb_prior = 0.45
        self.lr_post = 0.42
        self.tb_post = 0.45
        self.n_lr = 0
        self.n_tb = 0
        self.ctrl_src = None
        self.tps_w = None
        self.tps_a = None

    def fit(self, verbatim_map, chassis_map, prior_lr=0.42, prior_tb=0.45):
        self.lr_prior = float(prior_lr)
        self.tb_prior = float(prior_tb)

        lr_ratios = []
        tb_ratios = []
        src_pts = []
        dst_pts = []

        for ch, g in verbatim_map.items():
            rec = chassis_map.get(ch)
            sts = g.get("strokes", [])
            if not rec or not sts:
                continue
            op = rec.get("structure_op", "single")
            comps = rec.get("components", [])
            if op not in ("⿰", "⿱") or len(comps) != 2:
                continue
            c0_n = chassis_map.get(comps[0]["radical"], {}).get("stroke_count")
            c1_n = chassis_map.get(comps[1]["radical"], {}).get("stroke_count")
            if not (c0_n and c1_n and abs((c0_n + c1_n) - len(sts)) <= 1 and c0_n < len(sts)):
                continue

            xs_all = [p["x"] for st in sts for p in st.get("profile", [])]
            ys_all = [p["y"] for st in sts for p in st.get("profile", [])]
            if not xs_all:
                continue
            gx0, gx1, gy0, gy1 = min(xs_all), max(xs_all), min(ys_all), max(ys_all)
            gw, gh = max(gx1 - gx0, 1.0), max(gy1 - gy0, 1.0)

            axis_key = (lambda st: float(np.mean([p["x"] for p in st["profile"]]))) if op == "⿰" else (lambda st: float(np.mean([p["y"] for p in st["profile"]])))
            ordered = sorted(sts, key=axis_key)
            p0, p1 = ordered[:c0_n], ordered[c0_n:]
            if not p0 or not p1:
                continue

            if op == "⿰":
                r_max0 = max(p["x"] for st in p0 for p in st["profile"])
                r_min1 = min(p["x"] for st in p1 for p in st["profile"])
                split = (0.5 * (r_max0 + r_min1) - gx0) / gw
                if 0.18 <= split <= 0.72:
                    lr_ratios.append(split)
                    src_pts.append([self.lr_prior, 0.5])
                    dst_pts.append([split, 0.5])
            else:
                r_max0 = max(p["y"] for st in p0 for p in st["profile"])
                r_min1 = min(p["y"] for st in p1 for p in st["profile"])
                split = (0.5 * (r_max0 + r_min1) - gy0) / gh
                if 0.18 <= split <= 0.72:
                    tb_ratios.append(split)
                    src_pts.append([0.5, self.tb_prior])
                    dst_pts.append([0.5, split])

        self.n_lr = len(lr_ratios)
        self.n_tb = len(tb_ratios)
        w_lr = self.n_lr / (self.n_lr + self.prior_strength)
        w_tb = self.n_tb / (self.n_tb + self.prior_strength)
        self.lr_post = round((1.0 - w_lr) * self.lr_prior + w_lr * (float(np.median(lr_ratios)) if lr_ratios else self.lr_prior), 4)
        self.tb_post = round((1.0 - w_tb) * self.tb_prior + w_tb * (float(np.median(tb_ratios)) if tb_ratios else self.tb_prior), 4)

        # Fit regularized TPS only when >= 5 control observations exist
        if len(src_pts) >= 5:
            # Add pinned corners so TPS stays smooth and bounded on [0, 1]^2
            corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
            S = np.vstack([np.array(src_pts, dtype=float), corners])
            D = np.vstack([np.array(dst_pts, dtype=float), corners])
            n = S.shape[0]
            diff = S[:, None, :] - S[None, :, :]
            dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
            K = _tps_kernel(dist) + np.eye(n) * self.tps_lambda
            P = np.hstack([np.ones((n, 1)), S])
            A = np.zeros((n + 3, n + 3), dtype=float)
            A[:n, :n] = K
            A[:n, n:] = P
            A[n:, :n] = P.T
            Y = np.vstack([D, np.zeros((3, 2), dtype=float)])
            try:
                sol = np.linalg.lstsq(A, Y, rcond=None)[0]
                self.ctrl_src = S
                self.tps_w = sol[:n]
                self.tps_a = sol[n:]
            except Exception:
                self.ctrl_src = None
        return self

    def predict_split(self, op):
        return self.lr_post if op == "⿰" else self.tb_post

    def summary(self):
        return {
            "lr_prior": self.lr_prior,
            "lr_posterior": self.lr_post,
            "n_lr_samples": self.n_lr,
            "tb_prior": self.tb_prior,
            "tb_posterior": self.tb_post,
            "n_tb_samples": self.n_tb,
            "tps_active": self.ctrl_src is not None,
            "tps_lambda": self.tps_lambda,
            "prior_strength": self.prior_strength,
        }


def run_benchmark():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import mogu_os_engine as eng

    chassis_map = eng.load_chassis_map()
    report = {}
    for cid in ("huizong_shoujin_full", "huizong_nongfang_scarce40", "ouyangxun_jiuchenggong", "sushi_hanshi", "caoquan_clerical"):
        vm = eng.load_verbatim_map(cid)
        reg = EmpiricalBayesTPSLayout().fit(vm, chassis_map)
        report[cid] = reg.summary()
        print(f"  {cid:28s} -> {report[cid]}")

    out_path = ROOT / "features" / "layout_tps_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    run_benchmark()
