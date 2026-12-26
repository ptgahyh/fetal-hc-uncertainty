#!/usr/bin/env python3
"""
90% prediction intervals for head circumference (HC) from out-of-fold predictions (preds_cv.npz).

Designs (alpha = 0.1):
  naive-mc     : 5th to 95th percentile of the 40 MC dropout samples (as in Budd et al. 2019)
  conf-abs     : conformal, fixed width (mm)
  conf-rel     : conformal, relative to the predicted HC
  conf-norm    : conformal, divided by the SD of the MC samples
  mondrian-size: conf-rel, calibrated separately per bin of predicted head size (<150, 150–250, ≥250 mm)
  quality-aware: conf-rel, calibrated separately for "hard" images (contour far from the ellipse, or ellipse outside the image)
Reported: overall and subgroup coverage, width, 500 calibration/test splits grouped by examination; error flags (AUROC).

    python src/hc_uq.py --pred work/cv/preds_cv.npz --meta work/data/hc18_meta.csv --out work/uq
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ALPHA = 0.10
EDGES = (150.0, 250.0)
N_CAL = 200
RESID_Q = 0.75          # "hard" image: fit_resid above the 75th percentile of the calibration set (set in advance)
EDGE_MAX = 0.02         # more than 2% of the ellipse outside the image -> hard
METHODS = ["naive-mc", "conf-abs", "conf-rel", "conf-norm", "mondrian-size", "quality-aware", "size-norm", "size-quality"]


def cq(s, alpha=ALPHA):
    s = np.sort(s)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def auroc(score, label):
    label = label.astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def group_resplit(groups, pool, n_cal, rng):
    ug = rng.permutation(np.unique(groups[pool]))
    cal = []
    for g in ug:
        if len(cal) >= n_cal:
            break
        cal += list(pool[groups[pool] == g])
    cal = np.array(cal)
    return cal, np.setdiff1d(pool, cal)


def intervals(m, yh, sig, smp, hard_fn, cal, tst, y):
    r = np.abs(y - yh)
    if m == "naive-mc":
        return np.nanpercentile(smp[tst], 5, 1), np.nanpercentile(smp[tst], 95, 1)
    if m == "conf-abs":
        q = cq(r[cal])
        return yh[tst] - q, yh[tst] + q
    if m == "conf-rel":
        q = cq(r[cal] / yh[cal])
        return yh[tst] * (1 - q), yh[tst] * (1 + q)
    if m == "conf-norm":
        q = cq(r[cal] / sig[cal])
        return yh[tst] - q * sig[tst], yh[tst] + q * sig[tst]
    if m in ("size-norm", "size-quality"):
        sc_c, sc_t = (sig[cal], sig[tst]) if m == "size-norm" else (yh[cal], yh[tst])
        gc, gt = np.digitize(yh[cal], EDGES), np.digitize(yh[tst], EDGES)
        if m == "size-quality":
            gc, gt = gc * 2 + hard_fn(cal, cal), gt * 2 + hard_fn(tst, cal)
        lo, hi = np.empty(len(tst)), np.empty(len(tst))
        for g in np.unique(np.concatenate([gc, gt])):
            q = cq(r[cal][gc == g] / sc_c[gc == g]) if (gc == g).sum() else np.inf
            mm = gt == g
            lo[mm], hi[mm] = yh[tst][mm] - q * sc_t[mm], yh[tst][mm] + q * sc_t[mm]
        return lo, hi
    if m in ("mondrian-size", "quality-aware"):
        if m == "mondrian-size":
            gc, gt = np.digitize(yh[cal], EDGES), np.digitize(yh[tst], EDGES)
        else:
            gc, gt = hard_fn(cal, cal), hard_fn(tst, cal)
        lo, hi = np.empty(len(tst)), np.empty(len(tst))
        for g in np.unique(np.concatenate([gc, gt])):
            q = cq(r[cal][gc == g] / yh[cal][gc == g]) if (gc == g).sum() else np.inf
            mm = gt == g
            lo[mm], hi[mm] = yh[tst][mm] * (1 - q), yh[tst][mm] * (1 + q)
        return lo, hi
    raise ValueError(m)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resplits", type=int, default=500)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    P = np.load(a.pred)
    meta = {r["file"]: r for r in csv.DictReader(open(a.meta, encoding="utf-8"))}
    files = P["files"]
    y, yh, smp = P["gt"].astype(float), P["point"].astype(float), P["mc"].astype(float)
    resid, edge = P["resid"].astype(float), P["edge"].astype(float)
    groups = np.array([meta[f]["group"] for f in files])
    ok = np.isfinite(yh) & (np.isfinite(smp).mean(1) >= 0.5)
    n_fail = int((~ok).sum())
    pool = np.where(ok)[0]
    sig = np.nanstd(smp, 1) + 1e-3
    err = np.abs(yh - y)

    def hard_fn(idx, cal):
        thr = np.quantile(resid[cal], RESID_Q)
        return ((resid[idx] > thr) | (edge[idx] > EDGE_MAX)).astype(int)

    rng = np.random.default_rng(0)
    rec = {m: [] for m in METHODS}
    for _ in range(a.resplits):
        cal, tst = group_resplit(groups, pool, N_CAL, rng)
        size_t = np.digitize(y[tst], EDGES)          # bins of the REFERENCE head size, for a fair check
        hard_t = hard_fn(tst, cal)
        for m in METHODS:
            lo, hi = intervals(m, yh, sig, smp, hard_fn, cal, tst, y)
            c = (y[tst] >= lo) & (y[tst] <= hi)
            w = hi - lo
            row = {"cov": c.mean(), "width": np.median(w), "width_rel": np.median(w / yh[tst])}
            for g in range(3):
                row[f"cov_size{g}"] = c[size_t == g].mean() if (size_t == g).any() else np.nan
                row[f"width_size{g}"] = np.median(w[size_t == g]) if (size_t == g).any() else np.nan
            for g, nm in ((0, "easy"), (1, "hard")):
                row[f"cov_{nm}"] = c[hard_t == g].mean() if (hard_t == g).any() else np.nan
                row[f"width_{nm}"] = np.median(w[hard_t == g]) if (hard_t == g).any() else np.nan
            row["inf_frac"] = float(np.mean(~np.isfinite(w)))
            row["width"] = np.median(w[np.isfinite(w)]) if np.isfinite(w).any() else np.nan
            row["worst_group"] = np.nanmin([row[f"cov_size{g}"] for g in range(3)] + [row["cov_easy"], row["cov_hard"]])
            rec[m].append(row)
    summ = {}
    for m in METHODS:
        keys = rec[m][0].keys()
        summ[m] = {k: {"mean": float(np.nanmean([r[k] for r in rec[m]])),
                       "p5": float(np.nanpercentile([r[k] for r in rec[m]], 5)),
                       "p95": float(np.nanpercentile([r[k] for r in rec[m]], 95))} for k in keys}
    flags = {}
    for nm, sc in (("sigma_mc", sig), ("fit_resid", resid), ("edge_frac", edge)):
        for thr in (3.0, 6.0):
            flags[f"{nm} >{thr:.0f}mm"] = auroc(sc[pool], err[pool] > thr)
    o = np.argsort(sig[pool])
    keep = {f"mae_keep{int(f * 100)}": float(err[pool][o[: int(f * len(o))]].mean()) for f in (1.0, 0.8, 0.6)}
    acc = {"n": int(len(y)), "n_fail_ellipse": n_fail, "mae_mm": float(np.nanmean(err[pool])),
           "bias_mm": float(np.nanmean((yh - y)[pool])), "within_2mm": float((err[pool] <= 2).mean()),
           "within_3mm": float((err[pool] <= 3).mean()),
           "mae_by_size_mm": [float(err[pool][np.digitize(y[pool], EDGES) == g].mean()) for g in range(3)],
           "n_by_size": [int((np.digitize(y[pool], EDGES) == g).sum()) for g in range(3)],
           "mean_sample_minus_point_mm": float(np.nanmean(np.nanmean(smp[pool], 1) - yh[pool]))}
    res = {"accuracy": acc, "intervals": summ, "flag_auroc": flags, "risk_coverage": keep,
           "settings": {"alpha": ALPHA, "n_cal": N_CAL, "resplits": a.resplits, "size_edges_mm": EDGES,
                        "hard_rule": f"fit_resid > calib q{RESID_Q} or edge_frac > {EDGE_MAX}"}}
    (a.out / "hc_uq.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    L = [f"Accuracy (out of fold): {acc['n']} images, no ellipse {n_fail}; MAE {acc['mae_mm']:.2f} mm, "
         f"bias {acc['bias_mm']:+.2f} mm, ≤2 mm {acc['within_2mm']:.0%}, ≤3 mm {acc['within_3mm']:.0%}",
         f"MAE by head size (<150 / 150–250 / ≥250 mm): " + " / ".join(f"{v:.2f}" for v in acc["mae_by_size_mm"]) +
         f" mm (n = {acc['n_by_size']})", "",
         f"90% intervals (mean of {a.resplits} splits, {N_CAL} calibration images):",
         f"{'design':15s} {'cov':>5s} {'width mm':>8s} {'cov <150':>9s} {'150–250':>8s} {'≥250':>6s} "
         f"{'easy':>6s} {'hard':>6s} {'worst group':>13s} {'w. hard':>9s}"]
    for m in METHODS:
        s = summ[m]
        L.append(f"{m:15s} {s['cov']['mean']:5.3f} {s['width']['mean']:8.1f} {s['cov_size0']['mean']:9.3f} "
                 f"{s['cov_size1']['mean']:8.3f} {s['cov_size2']['mean']:6.3f} {s['cov_easy']['mean']:6.3f} "
                 f"{s['cov_hard']['mean']:6.3f} {s['worst_group']['mean']:13.3f} {s['width_hard']['mean']:9.1f}")
    L += ["", "AUROC for large errors: " + " | ".join(f"{k} {v:.2f}" for k, v in flags.items()),
          "MAE of the 100/80/60% of images with the smallest MC SD: " + " / ".join(f"{v:.2f}" for v in keep.values()) + " mm",
          f"Mean of the MC samples minus point estimate: {acc['mean_sample_minus_point_mm']:+.2f} mm"]
    txt = "\n".join(L)
    (a.out / "hc_uq.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
