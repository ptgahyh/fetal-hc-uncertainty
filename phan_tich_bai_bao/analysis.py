"""All numbers for the paper, from saved predictions (no retraining).

Usage:  python analysis.py                -> static-aug model (work/cv, work/ext)      -> results.json
        SUF=_strong python analysis.py    -> heavy augmentation (work/cv_strong, ...)  -> results_strong.json
        SUF=_base2  python analysis.py    -> standard model (work/cv_base2, ...)       -> results_base2.json
Looks for a 'work' folder up to three levels above this file (e.g. hc18/phan_tich_bai_bao/ -> hc18/work); otherwise set HC18_WORK.
"""
import csv, json, os, warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
_here = Path(__file__).resolve()
B = Path(os.environ.get("HC18_WORK", next((p / "work" for p in _here.parents[:3] if (p / "work").is_dir()), _here.parents[1] / "work")))
SUF = os.environ.get("SUF", "")
EDGES = (150.0, 250.0)
ALPHA = 0.1
N_MIN = int(np.ceil((1 - ALPHA) / ALPHA))  # 9: smallest cell that gives a finite (1-alpha) conformal quantile
SEED = 0
FEAT_NAMES = ("log_yh", "log_epx", "log_sig_mc", "log_resid", "edge")


# ----------------------------------------------------------------------------- conformal helpers
def cq(s, a=ALPHA):
    """split-conformal quantile: ceil((n+1)(1-a))-th smallest score (inf if n too small)"""
    s = np.sort(np.asarray(s)); n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else s[k - 1]


def load_hc18():
    H = np.load(B / f"cv{SUF}" / "preds_cv.npz")
    meta = {r["file"]: r for r in csv.DictReader(open(B / "data" / "hc18_meta.csv", encoding="utf-8"))}
    f = H["files"]
    d = dict(y=H["gt"].astype(float), yh=H["point"].astype(float), mc=H["mc"].astype(float),
             resid=H["resid"].astype(float), edge=H["edge"].astype(float),
             grp=np.array([meta[x]["group"] for x in f]), fold=np.array([int(meta[x]["fold"]) for x in f]),
             epx=np.array([float(meta[x]["pixel_mm"]) / float(meta[x]["scale"]) for x in f]),
             plane=np.array(["HC18"] * len(f)))
    d["sig"] = np.nanstd(d["mc"], 1) + 1e-3
    return d


EMETA = list(csv.DictReader(open(B / f"ext{SUF}" / "ext_meta.csv", encoding="utf-8")))


def load_ext(k):
    P = np.load(B / f"ext{SUF}" / f"ext_preds_fold{k}.npz"); R = EMETA
    d = dict(y=np.array([float(r["hc_mm"]) for r in R]), yh=P["point"].astype(float), mc=P["mc"].astype(float),
             resid=P["resid"].astype(float), edge=P["edge"].astype(float), grp=np.array([r["patient"] for r in R]),
             plane=np.array([r["plane"] for r in R]),
             epx=np.array([float(r["pixel_mm"]) / float(r["scale"]) for r in R]), dice=P["dice"])
    d["sig"] = np.nanstd(d["mc"], 1) + 1e-3
    return d


def merge(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in ("y", "yh", "mc", "resid", "edge", "grp", "epx", "plane", "sig")}


def feats(d, i, cols=None):
    X = np.c_[np.log(d["yh"][i]), np.log(d["epx"][i]), np.log(d["sig"][i]), np.log(d["resid"][i] + 1e-4), d["edge"][i]]
    return X if cols is None else X[:, cols]


def hard(d, idx, ref):
    thr = np.quantile(d["resid"][ref], 0.75)
    return ((d["resid"][idx] > thr) | (d["edge"][idx] > 0.02)).astype(int)


M = ["naive-mc", "conf-abs", "conf-rel", "conf-signed", "mondrian-size", "size-quality", "learn-mond"]
CONF = ["conf-abs", "conf-rel", "conf-signed", "mondrian-size", "size-quality", "learn-mond"]
NAMES = {"naive-mc": "MC dropout (raw)", "conf-mc": "MC-normalized conformal",
         "conf-abs": "Fixed width", "conf-rel": "Relative",
         "conf-signed": "Signed relative", "mondrian-size": "Mondrian by size", "size-quality": "Size × quality",
         "learn-mond": "Learned scale + size", "ensemble": "Deep ensemble (raw)"}


def interval(m, d, cal, tst, fit=None, href=None, feat_cols=None):
    """returns lo, hi, fallback flag per test image.
    Cell-wise designs fall back to the pooled calibration quantile (same score) when a cell has < N_MIN images."""
    y, yh = d["y"], d["yh"]; r = np.abs(y - yh); href = cal if href is None else href
    fb = np.zeros(len(tst), bool)
    if m == "naive-mc":
        return np.nanpercentile(d["mc"][tst], 5, 1), np.nanpercentile(d["mc"][tst], 95, 1), fb
    if m == "conf-mc":
        q = cq(r[cal] / d["sig"][cal]); w = q * d["sig"][tst]
        return yh[tst] - w, yh[tst] + w, fb
    if m == "conf-abs":
        q = cq(r[cal]); return yh[tst] - q, yh[tst] + q, fb
    if m == "conf-rel":
        q = cq(r[cal] / yh[cal]); return yh[tst] * (1 - q), yh[tst] * (1 + q), fb
    if m == "conf-signed":  # two one-sided conformal bounds at alpha/2 on the signed relative error
        e = (y[cal] - yh[cal]) / yh[cal]
        return yh[tst] * (1 - cq(-e, ALPHA / 2)), yh[tst] * (1 + cq(e, ALPHA / 2)), fb
    if m in ("mondrian-size", "size-quality", "learn-mond"):
        if m == "learn-mond":
            g = LinearRegression().fit(feats(d, fit, feat_cols), np.log(r[fit] + 0.05))
            sc = lambda i: np.exp(g.predict(feats(d, i, feat_cols)))
        else:
            sc = lambda i: yh[i]
        gc, gt = np.digitize(yh[cal], EDGES), np.digitize(yh[tst], EDGES)
        if m == "size-quality":
            gc, gt = gc * 2 + hard(d, cal, href), gt * 2 + hard(d, tst, href)
        s_cal = r[cal] / sc(cal); s_tst = sc(tst); q_all = cq(s_cal)
        lo, hi = np.empty(len(tst)), np.empty(len(tst))
        for gg in np.unique(gt):
            mm = gt == gg; n = (gc == gg).sum()
            if n >= N_MIN:
                q = cq(s_cal[gc == gg])
            else:
                q = q_all; fb[mm] = True
            w = q * s_tst[mm]; lo[mm], hi[mm] = yh[tst][mm] - w, yh[tst][mm] + w
        return lo, hi, fb
    raise ValueError(m)


def evaluate(d, lo, hi, tst, href, fb=None, min_n=15, one_per=None, rng=None):
    y = d["y"][tst]; c = (y >= lo) & (y <= hi); w = hi - lo
    row = dict(cov=c.mean(), width=float(np.median(w)), fallback=float(fb.mean()) if fb is not None else 0.0)
    sz = np.digitize(y, EDGES); hd = hard(d, tst, href); grp = {}
    for g, nm in enumerate(("small", "medium", "large")):
        if (sz == g).sum() >= min_n: grp[nm] = c[sz == g].mean()
    grp["easy"], grp["hard"] = c[hd == 0].mean(), c[hd == 1].mean()
    for p in np.unique(d["plane"][tst]):
        if p != "HC18": grp[p] = c[d["plane"][tst] == p].mean()
    row.update(grp); row["worst"] = min(grp.values())
    if one_per is not None:  # coverage with one random image per patient
        g = one_per[tst]; perm = rng.permutation(len(tst)); _, ix = np.unique(g[perm], return_index=True)
        row["cov_1pp"] = c[perm[ix]].mean()
    return row


def agg(rows):
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in rows], float)
        out[k] = dict(mean=float(np.nanmean(v)), p5=float(np.nanpercentile(v, 5)), p95=float(np.nanpercentile(v, 95)),
                      min=float(np.nanmin(v)), max=float(np.nanmax(v)))
    return out


def suspect_labels(y, pat, pl):
    """HC > 360 mm, or images of the same patient and plane whose HC differs by > 30% (max/min)"""
    flag = y > 360; g = np.char.add(pat, pl)
    for u in np.unique(g):
        i = np.where(g == u)[0]
        if len(i) > 1 and y[i].max() / y[i].min() > 1.3: flag[i] = True
    return flag


def boot_ci(x, f, n=2000, rng=None):
    v = [f(*(xi[rng.integers(0, len(xi), len(xi))] for xi in x)) for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


if __name__ == "__main__":
    rng = np.random.default_rng(SEED); out = {"settings": dict(alpha=ALPHA, edges=EDGES, n_min=N_MIN, suffix=SUF)}
    H = load_hc18(); nH = len(H["y"]); ok = np.where(np.isfinite(H["yh"]))[0]
    Es = [load_ext(k) for k in range(5)]
    y_e = Es[0]["y"]; pat_e = Es[0]["grp"]; pl_e = Es[0]["plane"]; up = np.unique(pat_e)

    # ---------------------------------------------------------------- accuracy
    eH = H["yh"] - H["y"]; szH = np.digitize(H["y"], EDGES)
    P = np.stack([e["yh"] for e in Es]); ens = P.mean(0); rel = (P - y_e) / y_e * 100
    rel_ens = (ens - y_e) / y_e * 100; rel_H = eH / H["y"] * 100
    sus = suspect_labels(y_e, pat_e, pl_e)
    acc = dict(
        hc18_mae=float(np.abs(eH).mean()), hc18_bias=float(eH.mean()),
        hc18_mae_folds=[float(np.abs(eH[H["fold"] == k]).mean()) for k in range(5)],
        hc18_within3=float((np.abs(eH) <= 3).mean()), hc18_within2=float((np.abs(eH) <= 2).mean()),
        hc18_mae_by_size=[float(np.abs(eH[szH == g]).mean()) for g in range(3)], hc18_n_by_size=[int((szH == g).sum()) for g in range(3)],
        hc18_relsd=float(np.std(rel_H)), hc18_median_hc=float(np.median(H["y"])), ext_median_hc=float(np.median(y_e)),
        hc18_q90_abs_rel=float(np.percentile(np.abs(rel_H), 90)),
        ext_n=int(len(y_e)), ext_patients=int(len(up)), ext_n_TT=int((pl_e == "TT").sum()), ext_n_TV=int((pl_e == "TV").sum()),
        ext_n_by_size=[int((np.digitize(y_e, EDGES) == g).sum()) for g in range(3)],
        ext_dice=float(np.mean([e["dice"].mean() for e in Es])),
        ext_mae_models=[float(np.abs(p - y_e).mean()) for p in P],
        ext_mae_mean_of_models=float(np.mean([np.abs(p - y_e).mean() for p in P])),
        ext_mae_ensemble=float(np.abs(ens - y_e).mean()),
        ext_bias_mm_mean_of_models=float(np.mean(P - y_e)),
        ext_relbias_models=[float(np.median(r)) for r in rel],
        ext_relbias_ensemble=float(np.median(rel_ens)),
        ext_relbias_ensemble_lt370=float(np.median(rel_ens[y_e < 370])),
        ext_relbias_TT=[float(np.median(r[pl_e == "TT"])) for r in rel],
        ext_relbias_TV=[float(np.median(r[pl_e == "TV"])) for r in rel],
        ext_relsd=[float(np.std(r)) for r in rel],
        ext_q90_abs_rel_debiased=[float(np.percentile(np.abs(r - np.median(r)), 90)) for r in rel],
        hc18_q90_abs_rel_debiased=float(np.percentile(np.abs(rel_H - np.median(rel_H)), 90)),
        suspect_n=int(sus.sum()), suspect_patients=int(len(np.unique(pat_e[sus]))),
        ext_mae_mean_of_models_clean=float(np.mean([np.abs(p - y_e)[~sus].mean() for p in P])),
        ext_relbias_models_clean=[float(np.median(r[~sus])) for r in rel],
        fig2_clipped=dict(
            hc18_x_ge370=int((H["y"] >= 370).sum()),
            hc18_y_out=int(((H["y"] < 370) & ((rel_H < -10) | (rel_H > 12))).sum()),
            ext_x_ge370=int((y_e >= 370).sum()),
            ext_y_out=int(((y_e < 370) & ((rel_ens < -10) | (rel_ens > 12))).sum()),
        ),
    )
    out["accuracy"] = acc

    # ---------------------------------------------------------------- A. HC18, 200 exam-grouped splits (pooled OOF)
    R = {m: [] for m in M}
    for _ in range(200):
        ug = rng.permutation(np.unique(H["grp"][ok])); take = lambda gs: ok[np.isin(H["grp"][ok], gs)]
        fit, cal, tst = take(ug[:240]), take(ug[240:400]), take(ug[400:])
        for m in M:
            lo, hi, fb = interval(m, H, cal, tst, fit); R[m].append(evaluate(H, lo, hi, tst, cal, fb))
    out["hc18"] = {m: agg(v) for m, v in R.items()}

    # ---------------------------------------------------------------- B. transfer + C. local recalibration (100 patients)
    T, L = {m: [] for m in M + ["ensemble"]}, {m: [] for m in M}
    allH = np.arange(nH); half_rng = np.random.default_rng(SEED + 1)
    for k, E in enumerate(Es):
        d = merge(H, E); tstE = nH + np.arange(len(E["y"])); pid = np.r_[H["grp"], E["grp"]]
        half = half_rng.permutation(np.unique(H["grp"]))
        fitH = allH[np.isin(H["grp"], half[:400])]; calH = allH[np.isin(H["grp"], half[400:])]
        for m in M:
            cal = calH if m == "learn-mond" else allH
            lo, hi, fb = interval(m, d, cal, tstE, fitH, href=allH)
            T[m].append(evaluate(d, lo, hi, tstE, allH, fb, one_per=pid, rng=rng))
        for _ in range(40):
            cp = rng.choice(up, 100, replace=False); isc = np.isin(E["grp"], cp)
            cal = nH + np.where(isc)[0]; tst = nH + np.where(~isc)[0]
            for m in M:
                lo, hi, fb = interval(m, d, cal, tst, allH, href=cal)
                L[m].append(evaluate(d, lo, hi, tst, cal, fb, one_per=pid, rng=rng))
    # deep ensemble, raw: mean +/- 1.645 SD over the 5 fold models (Barcelona only; HC18 has one out-of-fold model per image)
    sd = P.std(0, ddof=1); dE = merge(H, Es[0]); dE["y"][nH:] = y_e; dE["yh"][nH:] = ens; tstE = nH + np.arange(len(y_e))
    T["ensemble"].append(evaluate(dE, dE["yh"][tstE] - 1.645 * sd, dE["yh"][tstE] + 1.645 * sd, tstE, allH,
                                  one_per=np.r_[H["grp"], pat_e], rng=rng))
    out["transfer"] = {m: agg(v) for m, v in T.items()}
    out["local100"] = {m: agg(v) for m, v in L.items()}
    out["ensemble_flag_auroc_10mm"] = float(roc_auc_score(np.abs(ens - y_e) > 10, sd))

    # ---------------------------------------------------------------- D. number-of-patients curve (relative and signed)
    curve = {}
    for n in (5, 10, 20, 30, 50, 75, 100, 150, 200, 300):
        res = {m: ([], []) for m in ("conf-rel", "conf-signed")}
        for k, E in enumerate(Es):
            d = merge(H, E)
            for _ in range(200):
                cp = rng.choice(up, n, replace=False); isc = np.isin(E["grp"], cp)
                cal = nH + np.where(isc)[0]; tst = nH + np.where(~isc)[0]
                for m in res:
                    lo, hi, _ = interval(m, d, cal, tst); c = (d["y"][tst] >= lo) & (d["y"][tst] <= hi)
                    res[m][0].append(c.mean()); res[m][1].append(np.median(hi - lo))
        curve[n] = {}
        for m, (cs, ws) in res.items():
            cs = np.array(cs); ws = np.array(ws); fin = np.isfinite(ws)
            curve[n][m] = dict(mean=float(cs.mean()), p5=float(np.percentile(cs, 5)), p95=float(np.percentile(cs, 95)),
                               p_below85=float((cs < .85).mean()), width=float(np.median(ws[fin])) if fin.any() else None,
                               p_unbounded=float(1 - fin.mean()), n_img=float(n * len(y_e) / len(up)))
    out["curve"] = curve

    # ---------------------------------------------------------------- E. sensitivity: suspect labels removed
    S = {m: [] for m in ("conf-abs", "conf-rel", "conf-signed")}
    for k, E in enumerate(Es):
        d = merge(H, E); keep = nH + np.where(~sus)[0]
        for m in S:
            lo, hi, fb = interval(m, d, allH, keep); S[m].append(evaluate(d, lo, hi, keep, allH, fb))
    out["transfer_clean"] = {m: agg(v) for m, v in S.items()}

    # ---------------------------------------------------------------- F. oracle bias removal (needs Barcelona labels)
    orc = []
    for k, E in enumerate(Es):
        d = merge(H, E); tstE = nH + np.arange(len(y_e))
        q = cq(np.abs(H["y"] - H["yh"]) / H["yh"])
        b = np.median((E["yh"] - y_e) / y_e); yh2 = E["yh"] / (1 + b)
        c0 = ((y_e >= E["yh"] * (1 - q)) & (y_e <= E["yh"] * (1 + q))).mean()
        c1 = ((y_e >= yh2 * (1 - q)) & (y_e <= yh2 * (1 + q))).mean()
        orc.append((float(c0), float(c1)))
    out["oracle"] = dict(before=[o[0] for o in orc], after=[o[1] for o in orc])

    # ---------------------------------------------------------------- G. detectability of the shift + error flags
    # Grouped by exam/patient (StratifiedGroupKFold) with standardized features before L2 logistic regression
    auc = []
    grp_site = np.r_[np.char.add("H_", H["grp"]), np.char.add("E_", pat_e)]
    clf_site = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    cv_site = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, E in enumerate(Es):
        X = np.r_[np.c_[np.log(H["sig"]), np.log(H["resid"] + 1e-4), H["edge"]],
                  np.c_[np.log(E["sig"]), np.log(E["resid"] + 1e-4), E["edge"]]]
        yy = np.r_[np.zeros(nH), np.ones(len(E["y"]))]
        p = cross_val_predict(clf_site, X, yy, groups=grp_site, cv=cv_site, method="predict_proba")[:, 1]
        auc.append(float(roc_auc_score(yy, p)))
    out["site_auc"] = auc
    ae = np.abs(eH); keep80 = H["sig"] <= np.quantile(H["sig"], 0.8)
    out["flags_hc18"] = dict(auroc_3mm=float(roc_auc_score(ae > 3, H["sig"])), auroc_6mm=float(roc_auc_score(ae > 6, H["sig"])),
                             mae_all=float(ae.mean()), mae_keep80=float(ae[keep80].mean()))

    # ---------------------------------------------------------------- H. skull offset (model-independent) and observed bias
    pk = list(csv.DictReader(open(B / "lech" / "peak_per_image.csv", encoding="utf-8")))
    ds = np.array([r["dataset"] for r in pk]); pv = np.array([float(r["peak_mm"]) for r in pk])
    mpx = np.array([float(r["mm_per_px"]) for r in pk]); pfiles = np.array([r["file"] for r in pk])
    a = pv[ds == "HC18"]; groups = {"TT": pv[ds == "Barcelona-TT"], "TV": pv[ds == "Barcelona-TV"]}
    groups["All"] = np.r_[groups["TT"], groups["TV"]]
    off = dict(peak_mean={"HC18": float(a.mean()), **{g: float(v.mean()) for g, v in groups.items()}},
               peak_ci={"HC18": boot_ci([a], np.mean, rng=rng), **{g: boot_ci([v], np.mean, rng=rng) for g, v in groups.items()}})
    pred, obs = {}, {}
    for g, v in groups.items():
        dd = float(v.mean() - a.mean()); ci = boot_ci([v, a], lambda u, w: u.mean() - w.mean(), rng=rng)
        pred[g] = dict(offset_diff=dd, offset_ci=ci, pred_bias=2 * np.pi * dd, pred_ci=[2 * np.pi * c for c in ci])
        sel = np.ones(len(y_e), bool) if g == "All" else (pl_e == g)
        obs[g] = dict(mean=float(np.mean([(p - y_e)[sel].mean() for p in P])),
                      median=float(np.mean([np.median((p - y_e)[sel]) for p in P])), n=int(sel.sum()))
    bar = ds != "HC18"; t = np.quantile(mpx[bar], [1 / 3, 2 / 3]); tb = np.digitize(mpx[bar], t)
    off["barcelona_peak_by_px_tercile"] = [float(pv[bar][tb == i].mean()) for i in range(3)]
    off["pred"] = pred; off["obs"] = obs
    off["explained_fraction_all"] = float(pred["All"]["pred_bias"] / obs["All"]["mean"])
    off["explained_fraction_median"] = float(pred["All"]["pred_bias"] / obs["All"]["median"])

    # ---------------------------------------------------------------- I. extra checks & diagnostics (separate RNG)
    rng2 = np.random.default_rng(SEED + 7)

    # I1. skull-offset sensitivity excluding the 65 suspect Barcelona labels, plus predicted-ellipse skull offset
    sus_files = {EMETA[i]["file"] for i in np.where(sus)[0]}
    keep_pk = np.array([f not in sus_files for f in pfiles])
    groups_clean = {"TT": pv[(ds == "Barcelona-TT") & keep_pk], "TV": pv[(ds == "Barcelona-TV") & keep_pk]}
    groups_clean["All"] = np.r_[groups_clean["TT"], groups_clean["TV"]]
    off_clean = {}
    for g, v in groups_clean.items():
        dd = float(v.mean() - a.mean())
        sel = (~sus) if g == "All" else ((pl_e == g) & (~sus))
        om = float(np.mean([(p - y_e)[sel].mean() for p in P]))
        omed = float(np.mean([np.median((p - y_e)[sel]) for p in P]))
        off_clean[g] = dict(n=int(sel.sum()), offset_diff=dd, pred_bias=2 * np.pi * dd, obs_mean=om, obs_median=omed)
    off_clean["explained_fraction_mean"] = float(off_clean["All"]["pred_bias"] / off_clean["All"]["obs_mean"])
    off_clean["explained_fraction_median"] = float(off_clean["All"]["pred_bias"] / off_clean["All"]["obs_median"])
    off["clean"] = off_clean

    pred_csv_candidates = [B / "lech" / "pred_peak_per_image.csv",
                           _here.parents[2] / "03_ket_qua" / "vi_tri_nhan" / "pred_peak_per_image.csv"]
    pred_csv = next((p for p in pred_csv_candidates if p.exists()), None)
    if pred_csv is not None:
        ppk = list(csv.DictReader(open(pred_csv, encoding="utf-8")))
        pds = np.array([r["dataset"] for r in ppk])
        pe_ens = np.array([float(r["pred_ens_peak_mm"]) for r in ppk])
        pe_f0 = np.array([float(r["pred_fold0_peak_mm"]) for r in ppk])
        pred_ell = {}
        for g, mask in (("TT", pds == "Barcelona-TT"), ("TV", pds == "Barcelona-TV"), ("All", np.ones(len(pds), bool))):
            ve = pe_ens[mask & np.isfinite(pe_ens)]; v0 = pe_f0[mask & np.isfinite(pe_f0)]
            pred_ell[g] = dict(n=int(len(ve)), ens_mean=float(ve.mean()), ens_median=float(np.median(ve)),
                               ens_ci=boot_ci([ve], np.mean, rng=rng2), fold0_mean=float(v0.mean()))
        off["pred_ellipse_peak"] = pred_ell
    out["skull_offset"] = off

    # I2. single-model within-fold Split Conformal on HC18 (40 exam-grouped splits x 5 folds = 200 evaluations)
    WF = {m: [] for m in CONF}
    for fk in range(5):
        idx_f = ok[H["fold"][ok] == fk]; ug_f = np.unique(H["grp"][idx_f])
        take_f = lambda gs: idx_f[np.isin(H["grp"][idx_f], gs)]
        half_n = len(ug_f) // 2
        for _ in range(40):
            perm = rng2.permutation(ug_f)
            cal2, tst2 = take_f(perm[:half_n]), take_f(perm[half_n:])
            fit3, cal3, tst3 = take_f(perm[:45]), take_f(perm[45:103]), take_f(perm[103:])
            for m in CONF:
                if m == "learn-mond":
                    lo, hi, fb = interval(m, H, cal3, tst3, fit3)
                    WF[m].append(evaluate(H, lo, hi, tst3, cal3, fb, min_n=8))
                else:
                    lo, hi, fb = interval(m, H, cal2, tst2)
                    WF[m].append(evaluate(H, lo, hi, tst2, cal2, fb, min_n=8))
    out["hc18_within_fold"] = {m: agg(v) for m, v in WF.items()}

    # I3. direct MC-normalized conformal baseline (|y - yh| / sig_MC) + Eq. (3) standardized weights & ablation
    mc_hc, mc_tr, mc_loc, no_mc_hc = [], [], [], []
    cols_no_mc = [0, 1, 3, 4]
    for _ in range(200):
        ug = rng2.permutation(np.unique(H["grp"][ok])); take = lambda gs: ok[np.isin(H["grp"][ok], gs)]
        fit, cal, tst = take(ug[:240]), take(ug[240:400]), take(ug[400:])
        lo, hi, fb = interval("conf-mc", H, cal, tst); mc_hc.append(evaluate(H, lo, hi, tst, cal, fb))
        lo2, hi2, fb2 = interval("learn-mond", H, cal, tst, fit, feat_cols=cols_no_mc)
        no_mc_hc.append(evaluate(H, lo2, hi2, tst, cal, fb2))
    for k, E in enumerate(Es):
        d = merge(H, E); tstE = nH + np.arange(len(E["y"]))
        lo, hi, fb = interval("conf-mc", d, allH, tstE, href=allH)
        mc_tr.append(evaluate(d, lo, hi, tstE, allH, fb))
        for _ in range(40):
            cp = rng2.choice(up, 100, replace=False); isc = np.isin(E["grp"], cp)
            cal = nH + np.where(isc)[0]; tst = nH + np.where(~isc)[0]
            lo, hi, fb = interval("conf-mc", d, cal, tst, href=cal)
            mc_loc.append(evaluate(d, lo, hi, tst, cal, fb))
    out["aux_conf_mc"] = dict(hc18=agg(mc_hc), transfer=agg(mc_tr), local100=agg(mc_loc))

    X_ok = feats(H, ok); y_ok = np.log(np.abs(H["y"][ok] - H["yh"][ok]) + 0.05)
    scaler = StandardScaler().fit(X_ok); Xs = scaler.transform(X_ok)
    lr_std = LinearRegression().fit(Xs, y_ok); lr_raw = LinearRegression().fit(X_ok, y_ok)
    lr_nomc = LinearRegression().fit(X_ok[:, cols_no_mc], y_ok)
    ug_all = np.unique(H["grp"][ok])
    grp_idx = [ok[H["grp"][ok] == g] for g in ug_all]
    boot_b = []
    for _ in range(1000):
        bi = np.concatenate([grp_idx[j] for j in rng2.integers(0, len(ug_all), len(ug_all))])
        Xb = feats(H, bi); yb = np.log(np.abs(H["y"][bi] - H["yh"][bi]) + 0.05)
        boot_b.append(LinearRegression().fit(StandardScaler().fit_transform(Xb), yb).coef_)
    boot_b = np.array(boot_b)
    out["learned_scale_fit"] = dict(
        features=list(FEAT_NAMES),
        coef_std={nm: float(c) for nm, c in zip(FEAT_NAMES, lr_std.coef_)},
        coef_std_ci={nm: [float(np.percentile(boot_b[:, j], 2.5)), float(np.percentile(boot_b[:, j], 97.5))]
                     for j, nm in enumerate(FEAT_NAMES)},
        coef_raw={nm: float(c) for nm, c in zip(FEAT_NAMES, lr_raw.coef_)},
        intercept_raw=float(lr_raw.intercept_),
        r2_full=float(lr_std.score(Xs, y_ok)),
        r2_no_mc=float(lr_nomc.score(X_ok[:, cols_no_mc], y_ok)),
        hc18_learn_mond_no_mc=agg(no_mc_hc),
    )

    # I4. plane-consistent local recalibration on Barcelona trans-thalamic (TT) images only (100 TT patients)
    is_tt = pl_e == "TT"; up_tt = np.unique(pat_e[is_tt])
    L_tt = {m: [] for m in CONF}
    for k, E in enumerate(Es):
        d = merge(H, E); tt_idx = np.where(is_tt)[0]
        for _ in range(40):
            cp = rng2.choice(up_tt, 100, replace=False); isc = np.isin(pat_e[tt_idx], cp)
            cal = nH + tt_idx[isc]; tst = nH + tt_idx[~isc]
            for m in CONF:
                lo, hi, fb = interval(m, d, cal, tst, allH, href=cal)
                L_tt[m].append(evaluate(d, lo, hi, tst, cal, fb))
    out["local100_TT_only"] = {m: agg(v) for m, v in L_tt.items()}

    json.dump(out, open(f"results{SUF}.json", "w"), indent=1, default=float)

    # ---------------------------------------------------------------- short printout
    def show(name, D, keys):
        print(f"\n== {name}"); print(f"{'':16s}" + "".join(f"{k:>9s}" for k in keys))
        for m in D: print(f"{m:16s}" + "".join(f"{D[m][k]['mean']:9.3f}" if k in D[m] else "        -" for k in keys))
    show("HC18", out["hc18"], ["cov", "small", "medium", "large", "easy", "hard", "worst", "width", "fallback"])
    show("HC18 within-fold", out["hc18_within_fold"], ["cov", "small", "medium", "large", "easy", "hard", "worst", "width", "fallback"])
    show("Transfer", out["transfer"], ["cov", "medium", "large", "easy", "hard", "TT", "TV", "worst", "width", "cov_1pp"])
    show("Local 100", out["local100"], ["cov", "medium", "large", "easy", "hard", "TT", "TV", "worst", "width", "fallback", "cov_1pp"])
    show("Local 100 (TT)", out["local100_TT_only"], ["cov", "medium", "large", "easy", "hard", "worst", "width", "fallback"])
    print("\nconf-mc widths (HC18 / Transfer / Local100):",
          round(out["aux_conf_mc"]["hc18"]["width"]["mean"], 2),
          round(out["aux_conf_mc"]["transfer"]["width"]["mean"], 2),
          round(out["aux_conf_mc"]["local100"]["width"]["mean"], 2),
          "cov:", round(out["aux_conf_mc"]["hc18"]["cov"]["mean"], 3),
          round(out["aux_conf_mc"]["transfer"]["cov"]["mean"], 3),
          round(out["aux_conf_mc"]["local100"]["cov"]["mean"], 3))
    print("learned_scale_fit coef_std:", {k: round(v, 3) for k, v in out["learned_scale_fit"]["coef_std"].items()},
          "R2:", round(out["learned_scale_fit"]["r2_full"], 3), "no_mc R2:", round(out["learned_scale_fit"]["r2_no_mc"], 3))
    print("site AUC (grouped + scaled):", np.round(auc, 3))
    print("fig2_clipped:", acc["fig2_clipped"], "ens relbias:", round(acc["ext_relbias_ensemble"], 3))
    print("skull clean:", off["clean"])
    if "pred_ellipse_peak" in off:
        print("pred_ellipse_peak:", off["pred_ellipse_peak"])
