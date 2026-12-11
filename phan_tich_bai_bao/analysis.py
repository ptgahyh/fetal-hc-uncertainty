"""All numbers for the paper, from saved predictions (no retraining).

Usage:  python analysis.py                -> standard model   (work/cv, work/ext)      -> results.json
        SUF=_strong python analysis.py    -> heavy augmentation (work/cv_strong, ...)  -> results_strong.json
        SUF=_base2  python analysis.py    -> standard, augmentation bug fixed          -> results_base2.json
Looks for a 'work' folder up to three levels above this file (e.g. hc18/phan_tich_bai_bao/ -> hc18/work); otherwise set HC18_WORK.
"""
import csv, json, os, warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

warnings.filterwarnings("ignore")
_here = Path(__file__).resolve()
B = Path(os.environ.get("HC18_WORK", next((p / "work" for p in _here.parents[:3] if (p / "work").is_dir()), _here.parents[1] / "work")))
SUF = os.environ.get("SUF", "")
EDGES = (150.0, 250.0)
ALPHA = 0.1
N_MIN = int(np.ceil((1 - ALPHA) / ALPHA))  # 9: smallest cell that gives a finite (1-alpha) conformal quantile
SEED = 0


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


def feats(d, i):
    return np.c_[np.log(d["yh"][i]), np.log(d["epx"][i]), np.log(d["sig"][i]), np.log(d["resid"][i] + 1e-4), d["edge"][i]]


def hard(d, idx, ref):
    thr = np.quantile(d["resid"][ref], 0.75)
    return ((d["resid"][idx] > thr) | (d["edge"][idx] > 0.02)).astype(int)


M = ["naive-mc", "conf-abs", "conf-rel", "conf-signed", "mondrian-size", "size-quality", "learn-mond"]
NAMES = {"naive-mc": "MC dropout (raw)", "conf-abs": "Fixed width", "conf-rel": "Relative",
         "conf-signed": "Signed relative", "mondrian-size": "Mondrian by size", "size-quality": "Size × quality",
         "learn-mond": "Learned scale + size", "ensemble": "Deep ensemble (raw)"}


def interval(m, d, cal, tst, fit=None, href=None):
    """returns lo, hi, fallback flag per test image.
    Cell-wise designs fall back to the pooled calibration quantile (same score) when a cell has < N_MIN images."""
    y, yh = d["y"], d["yh"]; r = np.abs(y - yh); href = cal if href is None else href
    fb = np.zeros(len(tst), bool)
    if m == "naive-mc":
        return np.nanpercentile(d["mc"][tst], 5, 1), np.nanpercentile(d["mc"][tst], 95, 1), fb
    if m == "conf-abs":
        q = cq(r[cal]); return yh[tst] - q, yh[tst] + q, fb
    if m == "conf-rel":
        q = cq(r[cal] / yh[cal]); return yh[tst] * (1 - q), yh[tst] * (1 + q), fb
    if m == "conf-signed":  # two one-sided conformal bounds at alpha/2 on the signed relative error
        e = (y[cal] - yh[cal]) / yh[cal]
        return yh[tst] * (1 - cq(-e, ALPHA / 2)), yh[tst] * (1 + cq(e, ALPHA / 2)), fb
    if m in ("mondrian-size", "size-quality", "learn-mond"):
        if m == "learn-mond":
            g = LinearRegression().fit(feats(d, fit), np.log(r[fit] + 0.05))
            sc = lambda i: np.exp(g.predict(feats(d, i)))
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
    sus = suspect_labels(y_e, pat_e, pl_e)
    acc = dict(
        hc18_mae=float(np.abs(eH).mean()), hc18_bias=float(eH.mean()),
        hc18_mae_folds=[float(np.abs(eH[H["fold"] == k]).mean()) for k in range(5)],
        hc18_within3=float((np.abs(eH) <= 3).mean()), hc18_within2=float((np.abs(eH) <= 2).mean()),
        hc18_mae_by_size=[float(np.abs(eH[szH == g]).mean()) for g in range(3)], hc18_n_by_size=[int((szH == g).sum()) for g in range(3)],
        hc18_relsd=float(np.std(eH / H["y"] * 100)), hc18_median_hc=float(np.median(H["y"])), ext_median_hc=float(np.median(y_e)),
        hc18_q90_abs_rel=float(np.percentile(np.abs(eH / H["y"] * 100), 90)),
        ext_n=int(len(y_e)), ext_patients=int(len(up)), ext_n_TT=int((pl_e == "TT").sum()), ext_n_TV=int((pl_e == "TV").sum()),
        ext_n_by_size=[int((np.digitize(y_e, EDGES) == g).sum()) for g in range(3)],
        ext_dice=float(np.mean([e["dice"].mean() for e in Es])),
        ext_mae_models=[float(np.abs(p - y_e).mean()) for p in P],
        ext_mae_mean_of_models=float(np.mean([np.abs(p - y_e).mean() for p in P])),
        ext_mae_ensemble=float(np.abs(ens - y_e).mean()),
        ext_bias_mm_mean_of_models=float(np.mean(P - y_e)),
        ext_relbias_models=[float(np.median(r)) for r in rel],
        ext_relbias_TT=[float(np.median(r[pl_e == "TT"])) for r in rel],
        ext_relbias_TV=[float(np.median(r[pl_e == "TV"])) for r in rel],
        ext_relsd=[float(np.std(r)) for r in rel],
        ext_q90_abs_rel_debiased=[float(np.percentile(np.abs(r - np.median(r)), 90)) for r in rel],
        hc18_q90_abs_rel_debiased=float(np.percentile(np.abs(eH / H["y"] * 100 - np.median(eH / H["y"] * 100)), 90)),
        suspect_n=int(sus.sum()), suspect_patients=int(len(np.unique(pat_e[sus]))),
        ext_mae_mean_of_models_clean=float(np.mean([np.abs(p - y_e)[~sus].mean() for p in P])),
        ext_relbias_models_clean=[float(np.median(r[~sus])) for r in rel],
    )
    out["accuracy"] = acc

    # ---------------------------------------------------------------- A. HC18, 200 exam-grouped splits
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
    auc = []
    for k, E in enumerate(Es):
        X = np.r_[np.c_[np.log(H["sig"]), np.log(H["resid"] + 1e-4), H["edge"]],
                  np.c_[np.log(E["sig"]), np.log(E["resid"] + 1e-4), E["edge"]]]
        yy = np.r_[np.zeros(nH), np.ones(len(E["y"]))]
        p = cross_val_predict(LogisticRegression(max_iter=1000, class_weight="balanced"), X, yy,
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
        auc.append(float(roc_auc_score(yy, p)))
    out["site_auc"] = auc
    ae = np.abs(eH); keep80 = H["sig"] <= np.quantile(H["sig"], 0.8)
    out["flags_hc18"] = dict(auroc_3mm=float(roc_auc_score(ae > 3, H["sig"])), auroc_6mm=float(roc_auc_score(ae > 6, H["sig"])),
                             mae_all=float(ae.mean()), mae_keep80=float(ae[keep80].mean()))

    # ---------------------------------------------------------------- H. skull offset (model-independent) and observed bias
    pk = list(csv.DictReader(open(B / "lech" / "peak_per_image.csv", encoding="utf-8")))
    ds = np.array([r["dataset"] for r in pk]); pv = np.array([float(r["peak_mm"]) for r in pk])
    mpx = np.array([float(r["mm_per_px"]) for r in pk])
    a = pv[ds == "HC18"]; groups = {"TT": pv[ds == "Barcelona-TT"], "TV": pv[ds == "Barcelona-TV"]}
    groups["All"] = np.r_[groups["TT"], groups["TV"]]
    off = dict(peak_mean={"HC18": float(a.mean()), **{g: float(v.mean()) for g, v in groups.items()}},
               peak_ci={"HC18": boot_ci([a], np.mean, rng=rng), **{g: boot_ci([v], np.mean, rng=rng) for g, v in groups.items()}})
    pred, obs = {}, {}
    meanHC = {"TT": y_e[pl_e == "TT"], "TV": y_e[pl_e == "TV"], "All": y_e}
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
    out["skull_offset"] = off

    json.dump(out, open(f"results{SUF}.json", "w"), indent=1, default=float)

    # ---------------------------------------------------------------- short printout
    def show(name, D, keys):
        print(f"\n== {name}"); print(f"{'':16s}" + "".join(f"{k:>9s}" for k in keys))
        for m in D: print(f"{m:16s}" + "".join(f"{D[m][k]['mean']:9.3f}" if k in D[m] else "        -" for k in keys))
    show("HC18", out["hc18"], ["cov", "small", "medium", "large", "easy", "hard", "worst", "width", "fallback"])
    show("Transfer", out["transfer"], ["cov", "medium", "large", "easy", "hard", "TT", "TV", "worst", "width", "cov_1pp"])
    show("Local 100", out["local100"], ["cov", "medium", "large", "easy", "hard", "TT", "TV", "worst", "width", "fallback", "cov_1pp"])
    print("\ncurve", {n: (round(c["conf-rel"]["mean"], 3), round(c["conf-rel"]["p_below85"], 3), round(c["conf-signed"]["p_below85"], 3)) for n, c in curve.items()})
    print("accuracy", json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in acc.items()}))
    print("oracle", out["oracle"]); print("site AUC", np.round(auc, 3)); print("flags", out["flags_hc18"])
    print("ensemble flag AUROC >10mm", round(out["ensemble_flag_auroc_10mm"], 3))
    print("skull", json.dumps(off, indent=0, default=float)[:1500])
    print("clean", {m: round(v["cov"]["mean"], 3) for m, v in out["transfer_clean"].items()})
