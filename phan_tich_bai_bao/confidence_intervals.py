"""95% confidence intervals for accuracy and interval coverage (cluster bootstrap; no retraining).

Usage:  SUF=_base2 python confidence_intervals.py <results.json from analysis.py>     (HC18_WORK as for analysis.py)
Resamples examinations on HC18 and patients on Barcelona (2,000 times, percentile intervals), so repeated images of one
examination or patient stay together. The trained models and the calibration sets are held fixed.
Repeats the random splits of analysis.py and stops if the point estimates differ from <results.json>.
Writes confidence_intervals.json to the current folder. CPU only.
"""
import json, sys
import numpy as np
from analysis import M, SEED, EDGES, load_hc18, load_ext, merge, interval, evaluate

NB = 2000
ref = json.load(open(sys.argv[1], encoding="utf-8"))
boot = np.random.default_rng(12345)


def cluster_ci(num, den, grp):
    """percentile CI of sum(num)/sum(den) with whole groups resampled"""
    u, g = np.unique(grp, return_inverse=True)
    N = np.bincount(g, num, len(u)); D = np.bincount(g, den, len(u))
    ix = boot.integers(0, len(u), (NB, len(u)))
    v = N[ix].sum(1) / D[ix].sum(1)
    return dict(est=float(N.sum() / D.sum()), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))


def check(name, a, b, tol=1e-6):
    if abs(a - b) > tol: raise SystemExit(f"{name}: {a} differs from results.json ({b})")


rng = np.random.default_rng(SEED); out = {"n_boot": NB}
H = load_hc18(); Es = [load_ext(k) for k in range(5)]; nH = len(H["y"]); ok = np.where(np.isfinite(H["yh"]))[0]
y_e, pat = Es[0]["y"], Es[0]["grp"]; pl = Es[0]["plane"]; up = np.unique(pat); one = np.ones(nH); oneE = np.ones(len(y_e))
eH = H["yh"] - H["y"]; P = np.stack([e["yh"] for e in Es]); szH = np.digitize(H["y"], EDGES)

# accuracy
A = {"hc18_mae": cluster_ci(np.abs(eH), one, H["grp"]), "hc18_bias": cluster_ci(eH, one, H["grp"]),
     "ext_mae": cluster_ci(np.abs(P - y_e).mean(0), oneE, pat), "ext_bias": cluster_ci((P - y_e).mean(0), oneE, pat),
     "ext_dice": cluster_ci(np.mean([e["dice"] for e in Es], 0), oneE, pat)}
for g, nm in enumerate(("lt150", "150to250", "ge250")):
    m = szH == g; A[f"hc18_mae_{nm}"] = cluster_ci(np.abs(eH[m]), one[m], H["grp"][m])
rel = (P - y_e) / y_e * 100; gi = {u: np.where(pat == u)[0] for u in up}; v = []
for _ in range(NB):
    i = np.concatenate([gi[u] for u in up[boot.integers(0, len(up), len(up))]]); v.append(np.median(rel[:, i], 1).mean())
A["ext_median_relbias_pct"] = dict(est=float(np.median(rel, 1).mean()), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
out["accuracy"] = A; acc = ref["accuracy"]
check("HC18 MAE", A["hc18_mae"]["est"], acc["hc18_mae"]); check("Barcelona MAE", A["ext_mae"]["est"], acc["ext_mae_mean_of_models"])

# within-site coverage: hits and number of times tested, summed over the 200 splits of analysis.py
hit = {m: np.zeros(nH) for m in M}; cnt = np.zeros(nH); cov = {m: [] for m in M}
for _ in range(200):
    ug = rng.permutation(np.unique(H["grp"][ok])); take = lambda gs: ok[np.isin(H["grp"][ok], gs)]
    fit, cal, tst = take(ug[:240]), take(ug[240:400]), take(ug[400:]); cnt[tst] += 1
    for m in M:
        lo, hi, _f = interval(m, H, cal, tst, fit); c = (H["y"][tst] >= lo) & (H["y"][tst] <= hi)
        hit[m][tst] += c; cov[m].append(c.mean())
out["hc18_coverage"] = {}
for m in M:
    check(f"HC18 coverage {m}", np.mean(cov[m]), ref["hc18"][m]["cov"]["mean"])
    r = {"overall": cluster_ci(hit[m], cnt, H["grp"])}
    for g, nm in enumerate(("lt150", "150to250", "ge250")):
        s = szH == g; r[nm] = cluster_ci(hit[m][s], cnt[s], H["grp"][s])
    out["hc18_coverage"][m] = r

# transfer and local recalibration on 100 patients, same draws as analysis.py
allH = np.arange(nH); half_rng = np.random.default_rng(SEED + 1)
ht = {m: np.zeros(len(y_e)) for m in M}; hl = {m: np.zeros(len(y_e)) for m in M}; cl = np.zeros(len(y_e)); L = {m: [] for m in M}
for k, E in enumerate(Es):
    d = merge(H, E); tstE = nH + np.arange(len(y_e)); pid = np.r_[H["grp"], E["grp"]]
    half = half_rng.permutation(np.unique(H["grp"]))
    fitH = allH[np.isin(H["grp"], half[:400])]; calH = allH[np.isin(H["grp"], half[400:])]
    for m in M:
        lo, hi, fb = interval(m, d, calH if m == "learn-mond" else allH, tstE, fitH, href=allH)
        evaluate(d, lo, hi, tstE, allH, fb, one_per=pid, rng=rng)  # keeps the random stream in step with analysis.py
        ht[m] += ((y_e >= lo) & (y_e <= hi)) / 5
    for _ in range(40):
        cp = rng.choice(up, 100, replace=False); isc = np.isin(E["grp"], cp)
        cal = nH + np.where(isc)[0]; tst = nH + np.where(~isc)[0]; cl[~isc] += 1
        for m in M:
            lo, hi, fb = interval(m, d, cal, tst, allH, href=cal)
            L[m].append(evaluate(d, lo, hi, tst, cal, fb, one_per=pid, rng=rng)["cov"])
            hl[m][~isc] += (d["y"][tst] >= lo) & (d["y"][tst] <= hi)
out["transfer_coverage"], out["local100_coverage"] = {}, {}
for m in M:
    out["transfer_coverage"][m] = cluster_ci(ht[m], oneE, pat); check(f"transfer {m}", out["transfer_coverage"][m]["est"], ref["transfer"][m]["cov"]["mean"])
    out["local100_coverage"][m] = cluster_ci(hl[m], cl, pat); check(f"local {m}", np.mean(L[m]), ref["local100"][m]["cov"]["mean"])
json.dump(out, open("confidence_intervals.json", "w", encoding="utf-8"), indent=1)
f = lambda r: f"{r['est']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
for k, r in A.items(): print(k, f(r))
for s in ("hc18_coverage",):
    for m in M: print(s, m, {k: f(r) for k, r in out[s][m].items()})
for s in ("transfer_coverage", "local100_coverage"):
    for m in M: print(s, m, f(out[s][m]))
print("All point estimates agree with results.json")
