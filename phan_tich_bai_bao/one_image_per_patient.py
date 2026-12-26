"""Calibration with one random image per patient (Barcelona) or examination (HC18), and patient-level CIs for Table 4.

Usage:  SUF=_base2 python one_image_per_patient.py <part> <output folder>     (HC18_WORK as for analysis.py)
Parts:  hc18 | local | curve | peak       Each writes one_image_<part>.json. CPU only, no retraining.
"One image" and "all images" calibration use the same patient draws, so the two are directly comparable.
Test sets always hold all images of the remaining patients; cov_1pp uses one random image per test patient.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from analysis import B, CONF, SEED, load_hc18, load_ext, merge, interval, evaluate, agg

part, outdir = sys.argv[1], Path(sys.argv[2])
PRED = next((p for p in (outdir / "skull_offset" / "pred_peak_per_image.csv", outdir / "vi_tri_nhan" / "pred_peak_per_image.csv") if p.is_file()), None)
rng = np.random.default_rng(SEED + 100)


def one_per_group(idx, grp):
    """one random row index per group"""
    p = rng.permutation(idx); _, i = np.unique(grp[p], return_index=True); return np.sort(p[i])


H = load_hc18(); nH = len(H["y"]); allH = np.arange(nH); out = {}

if part == "hc18":
    R = {k: {m: [] for m in CONF} for k in ("all_images", "one_image")}
    for _ in range(200):
        ug = rng.permutation(np.unique(H["grp"])); take = lambda gs: allH[np.isin(H["grp"], gs)]
        fit, cal, tst = take(ug[:240]), take(ug[240:400]), take(ug[400:])
        for k, c in (("all_images", cal), ("one_image", one_per_group(cal, H["grp"]))):
            for m in CONF:
                lo, hi, fb = interval(m, H, c, tst, fit); R[k][m].append(evaluate(H, lo, hi, tst, c, fb))
    out = {k: {m: agg(v) for m, v in r.items()} for k, r in R.items()}

if part in ("local", "curve"):
    Es = [load_ext(k) for k in range(5)]; tt = Es[0]["plane"] == "TT"

    def draws(n, reps, designs, only_tt=False):
        R = {k: {m: [] for m in designs} for k in ("all_images", "one_image")}; nimg = []
        for E in Es:
            d = merge(H, E); g = d["grp"]; pool = nH + (np.where(tt)[0] if only_tt else np.arange(len(tt))); up = np.unique(g[pool])
            for _ in range(reps):
                isc = np.isin(g[pool], rng.choice(up, n, replace=False)); cal, tst = pool[isc], pool[~isc]; nimg.append(len(cal))
                for k, c in (("all_images", cal), ("one_image", one_per_group(cal, g))):
                    for m in designs:
                        lo, hi, fb = interval(m, d, c, tst, allH, href=c)
                        R[k][m].append(evaluate(d, lo, hi, tst, c, fb, one_per=g, rng=rng))
        res = {"n_img_all": float(np.mean(nimg))}
        for k, r in R.items():
            res[k] = {}
            for m, v in r.items():
                a = agg(v); cv = np.array([x["cov"] for x in v]); a["p_below85"] = float((cv < .85).mean())
                a["p_unbounded"] = float(np.mean([not np.isfinite(x["width"]) for x in v])); res[k][m] = a
        return res

    if part == "local":
        out = {"both_planes": draws(100, 100, CONF), "TT_only": draws(100, 100, CONF, True)}
    else:
        out = {str(n): draws(n, 200, ("conf-rel",)) for n in (10, 20, 30, 50, 75, 100, 150, 175, 200, 300)}

if part == "peak":
    rows = list(csv.DictReader(open(B / "lech" / "peak_per_image.csv", encoding="utf-8")))
    meta = {r["file"]: r["group"] for r in csv.DictReader(open(B / "data" / "hc18_meta.csv", encoding="utf-8"))}
    ds = np.array([r["dataset"] for r in rows]); v = np.array([float(r["peak_mm"]) for r in rows])
    grp = np.array([meta[r["file"]] if r["dataset"] == "HC18" else Path(r["file"]).name.split("_")[0] for r in rows])
    b2 = np.random.default_rng(12345)

    def boot(sel, nb=2000):
        _, i = np.unique(grp[sel], return_inverse=True); S, N = np.bincount(i, v[sel]), np.bincount(i)
        ix = b2.integers(0, len(S), (nb, len(S))); return S[ix].sum(1) / N[ix].sum(1), float(v[sel].mean()), len(S)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    h = boot(ds == "HC18"); out["peak"] = {"HC18": dict(mean=h[1], ci=ci(h[0]), groups=h[2])}; out["offset"] = {}
    for nm, sel in (("TT", ds == "Barcelona-TT"), ("TV", ds == "Barcelona-TV"), ("All", ds != "HC18")):
        b = boot(sel); D = b[0] - h[0]; out["peak"][nm] = dict(mean=b[1], ci=ci(b[0]), groups=b[2])
        out["offset"][nm] = dict(offset=b[1] - h[1], ci=ci(D), bias=2 * np.pi * (b[1] - h[1]), bias_ci=ci(2 * np.pi * D))
    pr = {r["file"]: float(r["pred_ens_peak_mm"]) for r in csv.DictReader(open(PRED, encoding="utf-8"))}
    for i in np.where(ds != "HC18")[0]: v[i] = pr[rows[i]["file"]]
    b = boot(ds != "HC18"); out["pred_peak_all"] = dict(mean=b[1], ci=ci(b[0]))

json.dump(out, open(outdir / f"one_image_{part}.json", "w", encoding="utf-8"), indent=1, default=float)
