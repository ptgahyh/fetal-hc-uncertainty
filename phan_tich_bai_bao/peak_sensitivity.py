"""Sensitivity of the skull-peak offset (Section 3.4) to how the per-image peak is summarized.

Usage:  python peak_sensitivity.py <folder with peak_per_image.csv, pred_peak_per_image.csv, profile.csv> <results.json from analysis.py>
Writes peak_sensitivity.json to the current folder. CPU only; no trained model needed.
"""
import csv, json, sys
from pathlib import Path
import numpy as np

D, RES = Path(sys.argv[1]), json.load(open(sys.argv[2], encoding="utf-8"))
rows = list(csv.DictReader(open(D / "peak_per_image.csv", encoding="utf-8")))
pred = {r["file"]: r for r in csv.DictReader(open(D / "pred_peak_per_image.csv", encoding="utf-8"))}
hc = np.array([float(r["peak_mm"]) for r in rows if r["dataset"] == "HC18"])
bar = [r for r in rows if r["dataset"] != "HC18"]
plane = np.array([r["dataset"].split("-")[1] for r in bar])
ref = np.array([float(r["peak_mm"]) for r in bar])
prd = np.array([float(pred[r["file"]]["pred_ens_peak_mm"]) for r in bar])
obs = RES["skull_offset"]["obs"]


def trimmed(v, p=0.1):
    v = np.sort(v); k = int(p * len(v)); return v[k:len(v) - k].mean()


EST = {"mean": np.mean, "median": np.median, "trimmed_mean_10pct": trimmed}
EST.update({f"mean_within_{w}mm": (lambda v, w=w: v[np.abs(v) <= w].mean()) for w in (2, 3, 4)})
sel = {"TT": plane == "TT", "TV": plane == "TV", "All": np.ones(len(ref), bool)}
out = {"hc18_n": len(hc), "hc18_frac_peak_deeper_than_3mm": float((hc < -3).mean()), "estimators": {}}
for nm, f in EST.items():
    o = {g: float(f(ref[m]) - f(hc)) for g, m in sel.items()}; b = 2 * np.pi * o["All"]
    out["estimators"][nm] = dict(offset_mm=o, predicted_bias_mm={g: 2 * np.pi * v for g, v in o.items()},
                                 share_of_mean_bias=b / obs["All"]["mean"], share_of_median_bias=b / obs["All"]["median"])
sh = [e[k] for e in out["estimators"].values() for k in ("share_of_mean_bias", "share_of_median_bias")]
out["share_range"] = [min(sh), max(sh)]
out["predicted_vs_reference_same_images"] = {
    g: dict(peak_offset_mm=float((ref[m] - prd[m]).mean()), implied_bias_mm=float(2 * np.pi * (ref[m] - prd[m]).mean()),
            observed_mean_bias_mm=obs[g]["mean"]) for g, m in sel.items()}
P = list(csv.reader(open(D / "profile.csv", encoding="utf-8"))); d = np.array([float(r[0]) for r in P[1:]])
out["fwhm_mm"] = {}
for j, nm in ((1, "HC18"), (2, "Barcelona")):
    y = np.array([float(r[j]) for r in P[1:]]); half = (y.max() + y.min()) / 2; i = int(y.argmax())
    a = i - int(np.argmax(y[:i + 1][::-1] < half)); b = i + int(np.argmax(y[i:] < half))
    left = np.interp(half, [y[a], y[a + 1]], [d[a], d[a + 1]]); right = np.interp(half, [y[b], y[b - 1]], [d[b], d[b - 1]])
    out["fwhm_mm"][nm] = float(right - left)
json.dump(out, open("peak_sensitivity.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))
