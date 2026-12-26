"""Publication figures (English), 600 dpi PNG + vector PDF.

Usage:  python figures_tap_chi.py results.json      (results.json from analysis.py; HC18_WORK as for analysis.py)
Figures are numbered in the order they are cited in the manuscript.
"""
import csv, json, math, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import B, EDGES, NAMES, load_hc18, load_ext

R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.json"))
OUT = Path(os.environ.get("FIG_OUT", "."))
INK, INK2, GRID = "#191919", "#5a5a5a", "#e6e6e6"
# categorical palette (fixed order, color-blind checked)
C = ["#2a6fdb", "#e8772e", "#14a37f", "#c2408c", "#7a5af5", "#8a6d00"]
# luminance-separated 3-series palette for Fig. 4 (grayscale luminances ~27%, ~70%, ~42%)
C_TR = ("#1d4e89", "#f4a259", "#1b8a6b")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": "#9a9a9a",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})
CONF = ["conf-abs", "conf-rel", "conf-signed", "mondrian-size", "size-quality", "learn-mond"]
GRP = {"small": "<150 mm", "medium": "150–250 mm", "large": "≥250 mm", "easy": "Easy", "hard": "Hard"}


def sgn(v, f="+.2f"):
    return format(v, f).replace("-", "\u2212")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def panel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right", color=INK)


# ----------------------------------------------------------------------------- Fig 1: example images
def ellipse_of(mask):
    import cv2
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    return cv2.fitEllipse(c.reshape(-1, 1, 2).astype(np.float32))


def ell_pts(el, th):
    (cx, cy), (w, h), ang = el; a, b, t = w / 2, h / 2, math.radians(ang)
    Rm = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    p = (Rm @ np.stack([a * np.cos(th), b * np.sin(th)])).T + (cx, cy)
    n = (Rm @ np.stack([b * np.cos(th), a * np.sin(th)])).T
    return p, n / np.linalg.norm(n, axis=1, keepdims=True)


def _predict_example_masks(im_h, fold_h, im_b):
    """Predict out-of-fold mask on HC18 example and 5-model averaged mask on Barcelona example."""
    try:
        import torch
        src_candidates = [Path(__file__).resolve().parents[1] / "src", B.parent / "src"]
        for sc in src_candidates:
            if (sc / "hc_cv.py").exists():
                sys.path.insert(0, str(sc))
                break
        from hc_cv import UNet
        suf = os.environ.get("SUF", "")
        cv_candidates = [B / f"cv{suf}", B / "cv_base2", B / "cv"]
        cv_dir = next((d for d in cv_candidates if (d / "model_fold0.pt").exists()), None)
        if cv_dir is None:
            return None, None
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def run_one(m, im):
            x = torch.from_numpy(((im.astype(np.float32) / 255.0 - 0.45) / 0.25)[None, None]).to(dev)
            xf = torch.flip(x, dims=[3])
            with torch.no_grad():
                p = torch.sigmoid(m(x).float())
                pf = torch.flip(torch.sigmoid(m(xf).float()), dims=[3])
            return ((p + pf) / 2)[0, 0].cpu().numpy()

        probs_b = []
        prob_h = None
        for k in range(5):
            m = UNet("", pretrained=False).to(dev)
            m.load_state_dict(torch.load(cv_dir / f"model_fold{k}.pt", map_location=dev))
            m.eval()
            if k == fold_h:
                prob_h = run_one(m, im_h)
            probs_b.append(run_one(m, im_b))
        return (prob_h > 0.5 if prob_h is not None else None), (np.mean(probs_b, axis=0) > 0.5)
    except Exception as e:
        print(f"[fig_examples] skipped predicted ellipse overlay: {e}")
        return None, None


def fig_examples():
    ext_npz = B / "ext_base2" / "ext_cache.npz" if (B / "ext_base2" / "ext_cache.npz").exists() else B / "ext" / "ext_cache.npz"
    C1 = np.load(B / "data" / "hc18_cache.npz"); E = np.load(ext_npz, allow_pickle=True)
    hm = {r["file"]: r for r in csv.DictReader(open(B / "data" / "hc18_meta.csv", encoding="utf-8"))}
    H, Wd = C1["img"].shape[1:]
    hf, bf = os.environ.get("EX_H", "296_HC.png"), os.environ.get("EX_B", "Patient00758_Plane3_2_of_3.png")
    hi = list(C1["files"]).index(hf); recs = list(E["recs"]); bi = [r["file"] for r in recs].index(bf)
    pm_h, pm_b = _predict_example_masks(C1["img"][hi], int(hm[hf]["fold"]), E["img"][bi])
    cases = [("HC18", C1["img"][hi], C1["mask"][hi] > 0, pm_h, float(hm[hf]["pixel_mm"]) / float(hm[hf]["scale"])),
             ("Barcelona (trans-thalamic)", E["img"][bi], np.unpackbits(E["gm"][bi])[:H * Wd].reshape(H, Wd).astype(bool),
              pm_b, recs[bi]["pixel_mm"] / recs[bi]["scale"])]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    th = np.linspace(0, 2 * np.pi, 720)
    for r, (name, im, m, pm, epx) in enumerate(cases):
        el = ellipse_of(m); p, n = ell_pts(el, th)
        p_pred = ell_pts(ellipse_of(pm), th)[0] if pm is not None else None
        ys, xs = np.nonzero(m); pad = 18
        y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, H), max(xs.min() - pad, 0), min(xs.max() + pad, Wd)
        a = axs[r, 0]; a.imshow(im[y0:y1, x0:x1], cmap="gray", extent=(x0, x1, y1, y0), interpolation="lanczos")
        a.plot(p[:, 0], p[:, 1], color="#2bd96b", lw=0.85)
        if p_pred is not None:
            a.plot(p_pred[:, 0], p_pred[:, 1], color="#ff7828", lw=0.85, ls="--")
        j = np.argmin(p[:, 1]); cx, cy = p[j]                            # top of the skull
        half = 7.0 / epx                                                   # zoom window: 14 mm wide
        a.add_patch(plt.Rectangle((cx - half, cy - half * 0.65), 2 * half, 1.3 * half, fill=False, ec="#ffd23f", lw=0.9))
        a.set_axis_off(); a.set_title(f"({'ac'[r]})  {name}", loc="left", color=INK, fontsize=8.5)
        # zoom: coordinates in mm relative to the ellipse point
        z = axs[r, 1]; zy0, zy1 = int(cy - half * 0.65), int(cy + half * 0.65); zx0, zx1 = int(cx - half), int(cx + half)
        # y axis: distance outward from the ellipse (mm, up = outside); x axis: along the skull (mm)
        X = lambda px: (px - cx) * epx; Y = lambda py: -(py - cy) * epx
        P = 200; imp = np.pad(im, P)                                      # pad so the window never leaves the image
        z.imshow(imp[zy0 + P:zy1 + P, zx0 + P:zx1 + P], cmap="gray", extent=(X(zx0), X(zx1), Y(zy1), Y(zy0)), interpolation="bicubic", vmin=0, vmax=255)
        sel = (np.abs(p[:, 0] - cx) < half * 1.1) & (np.abs(p[:, 1] - cy) < half)
        z.plot(X(p[sel, 0]), Y(p[sel, 1]), color="#2bd96b", lw=1.25, label="reference ellipse")
        if p_pred is not None:
            sel_p = (np.abs(p_pred[:, 0] - cx) < half * 1.1) & (np.abs(p_pred[:, 1] - cy) < half)
            z.plot(X(p_pred[sel_p, 0]), Y(p_pred[sel_p, 1]), color="#ff7828", lw=1.25, ls="--", label="predicted ellipse")
        # brightest point of the profile averaged over the rays inside the enlarged window (same sampling as Section 2.4)
        from scipy.ndimage import map_coordinates
        dgrid = np.arange(-4, 4.001, 0.25); rays = np.where(sel)[0]
        prof = np.mean([map_coordinates(im.astype(float), [p[k, 1] + n[k, 1] * dgrid / epx, p[k, 0] + n[k, 0] * dgrid / epx], order=1)
                        for k in rays], 0)
        peak = float(dgrid[np.argmax(prof)])
        nn = n[j]; dd = np.array([-4, 4])
        z.plot(dd * nn[0], -dd * nn[1], color="#ffd23f", lw=1.05, ls=":", label="normal profile")
        z.plot([peak * nn[0]], [-peak * nn[1]], "o", ms=4, mfc="#ff3b3b", mec="white", mew=0.6, label="brightest skull point")
        z.annotate(f"{sgn(peak)} mm", (peak * nn[0], -peak * nn[1]), xytext=(6, -2), textcoords="offset points", fontsize=7,
                   color="white", fontweight="bold")
        z.set_xlim(X(zx0), X(zx1)); z.set_ylim(Y(zy1), Y(zy0))
        z.set_xlabel("Along the skull (mm)"); z.set_ylabel("Outward from ellipse (mm)"); z.tick_params(length=2)
        z.set_title(f"({'bd'[r]})  skull at the top of the head, enlarged", loc="left", color=INK, fontsize=8.5)
    hs, ls = axs[1, 1].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.2, h_pad=2.2, rect=(0, 0.05, 1, 1))
    fig.legend(hs, ls, loc="lower center", ncol=len(ls), frameon=False, fontsize=7.3, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig1_examples")


# ----------------------------------------------------------------------------- Fig 2: relative error vs head size
def fig_relerror():
    H = load_hc18(); Es = [load_ext(k) for k in range(5)]; y = Es[0]["y"]; ens = np.mean([e["yh"] for e in Es], 0)
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    for yy, ee, col, lab in ((H["y"], H["yh"], C[0], "HC18 (out-of-fold)"), (y, ens, C[1], "Barcelona (5-model average)")):
        rel = (ee - yy) / yy * 100; ok = np.isfinite(rel) & (yy < 370)
        ax.scatter(yy[ok], rel[ok], s=3, alpha=0.35, color=col, lw=0, rasterized=True)
        bins = np.arange(60, 380, 25); mid = (bins[:-1] + bins[1:]) / 2
        med = [np.median(rel[ok][(yy[ok] >= a) & (yy[ok] < b)]) if ((yy[ok] >= a) & (yy[ok] < b)).sum() >= 15 else np.nan
               for a, b in zip(bins[:-1], bins[1:])]
        ax.plot(mid, med, color=col, lw=1.8, ls="-" if col == C[0] else (0, (4, 1.6)), label=f"{lab}: median {sgn(np.median(rel[ok]), '+.1f')}%")
    for e in EDGES: ax.axvline(e, color=INK2, lw=0.5, ls=":")
    ax.axhline(0, color=INK, lw=0.6); ax.set_ylim(-10, 12); ax.set_xlabel("Reference HC (mm)"); ax.set_ylabel("Predicted − reference (% of HC)")
    ax.legend(frameon=False, loc="upper left"); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    fig.tight_layout(); save(fig, "fig2_relerror")


# ----------------------------------------------------------------------------- Fig 3: HC18 coverage by subgroup
def fig_hc18():
    groups = list(GRP); fig, ax = plt.subplots(figsize=(7.0, 3.1)); x = np.arange(len(groups)); bw = 0.13
    for j, m in enumerate(CONF):
        D = R["hc18"][m]; v = [D[g]["mean"] for g in groups]
        ax.plot(x + (j - 2.5) * bw, v, ls="", marker="osD^vP"[j], ms=5.5, mfc=C[j] if j % 2 == 0 else "white", mec=C[j], mew=1.2,
                label=f"{NAMES[m]} ({D['width']['mean']:.1f} mm)")
    for i in x[:-1]: ax.axvline(i + 0.5, color=GRID, lw=0.8)
    ax.axhline(0.9, color=INK, lw=0.8, ls="--")
    ax.set_xticks(x, [GRP[g] for g in groups]); ax.set_ylim(0.6, 1.0); ax.set_ylabel("Coverage")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), title="Design (median width)", title_fontsize=7.5)
    fig.tight_layout(); save(fig, "fig3_hc18_subgroups")


# ----------------------------------------------------------------------------- Fig 4: within-site, transfer, local recalibration
def fig_transfer():
    fig, ax = plt.subplots(figsize=(7.0, 3.3)); x = np.arange(len(CONF)); bw = 0.26
    sets = (("hc18", "HC18 (within site)", "p5", "p95"), ("transfer", "Barcelona, HC18 calibration", "min", "max"),
            ("local100", "Barcelona, recalibrated on 100 local patients", "p5", "p95"))
    for j, (key, lab, a, b) in enumerate(sets):
        D = R[key]; v = np.array([D[m]["cov"]["mean"] for m in CONF]); w = np.array([D[m]["worst"]["mean"] for m in CONF])
        lo = v - np.array([D[m]["cov"][a] for m in CONF]); hi = np.array([D[m]["cov"][b] for m in CONF]) - v
        ax.bar(x + (j - 1) * bw, v, bw * 0.88, color=C_TR[j], edgecolor=INK, linewidth=0.35, label=lab,
               yerr=[lo, hi], ecolor=INK2, capsize=1.5, error_kw=dict(lw=0.6))
        ax.scatter(x + (j - 1) * bw, w, marker="_", s=60, color=INK, zorder=3, linewidths=1.4, label="mean worst subgroup" if j == 0 else None)
        for xi, vi, hii in zip(x + (j - 1) * bw, v, hi):
            ax.text(xi, vi + hii + 0.015, f"{vi:.0%}", ha="center", va="bottom", fontsize=6.0, color=INK)
    ax.axhline(0.9, color=INK, lw=0.8, ls="--")
    ax.set_xticks(x, [NAMES[m].replace(" + ", " +\n").replace(" × ", " ×\n").replace(" by ", "\nby ").replace("Signed ", "Signed\n") for m in CONF])
    ax.set_ylim(0, 1.09); ax.set_ylabel("Coverage"); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(); save(fig, "fig4_coverage_transfer")


# ----------------------------------------------------------------------------- Fig 5: skull offset profile
def fig_skull():
    rows = list(csv.DictReader(open(B / "lech" / "profile.csv", encoding="utf-8")))
    d = np.array([float(r["d_mm"]) for r in rows]); cols = list(rows[0])[1:]
    key = {"HC18": "HC18", "TT": [c for c in cols if "TT" in c][0], "TV": [c for c in cols if "TV" in c][0]}
    S = R["skull_offset"]; lab = {"HC18": "HC18", "TT": "Barcelona, trans-thalamic", "TV": "Barcelona, trans-ventricular"}
    sty = {"HC18": "-", "TT": "--", "TV": "-."}
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    for j, g in enumerate(("HC18", "TT", "TV")):
        prof = np.array([float(r[key[g]]) for r in rows]); m = S["peak_mean"][g]; lo, hi = S["peak_ci"][g]
        ax.plot(d, prof, color=C[j], lw=1.6, ls=sty[g], label=f"{lab[g]}: mean skull peak {sgn(m)} mm")
        ax.axvspan(lo, hi, color=C[j], alpha=0.25, lw=0); ax.axvline(m, color=C[j], lw=0.8)
    ax.axvline(0, color=INK, lw=0.8); ax.text(0.1, -1.05, "reference ellipse", fontsize=6.5, color=INK, va="bottom")
    ax.set_xlim(-6, 6); ax.set_ylim(-1.2, 3.6); ax.set_xlabel("Distance from reference ellipse (mm); negative = inside")
    ax.set_ylabel("Mean intensity (z-score)"); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); save(fig, "fig5_skull_offset")


# ----------------------------------------------------------------------------- Fig 6: number of local patients
def fig_npatients():
    c = R["curve"]; n = np.array([int(k) for k in c])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    mm = np.array([c[k]["conf-rel"]["mean"] for k in c]); p5 = np.array([c[k]["conf-rel"]["p5"] for k in c])
    p95 = np.array([c[k]["conf-rel"]["p95"] for k in c])
    a1.fill_between(n, p5, p95, color=C[1], alpha=0.18, lw=0, label="Relative: 5th–95th percentile")
    a1.plot(n, mm, color=C[1], lw=1.5, marker="o", ms=3, label="Relative: mean")
    ok = np.array([c[k]["conf-signed"]["p_unbounded"] == 0 for k in c])  # signed needs >= 19 images for finite bounds
    a1.plot(n[ok], np.array([c[k]["conf-signed"]["p5"] for k in c])[ok], color=C[2], lw=1.2, ls="--", marker="s", ms=2.5,
            label="Signed relative: 5th percentile")
    a1.axhline(0.9, color=INK, lw=0.8, ls="--"); a1.axhline(0.85, color=INK2, lw=0.6, ls=":")
    a1.set_xscale("log"); a1.set_xticks(n, [str(v) for v in n]); a1.minorticks_off(); a1.tick_params(axis="x", labelsize=6.5)
    a1.set_xlabel("Local calibration patients"); a1.set_ylabel("Coverage")
    a1.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); a1.legend(frameon=False, loc="lower right"); a1.grid(color=GRID, lw=0.5)
    panel(a1, "(a)", x=-0.14)
    r = np.array([c[k]["conf-rel"]["p_below85"] for k in c]); xi = np.arange(len(n))
    a2.bar(xi, r, color=C[1], width=0.7)
    a2.set_xticks(xi, [str(v) for v in n], fontsize=6.5); a2.set_xlabel("Local calibration patients")
    a2.set_ylabel("P(coverage < 85%), relative score"); a2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    for i, v in enumerate(r):
        s = "0%" if v == 0 else (f"{v:.1%}" if v < 0.1 else f"{v:.0%}")
        a2.text(i, v + 0.003, s, ha="center", fontsize=5.8, color=INK2, rotation=90 if v < 0.1 else 0, va="bottom")
    a2.set_ylim(0, max(r) * 1.25); a2.set_yticks(np.arange(0, max(r) * 1.25, 0.04)); a2.grid(axis="y", color=GRID, lw=0.5); a2.set_axisbelow(True); panel(a2, "(b)", x=-0.16)
    fig.tight_layout(w_pad=2); save(fig, "fig6_npatients")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[2:]  # optional: names of figures to redraw, e.g. fig_examples
    for f in (fig_examples, fig_relerror, fig_hc18, fig_transfer, fig_skull, fig_npatients):
        if not only or f.__name__ in only:
            f(); print(f.__name__, "ok")
