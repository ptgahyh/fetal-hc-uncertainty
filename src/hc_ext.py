#!/usr/bin/env python3
"""
External test: models trained on HC18 (Netherlands) applied to fetal head images of two hospitals in Barcelona
(Alzubaidi et al. 2023, Zenodo 10.5281/zenodo.8265464: Trans-thalamic.zip, Trans-ventricular.zip).
Reads the zip files directly, no extraction needed.

Steps:
  1. Labels: "Brain" mask (ellipse around the skull) -> fitted ellipse -> circumference × pixel size (csv) = reference HC (mm).
     Prints data checks: distribution of HC, differences between images of one patient, how elliptical the labels are.
  2. Run the 5 fold models (model_fold{k}.pt) on every image: predicted HC, 40 MC samples, quality measures, Dice.
  3. 90% intervals:
       (a) transfer: calibrated on the out-of-fold predictions of HC18 (999 images), used unchanged in Barcelona
       (b) local recalibration: calibrated on 30% of the Barcelona patients, tested on the other 70%
     Coverage overall, by head size, for easy and hard images and by plane; mean over the 5 models.

    python src/hc_ext.py --zips ../Trans-thalamic.zip ../Trans-ventricular.zip \
        --models work/cv --hc18 work/cv/preds_cv.npz --meta work/data/hc18_meta.csv --out work/ext
"""
import argparse
import csv
import io
import json
import math
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hc_data import IMG_H, IMG_W, letterbox, ramanujan  # noqa: E402
import hc_uq  # noqa: E402

ALPHA = hc_uq.ALPHA
EDGES = hc_uq.EDGES
METHODS = hc_uq.METHODS
LOCAL_FRAC = 0.30


# ----------------------------------------------------------------------------- reading the Barcelona data
def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def ellipse_from_mask(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 20:
        return None
    pts = c.reshape(-1, 2).astype(np.float64)
    (cx, cy), (w, h), ang = cv2.fitEllipse(pts.astype(np.float32).reshape(-1, 1, 2))
    a, b = w / 2.0, h / 2.0
    t = math.radians(ang)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    xr = dx * math.cos(t) + dy * math.sin(t)
    yr = -dx * math.sin(t) + dy * math.cos(t)
    resid = float(np.abs(np.sqrt((xr / a) ** 2 + (yr / b) ** 2) - 1).mean())
    return ramanujan(a, b), resid, ((cx, cy), (w, h), ang)


def load_zip(zp, log):
    plane = "TT" if "thalamic" in zp.name.lower() else ("TV" if "ventric" in zp.name.lower() else zp.stem)
    z = zipfile.ZipFile(zp)
    names = z.namelist()
    csvn = next(n for n in names if n.lower().endswith(".csv") and "pixel" in n.lower())
    rows = list(csv.reader(io.StringIO(z.read(csvn).decode("utf-8-sig"))))
    px = {_norm(Path(r[0]).stem): float(r[1]) for r in rows[1:] if len(r) >= 2 and r[1].strip()}
    imgs = {_norm(Path(n).stem): n for n in names if n.lower().endswith(".png") and n.count("/") >= 2}
    oz_name = next(n for n in names if n.lower().endswith(".zip") and "open" in n.lower())
    oz = zipfile.ZipFile(io.BytesIO(z.read(oz_name)))
    seg_csv = next(n for n in oz.namelist() if n.endswith("object-segmentation.csv"))
    brain = {}
    for r in csv.DictReader(io.StringIO(oz.read(seg_csv).decode("utf-8-sig"))):
        if r["LabelName"].strip().lower() == "brain":
            brain.setdefault(_norm(r["ImageID"]), []).append(r["MaskPath"])
    mask_paths = {Path(n).name.lower(): n for n in oz.namelist() if n.lower().endswith(".png")}
    recs, ims, gms, skipped = [], [], [], {"no_mask": 0, "multi_mask": 0, "no_px": 0, "decode": 0,
                                       "shape": 0, "mask_empty": 0, "bad_fit": 0}
    shown = 0
    for key, iname in sorted(imgs.items()):
        if key not in brain:
            skipped["no_mask"] += 1
            continue
        if len(brain[key]) > 1:
            skipped["multi_mask"] += 1
            continue
        if key not in px:
            skipped["no_px"] += 1
            continue
        mp = mask_paths.get(brain[key][0].lower())
        if mp is None:
            skipped["no_mask"] += 1
            continue
        m = cv2.imdecode(np.frombuffer(oz.read(mp), np.uint8), cv2.IMREAD_UNCHANGED)
        im = cv2.imdecode(np.frombuffer(z.read(iname), np.uint8), cv2.IMREAD_GRAYSCALE)
        if m is None or im is None:
            skipped["decode"] += 1
            continue
        if shown < 2:
            vals = np.unique(m)
            log(f"  [check] mask {mp}: shape {m.shape}, dtype {m.dtype}, values {vals[:8]}{'...' if len(vals) > 8 else ''}"
                f" | image {im.shape}")
            shown += 1
        if m.ndim == 3:                       # RGBA/RGB: alpha channel if there is one, otherwise the maximum over colours
            m = m[..., 3] if m.shape[2] == 4 else m.max(2)
        if m.shape != im.shape:
            if m.shape[::-1] == im.shape or abs(m.shape[0] / m.shape[1] - im.shape[0] / im.shape[1]) < 0.01:
                m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                skipped["shape"] += 1
                continue
        mb = m > 0                            # masks can be 0/1 or 0/255
        if mb.mean() > 0.9:                   # inverted (white background)
            mb = ~mb
        if mb.sum() < 100:
            skipped["mask_empty"] += 1
            continue
        fit = ellipse_from_mask(mb)
        if fit is None:
            skipped["bad_fit"] += 1
            continue
        hc_px, gt_resid, _ = fit
        H, W = im.shape
        li, (s, top, left) = letterbox(im)
        lm, _ = letterbox(mb.astype(np.uint8) * 255, interp=cv2.INTER_LINEAR)
        pid = re.match(r"(patient\d+)", Path(iname).stem.lower())
        recs.append({"file": Path(iname).name, "plane": plane, "patient": pid.group(1) if pid else key,
                     "pixel_mm": px[key], "hc_mm": hc_px * px[key], "gt_resid": gt_resid,
                     "H": H, "W": W, "scale": s, "top": top, "left": left})
        ims.append(li)
        gms.append(np.packbits(lm > 127))
    log(f"{zp.name}: {len(imgs)} images, {len(recs)} usable; skipped: {skipped}")
    return recs, ims, gms


# ----------------------------------------------------------------------------- prediction
def run_model(model, img, gmask, recs, dev, mc=20, batch=8):
    import torch
    from hc_cv import measure
    model.eval()
    out = {"point": [], "mc": [], "resid": [], "edge": [], "dice": []}
    for s in range(0, len(img), batch):
        ii = list(range(s, min(s + batch, len(img))))
        x = torch.from_numpy(((img[ii].astype(np.float32) / 255.0 - 0.45) / 0.25)[:, None]).to(dev)
        xf = torch.flip(x, dims=[3])
        with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
            d, df = model.features(x), model.features(xf)
            p = torch.sigmoid(model.head_out(d).float())
            pf = torch.flip(torch.sigmoid(model.head_out(df).float()), dims=[3])
            pm = [torch.sigmoid(model.head_out(d, mc=True).float()) for _ in range(mc)]
            pm += [torch.flip(torch.sigmoid(model.head_out(df, mc=True).float()), dims=[3]) for _ in range(mc)]
        p, pf = p.cpu().numpy()[:, 0], pf.cpu().numpy()[:, 0]
        pm = torch.stack(pm, 1).cpu().numpy()[:, :, 0]
        for j, i in enumerate(ii):
            r = recs[i]
            pr = (p[j] + pf[j]) / 2
            hc, res, ed = measure(pr, r)
            out["point"].append(hc)
            out["resid"].append(res)
            out["edge"].append(ed)
            out["mc"].append([measure(pm[j, t], r)[0] for t in range(pm.shape[1])])
            g = np.unpackbits(gmask[i])[: IMG_H * IMG_W].reshape(IMG_H, IMG_W).astype(bool)
            a_ = pr > 0.5
            out["dice"].append(2 * (a_ & g).sum() / max(a_.sum() + g.sum(), 1))
    return {k: np.array(v, np.float64) for k, v in out.items()}


# ----------------------------------------------------------------------------- evaluation
def cover_rows(m, yh, sig, smp, resid, edge, y, cal, tst, plane):
    def hard_fn(idx, cal_):
        thr = np.quantile(resid[cal_], hc_uq.RESID_Q)
        return ((resid[idx] > thr) | (edge[idx] > hc_uq.EDGE_MAX)).astype(int)
    lo, hi = hc_uq.intervals(m, yh, sig, smp, hard_fn, cal, tst, y)
    c = (y[tst] >= lo) & (y[tst] <= hi)
    w = hi - lo
    size_t = np.digitize(y[tst], EDGES)
    hard_t = hard_fn(tst, cal)
    row = {"cov": c.mean(), "width": float(np.median(w[np.isfinite(w)])) if np.isfinite(w).any() else np.nan,
           "inf_frac": float(np.mean(~np.isfinite(w)))}
    for g in range(3):
        row[f"cov_size{g}"] = c[size_t == g].mean() if (size_t == g).any() else np.nan
    for g, nm in ((0, "easy"), (1, "hard")):
        row[f"cov_{nm}"] = c[hard_t == g].mean() if (hard_t == g).any() else np.nan
    for pl in np.unique(plane[tst]):
        row[f"cov_{pl}"] = c[plane[tst] == pl].mean()
    keys = [k for k in row if k.startswith("cov_")]
    row["worst_group"] = np.nanmin([row[k] for k in keys])
    return row


def mean_rows(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.nanmean([r.get(k, np.nan) for r in rows])) for k in keys}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", type=Path, nargs="+", required=True)
    ap.add_argument("--models", type=Path, required=True, help="folder with model_fold{k}.pt")
    ap.add_argument("--hc18", type=Path, required=True, help="preds_cv.npz of HC18")
    ap.add_argument("--meta", type=Path, required=True, help="hc18_meta.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--resplits", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N images (test run)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    L = []

    def log(s=""):
        print(s, flush=True)
        L.append(s)

    t0 = time.time()
    # ---- 1. data
    cache = a.out / "ext_cache.npz"
    if cache.exists() and not a.limit:
        C = np.load(cache, allow_pickle=True)
        recs, img, gms = list(C["recs"]), C["img"], C["gm"]
        log(f"Read {cache}: {len(recs)} images")
    else:
        recs, img, gms = [], [], []
        for zp in a.zips:
            r_, i_, g_ = load_zip(zp, log)
            recs += r_
            img += i_
            gms += g_
        if a.limit:
            recs, img, gms = recs[:a.limit], img[:a.limit], gms[:a.limit]
        if not img:
            log("No image with a label could be read; see logs/ext.log for the reason.")
            sys.exit(2)
        img, gms = np.stack(img), np.stack(gms)
        if not a.limit:
            np.savez_compressed(cache, recs=np.array(recs, dtype=object), img=img, gm=gms)
    y = np.array([r["hc_mm"] for r in recs])
    plane = np.array([r["plane"] for r in recs])
    pat = np.array([r["patient"] for r in recs])
    pxs = np.array([r["pixel_mm"] for r in recs])
    gres = np.array([r["gt_resid"] for r in recs])
    log("\n== BARCELONA DATA CHECKS")
    log(f"{len(y)} images, {len(np.unique(pat))} patients; by plane: "
        + ", ".join(f"{p} {int((plane == p).sum())}" for p in np.unique(plane)))
    log(f"Image sizes: {sorted({(r['W'], r['H']) for r in recs})[:5]} | pixel size {pxs.min():.3f}–{pxs.max():.3f} mm "
        f"(median {np.median(pxs):.3f})")
    log(f"Reference HC (mm): min {y.min():.0f} | p5 {np.percentile(y, 5):.0f} | median {np.median(y):.0f} | "
        f"p95 {np.percentile(y, 95):.0f} | max {y.max():.0f}; bins <150 / 150–250 / ≥250: "
        f"{[int((np.digitize(y, EDGES) == g).sum()) for g in range(3)]}")
    sds, rng_ = [], []
    for p_ in np.unique(pat):
        for pl in np.unique(plane):
            v = y[(pat == p_) & (plane == pl)]
            if len(v) >= 2:
                sds.append(v.std(ddof=1))
                rng_.append(v.max() - v.min())
    log(f"Same patient and plane ({len(sds)} groups with ≥ 2 images): median SD of HC {np.median(sds):.1f} mm, "
        f"p90 {np.percentile(sds, 90):.1f} mm; median range {np.median(rng_):.1f} mm "
        f"(with correct pixel sizes, images of one examination should agree)")
    log(f"Are the labels ellipses: distance of the contour from the fitted ellipse, median {np.median(gres):.4f} "
        f"(a drawn ellipse, as in HC18, gives about 0)")

    # ---- 2. prediction
    import torch
    from hc_cv import UNet
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds = {}
    for k in a.folds:
        f = a.out / f"ext_preds_fold{k}.npz"
        if f.exists() and not a.limit:
            preds[k] = dict(np.load(f))
            log(f"fold {k}: predictions exist, skipped")
            continue
        model = UNet("", pretrained=False).to(dev)
        model.load_state_dict(torch.load(a.models / f"model_fold{k}.pt", map_location=dev))
        t1 = time.time()
        preds[k] = run_model(model, img, gms, recs, dev, mc=a.mc, batch=a.batch)
        if not a.limit:
            np.savez_compressed(f, **preds[k])
        log(f"fold {k}: {len(img)} images in {(time.time() - t1) / 60:.1f} min")
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ---- 3. accuracy
    log("\n== ACCURACY IN BARCELONA (models trained on HC18, no retraining)")
    acc = {}
    for k, P in preds.items():
        ok = np.isfinite(P["point"])
        e = P["point"] - y
        acc[k] = {"n_fail": int((~ok).sum()), "mae": float(np.nanmean(np.abs(e))), "bias": float(np.nanmean(e)),
                  "dice": float(np.nanmean(P["dice"])),
                  "mae_size": [float(np.nanmean(np.abs(e)[np.digitize(y, EDGES) == g])) if (np.digitize(y, EDGES) == g).any()
                               else float("nan") for g in range(3)],
                  "mae_plane": {pl: float(np.nanmean(np.abs(e)[plane == pl])) for pl in np.unique(plane)},
                  "within3": float(np.nanmean(np.abs(e) <= 3))}
        log(f"fold {k}: MAE {acc[k]['mae']:.2f} mm | bias {acc[k]['bias']:+.2f} mm | Dice {acc[k]['dice']:.3f} | "
            f"≤3 mm {acc[k]['within3']:.0%} | no ellipse {acc[k]['n_fail']} | by head size "
            + " / ".join(f"{v:.2f}" for v in acc[k]["mae_size"]) + " | by plane "
            + ", ".join(f"{p_} {v:.2f}" for p_, v in acc[k]["mae_plane"].items()))
    ens = np.nanmean(np.stack([P["point"] for P in preds.values()]), 0)
    e = ens - y
    log(f"Mean of {len(preds)} models: MAE {np.nanmean(np.abs(e)):.2f} mm | bias {np.nanmean(e):+.2f} mm | "
        f"relative MAE {np.nanmean(np.abs(e) / y):.2%}")
    rel_bias = np.nanmedian(e / y)
    log(f"Median relative bias {rel_bias:+.2%} (a constant relative bias points to another labelling convention or pixel size)")

    # ---- 4. 90% intervals
    H = np.load(a.hc18)
    yH, yhH, smpH = H["gt"].astype(float), H["point"].astype(float), H["mc"].astype(float)
    resH, edgH = H["resid"].astype(float), H["edge"].astype(float)
    okH = np.isfinite(yhH) & (np.isfinite(smpH).mean(1) >= 0.5)
    rows_transfer = {m: [] for m in METHODS}
    rows_local = {m: [] for m in METHODS}
    rng = np.random.default_rng(0)
    up = np.unique(pat)
    for k, P in preds.items():
        okE = np.isfinite(P["point"]) & (np.isfinite(P["mc"]).mean(1) >= 0.5)
        yy = np.concatenate([yH, y])
        yh = np.concatenate([yhH, P["point"]])
        mcE = P["mc"]
        if mcE.shape[1] != smpH.shape[1]:          # other number of samples than HC18 (test runs only) -> pad with NaN
            wmax = max(mcE.shape[1], smpH.shape[1])
            pad = lambda A: np.pad(A, ((0, 0), (0, wmax - A.shape[1])), constant_values=np.nan)  # noqa: E731
            mcE, smpH_ = pad(mcE), pad(smpH)
        else:
            smpH_ = smpH
        smp = np.concatenate([smpH_, mcE])
        sig = np.nanstd(smp, 1) + 1e-3
        res = np.concatenate([resH, P["resid"]])
        edg = np.concatenate([edgH, P["edge"]])
        pl = np.concatenate([np.array(["HC18"] * len(yH)), plane])
        nH = len(yH)
        cal = np.where(okH)[0]
        tst = nH + np.where(okE)[0]
        if okE.sum() < 20:
            log(f"fold {k}: only {int(okE.sum())} images with an ellipse -> left out of the interval analysis")
            continue
        for m in METHODS:
            rows_transfer[m].append(cover_rows(m, yh, sig, smp, res, edg, yy, cal, tst, pl))
        # local recalibration: 30% of the Barcelona patients are the calibration set
        for _ in range(a.resplits // len(preds) if len(preds) > 1 else a.resplits):
            cp = set(rng.choice(up, int(round(LOCAL_FRAC * len(up))), replace=False))
            isc = np.array([p_ in cp for p_ in pat])
            calE = nH + np.where(okE & isc)[0]
            tstE = nH + np.where(okE & ~isc)[0]
            if len(calE) < 10 or len(tstE) < 10:
                continue
            for m in METHODS:
                rows_local[m].append(cover_rows(m, yh, sig, smp, res, edg, yy, calE, tstE, pl))
    out_json = {"accuracy": acc, "transfer": {m: mean_rows(v) for m, v in rows_transfer.items()},
                "local": {m: mean_rows(v) for m, v in rows_local.items()}, "n": int(len(y)),
                "n_patients": int(len(up)), "within_patient_sd_mm": float(np.median(sds)),
                "settings": {"alpha": ALPHA, "local_frac": LOCAL_FRAC, "resplits": a.resplits, "mc": a.mc}}
    pls = [p_ for p_ in np.unique(plane)]
    for title, R in (("(a) TRANSFER: calibrated on HC18, used unchanged in Barcelona", out_json["transfer"]),
                     (f"(b) LOCAL RECALIBRATION: {int(LOCAL_FRAC * 100)}% of the Barcelona patients for calibration",
                      out_json["local"])):
        log(f"\n== 90% INTERVALS, {title}")
        log(f"{'design':15s} {'cov':>5s} {'width mm':>8s} {'<150':>6s} {'150–250':>8s} {'≥250':>6s} "
            f"{'easy':>6s} {'hard':>6s} " + " ".join(f"{p_:>6s}" for p_ in pls) + f" {'worst':>9s} {'inf.':>7s}")
        for m in METHODS:
            s = R[m]
            log(f"{m:15s} {s['cov']:5.3f} {s['width']:8.1f} {s.get('cov_size0', np.nan):6.3f} "
                f"{s.get('cov_size1', np.nan):8.3f} {s.get('cov_size2', np.nan):6.3f} {s.get('cov_easy', np.nan):6.3f} "
                f"{s.get('cov_hard', np.nan):6.3f} " + " ".join(f"{s.get('cov_' + p_, np.nan):6.3f}" for p_ in pls)
                + f" {s['worst_group']:9.3f} {s['inf_frac']:7.3f}")
    log(f"\nTotal time {(time.time() - t0) / 60:.1f} min")
    (a.out / "ext_report.json").write_text(json.dumps(out_json, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.out / "ext_report.txt").write_text("\n".join(L), encoding="utf-8")
    with open(a.out / "ext_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)


if __name__ == "__main__":
    main()
