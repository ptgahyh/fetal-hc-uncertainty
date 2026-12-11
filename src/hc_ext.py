#!/usr/bin/env python3
"""
Kiểm tra ngoài: mô hình train trên HC18 (Hà Lan) chạy trên ảnh đầu thai nhi của 2 bệnh viện Barcelona
(Alzubaidi et al. 2023, Zenodo 10.5281/zenodo.8265464: Trans-thalamic.zip, Trans-ventricular.zip).
Đọc thẳng từ file zip, không cần giải nén.

Làm:
  1. Nhãn: mặt nạ "Brain" (elip ôm hộp sọ) -> khớp elip -> chu vi × cỡ điểm ảnh (CSV) = HC thật (mm).
     In các kiểm tra dữ liệu: phân bố HC, độ lệch HC giữa các ảnh của cùng một bệnh nhân, độ "elip" của nhãn.
  2. Chạy 5 mô hình fold (model_fold{k}.pt) trên mọi ảnh: HC dự đoán, 40 mẫu MC, chỉ số chất lượng, Dice.
  3. Khoảng 90%:
       (a) "mang sang": hiệu chỉnh trên dự đoán ngoài fold của HC18 (999 ảnh), dùng nguyên cho Barcelona
       (b) "hiệu chỉnh lại tại chỗ": dùng 30% bệnh nhân Barcelona để hiệu chỉnh, kiểm tra trên 70% còn lại
     Báo cáo độ phủ chung, theo cỡ đầu, theo ảnh dễ/khó, theo mặt cắt; trung bình qua 5 mô hình.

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


# ----------------------------------------------------------------------------- đọc dữ liệu Barcelona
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
            log(f"  [kiểm tra] mặt nạ {mp}: shape {m.shape}, dtype {m.dtype}, giá trị {vals[:8]}{'...' if len(vals) > 8 else ''}"
                f" | ảnh {im.shape}")
            shown += 1
        if m.ndim == 3:                       # RGBA/RGB: lấy kênh alpha nếu có, không thì gộp màu
            m = m[..., 3] if m.shape[2] == 4 else m.max(2)
        if m.shape != im.shape:
            if m.shape[::-1] == im.shape or abs(m.shape[0] / m.shape[1] - im.shape[0] / im.shape[1]) < 0.01:
                m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                skipped["shape"] += 1
                continue
        mb = m > 0                            # mặt nạ có thể là 0/1 hoặc 0/255
        if mb.mean() > 0.9:                   # đảo màu (nền trắng)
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
    log(f"{zp.name}: {len(imgs)} ảnh, dùng được {len(recs)}; bỏ: {skipped}")
    return recs, ims, gms


# ----------------------------------------------------------------------------- dự đoán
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


# ----------------------------------------------------------------------------- đánh giá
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
    ap.add_argument("--models", type=Path, required=True, help="thư mục có model_fold{k}.pt")
    ap.add_argument("--hc18", type=Path, required=True, help="preds_cv.npz của HC18")
    ap.add_argument("--meta", type=Path, required=True, help="hc18_meta.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--resplits", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N ảnh đầu (chạy thử)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    L = []

    def log(s=""):
        print(s, flush=True)
        L.append(s)

    t0 = time.time()
    # ---- 1. dữ liệu
    cache = a.out / "ext_cache.npz"
    if cache.exists() and not a.limit:
        C = np.load(cache, allow_pickle=True)
        recs, img, gms = list(C["recs"]), C["img"], C["gm"]
        log(f"Đọc lại {cache}: {len(recs)} ảnh")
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
            log("Không đọc được ảnh nào có nhãn — xem logs/ext.log để biết lý do.")
            sys.exit(2)
        img, gms = np.stack(img), np.stack(gms)
        if not a.limit:
            np.savez_compressed(cache, recs=np.array(recs, dtype=object), img=img, gm=gms)
    y = np.array([r["hc_mm"] for r in recs])
    plane = np.array([r["plane"] for r in recs])
    pat = np.array([r["patient"] for r in recs])
    pxs = np.array([r["pixel_mm"] for r in recs])
    gres = np.array([r["gt_resid"] for r in recs])
    log("\n== KIỂM TRA DỮ LIỆU BARCELONA")
    log(f"{len(y)} ảnh, {len(np.unique(pat))} bệnh nhân; theo mặt cắt: "
        + ", ".join(f"{p} {int((plane == p).sum())}" for p in np.unique(plane)))
    log(f"Cỡ ảnh: {sorted({(r['W'], r['H']) for r in recs})[:5]} | cỡ điểm ảnh {pxs.min():.3f}–{pxs.max():.3f} mm "
        f"(trung vị {np.median(pxs):.3f})")
    log(f"HC thật (mm): min {y.min():.0f} | p5 {np.percentile(y, 5):.0f} | trung vị {np.median(y):.0f} | "
        f"p95 {np.percentile(y, 95):.0f} | max {y.max():.0f}; nhóm <150 / 150–250 / ≥250: "
        f"{[int((np.digitize(y, EDGES) == g).sum()) for g in range(3)]}")
    sds, rng_ = [], []
    for p_ in np.unique(pat):
        for pl in np.unique(plane):
            v = y[(pat == p_) & (plane == pl)]
            if len(v) >= 2:
                sds.append(v.std(ddof=1))
                rng_.append(v.max() - v.min())
    log(f"Cùng bệnh nhân, cùng mặt cắt ({len(sds)} nhóm ≥ 2 ảnh): độ lệch chuẩn HC trung vị {np.median(sds):.1f} mm, "
        f"p90 {np.percentile(sds, 90):.1f} mm; chênh lớn nhất trung vị {np.median(rng_):.1f} mm "
        f"(nếu cỡ điểm ảnh đúng, các ảnh cùng lần khám phải gần nhau)")
    log(f"Nhãn có phải elip: độ lệch đường viền so với elip khớp, trung vị {np.median(gres):.4f} "
        f"(HC18 tham khảo: nhãn vẽ đúng elip ≈ 0)")

    # ---- 2. dự đoán
    import torch
    from hc_cv import UNet
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds = {}
    for k in a.folds:
        f = a.out / f"ext_preds_fold{k}.npz"
        if f.exists() and not a.limit:
            preds[k] = dict(np.load(f))
            log(f"fold {k}: đã có dự đoán, bỏ qua")
            continue
        model = UNet("", pretrained=False).to(dev)
        model.load_state_dict(torch.load(a.models / f"model_fold{k}.pt", map_location=dev))
        t1 = time.time()
        preds[k] = run_model(model, img, gms, recs, dev, mc=a.mc, batch=a.batch)
        if not a.limit:
            np.savez_compressed(f, **preds[k])
        log(f"fold {k}: xong {len(img)} ảnh trong {(time.time() - t1) / 60:.1f} phút")
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ---- 3. độ chính xác
    log("\n== ĐỘ CHÍNH XÁC TRÊN BARCELONA (mô hình train ở HC18, không train lại)")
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
        log(f"fold {k}: MAE {acc[k]['mae']:.2f} mm | lệch {acc[k]['bias']:+.2f} mm | Dice {acc[k]['dice']:.3f} | "
            f"≤3 mm {acc[k]['within3']:.0%} | không khớp {acc[k]['n_fail']} | theo cỡ đầu "
            + " / ".join(f"{v:.2f}" for v in acc[k]["mae_size"]) + " | theo mặt cắt "
            + ", ".join(f"{p_} {v:.2f}" for p_, v in acc[k]["mae_plane"].items()))
    ens = np.nanmean(np.stack([P["point"] for P in preds.values()]), 0)
    e = ens - y
    log(f"Trung bình {len(preds)} mô hình: MAE {np.nanmean(np.abs(e)):.2f} mm | lệch {np.nanmean(e):+.2f} mm | "
        f"MAE tương đối {np.nanmean(np.abs(e) / y):.2%}")
    rel_bias = np.nanmedian(e / y)
    log(f"Lệch tương đối trung vị {rel_bias:+.2%} (nếu lệch đều theo tỉ lệ -> khác quy ước vẽ nhãn hoặc cỡ điểm ảnh)")

    # ---- 4. khoảng 90%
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
        if mcE.shape[1] != smpH.shape[1]:          # số mẫu khác HC18 (chỉ khi chạy thử) -> đệm NaN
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
            log(f"fold {k}: chỉ {int(okE.sum())} ảnh khớp được elip -> bỏ khỏi phần khoảng tin cậy")
            continue
        for m in METHODS:
            rows_transfer[m].append(cover_rows(m, yh, sig, smp, res, edg, yy, cal, tst, pl))
        # hiệu chỉnh lại tại chỗ: 30% bệnh nhân Barcelona làm tập hiệu chỉnh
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
    for title, R in (("(a) MANG SANG: hiệu chỉnh trên HC18, dùng nguyên cho Barcelona", out_json["transfer"]),
                     (f"(b) HIỆU CHỈNH LẠI: {int(LOCAL_FRAC * 100)}% bệnh nhân Barcelona làm tập hiệu chỉnh",
                      out_json["local"])):
        log(f"\n== KHOẢNG 90% — {title}")
        log(f"{'phương pháp':15s} {'phủ':>5s} {'rộng mm':>8s} {'<150':>6s} {'150–250':>8s} {'≥250':>6s} "
            f"{'dễ':>6s} {'khó':>6s} " + " ".join(f"{p_:>6s}" for p_ in pls) + f" {'kém nhất':>9s} {'vô hạn':>7s}")
        for m in METHODS:
            s = R[m]
            log(f"{m:15s} {s['cov']:5.3f} {s['width']:8.1f} {s.get('cov_size0', np.nan):6.3f} "
                f"{s.get('cov_size1', np.nan):8.3f} {s.get('cov_size2', np.nan):6.3f} {s.get('cov_easy', np.nan):6.3f} "
                f"{s.get('cov_hard', np.nan):6.3f} " + " ".join(f"{s.get('cov_' + p_, np.nan):6.3f}" for p_ in pls)
                + f" {s['worst_group']:9.3f} {s['inf_frac']:7.3f}")
    log(f"\nTổng thời gian {(time.time() - t0) / 60:.1f} phút")
    (a.out / "ext_report.json").write_text(json.dumps(out_json, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.out / "ext_report.txt").write_text("\n".join(L), encoding="utf-8")
    with open(a.out / "ext_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)


if __name__ == "__main__":
    main()
