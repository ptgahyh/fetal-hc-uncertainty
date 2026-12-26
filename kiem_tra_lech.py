"""
Why does the model (trained on HC18) measure Barcelona heads about 2% too large?
Hypothesis: the two datasets draw the ellipse at different positions on the skull (outer edge / middle / inner edge).

Method (images and labels; the models are used only for the predicted ellipses):
  For each image, move along the outward normal of the reference ellipse from -8 to +8 mm and read the brightness.
  The skull is the brightest band, so the peak of the mean profile shows where the label lies relative to the bone.
  If the Barcelona labels lie d mm further inside than those of HC18, the circumference is smaller by exactly 2*pi*d (parallel curves),
  which can be compared directly with the measured bias of about +4 mm.
Also: 12 example images (6 HC18, 6 Barcelona) with the reference ellipse (green) and the ellipse of the fold 0 model (red).

A few minutes; the predicted ellipses need a GPU or take longer on the CPU.
Results: work/lech/.
"""
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
W = ROOT / "work"
OUT = W / "lech"
D_MM = np.arange(-8.0, 8.01, 0.25)            # + outside the ellipse, - inside
N_PTS = 360
sys.path.insert(0, str(ROOT / "src"))
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def ellipse_of(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 20:
        return None
    return cv2.fitEllipse(c.reshape(-1, 1, 2).astype(np.float32))


def profile(img, el, epx, box):
    """mean brightness (z-scored) along the normals of the ellipse at D_MM; box = (top, bottom, left, right) of the real image area"""
    (cx, cy), (w, h), ang = el
    a, b, t = w / 2, h / 2, math.radians(ang)
    th = np.linspace(0, 2 * np.pi, N_PTS, endpoint=False)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    p = (R @ np.stack([a * np.cos(th), b * np.sin(th)])).T + (cx, cy)
    n = (R @ np.stack([b * np.cos(th), a * np.sin(th)])).T
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    dpx = D_MM / epx
    X = p[:, None, 0] + n[:, None, 0] * dpx[None]
    Y = p[:, None, 1] + n[:, None, 1] * dpx[None]
    top, bot, left, right = box
    ok = ((X > left + 2) & (X < right - 3) & (Y > top + 2) & (Y < bot - 3)).all(1)
    if ok.sum() < 90:
        return None
    v = cv2.remap(img.astype(np.float32), X[ok].astype(np.float32), Y[ok].astype(np.float32), cv2.INTER_LINEAR)
    prof = v.mean(0)
    sd = prof.std()
    return (prof - prof.mean()) / sd if sd > 1e-6 else None


def summarise(name, P):
    P = np.array(P)
    m = P.mean(0)
    peak = D_MM[np.argmax(m)]
    pk_each = D_MM[np.argmax(P, 1)]
    rng = np.random.default_rng(0)
    bs = [D_MM[np.argmax(P[rng.integers(0, len(P), len(P))].mean(0))] for _ in range(1000)]
    half = m.max() - (m.max() - m.min()) / 2           # inner/outer edge of the bright band (half maximum)
    i0 = np.argmax(m)
    inner = D_MM[i0 - np.argmax(m[:i0 + 1][::-1] < half)] if (m[:i0] < half).any() else np.nan
    outer = D_MM[i0 + np.argmax(m[i0:] < half)] if (m[i0:] < half).any() else np.nan
    log(f"  {name:28s} n={len(P):4d} | bright peak (bone) at {peak:+.2f} mm from the label "
        f"[95% CI {np.percentile(bs, 2.5):+.2f}; {np.percentile(bs, 97.5):+.2f}] | median per image {np.median(pk_each):+.2f} | "
        f"bright band from {inner:+.2f} to {outer:+.2f} mm")
    return m, peak


def load_models():
    try:
        import torch
        from hc_cv import UNet
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cv_dir = W / "cv_base2" if (W / "cv_base2" / "model_fold0.pt").exists() else W / "cv"
        ms = []
        for k in range(5):
            f = cv_dir / f"model_fold{k}.pt"
            if f.exists():
                m = UNet("", pretrained=False).to(dev)
                m.load_state_dict(torch.load(f, map_location=dev))
                m.eval()
                ms.append(m)
        return ms, torch, dev
    except Exception as e:                                     # noqa: BLE001
        log(f"(models could not be loaded: {e})")
        return [], None, None


def predict_masks_batch(models, torch, dev, imgs, batch=16):
    out0, out_ens = [], []
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
        for s in range(0, len(imgs), batch):
            x = torch.from_numpy(((imgs[s:s + batch].astype(np.float32) / 255.0 - 0.45) / 0.25)[:, None]).to(dev)
            xf = torch.flip(x, dims=[3])
            ps = []
            for m in models:
                p = torch.sigmoid(m(x).float())
                pf = torch.flip(torch.sigmoid(m(xf).float()), dims=[3])
                ps.append(((p + pf) / 2)[:, 0].cpu().numpy())
            out0.append(ps[0] > 0.5)
            out_ens.append(np.mean(ps, axis=0) > 0.5)
    return np.concatenate(out0, 0), np.concatenate(out_ens, 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = list(csv.DictReader(open(W / "data" / "hc18_meta.csv", encoding="utf-8")))
    C = np.load(W / "data" / "hc18_cache.npz")
    himg, hmask = C["img"], C["mask"]
    E = np.load(W / "ext" / "ext_cache.npz", allow_pickle=True)
    eimg, egm, erecs = E["img"], E["gm"], list(E["recs"])
    H, Wd = himg.shape[1:]

    def box(r):
        top, left, s = int(r["top"]), int(r["left"]), float(r["scale"])
        return top, top + int(round(float(r["H"]) * s)), left, left + int(round(float(r["W"]) * s))

    groups = {"HC18": [], "Barcelona": [], "Barcelona TT": [], "Barcelona TV": []}
    by_px = {}
    rows = []
    for i, r in enumerate(meta):
        el = ellipse_of(hmask[i] > 0)
        if el is None:
            continue
        epx = float(r["pixel_mm"]) / float(r["scale"])
        pr = profile(himg[i], el, epx, box(r))
        if pr is not None:
            groups["HC18"].append(pr)
            rows.append(("HC18", r["file"], epx, D_MM[np.argmax(pr)]))
    for i, r in enumerate(erecs):
        g = np.unpackbits(egm[i])[: H * Wd].reshape(H, Wd).astype(bool)
        el = ellipse_of(g)
        if el is None:
            continue
        epx = float(r["pixel_mm"]) / float(r["scale"])
        pr = profile(eimg[i], el, epx, box(r))
        if pr is not None:
            groups["Barcelona"].append(pr)
            groups[f"Barcelona {'TT' if r['plane'] == 'TT' else 'TV'}"].append(pr)
            by_px.setdefault(epx, []).append(pr)
            rows.append(("Barcelona-" + r["plane"], r["file"], epx, D_MM[np.argmax(pr)]))

    log("Position of the skull relative to the reference ellipse (negative = bone INSIDE the ellipse, positive = OUTSIDE):")
    res = {k: summarise(k, v) for k, v in groups.items() if len(v) >= 10}
    if "HC18" in res and "Barcelona" in res:
        d = res["Barcelona"][1] - res["HC18"][1]
        log(f"\nDifference in bone position: Barcelona − HC18 = {d:+.2f} mm")
        log(f"  -> if only the labelling convention differs, an HC18 model should be off by about 2·π·{d:+.2f} = "
            f"{2 * math.pi * d:+.1f} mm in Barcelona (measured: about +4 mm)")
        for nm in ("Barcelona TT", "Barcelona TV"):
            if nm in res:
                dd = res[nm][1] - res["HC18"][1]
                log(f"  {nm}: difference {dd:+.2f} mm -> expected bias {2 * math.pi * dd:+.1f} mm")
    # by pixel size (Barcelona)
    ks = sorted(by_px)
    if len(ks) > 3:
        allp = np.array([[k, D_MM[np.argmax(p)]] for k in ks for p in by_px[k]])
        q = np.quantile(allp[:, 0], [1 / 3, 2 / 3])
        log("\nBarcelona by pixel size (mm per pixel after resizing):")
        for lo, hi, nm in ((0, q[0], "small"), (q[0], q[1], "medium"), (q[1], 9, "large")):
            P = [p for k in ks if lo <= k < hi for p in by_px[k]]
            if len(P) >= 10:
                summarise(f"pixel size {nm} ({lo:.2f}–{min(hi, allp[:, 0].max()):.2f})", P)

    with open(OUT / "profile.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["d_mm"] + list(res))
        for j, d in enumerate(D_MM):
            w.writerow([f"{d:.2f}"] + [f"{res[k][0][j]:.4f}" for k in res])
    with open(OUT / "peak_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "file", "mm_per_px", "peak_mm"])
        w.writerows(rows)

    # ---- bone position relative to the PREDICTED ellipse in Barcelona, and example images
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models, torch, dev = load_models()
    if models:
        m0_all, me_all = predict_masks_batch(models, torch, dev, eimg)
        pred_rows = []
        for i, r in enumerate(erecs):
            epx = float(r["pixel_mm"]) / float(r["scale"])
            bx = box(r)
            el0, ele = ellipse_of(m0_all[i]), ellipse_of(me_all[i])
            pr0 = profile(eimg[i], el0, epx, bx) if el0 is not None else None
            pre = profile(eimg[i], ele, epx, bx) if ele is not None else None
            pk0 = float(D_MM[np.argmax(pr0)]) if pr0 is not None else float("nan")
            pke = float(D_MM[np.argmax(pre)]) if pre is not None else float("nan")
            pred_rows.append(("Barcelona-" + r["plane"], r["file"], f"{epx:.6f}", f"{pk0:.2f}", f"{pke:.2f}"))
        with open(OUT / "pred_peak_per_image.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "file", "mm_per_px", "pred_fold0_peak_mm", "pred_ens_peak_mm"])
            w.writerows(pred_rows)
        ve = np.array([float(x[4]) for x in pred_rows if not math.isnan(float(x[4]))])
        log(f"\nBone peak relative to the PREDICTED ellipse (5-model mean) in Barcelona: mean {ve.mean():+.2f} mm (n={len(ve)})")
    rng = np.random.default_rng(1)
    picks = [("HC18", i) for i in rng.choice(len(meta), 6, replace=False)] + \
            [("Barcelona", i) for i in rng.choice(len(erecs), 6, replace=False)]
    fig, axs = plt.subplots(2, 6, figsize=(24, 8.5))
    for ax, (ds, i) in zip(axs.ravel(), picks):
        im = himg[i] if ds == "HC18" else eimg[i]
        gt = (hmask[i] > 0) if ds == "HC18" else np.unpackbits(egm[i])[: H * Wd].reshape(H, Wd).astype(bool)
        rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        el = ellipse_of(gt)
        if el is not None:
            cv2.ellipse(rgb, el, (0, 220, 0), 1)
        if models:
            pm = predict_masks_batch(models[:1], torch, dev, im[None])[0][0]
            pe = ellipse_of(pm)
            if pe is not None:
                cv2.ellipse(rgb, pe, (255, 40, 40), 1)
        ys, xs = np.nonzero(gt)
        if len(xs):
            m = 20
            rgb = rgb[max(0, ys.min() - m): ys.max() + m, max(0, xs.min() - m): xs.max() + m]
        ax.imshow(rgb)
        ax.set_title(f"{ds}", fontsize=13)
        ax.axis("off")
    fig.suptitle("Green = reference ellipse | Red = ellipse of the fold 0 model (trained on HC18)", fontsize=15)
    plt.tight_layout()
    plt.savefig(OUT / "vi_du_elip.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, (m, pk) in res.items():
        if k in ("HC18", "Barcelona"):
            ax.plot(D_MM, m, lw=2.2, label=f"{k} (peak {pk:+.2f} mm)")
        else:
            ax.plot(D_MM, m, lw=1, ls="--", label=f"{k} (peak {pk:+.2f} mm)")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Distance from the reference ellipse (mm): negative = inside, positive = outside")
    ax.set_ylabel("Mean brightness (z-score)")
    ax.legend(fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / "duong_do_sang.png", dpi=150)
    plt.close()
    (OUT / "ket_qua_lech.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDone. Results: {OUT}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                          # noqa: BLE001
        pass
    main()
