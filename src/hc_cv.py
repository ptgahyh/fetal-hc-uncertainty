#!/usr/bin/env python3
"""
Fetal head segmentation and circumference, 5-fold cross-validation grouped by examination.

Each fold: train a U-Net (ResNet34 encoder, ImageNet weights) on the other 4 folds (10% of the examinations select the model),
then predict the held-out fold:
  - point estimate: mean probability of the image and its horizontal flip -> mask -> fitted ellipse -> circumference (mm)
  - uncertainty samples: 20 MC dropout passes on the image + 20 on its flip -> 40 circumferences
  - quality measures: distance of the contour from the fitted ellipse (fit_resid), share of the ellipse outside the image (edge_frac)
The 5 folds together give preds_cv.npz (an out-of-fold prediction for every image).

    python src/hc_cv.py --data work/data --work work/cv --weights ../weights
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hc_data import IMG_H, IMG_W, ramanujan  # noqa: E402

TV_URL = "https://download.pytorch.org/models/resnet34-b627a593.pth"


# ----------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                               nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.c(x)


class UNet(nn.Module):
    def __init__(self, pretrained_file="", pretrained=True, p=0.2):
        super().__init__()
        import timm
        kw = {"pretrained_cfg_overlay": {"file": pretrained_file}} if (pretrained and pretrained_file) else {}
        try:
            self.enc = timm.create_model("resnet34", pretrained=pretrained, features_only=True,
                                         out_indices=(0, 1, 2, 3, 4), **kw)
        except Exception as e:
            print(f"[warning] ImageNet weights could not be loaded ({type(e).__name__}); training from scratch")
            self.enc = timm.create_model("resnet34", pretrained=False, features_only=True, out_indices=(0, 1, 2, 3, 4))
        c = self.enc.feature_info.channels()          # 64, 64, 128, 256, 512 (stride 2..32)
        self.u4 = Block(c[4] + c[3], 256)
        self.u3 = Block(256 + c[2], 128)
        self.u2 = Block(128 + c[1], 64)
        self.u1 = Block(64 + c[0], 32)
        self.u0 = Block(32, 16)
        self.p = p
        self.head = nn.Conv2d(16, 1, 1)

    def features(self, x):
        f0, f1, f2, f3, f4 = self.enc(x.expand(-1, 3, -1, -1))
        d = self.u4(f4, f3)
        d = self.u3(d, f2)
        d = self.u2(d, f1)
        d = self.u1(d, f0)
        return self.u0(d)

    def head_out(self, d, mc=False):
        return self.head(F.dropout2d(d, self.p, training=self.training or mc))

    def forward(self, x):
        return self.head_out(self.features(x))


def ensure_weights(weights_dir):
    """torchvision ResNet34 weights (stored in the weights/ folder)."""
    import timm
    weights_dir.mkdir(parents=True, exist_ok=True)
    local = weights_dir / Path(TV_URL).name
    if not local.exists():
        try:
            timm.create_model("resnet34", pretrained=True, features_only=True)
            return ""
        except Exception:
            print(f"Downloading weights from {TV_URL} ...")
            torch.hub.download_url_to_file(TV_URL, str(local), progress=True)
    return str(local)


# ----------------------------------------------------------------------------- circumference from a mask
def measure(prob, rec, thr=0.5):
    """prob (H,W) on the resized image -> (circumference in mm, fit_resid, edge_frac); nan if no ellipse can be fitted."""
    m = (prob > thr).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return math.nan, math.nan, math.nan
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 20:
        return math.nan, math.nan, math.nan
    pts = c.reshape(-1, 2).astype(np.float64)
    # back to the coordinates of the original image
    pts[:, 0] = (pts[:, 0] - rec["left"]) / rec["scale"]
    pts[:, 1] = (pts[:, 1] - rec["top"]) / rec["scale"]
    (cx, cy), (w, h), ang = cv2.fitEllipse(pts.astype(np.float32).reshape(-1, 1, 2))
    a, b = w / 2.0, h / 2.0
    if min(a, b) < 2:
        return math.nan, math.nan, math.nan
    hc = ramanujan(a, b) * rec["pixel_mm"]
    t = math.radians(ang)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    xr = dx * math.cos(t) + dy * math.sin(t)
    yr = -dx * math.sin(t) + dy * math.cos(t)
    resid = float(np.abs(np.sqrt((xr / a) ** 2 + (yr / b) ** 2) - 1).mean())
    th = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    ex = cx + a * np.cos(th) * math.cos(t) - b * np.sin(th) * math.sin(t)
    ey = cy + a * np.cos(th) * math.sin(t) + b * np.sin(th) * math.cos(t)
    out = (ex < 0) | (ex >= rec["W"]) | (ey < 0) | (ey >= rec["H"])
    return float(hc), resid, float(out.mean())


# ----------------------------------------------------------------------------- data / augmentation
def augment(img, mask, rng):
    h, w = img.shape
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    ang = rng.uniform(-15, 15)
    sc = rng.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += rng.uniform(-0.05, 0.05, 2) * (w, h)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    x = img.astype(np.float32) / 255.0
    if rng.random() < 0.8:
        x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.4)
        x = (x - x.mean()) * rng.uniform(0.8, 1.2) + x.mean() + rng.uniform(-0.08, 0.08)
    if rng.random() < 0.3:                      # speckle noise
        x = x * rng.gamma(8.0, 1 / 8.0, x.shape)
    return np.clip(x, 0, 1).astype(np.float32), mask


def augment_strong(img, mask, rng):
    """Heavy augmentation that imitates another scanner or hospital:
    apparent head size (pixel size), wider contrast and gamma range, blur, lower resolution, stronger speckle,
    brightness that changes with depth, and a masked part of the sector."""
    h, w = img.shape
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    ang = rng.uniform(-20, 20)
    sc = float(np.exp(rng.uniform(np.log(0.75), np.log(1.3))))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += rng.uniform(-0.08, 0.08, 2) * (w, h)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    x = img.astype(np.float32) / 255.0
    if rng.random() < 0.4:                      # lower the resolution, then scale back
        f = rng.uniform(0.35, 0.8)
        x = cv2.resize(cv2.resize(x, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA),
                       (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:                      # blur
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.9:
        x = np.clip(x, 0, 1) ** rng.uniform(0.5, 2.0)
        x = (x - x.mean()) * rng.uniform(0.6, 1.5) + x.mean() + rng.uniform(-0.12, 0.12)
    if rng.random() < 0.4:                      # brightness changes with depth (different TGC)
        ramp = np.linspace(rng.uniform(0.6, 1.2), rng.uniform(0.6, 1.2), h, dtype=np.float32)[:, None]
        x = x * ramp
    if rng.random() < 0.5:                      # speckle noise
        kk = rng.uniform(3.0, 10.0)
        x = x * rng.gamma(kk, 1.0 / kk, x.shape).astype(np.float32)
    if rng.random() < 0.2:                      # mask one image border (different sector shape)
        side, cut = rng.integers(4), int(rng.uniform(0.03, 0.12) * min(h, w))
        if side == 0:
            x[:cut] = 0
        elif side == 1:
            x[-cut:] = 0
        elif side == 2:
            x[:, :cut] = 0
        else:
            x[:, -cut:] = 0
    return np.clip(x, 0, 1).astype(np.float32), mask


AUG = {"base": augment, "strong": augment_strong}
AUG_VERSION = 2     # 2: new augmentation in every epoch (version 1 repeated the same one, because workers kept the old epoch)


class DS(torch.utils.data.Dataset):
    def __init__(self, img, mask, idx, train, seed=0, aug="base"):
        self.img, self.mask, self.idx, self.train, self.seed, self.aug = img, mask, idx, train, seed, aug
        self.epoch = 0
        self._n = 0

    # Windows starts a worker by pickling the whole dataset: send the file path instead of 400 MB of images
    def __getstate__(self):
        st = self.__dict__.copy()
        for k in ("img", "mask"):
            if isinstance(st[k], np.memmap) and st[k].filename:
                st[k] = ("__memmap__", str(st[k].filename))
        return st

    def __setstate__(self, st):
        for k in ("img", "mask"):
            if isinstance(st[k], tuple) and st[k][0] == "__memmap__":
                st[k] = np.load(st[k][1], mmap_mode="r")
        self.__dict__.update(st)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        if self.train:
            self._n += 1        # counted in each worker -> a new transformation in every epoch
            rng = np.random.default_rng((self.seed, int(torch.utils.data.get_worker_info().id
                                                        if torch.utils.data.get_worker_info() else 0),
                                         self._n, int(i)))
            x, m = AUG[self.aug](self.img[i], self.mask[i], rng)
        else:
            x, m = self.img[i].astype(np.float32) / 255.0, self.mask[i]
        x = (x - 0.45) / 0.25
        return torch.from_numpy(x[None].copy()), torch.from_numpy(m[None].astype(np.float32).copy())


def loss_fn(logit, m):
    bce = F.binary_cross_entropy_with_logits(logit, m)
    p = torch.sigmoid(logit)
    inter = (p * m).sum((2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + m.sum((2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict(model, img, idx, recs, dev, mc=20, batch=4):
    """Returns point, mc (N, 2*mc), resid, edge, prob_flip_dice (Dice between the image and its flip)."""
    model.eval()
    out = {"point": [], "mc": [], "resid": [], "edge": [], "prob_flip_dice": []}
    for s in range(0, len(idx), batch):
        ii = idx[s:s + batch]
        x = torch.from_numpy(((img[ii].astype(np.float32) / 255.0 - 0.45) / 0.25)[:, None]).to(dev)
        xf = torch.flip(x, dims=[3])
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            d, df = model.features(x), model.features(xf)
            p = torch.sigmoid(model.head_out(d).float())
            pf = torch.flip(torch.sigmoid(model.head_out(df).float()), dims=[3])
            pm = [torch.sigmoid(model.head_out(d, mc=True).float()) for _ in range(mc)]
            pm += [torch.flip(torch.sigmoid(model.head_out(df, mc=True).float()), dims=[3]) for _ in range(mc)]
        p, pf = p.cpu().numpy()[:, 0], pf.cpu().numpy()[:, 0]
        pm = torch.stack(pm, 1).cpu().numpy()[:, :, 0] if pm else np.zeros((len(ii), 0, 1, 1), np.float32)
        for j, i in enumerate(ii):
            r = recs[i]
            hc, res, ed = measure((p[j] + pf[j]) / 2, r)
            out["point"].append(hc)
            out["resid"].append(res)
            out["edge"].append(ed)
            out["mc"].append([measure(pm[j, t], r)[0] for t in range(pm.shape[1])])
            a_, b_ = p[j] > 0.5, pf[j] > 0.5
            out["prob_flip_dice"].append(2 * (a_ & b_).sum() / max(a_.sum() + b_.sum(), 1))
    return {k: np.array(v, np.float64) for k, v in out.items()}


def train_fold(img, mask, recs, tr, va, cfg, dev, ckpt, pretrained_file, log):
    torch.manual_seed(cfg["seed"])
    model = UNet(pretrained_file, pretrained=cfg["pretrained"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    ds = DS(img, mask, tr, True, cfg["seed"], cfg.get("aug", "base"))
    def make_dl(nw):
        return torch.utils.data.DataLoader(ds, batch_size=cfg["batch"], shuffle=True, num_workers=nw,
                                           drop_last=True, persistent_workers=nw > 0)
    dl = make_dl(cfg["workers"])
    if cfg["workers"] > 0:
        try:
            next(iter(dl))
        except Exception as e:            # not enough memory for workers on Windows -> run without workers
            log(f"  ({cfg['workers']} workers could not be started: {type(e).__name__}; using workers=0, slower)")
            dl = make_dl(0)
    total = cfg["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(1, (it + 1) / len(dl)) * 0.5 *
                                              (1 + math.cos(math.pi * min(it, total) / total)))
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    best, start = float("inf"), 1
    last = ckpt.with_name(ckpt.stem + "_last.pt")
    st = torch.load(last, map_location=dev, weights_only=False) if last.exists() else None
    if st is not None and (st.get("aug_version") != AUG_VERSION or st.get("aug") != cfg.get("aug", "base")):
        log("  unfinished checkpoint of another version ignored, this fold is trained from the start")
        st = None
    if st is not None:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        best, start = st["best"], st["epoch"] + 1
        log(f"  resuming from epoch {start}")
    t0 = time.time()
    for ep in range(start, cfg["epochs"] + 1):
        model.train()
        ds.epoch = ep
        tot, nb = 0.0, 0
        while True:
            try:
                for x, m in dl:
                    x, m = x.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
                    with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                        lo = loss_fn(model(x).float(), m)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(lo).backward()
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    tot += lo.item()
                    nb += 1
                break
            except RuntimeError as e:          # out of virtual memory in a worker (Windows error 1455) -> go on without workers
                if dl.num_workers == 0:
                    raise
                log(f"  (worker error in epoch {ep}: {str(e).splitlines()[0][:90]}; going on with workers=0)")
                del dl
                dl = make_dl(0)
                if nb >= len(dl) // 2:          # more than half of the epoch done -> count it as finished
                    break
        if ep % cfg["eval_every"] == 0 or ep == cfg["epochs"]:
            pr = predict(model, img, va, recs, dev, mc=0)
            gt = np.array([recs[i]["hc_mm"] for i in va])
            err = np.abs(pr["point"] - gt)
            mae = float(np.nanmean(err)) if np.isfinite(err).any() else 1e6
            nfail = int(np.isnan(err).sum())
            score = mae + 50 * nfail / len(va)
            flag = ""
            if score < best or not ckpt.exists():
                best = score
                torch.save(model.state_dict(), ckpt)
                flag = " *"
            log(f"  ep {ep:3d} | loss {tot / max(nb, 1):.3f} | val MAE {mae:.2f} mm | no ellipse {nfail} | "
                f"{(time.time() - t0) / 60:.1f} min{flag}")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "best": best, "epoch": ep, "aug_version": AUG_VERSION, "aug": cfg.get("aug", "base")}, last)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with hc18_meta.csv and hc18_cache.npz")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=Path("weights"))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--smoke", action="store_true", help="quick test on the CPU")
    ap.add_argument("--aug", choices=["base", "strong"], default="base", help="augmentation used for training")
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    logf = open(a.work / "train_log.txt", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    recs = list(csv.DictReader(open(a.data / "hc18_meta.csv", encoding="utf-8")))
    for r in recs:
        for k in ("pixel_mm", "hc_mm", "hc_fit_mm", "scale"):
            r[k] = float(r[k])
        for k in ("H", "W", "top", "left", "fold", "size_bin"):
            r[k] = int(r[k])
    if not (a.data / "img.npy").exists() or not (a.data / "mask.npy").exists():
        C = np.load(a.data / "hc18_cache.npz")
        np.save(a.data / "img.npy", C["img"])
        np.save(a.data / "mask.npy", C["mask"])
        del C
    img = np.load(a.data / "img.npy", mmap_mode="r")       # read from disk when needed, not kept in memory
    mask = np.load(a.data / "mask.npy", mmap_mode="r")
    cfg = {"epochs": a.epochs, "batch": a.batch, "workers": a.workers, "lr": 3e-4, "seed": 0, "eval_every": 2,
           "pretrained": True, "aug": a.aug}
    if a.smoke:
        cfg.update(epochs=1, batch=2, workers=0, eval_every=1, pretrained=False)
        a.mc = 2
    pretrained_file = "" if a.smoke else ensure_weights(a.weights)
    log(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} | device {dev} | {json.dumps(cfg)}")
    fold = np.array([r["fold"] for r in recs])
    groups = np.array([r["group"] for r in recs])
    for k in a.folds:
        out = a.work / f"preds_fold{k}.npz"
        if out.exists():
            log(f"fold {k}: done before, skipped")
            continue
        test = np.where(fold == k)[0]
        rest = np.where(fold != k)[0]
        rng = np.random.default_rng(100 + k)
        ug = rng.permutation(np.unique(groups[rest]))
        vg = set(ug[: max(1, len(ug) // 10)])
        va = np.array([i for i in rest if groups[i] in vg])
        tr = np.array([i for i in rest if groups[i] not in vg])
        if a.smoke:
            tr, va, test = tr[:8], va[:4], test[:6]
        log(f"--- fold {k}: train {len(tr)} | model selection {len(va)} | held-out {len(test)}")
        cfg["seed"] = k
        model = train_fold(img, mask, recs, tr, va, cfg, dev, a.work / f"model_fold{k}.pt", pretrained_file, log)
        pr = predict(model, img, test, recs, dev, mc=a.mc)
        gt = np.array([recs[i]["hc_mm"] for i in test])
        np.savez_compressed(out, idx=test, files=np.array([recs[i]["file"] for i in test]), gt=gt, **pr)
        err = np.abs(pr["point"] - gt)
        log(f"fold {k}: MAE {np.nanmean(err):.2f} mm | no ellipse {int(np.isnan(err).sum())} images")
    parts = [a.work / f"preds_fold{k}.npz" for k in range(5)]
    if all(p.exists() for p in parts):
        P = [np.load(p) for p in parts]
        M = {key: np.concatenate([p[key] for p in P]) for key in P[0].files}
        np.savez_compressed(a.work / "preds_cv.npz", **M)
        err = np.abs(M["point"] - M["gt"])
        summ = {"n": int(len(err)), "mae_mm": float(np.nanmean(err)), "n_fail": int(np.isnan(err).sum()),
                "within_3mm": float(np.nanmean(err <= 3))}
        (a.work / "summary_cv.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        log(f"Out of fold, {summ['n']} images: MAE {summ['mae_mm']:.2f} mm | ≤ 3 mm {summ['within_3mm']:.0%} | "
            f"no ellipse {summ['n_fail']}")


if __name__ == "__main__":
    main()
