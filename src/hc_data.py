#!/usr/bin/env python3
"""
Prepares the HC18 data (fetal head circumference in ultrasound images).

Input (unzipped from Zenodo 10.5281/zenodo.1327317):
    data/training_set/NNN_HC.png, NNN_HC_Annotation.png  (999 pairs; NNN_2HC.png = second image of the same examination)
    data/training_set_pixel_size_and_HC.csv              (filename, pixel size(mm), head circumference (mm))

Steps:
  1. Turn the ellipse outline of the annotation into a filled mask (ellipse fitted to the outline pixels).
  2. Check the labels: circumference of the fitted ellipse against the HC column of the csv.
  3. Group images by examination (number at the start of the file name) and make 5 grouped folds, stratified by head size.
  4. Resize images and masks (aspect ratio kept, padded) and save them as .npz for fast training.

    python src/hc_data.py --data data --out work/data
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

IMG_H, IMG_W = 384, 576          # divisible by 32; original images are 540 x 800
EDGES_MM = (150.0, 250.0)        # head-size bins (about <18, 18-27 and >=27 weeks)


def ramanujan(a, b):
    """Circumference of an ellipse with semi-axes a, b."""
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def ellipse_from_points(pts):
    """pts (N,2) x,y -> ((cx,cy),(w,h),angle) of cv2 (w,h = full axes)."""
    return cv2.fitEllipse(pts.astype(np.float32).reshape(-1, 1, 2))


def ellipse_hc_px(el):
    (_, _), (w, h), _ = el
    return ramanujan(w / 2.0, h / 2.0)


def annotation_to_mask(ann):
    """Annotation image (white outline) -> (filled uint8 mask, ellipse)."""
    ys, xs = np.nonzero(ann > 127)
    if len(xs) < 5:
        raise ValueError("empty annotation")
    el = ellipse_from_points(np.stack([xs, ys], 1))
    mask = np.zeros(ann.shape, np.uint8)
    cv2.ellipse(mask, el, 1, -1)
    return mask, el


def letterbox(img, h=IMG_H, w=IMG_W, interp=cv2.INTER_AREA):
    H, W = img.shape[:2]
    s = min(h / H, w / W)
    nh, nw = int(round(H * s)), int(round(W * s))
    r = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.zeros((h, w), img.dtype)
    top, left = (h - nh) // 2, (w - nw) // 2
    out[top:top + nh, left:left + nw] = r
    return out, (s, top, left)


def group_of(name):
    m = re.match(r"(\d+)_", name)
    return m.group(1) if m else name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    meta_path, cache_path = a.out / "hc18_meta.csv", a.out / "hc18_cache.npz"
    if meta_path.exists() and cache_path.exists():
        print(f"{meta_path} and {cache_path} exist, preparation skipped.")
        return meta_path, cache_path

    csv_path = a.data / "training_set_pixel_size_and_HC.csv"
    img_dir = a.data / "training_set"
    if not csv_path.exists() or not img_dir.exists():
        raise SystemExit(f"{csv_path} or {img_dir} not found. Download HC18 from https://zenodo.org/records/1327317 "
                         f"and unzip it into {a.data}.")
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    key = {k.strip().lower(): k for k in rows[0]}
    f_col = key["filename"]
    p_col = next(v for k, v in key.items() if k.startswith("pixel"))
    h_col = next(v for k, v in key.items() if k.startswith("head"))

    recs, imgs, masks, problems = [], [], [], []
    for r in rows:
        name = r[f_col].strip()
        px, hc = float(r[p_col]), float(r[h_col])
        img = cv2.imread(str(img_dir / name), cv2.IMREAD_GRAYSCALE)
        ann = cv2.imread(str(img_dir / name.replace(".png", "_Annotation.png")), cv2.IMREAD_GRAYSCALE)
        if img is None or ann is None:
            problems.append({"file": name, "issue": "image or annotation missing"})
            continue
        try:
            mask, el = annotation_to_mask(ann)
        except ValueError as e:
            problems.append({"file": name, "issue": str(e)})
            continue
        hc_fit = ellipse_hc_px(el) * px
        H, W = img.shape
        li, (s, top, left) = letterbox(img)
        lm, _ = letterbox(mask * 255, interp=cv2.INTER_LINEAR)
        imgs.append(li)
        masks.append((lm > 127).astype(np.uint8))
        recs.append({"file": name, "group": group_of(name), "pixel_mm": px, "hc_mm": hc, "hc_fit_mm": hc_fit,
                     "H": H, "W": W, "scale": s, "top": top, "left": left})

    # group by examination; 5 folds stratified by head size (group mean)
    rng = np.random.default_rng(a.seed)
    groups = {}
    for r in recs:
        groups.setdefault(r["group"], []).append(r["hc_mm"])
    gl = sorted(groups, key=lambda g: (np.mean(groups[g]), rng.random()))
    fold_of = {}
    for i in range(0, len(gl), a.folds):
        chunk = gl[i:i + a.folds]
        perm = rng.permutation(a.folds)[:len(chunk)]
        for g, f in zip(chunk, perm):
            fold_of[g] = int(f)
    for r in recs:
        r["fold"] = fold_of[r["group"]]
        r["size_bin"] = int(np.digitize(r["hc_mm"], EDGES_MM))

    from hc_cv import measure       # smallest possible error after resizing: measured on the resized reference masks
    floor = np.array([measure(m.astype(np.float32), r)[0] - r["hc_mm"] for m, r in zip(masks, recs)])
    diff = np.array([r["hc_fit_mm"] - r["hc_mm"] for r in recs])
    rel = np.abs(diff) / np.array([r["hc_mm"] for r in recs])
    report = {
        "n_images": len(recs), "n_groups": len(groups), "problems": problems,
        "hc_mm_range": [float(min(r["hc_mm"] for r in recs)), float(max(r["hc_mm"] for r in recs))],
        "label_check_fit_vs_csv_mm": {"mean": float(diff.mean()), "mae": float(np.abs(diff).mean()),
                                      "max_abs": float(np.abs(diff).max()),
                                      "n_rel_gt_1pct": int((rel > 0.01).sum())},
        "resize_floor_mm": {"mean": float(np.nanmean(floor)), "mae": float(np.nanmean(np.abs(floor))),
                            "max_abs": float(np.nanmax(np.abs(floor)))},
        "images_per_fold": {str(f): sum(r["fold"] == f for r in recs) for f in range(a.folds)},
        "images_per_size_bin": {str(b): sum(r["size_bin"] == b for r in recs) for b in range(3)},
        "input_size": [IMG_H, IMG_W],
    }
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    np.savez_compressed(cache_path, img=np.stack(imgs), mask=np.stack(masks), files=np.array([r["file"] for r in recs]))
    (a.out / "data_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(recs)} images, {len(groups)} examinations; problems: {len(problems)}")
    print(f"Label check: fitted ellipse vs csv, mean difference {np.abs(diff).mean():.2f} mm, "
          f"largest {np.abs(diff).max():.2f} mm; {report['label_check_fit_vs_csv_mm']['n_rel_gt_1pct']} images differ by > 1%")
    print(f"Resized reference masks (error floor): bias {np.nanmean(floor):+.2f} mm, "
          f"MAE {np.nanmean(np.abs(floor)):.2f} mm")
    print("Images per fold:", report["images_per_fold"], "| per head-size bin:", report["images_per_size_bin"])
    return meta_path, cache_path


if __name__ == "__main__":
    main()
