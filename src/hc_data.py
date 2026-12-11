#!/usr/bin/env python3
"""
Chuẩn bị dữ liệu HC18 (chu vi vòng đầu thai nhi trên ảnh siêu âm).

Đầu vào (giải nén từ Zenodo 10.5281/zenodo.1327317):
    data/training_set/NNN_HC.png, NNN_HC_Annotation.png  (999 cặp; NNN_2HC.png = ảnh thứ 2 của cùng lần khám)
    data/training_set_pixel_size_and_HC.csv              (filename, pixel size(mm), head circumference (mm))

Làm:
  1. Biến đường viền elip trong ảnh nhãn thành mặt nạ đặc (khớp elip lên các điểm viền).
  2. Kiểm tra nhãn: chu vi tính từ elip khớp được so với cột HC trong csv.
  3. Gom ảnh theo lần khám (số đầu tên file) và chia 5 fold theo nhóm, phân tầng theo cỡ đầu.
  4. Thu nhỏ ảnh + mặt nạ (giữ tỉ lệ, đệm viền) và lưu cache .npz để train nhanh.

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

IMG_H, IMG_W = 384, 576          # chia hết cho 32; ảnh gốc 540 x 800
EDGES_MM = (150.0, 250.0)        # nhóm cỡ đầu (~ <18 tuần, 18–27 tuần, ≥ 27 tuần)


def ramanujan(a, b):
    """Chu vi elip với bán trục a, b."""
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def ellipse_from_points(pts):
    """pts (N,2) x,y -> ((cx,cy),(w,h),angle) của cv2 (w,h = trục đầy đủ)."""
    return cv2.fitEllipse(pts.astype(np.float32).reshape(-1, 1, 2))


def ellipse_hc_px(el):
    (_, _), (w, h), _ = el
    return ramanujan(w / 2.0, h / 2.0)


def annotation_to_mask(ann):
    """Ảnh nhãn (đường viền trắng) -> (mặt nạ đặc uint8, elip)."""
    ys, xs = np.nonzero(ann > 127)
    if len(xs) < 5:
        raise ValueError("nhãn rỗng")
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
        print(f"Đã có {meta_path} và {cache_path}, bỏ qua bước chuẩn bị.")
        return meta_path, cache_path

    csv_path = a.data / "training_set_pixel_size_and_HC.csv"
    img_dir = a.data / "training_set"
    if not csv_path.exists() or not img_dir.exists():
        raise SystemExit(f"Không thấy {csv_path} hoặc {img_dir}. Tải HC18 từ https://zenodo.org/records/1327317 "
                         f"và giải nén vào {a.data}.")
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
            problems.append({"file": name, "issue": "thiếu ảnh hoặc nhãn"})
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

    # nhóm theo lần khám, chia 5 fold phân tầng theo cỡ đầu (trung bình nhóm)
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

    from hc_cv import measure       # sai số tối thiểu do thu nhỏ ảnh: đo lại trên mặt nạ nhãn đã thu nhỏ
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
    print(f"{len(recs)} ảnh, {len(groups)} lần khám; ảnh lỗi: {len(problems)}")
    print(f"Kiểm tra nhãn: chu vi từ elip khớp lại so với csv lệch trung bình {np.abs(diff).mean():.2f} mm, "
          f"lớn nhất {np.abs(diff).max():.2f} mm; {report['label_check_fit_vs_csv_mm']['n_rel_gt_1pct']} ảnh lệch > 1%")
    print(f"Đo lại trên mặt nạ nhãn sau khi thu nhỏ (sai số sàn): lệch {np.nanmean(floor):+.2f} mm, "
          f"MAE {np.nanmean(np.abs(floor)):.2f} mm")
    print("Ảnh mỗi fold:", report["images_per_fold"], "| mỗi nhóm cỡ đầu:", report["images_per_size_bin"])
    return meta_path, cache_path


if __name__ == "__main__":
    main()
