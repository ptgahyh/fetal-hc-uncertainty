"""
Vì sao mô hình (train trên HC18) đo Barcelona lớn hơn ~2%?
Giả thuyết: hai bộ dữ liệu vẽ elip ở vị trí khác nhau so với xương sọ (mép ngoài / giữa / mép trong).

Cách kiểm tra (chỉ dùng ảnh + nhãn, không cần GPU):
  Với mỗi ảnh, lấy elip nhãn, đi dọc pháp tuyến ra ngoài/vào trong từ -8 đến +8 mm và đo độ sáng.
  Xương sọ là dải sáng nhất -> đỉnh của "đường độ sáng trung bình" cho biết nhãn nằm ở đâu so với xương.
  Nếu nhãn Barcelona nằm vào trong hơn HC18 một khoảng d (mm) thì chu vi nhỏ hơn đúng 2·π·d (đường song song),
  so sánh được trực tiếp với độ lệch ~+4 mm đã đo.
Thêm: vẽ 12 ảnh ví dụ (6 HC18, 6 Barcelona) với elip nhãn (xanh) và elip mô hình fold 0 dự đoán (đỏ, chạy CPU).

Mở trong VS Code, bấm ▶ (chạy song song với việc train được, chỉ dùng CPU, vài phút).
Kết quả: work/lech/.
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
D_MM = np.arange(-8.0, 8.01, 0.25)            # + là ra ngoài elip, - là vào trong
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
    """độ sáng trung bình (chuẩn hóa z) dọc pháp tuyến của elip, theo D_MM; box = (top, bottom, left, right) vùng ảnh thật"""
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
    half = m.max() - (m.max() - m.min()) / 2           # mép trong/ngoài của dải sáng (nửa chiều cao)
    i0 = np.argmax(m)
    inner = D_MM[i0 - np.argmax(m[:i0 + 1][::-1] < half)] if (m[:i0] < half).any() else np.nan
    outer = D_MM[i0 + np.argmax(m[i0:] < half)] if (m[i0:] < half).any() else np.nan
    log(f"  {name:28s} n={len(P):4d} | đỉnh sáng (xương) ở {peak:+.2f} mm so với nhãn "
        f"[KTC95 {np.percentile(bs, 2.5):+.2f}; {np.percentile(bs, 97.5):+.2f}] | trung vị từng ảnh {np.median(pk_each):+.2f} | "
        f"dải sáng từ {inner:+.2f} đến {outer:+.2f} mm")
    return m, peak


def load_model():
    try:
        import torch
        from hc_cv import UNet
        f = W / "cv" / "model_fold0.pt"
        if not f.exists():
            return None, None
        m = UNet("", pretrained=False)
        m.load_state_dict(torch.load(f, map_location="cpu"))
        m.eval()
        return m, torch
    except Exception as e:                                     # noqa: BLE001
        log(f"(không nạp được mô hình để vẽ ví dụ: {e})")
        return None, None


def predict_mask(model, torch, img):
    x = torch.from_numpy(((img.astype(np.float32) / 255.0 - 0.45) / 0.25)[None, None])
    with torch.no_grad():
        p = torch.sigmoid(model(x)).numpy()[0, 0]
        pf = torch.sigmoid(model(torch.flip(x, dims=[3]))).numpy()[0, 0][:, ::-1]
    return (p + pf) / 2 > 0.5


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

    groups = {"HC18": [], "Barcelona": [], "Barcelona đồi thị (TT)": [], "Barcelona não thất (TV)": []}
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
            groups[f"Barcelona {'đồi thị (TT)' if r['plane'] == 'TT' else 'não thất (TV)'}"].append(pr)
            by_px.setdefault(epx, []).append(pr)
            rows.append(("Barcelona-" + r["plane"], r["file"], epx, D_MM[np.argmax(pr)]))

    log("Vị trí xương sọ so với đường elip nhãn (âm = xương nằm TRONG elip, dương = NGOÀI elip):")
    res = {k: summarise(k, v) for k, v in groups.items() if len(v) >= 10}
    if "HC18" in res and "Barcelona" in res:
        d = res["Barcelona"][1] - res["HC18"][1]
        log(f"\nChênh vị trí xương: Barcelona − HC18 = {d:+.2f} mm")
        log(f"  -> nếu chỉ do quy ước vẽ nhãn, mô hình (học kiểu HC18) đo Barcelona lệch khoảng 2·π·{d:+.2f} = "
            f"{2 * math.pi * d:+.1f} mm (đo thực tế: khoảng +4 mm)")
        for nm in ("Barcelona đồi thị (TT)", "Barcelona não thất (TV)"):
            if nm in res:
                dd = res[nm][1] - res["HC18"][1]
                log(f"  {nm}: chênh {dd:+.2f} mm -> dự kiến lệch {2 * math.pi * dd:+.1f} mm")
    # theo cỡ điểm ảnh (Barcelona)
    ks = sorted(by_px)
    if len(ks) > 3:
        allp = np.array([[k, D_MM[np.argmax(p)]] for k in ks for p in by_px[k]])
        q = np.quantile(allp[:, 0], [1 / 3, 2 / 3])
        log("\nBarcelona theo cỡ điểm ảnh (mm/điểm ảnh sau chuẩn hóa):")
        for lo, hi, nm in ((0, q[0], "nhỏ"), (q[0], q[1], "vừa"), (q[1], 9, "lớn")):
            P = [p for k in ks if lo <= k < hi for p in by_px[k]]
            if len(P) >= 10:
                summarise(f"cỡ điểm ảnh {nm} ({lo:.2f}–{min(hi, allp[:, 0].max()):.2f})", P)

    with open(OUT / "profile.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["d_mm"] + list(res))
        for j, d in enumerate(D_MM):
            w.writerow([f"{d:.2f}"] + [f"{res[k][0][j]:.4f}" for k in res])
    with open(OUT / "peak_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "file", "mm_per_px", "peak_mm"])
        w.writerows(rows)

    # ---- ảnh ví dụ
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model, torch = load_model()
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
        if model is not None:
            pe = ellipse_of(predict_mask(model, torch, im))
            if pe is not None:
                cv2.ellipse(rgb, pe, (255, 40, 40), 1)
        ys, xs = np.nonzero(gt)
        if len(xs):
            m = 20
            rgb = rgb[max(0, ys.min() - m): ys.max() + m, max(0, xs.min() - m): xs.max() + m]
        ax.imshow(rgb)
        ax.set_title(f"{ds}", fontsize=13)
        ax.axis("off")
    fig.suptitle("Xanh lá = elip nhãn | Đỏ = elip mô hình fold 0 (train trên HC18)", fontsize=15)
    plt.tight_layout()
    plt.savefig(OUT / "vi_du_elip.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, (m, pk) in res.items():
        if k in ("HC18", "Barcelona"):
            ax.plot(D_MM, m, lw=2.2, label=f"{k} (đỉnh {pk:+.2f} mm)")
        else:
            ax.plot(D_MM, m, lw=1, ls="--", label=f"{k} (đỉnh {pk:+.2f} mm)")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Khoảng cách tới đường elip nhãn (mm): âm = vào trong, dương = ra ngoài")
    ax.set_ylabel("Độ sáng trung bình (chuẩn hóa)")
    ax.legend(fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / "duong_do_sang.png", dpi=150)
    plt.close()
    (OUT / "ket_qua_lech.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nXONG — kết quả ở {OUT}. ")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                          # noqa: BLE001
        pass
    main()
