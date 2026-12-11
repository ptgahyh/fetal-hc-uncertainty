"""
Thử nghiệm: train lại U-Net với TĂNG CƯỜNG ẢNH MẠNH (mô phỏng đổi máy / đổi bệnh viện),
rồi so với mô hình cũ trên HC18 và trên ảnh Barcelona.
Câu hỏi: mô hình "chịu lệch miền" tốt hơn có hết phải hiệu chỉnh lại khoảng tin cậy ở bệnh viện mới không?

Mở file này trong VS Code và bấm ▶. Chạy khoảng 2–2,5 giờ (GPU). Chạy lại được: bước nào xong sẽ bỏ qua.
Không đụng vào kết quả cũ (work/cv, work/uq, work/ext) — kết quả mới ở work/cv_strong, work/uq_strong, work/ext_strong.
Xong: đọc work/so_sanh_aug.txt.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ============================== CẤU HÌNH ==============================
EPOCHS = 60
BATCH_SIZE = 8      # giảm xuống 4 nếu báo "CUDA out of memory"
WORKERS = 2         # tăng lên 4 nếu CPU khỏe (tăng cường mạnh tốn CPU hơn)
CHAY_LAI_BAN_CU = False   # True: train thêm bản tăng cường CŨ đã sửa lỗi (thêm ~1,5–2 giờ) để so sánh công bằng
# ======================================================================

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
W = ROOT / "work"


def run(args, log):
    print("\n>>>", " ".join(str(x) for x in args), flush=True)
    with open(log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen([PY, "-u", *map(str, args)], cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
        return p.wait()


def ext_bias(ext_dir):
    """lệch tương đối trung vị (%) của từng mô hình trên Barcelona, tổng và theo mặt cắt"""
    import numpy as np
    meta = list(csv.DictReader(open(ext_dir / "ext_meta.csv", encoding="utf-8")))
    y = np.array([float(r["hc_mm"]) for r in meta])
    pl = np.array([r["plane"] for r in meta])
    out = []
    for k in range(5):
        f = ext_dir / f"ext_preds_fold{k}.npz"
        if not f.exists():
            continue
        r = (np.load(f)["point"] - y) / y * 100
        out.append((np.nanmedian(r), np.nanmedian(r[pl == "TT"]), np.nanmedian(r[pl == "TV"]), np.nanstd(r)))
    return np.array(out)


def compare():
    import numpy as np
    L = []

    def p(s=""):
        print(s)
        L.append(s)

    V = {"cũ": ("uq", "ext"), "cũ-sửa": ("uq_base2", "ext_base2"), "mạnh": ("uq_strong", "ext_strong")}
    V = {k: (W / u / "hc_uq.json", W / e) for k, (u, e) in V.items()
         if (W / u / "hc_uq.json").exists() and (W / e / "ext_report.json").exists()}
    U = {k: json.loads(v[0].read_text(encoding="utf-8")) for k, v in V.items()}
    E = {k: json.loads((v[1] / "ext_report.json").read_text(encoding="utf-8")) for k, v in V.items()}
    p("SO SÁNH các bản tăng cường ảnh: " + ", ".join(V) +
      "\n(cũ = lần chạy đầu, tăng cường lặp lại y hệt mỗi epoch; cũ-sửa = cùng mức tăng cường cũ nhưng đã sửa lỗi;"
      " mạnh = tăng cường mạnh, đã sửa lỗi)\n")
    p("== 1. HC18 (kiểm tra chéo 5 phần)")
    for k in V:
        a = U[k]["accuracy"]
        p(f"  {k:7s}: MAE {a['mae_mm']:.2f} mm | lệch {a['bias_mm']:+.2f} | ≤3 mm {a['within_3mm']:.0%} | theo cỡ đầu "
          + " / ".join(f"{v:.2f}" for v in a["mae_by_size_mm"]) + f" | không khớp {a['n_fail_ellipse']}")
    p("== 2. Barcelona, không train lại (trung bình 5 mô hình)")
    for k in V:
        acc = E[k]["accuracy"].values()
        b = ext_bias(V[k][1])
        p(f"  {k:7s}: MAE {np.mean([v['mae'] for v in acc]):.2f} mm | Dice {np.mean([v['dice'] for v in acc]):.3f} | "
          f"lệch tương đối {b[:, 0].mean():+.2f}% (đồi thị {b[:, 1].mean():+.2f}%, não thất {b[:, 2].mean():+.2f}%) | "
          f"độ tản {b[:, 3].mean():.2f}% | lệch giữa 5 mô hình {b[:, 0].min():+.2f} … {b[:, 0].max():+.2f}%")
    for title, src in (("HC18", "uq"), ("MANG SANG Barcelona (hiệu chỉnh trên HC18)", "transfer"),
                       ("HIỆU CHỈNH LẠI (30% bệnh nhân Barcelona)", "local")):
        p(f"== 3. Khoảng 90% — {title}: độ phủ chung / nhóm kém nhất / độ rộng mm")
        p(f"  {'phương pháp':14s} | " + " | ".join(f"{k:>17s}" for k in V))
        for m in U[next(iter(V))]["intervals"]:
            cells = []
            for k in V:
                if src == "uq":
                    s_ = U[k]["intervals"].get(m)
                    cells.append(f"{s_['cov']['mean']:.2f}/{s_['worst_group']['mean']:.2f}/{s_['width']['mean']:4.1f}"
                                 if s_ else "-")
                else:
                    s_ = E[k][src].get(m)
                    cells.append(f"{s_['cov']:.2f}/{s_['worst_group']:.2f}/{s_['width']:4.1f}" if s_ else "-")
            p(f"  {m:14s} | " + " | ".join(f"{c:>17s}" for c in cells))
    (W / "so_sanh_aug.txt").write_text("\n".join(L), encoding="utf-8")
    print(f"\nĐã lưu {W / 'so_sanh_aug.txt'}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    log = ROOT / "logs" / "strong.log"
    log.parent.mkdir(exist_ok=True)
    need = [W / "data" / "hc18_cache.npz", W / "uq" / "hc_uq.json", W / "ext" / "ext_report.json"]
    miss = [str(x) for x in need if not x.exists()]
    if miss:
        print("Thiếu kết quả cũ (chạy run_hc18.py và run_ext.py trước):\n  " + "\n  ".join(miss))
        sys.exit(1)
    zips = []
    for name in ("Trans-thalamic.zip", "Trans-ventricular.zip"):
        z = next((d / name for d in (ROOT.parent, ROOT, ROOT / "data") if (d / name).exists()), None)
        if z:
            zips.append(z)
    if not zips and not (W / "ext" / "ext_cache.npz").exists():
        print("Không thấy Trans-thalamic.zip / Trans-ventricular.zip và không có ext_cache.npz")
        sys.exit(1)
    variants = [("strong", "cv_strong", "uq_strong", "ext_strong")]
    if CHAY_LAI_BAN_CU:
        variants.append(("base", "cv_base2", "uq_base2", "ext_base2"))
    for aug, cvd, uqd, exd in variants:
        (W / exd).mkdir(parents=True, exist_ok=True)
        if not (W / exd / "ext_cache.npz").exists() and (W / "ext" / "ext_cache.npz").exists():
            shutil.copy2(W / "ext" / "ext_cache.npz", W / exd / "ext_cache.npz")   # dùng lại ảnh đã đọc
        steps = [
            [ROOT / "src" / "hc_cv.py", "--data", W / "data", "--work", W / cvd, "--weights", ROOT.parent / "weights",
             "--epochs", EPOCHS, "--batch", BATCH_SIZE, "--workers", WORKERS, "--aug", aug],
            [ROOT / "src" / "hc_uq.py", "--pred", W / cvd / "preds_cv.npz", "--meta", W / "data" / "hc18_meta.csv",
             "--out", W / uqd],
            [ROOT / "src" / "hc_ext.py", "--zips", *(zips or [ROOT.parent / "Trans-thalamic.zip"]), "--models", W / cvd,
             "--hc18", W / cvd / "preds_cv.npz", "--meta", W / "data" / "hc18_meta.csv", "--out", W / exd],
        ]
        for st in steps:
            if st[0].name == "hc_uq.py" and (W / uqd / "hc_uq.json").exists():
                print(f"hc_uq ({uqd}): đã có, bỏ qua")
                continue
            if st[0].name == "hc_ext.py" and (W / exd / "ext_report.json").exists():
                print(f"hc_ext ({exd}): đã có, bỏ qua")
                continue
            code = run(st, log)
            if code != 0:
                print(f"\nCÓ LỖI (mã {code}) — xem log ở {log}.")
                sys.exit(code)
    compare()
    print("\nXONG.")
