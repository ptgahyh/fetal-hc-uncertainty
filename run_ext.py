"""
Kiểm tra ngoài trên ảnh 2 bệnh viện Barcelona — mở trong VS Code và bấm ▶.
Cần: đã chạy xong run_hc18.py (có work/cv/model_fold0..4.pt) và có Trans-thalamic.zip, Trans-ventricular.zip
ở thư mục cha của hc18 (hoặc hc18, hc18\\data). KHÔNG cần giải nén. Chạy khoảng 20–30 phút (GPU).
Kết quả: work/ext/ext_report.txt.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    zips = []
    for name in ("Trans-thalamic.zip", "Trans-ventricular.zip"):
        z = next((d / name for d in (ROOT.parent, ROOT, ROOT / "data") if (d / name).exists()), None)
        if z is None:
            print(f"Không thấy {name} (tìm ở {ROOT.parent}, {ROOT}, {ROOT / 'data'})")
        else:
            zips.append(z)
    if not zips:
        sys.exit(1)
    models = ROOT / "work" / "cv"
    miss = [k for k in range(5) if not (models / f"model_fold{k}.pt").exists()]
    if miss or not (models / "preds_cv.npz").exists():
        print(f"Chưa đủ mô hình HC18 (thiếu fold {miss}) — chạy run_hc18.py trước.")
        sys.exit(1)
    log = ROOT / "logs" / "ext.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [PY, "-u", str(ROOT / "src" / "hc_ext.py"), "--zips", *map(str, zips), "--models", str(models),
           "--hc18", str(models / "preds_cv.npz"), "--meta", str(ROOT / "work" / "data" / "hc18_meta.csv"),
           "--out", str(ROOT / "work" / "ext")]
    print(">>>", " ".join(cmd), flush=True)
    with open(log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
        code = p.wait()
    if code != 0:
        print(f"\nCÓ LỖI (mã {code}) — xem log ở {log}")
        sys.exit(code)
    print("\nXONG.")
