"""
Đề tài 4 — Đo chu vi vòng đầu thai nhi kèm khoảng tin cậy 90% (HC18).
Mở file này trong VS Code và bấm ▶. Chạy lại bao nhiêu lần cũng được: bước nào xong rồi sẽ được bỏ qua.

Cần trước: tải HC18 từ https://zenodo.org/records/1327317 và bỏ 2 file vào thư mục hc18/data/
  - training_set.zip (133 MB)              -> KHÔNG cần giải nén, file này tự giải nén
  - training_set_pixel_size_and_HC.csv
  (test_set.zip không cần: ảnh test không có nhãn)

Ba bước:
  1. Chuẩn bị dữ liệu (vài phút)           -> work/data/
  2. Train 5 fold + dự đoán ngoài fold     -> work/cv/  (GPU, khoảng 1 giờ)
  3. Phân tích khoảng tin cậy               -> work/uq/hc_uq.txt
Log: logs/hc18.log.
"""
import os
import subprocess
import sys
from pathlib import Path

# ============================== CẤU HÌNH ==============================
EPOCHS = 60
BATCH_SIZE = 8      # giảm xuống 4 nếu báo "CUDA out of memory"
WORKERS = 2
# ======================================================================

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_XET="1")


def run(args, log):
    print("\n>>>", " ".join(str(x) for x in args), flush=True)
    with open(log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen([PY, "-u", *map(str, args)], cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
        return p.wait()


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    log = ROOT / "logs" / "hc18.log"
    log.parent.mkdir(exist_ok=True)
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    import shutil
    CSV = "training_set_pixel_size_and_HC.csv"
    # tìm file ở hc18/data, ở thư mục cha của hc18 hoặc trong Downloads
    places = [data, ROOT.parent, Path.home() / "Downloads"]
    if not (data / CSV).exists():
        for d in places[1:]:
            if (d / CSV).exists():
                shutil.copy2(d / CSV, data / CSV)
                print(f"Đã lấy {d / CSV}")
                break
    zp = next((d / "training_set.zip" for d in places if (d / "training_set.zip").exists()), data / "training_set.zip")
    if not (data / "training_set").exists() and zp.exists():
        import zipfile
        print(f"Giải nén {zp} ...")
        try:
            with zipfile.ZipFile(zp) as z:
                names = z.namelist()
                z.extractall(data if any(n.startswith("training_set/") for n in names) else data / "training_set")
        except zipfile.BadZipFile:
            print("File zip bị hỏng hoặc tải chưa xong (đúng phải nặng khoảng 133 MB). Tải lại rồi bấm ▶.")
            sys.exit(1)
        inner = data / "training_set" / "training_set"
        if inner.exists():                      # zip lồng thêm một tầng thư mục
            for f in inner.iterdir():
                f.replace(data / "training_set" / f.name)
            inner.rmdir()
    if not (data / "training_set").exists() or not (data / "training_set_pixel_size_and_HC.csv").exists():
        print(f"Chưa thấy dữ liệu trong {data}.\nTải từ https://zenodo.org/records/1327317 (training_set.zip và "
              f"training_set_pixel_size_and_HC.csv), bỏ vào {ROOT.parent} hoặc {data} rồi bấm ▶ lại.\n"
              f"  có training_set: {(data / 'training_set').exists()} | có file csv: {(data / CSV).exists()}")
        sys.exit(1)
    try:
        import cv2, timm, torch  # noqa: F401,E401
        print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | GPU: "
              f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG CÓ (sẽ rất chậm)'}")
    except ImportError as e:
        print(f"Thiếu thư viện: {e}. Chọn đúng Python 3.11 (có torch, timm) ở góc dưới phải VS Code.")
        sys.exit(1)
    steps = [
        [ROOT / "src" / "hc_data.py", "--data", data, "--out", ROOT / "work" / "data"],
        [ROOT / "src" / "hc_cv.py", "--data", ROOT / "work" / "data", "--work", ROOT / "work" / "cv",
         "--weights", ROOT.parent / "weights", "--epochs", EPOCHS, "--batch", BATCH_SIZE, "--workers", WORKERS],
        [ROOT / "src" / "hc_uq.py", "--pred", ROOT / "work" / "cv" / "preds_cv.npz", "--meta",
         ROOT / "work" / "data" / "hc18_meta.csv", "--out", ROOT / "work" / "uq"],
    ]
    for st in steps:
        code = run(st, log)
        if code != 0:
            print(f"\nCÓ LỖI (mã {code}) — xem log ở {log}.")
            sys.exit(code)
    print("\nXONG — kết quả ở work/uq/hc_uq.txt.")
