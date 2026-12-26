"""
Fetal head circumference with 90% prediction intervals (HC18): data, training and first interval analysis.
Can be run again at any time: finished steps are skipped.

Needed: two files from https://zenodo.org/records/1327317 in data/ (or in the parent folder)
  - training_set.zip (133 MB), extracted by this script
  - training_set_pixel_size_and_HC.csv
  (test_set.zip is not needed: the test images have no labels)

Three steps:
  1. Prepare the data (a few minutes)       -> work/data/
  2. Train 5 folds, out-of-fold predictions -> work/cv/  (GPU, 1.5 to 2 hours)
  3. Interval analysis                      -> work/uq/hc_uq.txt
Log: logs/hc18.log.
"""
import os
import subprocess
import sys
from pathlib import Path

# ============================== SETTINGS ==============================
EPOCHS = 60
BATCH_SIZE = 8      # use 4 if CUDA runs out of memory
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
    # look for the files in data/, in the parent folder and in Downloads
    places = [data, ROOT.parent, Path.home() / "Downloads"]
    if not (data / CSV).exists():
        for d in places[1:]:
            if (d / CSV).exists():
                shutil.copy2(d / CSV, data / CSV)
                print(f"Copied {d / CSV}")
                break
    zp = next((d / "training_set.zip" for d in places if (d / "training_set.zip").exists()), data / "training_set.zip")
    if not (data / "training_set").exists() and zp.exists():
        import zipfile
        print(f"Extracting {zp} ...")
        try:
            with zipfile.ZipFile(zp) as z:
                names = z.namelist()
                z.extractall(data if any(n.startswith("training_set/") for n in names) else data / "training_set")
        except zipfile.BadZipFile:
            print("The zip file is damaged or incomplete (it should be about 133 MB). Download it again.")
            sys.exit(1)
        inner = data / "training_set" / "training_set"
        if inner.exists():                      # one more folder level inside the zip
            for f in inner.iterdir():
                f.replace(data / "training_set" / f.name)
            inner.rmdir()
    if not (data / "training_set").exists() or not (data / "training_set_pixel_size_and_HC.csv").exists():
        print(f"No data in {data}.\nDownload training_set.zip and training_set_pixel_size_and_HC.csv from "
              f"https://zenodo.org/records/1327317, put them in {ROOT.parent} or {data} and run this script again.\n"
              f"  training_set: {(data / 'training_set').exists()} | csv file: {(data / CSV).exists()}")
        sys.exit(1)
    try:
        import cv2, timm, torch  # noqa: F401,E401
        print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | GPU: "
              f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE (very slow)'}")
    except ImportError as e:
        print(f"Missing package: {e}. Install the packages in requirements.txt.")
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
            print(f"\nERROR (code {code}), see the log {log}.")
            sys.exit(code)
    print("\nDone. Results: work/uq/hc_uq.txt.")
