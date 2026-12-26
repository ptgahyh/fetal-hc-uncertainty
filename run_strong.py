"""
Ablation: train the U-Net again with HEAVY AUGMENTATION (imitates another scanner or hospital)
and compare it with the first model on HC18 and on the Barcelona images.
Question: does a model that is more robust to the shift still need local recalibration of its intervals?

About 2 to 2.5 hours on a GPU. Can be run again: finished steps are skipped.
Does not change work/cv, work/uq or work/ext; the new results are in work/cv_strong, work/uq_strong and work/ext_strong.
Summary: work/augmentation_comparison.txt.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ============================== SETTINGS ==============================
EPOCHS = 60
BATCH_SIZE = 8      # use 4 if CUDA runs out of memory
WORKERS = 2         # 4 on a fast CPU (heavy augmentation needs more CPU time)
RERUN_STANDARD = False   # True: also train the standard augmentation again (work/cv_base2, 1.5 to 2 hours more)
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
    """median relative bias (%) of each model in Barcelona, overall and by plane"""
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

    V = {"first": ("uq", "ext"), "rerun": ("uq_base2", "ext_base2"), "heavy": ("uq_strong", "ext_strong")}
    V = {k: (W / u / "hc_uq.json", W / e) for k, (u, e) in V.items()
         if (W / u / "hc_uq.json").exists() and (W / e / "ext_report.json").exists()}
    U = {k: json.loads(v[0].read_text(encoding="utf-8")) for k, v in V.items()}
    E = {k: json.loads((v[1] / "ext_report.json").read_text(encoding="utf-8")) for k, v in V.items()}
    p("COMPARISON of the augmentation variants: " + ", ".join(V) +
      "\n(first = work/cv; rerun = standard augmentation trained again, work/cv_base2;"
      " heavy = heavy augmentation, work/cv_strong)\n")
    p("== 1. HC18 (5-fold cross-validation)")
    for k in V:
        a = U[k]["accuracy"]
        p(f"  {k:7s}: MAE {a['mae_mm']:.2f} mm | bias {a['bias_mm']:+.2f} | ≤3 mm {a['within_3mm']:.0%} | by head size "
          + " / ".join(f"{v:.2f}" for v in a["mae_by_size_mm"]) + f" | no ellipse {a['n_fail_ellipse']}")
    p("== 2. Barcelona, no retraining (mean of 5 models)")
    for k in V:
        acc = E[k]["accuracy"].values()
        b = ext_bias(V[k][1])
        p(f"  {k:7s}: MAE {np.mean([v['mae'] for v in acc]):.2f} mm | Dice {np.mean([v['dice'] for v in acc]):.3f} | "
          f"relative bias {b[:, 0].mean():+.2f}% (TT {b[:, 1].mean():+.2f}%, TV {b[:, 2].mean():+.2f}%) | "
          f"spread {b[:, 3].mean():.2f}% | bias of the 5 models {b[:, 0].min():+.2f} … {b[:, 0].max():+.2f}%")
    for title, src in (("HC18", "uq"), ("TRANSFER to Barcelona (calibrated on HC18)", "transfer"),
                       ("LOCAL RECALIBRATION (30% of the Barcelona patients)", "local")):
        p(f"== 3. 90% intervals, {title}: coverage / worst group / width in mm")
        p(f"  {'design':14s} | " + " | ".join(f"{k:>17s}" for k in V))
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
    (W / "augmentation_comparison.txt").write_text("\n".join(L), encoding="utf-8")
    print(f"\nSaved {W / 'augmentation_comparison.txt'}")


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
        print("Results are missing (run run_hc18.py and run_ext.py first):\n  " + "\n  ".join(miss))
        sys.exit(1)
    zips = []
    for name in ("Trans-thalamic.zip", "Trans-ventricular.zip"):
        z = next((d / name for d in (ROOT.parent, ROOT, ROOT / "data") if (d / name).exists()), None)
        if z:
            zips.append(z)
    if not zips and not (W / "ext" / "ext_cache.npz").exists():
        print("Trans-thalamic.zip / Trans-ventricular.zip not found and no ext_cache.npz")
        sys.exit(1)
    variants = [("strong", "cv_strong", "uq_strong", "ext_strong")]
    if RERUN_STANDARD:
        variants.append(("base", "cv_base2", "uq_base2", "ext_base2"))
    for aug, cvd, uqd, exd in variants:
        (W / exd).mkdir(parents=True, exist_ok=True)
        if not (W / exd / "ext_cache.npz").exists() and (W / "ext" / "ext_cache.npz").exists():
            shutil.copy2(W / "ext" / "ext_cache.npz", W / exd / "ext_cache.npz")   # reuse the images that were read before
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
                print(f"hc_uq ({uqd}): done before, skipped")
                continue
            if st[0].name == "hc_ext.py" and (W / exd / "ext_report.json").exists():
                print(f"hc_ext ({exd}): done before, skipped")
                continue
            code = run(st, log)
            if code != 0:
                print(f"\nERROR (code {code}), see the log {log}.")
                sys.exit(code)
    compare()
    print("\nDone.")
