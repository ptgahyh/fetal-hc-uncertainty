# Fetal head circumference with calibrated uncertainty (HC18)

Code for measuring fetal head circumference (HC) on ultrasound images and attaching a 90% prediction interval to each measurement, trained and cross-validated on HC18 and tested on an external set.

## Data

Download HC18 from Zenodo (https://zenodo.org/records/1327317, doi:10.5281/zenodo.1327317) and put these two files in `hc18/data/`:

- `training_set.zip` (no need to unzip)
- `training_set_pixel_size_and_HC.csv`

## Setup

Python 3.11. Install the CUDA build of PyTorch from pytorch.org first, then:

```
pip install -r requirements.txt
```

## Running

| Script | What it does |
|---|---|
| `run_hc18.py` | Prepares the data, trains 5 folds, predicts out of fold and runs the interval analysis |
| `run_strong.py` | Same pipeline with heavy augmentation |
| `run_ext.py` | Applies the trained models to the external set |
| `kiem_tra_lech.py` | Checks where each dataset draws the annotation ellipse relative to the skull (CPU only) |
| `phan_tich_bai_bao/analysis.py` | Computes every number reported in the paper from the saved predictions |
| `phan_tich_bai_bao/figures.py` | Draws the paper's figures |

Core modules are in `src/`: `hc_data.py` (data preparation), `hc_cv.py` (training and cross-validation), `hc_uq.py` (prediction intervals), `hc_ext.py` (external evaluation).

Outputs go to `work/` and logs to `logs/`; neither is tracked.
