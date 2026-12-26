# Calibrated Interval Estimates for Automated Fetal Head Circumference in Ultrasound

Code for training, conformal interval construction, external evaluation, skull-profile offset analysis, and figure generation for the study:

> **Calibrated interval estimates for automated fetal head circumference in ultrasound: subgroup coverage and cross-site transfer**
>
> Tran Kim Phuong, Hoang Minh Phuc, Nguyen Thanh Tam

## Datasets

Both datasets are publicly available on Zenodo under CC BY 4.0:

1. **HC18 (development, 999 annotated images from 806 exams):**
   - Download `training_set.zip` and `training_set_pixel_size_and_HC.csv` from [Zenodo (doi:10.5281/zenodo.1327317)](https://doi.org/10.5281/zenodo.1327317).
   - Place both files inside `data/` (or the parent folder of this repository).
2. **Barcelona external test set (2,112 annotated images of 996 patients across trans-thalamic and trans-ventricular planes):**
   - Download `Trans-thalamic.zip` and `Trans-ventricular.zip` from [Zenodo (doi:10.5281/zenodo.8265464)](https://doi.org/10.5281/zenodo.8265464) (Alzubaidi et al., *Data in Brief*, 2023).
   - Place both zip archives in `data/` (or the parent folder); `run_ext.py` reads directly from the zip archives without extraction.

## Environment

Python 3.11 on Windows with an NVIDIA RTX 4050 Laptop GPU (6 GB). Install CUDA-enabled PyTorch first, then the other packages. The versions on the machine used for the study are listed in `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Reproducing All Experiments and Figures

Run the scripts in order from the repository root:

1. **Prepare HC18 cache, train 5-fold exam-grouped U-Net models, and run initial UQ checks:**
   ```bash
   python run_hc18.py
   ```
2. **Run zero-shot external evaluation on the 2,112 Barcelona images:**
   ```bash
   python run_ext.py
   ```
3. **(Optional) Train the heavy-augmentation variant of Table 5 (`work/cv_strong`, `work/ext_strong`; about 2 hours on the GPU):**
   ```bash
   python run_strong.py
   ```
4. **Measure skull echo intensity profiles relative to reference and predicted ellipses (`work/lech/`; steps 1 and 2 must be finished):**
   ```bash
   python kiem_tra_lech.py
   ```
5. **Compute all manuscript statistics and generate 600-dpi PNG + vector PDF figures:**
   ```bash
   cd phan_tich_bai_bao
   python analysis.py
   python confidence_intervals.py results.json
   python figures.py results.json
   python peak_sensitivity.py ../results/skull_offset results.json
   python one_image_per_patient.py hc18 ../results
   python one_image_per_patient.py local ../results
   python one_image_per_patient.py curve ../results
   python one_image_per_patient.py peak ../results
   ```
   *(If `work/` contains multiple augmentation runs such as `cv_base2` or `cv_strong`, set `SUF=_base2` or `SUF=_strong` for `analysis.py`, `confidence_intervals.py`, `one_image_per_patient.py` and `figures.py`.)*

   *`peak_sensitivity.py` and the `peak` part of `one_image_per_patient.py` read the saved peak positions in `results/skull_offset/`. To use a new run, copy the csv files of `work/lech/` there first.*

## Repository Structure

- `src/hc_data.py`: HC18 ellipse mask generation, exam-grouped 5-fold split, and image letterboxing (`384×576`).
- `src/hc_cv.py`: ResNet34 U-Net training with spatial dropout, augmentation variants, and out-of-fold inference.
- `src/hc_uq.py`: Initial conformal prediction and error-flag evaluation on HC18.
- `src/hc_ext.py`: External dataset loader, label quality checks, and 5-model inference on Barcelona.
- `kiem_tra_lech.py`: Outward-normal intensity profile analysis across the fetal skull (`−8` to `+8 mm`).
- `phan_tich_bai_bao/analysis.py`: All interval evaluations, subgroup coverages, transfer and recalibration curves, shift-detection AUCs, and skull-offset intervals from saved predictions.
- `phan_tich_bai_bao/confidence_intervals.py`: 95% confidence intervals for accuracy and coverage (bootstrap over examinations or patients).
- `phan_tich_bai_bao/peak_sensitivity.py`: Sensitivity of the skull-peak offset to how the peak is summarized.
- `phan_tich_bai_bao/one_image_per_patient.py`: Calibration with one random image per patient or examination, and patient-level confidence intervals for the skull-peak offset (Table 4).
- `phan_tich_bai_bao/figures.py`: Figures 1–6 (`600 dpi` PNG and vector PDF). `figures_tap_chi.py` is the version used for journal submission, where series also differ by line style or marker.

## Saved Results

`results/` holds the numbers behind the manuscript, so the tables can be checked without training:

- `paper_standard.json`: main model (Tables 2–4; column "Standard" of Table 5).
- `paper_heavy_augmentation.json`, `paper_static_augmentation.json`: the other two columns of Table 5. The "Static" column comes from an early run in which every epoch repeated the same augmentation because of a data-loader error. The error is fixed in `src/hc_cv.py` (`AUG_VERSION = 2`), so the current code cannot train this variant again; only its results are given.
- `confidence_intervals.json`: 95% confidence intervals for accuracy and coverage.
- `one_image_hc18.json`, `one_image_local.json`, `one_image_curve.json`: calibration with one image per examination or patient (Sections 3.2 and 3.5).
- `one_image_peak.json`: patient-level confidence intervals of Table 4 (the intervals in `paper_standard.json` resample images).
- `skull_offset/`: skull-peak position per image, mean intensity profiles, and the sensitivity analysis of Section 3.4.

Images and trained weights are not included. The images are on Zenodo (links above); step 1 trains the networks again. GPU training is not fully deterministic, so a new run gives slightly different numbers.

## License

The code is released under the MIT License (see `LICENSE`). HC18 and the Barcelona annotations are distributed by their authors under CC BY 4.0; please cite the original datasets when using them.
