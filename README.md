# Borehole Fracture Recognition

Borehole unwrapped-image fracture detection, sinusoidal fracture parameter fitting, and JRC roughness analysis.

This is a portfolio snapshot of our team's work for the **2025 "Huawei Cup" 22nd China Postgraduate Mathematical Contest in Modeling, Problem C** (*围岩裂隙精准识别与三维模型重构*). It contains the consolidated Python pipeline for pixel-level fracture recognition, scripts for sinusoidal fracture fitting, MATLAB analysis for JRC sampling sensitivity, and representative results.

## Method overview

### Q1 — Fracture pixel detection on borehole unwrapped images

The pipeline treats fracture detection as unsupervised pixel classification:

1. **Preprocessing**: morphological removal of horizontal seams and vertical drill marks, followed by histogram equalization. Near-constant top/bottom border strips are optionally trimmed and restored after detection.
2. **Seven pixel features**: intensity, gradient magnitude, gradient direction, de-verticalized edges, local texture variance, black-hat dark ridge response, and negative-Laplacian dark-center response.
3. **PCA-based weighting**: features are standardized; principal-components loadings are aggregated into normalized per-feature weights.
4. **Fusion and thresholding**: weighted decision score minus a high-brightness suppression term, followed by an adaptive threshold (75th percentile of the decision score).
5. **Post-processing**: 3×3 elliptical morphological opening/closing and connected-component filtering (area ≥ 50 pixels).

Example on `img_1` (original, preprocessed, decision score, binary result, overlay, and score distribution):

![Q1 fracture detection overview](results/q1/analysis_img_1.png)

The full output for the ten sample images is in [`results/q1/`](results/q1/), including the binary masks (`black = fracture`) and [`summary.csv`](results/q1/summary.csv).

### Q2 — Sinusoidal fracture parameter estimation

Fracture pixels are represented by the borehole-wall model

`y(x) = R · sin(2πx / P + β) + C`

where `R` is amplitude, `P` is period, `β` is phase, and `C` is centerline position. The demo fits a sinusoid to a binary fracture mask by nonlinear least squares; the team report additionally studies constrained iterative fitting for incomplete and multi-fragment fracture point clouds. The reported mean goodness of fit on Attachment 2 is **R² = 0.659** (each fitted fracture > 0.55).

![Q2 sinusoidal fracture fitting example](figures/q2_sinusoid_fit.png)

### Q3 — JRC roughness and sampling-density sensitivity

For complex fractures, upper and lower fracture contours are extracted and resampled at a range of point counts (`N = 10, 20, …, 70`). The analysis reports JRC, contour area, processing time, and sampling-quality metrics; it examines how sampling density and contour geometry affect the estimated Joint Roughness Coefficient.

![Q3 JRC sampling sensitivity](figures/q3_jrc_sampling.png)

The MATLAB analysis script is [`matlab/q3_jrc_sampling_analysis.m`](matlab/q3_jrc_sampling_analysis.m); its inputs are the ten contour masks in [`data/q3_curves/`](data/q3_curves/), and its summary tables are in [`results/q3/`](results/q3/).

### Q4 — Multi-borehole connectivity and 3D reconstruction

The contest problem also asks for fracture connectivity across boreholes and a 3D structural model. The report discusses a geometric formulation using sinusoid parameters, plane orientation, spatial proximity, JRC similarity, and uncertainty-driven supplemental borehole planning. This snapshot does **not** include a Q4 code release.

## Repository layout

```text
.
├── data/
│   ├── q1/                       # 10 Q1 unwrapped borehole images (img_1 … img_10)
│   ├── q2/sample_mask.jpeg       # fracture mask used by the Q2 demo
│   └── q3_curves/                # 10 contour masks used by the Q3 analysis
├── src/
│   ├── q1_pca_fracture_detection.py
│   └── q2_sinusoid_fit.py
├── matlab/
│   ├── q2_sinusoid_fit.m
│   └── q3_jrc_sampling_analysis.m
├── results/
│   ├── q1/                       # masks, analysis figures, summary.csv
│   ├── q2/q2_fit_results.xlsx    # sinusoid fitting results
│   └── q3/                       # JRC sampling tables and figures
└── figures/                      # README figures
```

## Quick start

Tested with Python 3.12, NumPy 1.26.4, OpenCV 5.0.0, SciPy 1.14.0, scikit-learn 1.5.0, Matplotlib 3.9.0, and Pillow 10.3.0.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

Run the Q1 pipeline on the included sample images:

```bash
python src/q1_pca_fracture_detection.py \
  --input-dir data/q1 \
  --output-dir results/q1
```

Run the Q2 sinusoid-fit demo:

```bash
python src/q2_sinusoid_fit.py \
  --input data/q2/sample_mask.jpeg \
  --output figures/q2_fit_example.png
```

The MATLAB scripts in `matlab/` are retained from the competition analysis. They expect to be run from the repository root; the Q3 script uses relative `data/q3_curves/` paths and writes its summary outputs to the current directory.

## Notes

- Figures and metrics quoted as "reported" come from the team's contest manuscript. The released Q1 script is the consolidated working version; small changes in adaptive thresholds and post-processing can produce slightly different pixel counts from those in the manuscript.
- The original competition attachments are not all redistributed here. The ten small Q1 images, one Q2 mask, and the ten Q3 contour masks are included as sample inputs for the code in this repository.
- This repository is a research/portfolio artifact rather than a production package.

## Contact

Shiqi Wu — [GitHub](https://github.com/Sunrise-57)
