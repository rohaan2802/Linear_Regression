<div align="center">

# Multiple Linear Regression — Six Joints to End-Effector Position

**Three ordinary-least-squares models that map a manipulator’s six joint readings to end-effector X, Y and Z.**

[![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://github.com/rohaan2802/Linear_Regression)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-LinearRegression-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://github.com/rohaan2802/Linear_Regression)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://github.com/rohaan2802/Linear_Regression)
[![Repo Size](https://img.shields.io/github/repo-size/rohaan2802/Linear_Regression?style=for-the-badge)](https://github.com/rohaan2802/Linear_Regression)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

**Mohammad Rohaan** · 22I-2327

</div>

---

## Live Links

| What | Link |
|------|------|
| Repository | [https://github.com/rohaan2802/Linear_Regression](https://github.com/rohaan2802/Linear_Regression) |
| Website | [https://rohaan2802.github.io/Linear_Regression/](https://rohaan2802.github.io/Linear_Regression/) |
| Download ZIP | [https://github.com/rohaan2802/Linear_Regression/archive/refs/heads/main.zip](https://github.com/rohaan2802/Linear_Regression/archive/refs/heads/main.zip) |

---

## Table of Contents

1. [Live Links](#live-links)
2. [Overview](#overview)
3. [What's Inside](#whats-inside)
4. [The Data](#the-data)
5. [How the Models Are Fitted](#how-the-models-are-fitted)
6. [Test Results](#test-results)
7. [Learned Equations](#learned-equations)
8. [What the Residuals Show](#what-the-residuals-show)
9. [Training and Test Files](#training-and-test-files)
10. [Folder Structure](#folder-structure)
11. [How to Use This Repository](#how-to-use-this-repository)
12. [Running the Fit](#running-the-fit)
13. [Screenshots](#screenshots)
14. [License](#license)
15. [Author](#author)

---

## Overview

I fitted three ordinary-least-squares models that map a manipulator's six joint readings — five revolute joints, `Rev1` through `Rev5`, and one prismatic joint, `Pris` — to the Cartesian end-effector coordinates `X`, `Y` and `Z`.

Forward kinematics from joint angles to pose is trigonometric. This project asks a simpler question: how far can a purely linear model go as a stand-in? Each axis gets its own equation of the form

```
coord = b0 + b1*Rev1 + b2*Rev2 + b3*Rev3 + b4*Rev4 + b5*Rev5 + b6*Pris
```

I used `sklearn.linear_model.LinearRegression` for all three fits (ordinary least squares, intercept on, no feature scaling). There is no shared multi-output estimator. The train and test Excel files already come as a split — 3,998 rows and 1,002 rows, the same nine columns — so I did not call `train_test_split`.

The Excel files themselves are not stored in this repository. Names and links are in [data/README.md](data/README.md). I re-ran the fit from [src/fit_mlr.py](src/fit_mlr.py) on those files; the printed test metrics (four decimal places) and the first ten predictions match the original notebook, which is in [notebooks/multiple_linear_regression.ipynb](notebooks/multiple_linear_regression.ipynb). The raw numbers from that run are under [results/](results/).

On the 1,002-row test set, Z is the closest of the three axes (R² 0.9787, RMSE 2.0767). Y is the furthest (R² 0.8822, RMSE 3.7658). The residual plots still show structure, which is what I would expect from a linear model of a trigonometric relationship.

---

## What's Inside

| Section | Path | What's there |
|---------|------|----------------|
| Notebook | [notebooks/multiple_linear_regression.ipynb](notebooks/multiple_linear_regression.ipynb) | The cleaned walkthrough: load the two tables, print statistics and correlations, fit the three models, print metrics and equations, and plot the charts |
| Script | [src/fit_mlr.py](src/fit_mlr.py) | The same ordinary-least-squares fit, runnable from the command line. It prints the report and writes the files under `results/` |
| Data notes | [data/README.md](data/README.md) | File names, row counts, and where to get `traindata1.xlsx` and `testdata1.xlsx` (they are gitignored here) |
| Results | [results/](results/) | `metrics.csv`, `equations.txt`, `predictions_head.csv`, and the figures |
| Screenshots | [screenshots/](screenshots/) | 24 images, all 1600×1000, covering the data, the fit, the charts and the website |
| Website | [index.html](index.html) | The GitHub Pages site for this repo (raspberry and gold, dark and light) |
| Dependencies | [requirements.txt](requirements.txt) | pandas, numpy, matplotlib, scikit-learn, openpyxl |

---

## The Data

Both files have the same nine columns. The six joint columns are integers; `X`, `Y` and `Z` are floating-point.

| Column | Role | Training values I actually saw |
|--------|------|--------------------------------|
| `Rev1` | Revolute joint | Only two values: −12 (3,776 rows) and −4 (222 rows) |
| `Rev2` | Revolute joint | Six values: −20, −12, −4, 4, 12, 20 |
| `Rev3` | Revolute joint | The same six values as `Rev2` |
| `Rev4` | Revolute joint | The same six values as `Rev2` |
| `Rev5` | Revolute joint | Six values: 70, 78, 86, 94, 102, 110 |
| `Pris` | Prismatic joint | Only three values: 0 (1,332 rows), 7 (1,333) and 14 (1,333) |
| `X`, `Y`, `Z` | End-effector position | Continuous targets |

Training set: **3,998 rows × 9 columns**. Test set: **1,002 rows × 9 columns**. Neither file has missing cells.

A few things stood out when I looked at the training table:

- `Rev1` barely moves, so its coefficient is weakly identified. Every one of the 1,002 test rows has `Rev1 = -4`; the test set never uses the −12 value that dominates the training file.
- `Pris` is almost evenly split across 0, 7 and 14 in both files (the test set has 334 rows of each).
- On the training set, `Y` averages −4.38; on the test set it averages 6.74. `X` and `Z` stay closer across the split (train `X` 22.83 vs test 22.61; train `Z` 35.24 vs test 33.55).

Training-set summary (rounded):

| Column | Mean | Std | Min | Max |
|--------|-----:|----:|----:|----:|
| Rev1 | −11.5558 | 1.8323 | −12 | −4 |
| Rev2 | −0.5503 | 13.8666 | −20 | 20 |
| Rev3 | −0.3182 | 13.6105 | −20 | 20 |
| Rev4 | −0.0100 | 13.6682 | −20 | 20 |
| Rev5 | 89.9940 | 13.6635 | 70 | 110 |
| Pris | 7.0018 | 5.7158 | 0 | 14 |
| X | 22.8283 | 10.5527 | −1.9378 | 54.2720 |
| Y | −4.3798 | 12.5314 | −34.8338 | 29.8622 |
| Z | 35.2404 | 14.9007 | −0.5183 | 68.1762 |

Pearson correlations on the training set, joints against `X`, `Y` and `Z`:

| Joint | corr(X) | corr(Y) | corr(Z) |
|-------|--------:|--------:|--------:|
| Rev1 | 0.261 | 0.161 | 0.187 |
| Rev2 | −0.153 | **−0.533** | −0.024 |
| Rev3 | **−0.760** | 0.099 | **−0.689** |
| Rev4 | −0.204 | **−0.807** | 0.000 |
| Rev5 | −0.005 | −0.001 | **−0.711** |
| Pris | **−0.472** | 0.086 | 0.002 |

The strongest pairs are `Rev4` with Y (−0.807), `Rev3` with X (−0.760), `Rev5` with Z (−0.711) and `Rev3` with Z (−0.689). `Pris` is moderately tied to X (−0.472). `Rev1` is only weakly correlated with all three coordinates, which matches how little it varies.

---

## How the Models Are Fitted

The work is in [src/fit_mlr.py](src/fit_mlr.py) and in the notebook. The steps are the same in both:

1. Read `data/traindata1.xlsx` and `data/testdata1.xlsx`. If either file is missing, the script stops with a short message that points at [data/README.md](data/README.md).
2. Print the shapes, the first look at the columns, the training statistics and the joint–pose correlations.
3. For each of `X`, `Y` and `Z`, fit `LinearRegression()` on the six joint columns, predict on the test set, and compute MSE, RMSE and R².
4. Print the intercept and the six coefficients (four decimal places), the evaluation table, and the three equations.
5. Write `results/metrics.csv` (full precision), `results/equations.txt` and `results/predictions_head.csv` (the first ten test rows).

The sklearn estimator is used with its defaults for this model: the intercept is fitted, and the joints are not standardised. I did not add regularisation, polynomial terms, or a second model family. The point of the exercise is this linear baseline, not a search for a better regressor.

---

## Test Results

Test set, 1,002 rows. The four-decimal figures below are exactly what the original notebook printed, and what a fresh run of `src/fit_mlr.py` prints.

| Coord | MSE | RMSE | R² |
|-------|----:|-----:|---:|
| X | 11.2929 | 3.3605 | 0.8729 |
| Y | 14.1810 | 3.7658 | 0.8822 |
| **Z** | **4.3125** | **2.0767** | **0.9787** |

Z is the closest of the three (lowest MSE, highest R²). Y has the largest MSE. X sits in the middle on MSE and a little below Y on R².

First ten test rows, actual vs predicted (four decimal places):

| # | X actual | X pred | Y actual | Y pred | Z actual | Z pred |
|--:|--------:|-------:|--------:|-------:|--------:|-------:|
| 0 | 37.7888 | 36.5483 | 16.6470 | 18.2876 | 41.2439 | 40.6308 |
| 1 | 32.8114 | 30.4382 | 21.4774 | 19.5993 | 42.1887 | 40.6677 |
| 2 | 27.8340 | 24.3280 | **26.3078** | **20.9111** | 43.1335 | 40.7047 |
| 3 | 37.4376 | 36.5142 | 16.8034 | 18.2878 | 35.7465 | 34.4208 |
| 4 | 32.3980 | 30.4041 | 21.6615 | 19.5996 | 35.7172 | 34.4578 |
| 5 | 27.3584 | 24.2939 | 26.5196 | 20.9113 | 35.6878 | 34.4947 |
| 6 | 37.6399 | 36.4801 | 16.4262 | 18.2881 | 30.2524 | 28.2109 |
| 7 | 32.6362 | 30.3699 | 21.2174 | 19.5998 | 29.2494 | 28.2478 |
| 8 | 27.6324 | 24.2598 | 26.0087 | 20.9116 | 28.2464 | 28.2848 |
| 9 | 38.3919 | 36.4460 | 15.5227 | 18.2883 | 24.8685 | 22.0010 |

Z tracks the actual values closely on these rows. Y sample 2 is a clear miss (26.3078 against a prediction of 20.9111), which is consistent with Y being the weakest of the three fits.

The full-precision coefficients and metrics are in [results/metrics.csv](results/metrics.csv).

---

## Learned Equations

Coefficients rounded to four decimal places, as the script and the notebook print them:

```
X = 29.7374 + 0.0565×Rev1 - 0.0951×Rev2 - 0.5845×Rev3 - 0.1582×Rev4 - 0.0043×Rev5 - 0.8729×Pris
Y = -5.6235 + 0.0268×Rev1 - 0.4833×Rev2 + 0.1079×Rev3 - 0.7391×Rev4 + 0.0000×Rev5 + 0.1874×Pris
Z = 103.9744 - 0.0730×Rev1 - 0.0043×Rev2 - 0.7571×Rev3 - 0.0004×Rev4 - 0.7762×Rev5 + 0.0053×Pris
```

A few things worth pointing at:

- On X, the largest weights are `Pris` (−0.8729) and `Rev3` (−0.5845), which matches the correlations above.
- On Y, `Rev4` (−0.7391) and `Rev2` (−0.4833) dominate. Y's `Rev5` coefficient is about 0.0000306888, so it prints as `0.0000`.
- On Z, `Rev5` (−0.7762) and `Rev3` (−0.7571) dominate, and `Pris` is almost unused (0.0053), which again matches the correlations (`Pris` with Z is 0.002).

The intercepts are 29.7374, −5.6235 and 103.9744 for X, Y and Z.

---

## What the Residuals Show

The residual plots (predicted value against actual minus predicted) are in the screenshots below, one axis per image. They are not a random cloud. You can still see bands and curves, most clearly on Z, even though Z has the highest R². That is what I would expect: a straight line is a useful rough surrogate for this mapping — especially for Z — but it is not a substitute for forward kinematics.

I left the model as plain ordinary least squares. The leftover structure is part of the result, not something I tried to hide with a more flexible regressor.

---

## Training and Test Files

The two Excel files are not in this repository (they never were, and they are listed in `.gitignore`). Place them in `data/` under these exact names:

| File | Rows | Columns | Direct link |
|------|------|---------|-------------|
| `traindata1.xlsx` | 3,998 | Rev1–Rev5, Pris, X, Y, Z | [traindata1.xlsx](https://github.com/rohaan2802/Machine_Learning/raw/main/Lecture%20%2311/traindata1.xlsx) |
| `testdata1.xlsx` | 1,002 | same nine columns | [testdata1.xlsx](https://github.com/rohaan2802/Machine_Learning/raw/main/Lecture%20%2311/testdata1.xlsx) |

I used the copies from Lecture #11 of my [Machine_Learning](https://github.com/rohaan2802/Machine_Learning/tree/main/Lecture%20%2311) repository. A re-run on those files produced the same shapes, the same printed statistics, the same first ten predictions and the same four-decimal test metrics as the original notebook.

There is no GitHub Release on this repo; the working copies of the data live in that other repository.

---

## Folder Structure

```
Linear_Regression/
├── notebooks/
│   └── multiple_linear_regression.ipynb
├── src/
│   └── fit_mlr.py
├── data/
│   └── README.md              (place traindata1.xlsx and testdata1.xlsx here; gitignored)
├── results/
│   ├── metrics.csv
│   ├── equations.txt
│   ├── predictions_head.csv
│   ├── README.txt
│   └── figures/
├── screenshots/               (24 images, 1600×1000, used in this README)
├── assets/
│   ├── css/style.css
│   ├── js/main.js
│   └── favicon.svg
├── index.html
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## How to Use This Repository

1. **Browse** – this README and the [website](https://rohaan2802.github.io/Linear_Regression/) walk through the data, the fit, the numbers and the charts.
2. **Clone the repo:**
   ```bash
   git clone https://github.com/rohaan2802/Linear_Regression.git
   cd Linear_Regression
   ```
   or download the [ZIP of main](https://github.com/rohaan2802/Linear_Regression/archive/refs/heads/main.zip).
3. **Get the Excel files** – follow [data/README.md](data/README.md) and put `traindata1.xlsx` and `testdata1.xlsx` in `data/`.
4. **Run the fit** – the commands are in the next section. The script prints the full report and writes `results/`.
5. **Open the notebook** if you would rather step through the same work in Jupyter.

---

## Running the Fit

Python 3, with the packages in [requirements.txt](requirements.txt).

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/fit_mlr.py
```

**Windows:**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src\fit_mlr.py
```

That prints the training statistics, the correlations, the coefficients, the test metrics and the three equations, and writes `results/metrics.csv`, `results/equations.txt` and `results/predictions_head.csv`. Optional flags: `--data-dir` and `--results-dir`.

To walk through the same steps in Jupyter:

```bash
jupyter notebook notebooks/multiple_linear_regression.ipynb
```

---

## Screenshots

Every image is 1600×1000. Click one to open it at full size.

### 1. Repository Folder Structure

<p align="center"><img src="screenshots/01-repo-structure.png" alt="Repository folder structure" width="900"></p>

### 2. The Problem

<p align="center"><img src="screenshots/02-problem.png" alt="Six joints mapped to end-effector X, Y and Z" width="900"></p>

### 3. Training and Test Tables

<p align="center"><img src="screenshots/03-data-schema.png" alt="Training and test shapes, columns and first rows" width="900"></p>

### 4. Training Statistics

<p align="center"><img src="screenshots/04-train-statistics.png" alt="Training-set mean, standard deviation, min and max" width="900"></p>

### 5. Joint–Pose Correlations

<p align="center"><img src="screenshots/05-correlations.png" alt="Correlations of the six joints with X, Y and Z" width="900"></p>

### 6. Fitting the Three Models

<p align="center"><img src="screenshots/06-fit-code.png" alt="Python code that fits three LinearRegression models" width="900"></p>

### 7. First Ten Test Predictions

<p align="center"><img src="screenshots/07-predictions-head.png" alt="First ten actual and predicted X, Y and Z values" width="900"></p>

### 8. Test Metrics

<p align="center"><img src="screenshots/08-evaluation-metrics.png" alt="Test-set MSE, RMSE and R-squared for X, Y and Z" width="900"></p>

### 9. Learned Equations

<p align="center"><img src="screenshots/09-learned-equations.png" alt="The three learned linear equations" width="900"></p>

### 10. Actual vs Predicted — X

<p align="center"><img src="screenshots/10-actual-vs-predicted-x.png" alt="Actual versus predicted scatter plot for X" width="900"></p>

### 11. Actual vs Predicted — Y

<p align="center"><img src="screenshots/11-actual-vs-predicted-y.png" alt="Actual versus predicted scatter plot for Y" width="900"></p>

### 12. Actual vs Predicted — Z

<p align="center"><img src="screenshots/12-actual-vs-predicted-z.png" alt="Actual versus predicted scatter plot for Z" width="900"></p>

### 13. Residuals — X

<p align="center"><img src="screenshots/13-residuals-x.png" alt="Residual plot for X" width="900"></p>

### 14. Residuals — Y

<p align="center"><img src="screenshots/14-residuals-y.png" alt="Residual plot for Y" width="900"></p>

### 15. Residuals — Z

<p align="center"><img src="screenshots/15-residuals-z.png" alt="Residual plot for Z" width="900"></p>

### 16. Coefficients — X

<p align="center"><img src="screenshots/16-coefficients-x.png" alt="Bar chart of the six joint coefficients for X" width="900"></p>

### 17. Coefficients — Y

<p align="center"><img src="screenshots/17-coefficients-y.png" alt="Bar chart of the six joint coefficients for Y" width="900"></p>

### 18. Coefficients — Z

<p align="center"><img src="screenshots/18-coefficients-z.png" alt="Bar chart of the six joint coefficients for Z" width="900"></p>

### 19. Rev1 and Pris Value Counts

<p align="center"><img src="screenshots/19-joint-ranges.png" alt="Value counts for Rev1 and the prismatic joint" width="900"></p>

### 20. Website Home, Dark Theme

<p align="center"><img src="screenshots/20-website-home-dark.png" alt="Project website home, dark theme" width="900"></p>

### 21. Website Home, Light Theme

<p align="center"><img src="screenshots/21-website-home-light.png" alt="Project website home, light theme" width="900"></p>

### 22. Website on a Phone

<p align="center"><img src="screenshots/22-website-phone.png" alt="Project website on a 390-pixel-wide phone" width="900"></p>

### 23. Website — Results

<p align="center"><img src="screenshots/23-website-results.png" alt="Website results section, test metrics" width="900"></p>

### 24. Website — How to Run

<p align="center"><img src="screenshots/24-website-how-to-run.png" alt="Website how-to-run section" width="900"></p>

---

## License

The code in this repository is under the [MIT License](LICENSE), Copyright (c) 2026 Mohammad Rohaan.

---

## Author

**Mohammad Rohaan**
22I-2327

- GitHub: [@rohaan2802](https://github.com/rohaan2802)
- Email: [m.rohaanarshad@gmail.com](mailto:m.rohaanarshad@gmail.com)
