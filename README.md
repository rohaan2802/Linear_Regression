# Multiple Linear Regression — Six Joints to End-Effector (X, Y, Z)

Ordinary-least-squares mapping from a manipulator’s **six joint readings** (`Rev1`–`Rev5` revolute + `Pris` prismatic) to Cartesian **end-effector coordinates** `(X, Y, Z)`. Lab notebook by **Mohammad Rohaan (22I-2327)** that fits **three separate** `LinearRegression` models (one per axis), reports MSE / RMSE / R², and visualizes residuals on a dark-theme 4×3 grid. **Z is the best axis: test R² = 0.9787.**

## Table of contents

- [Problem statement / academic context](#problem-statement--academic-context)
- [Features](#features)
- [Architecture / design](#architecture--design)
- [Algorithms and data structures](#algorithms-and-data-structures)
- [File-by-file reference](#file-by-file-reference)
- [Data formats / schemas](#data-formats--schemas)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Prerequisites and install](#prerequisites-and-install)
- [How to build and run](#how-to-build-and-run)
- [Usage walkthrough](#usage-walkthrough)
- [Configuration / constants](#configuration--constants)
- [Results / metrics](#results--metrics)
- [Controls / CLI](#controls--cli)
- [Known limitations / bugs](#known-limitations--bugs)
- [How to extend](#how-to-extend)
- [Author](#author)

## Problem statement / academic context

Forward kinematics are trigonometric in joint angles. This notebook asks how far a **purely linear** model can go as a cheap surrogate: \(\hat{X} = \beta_0 + \sum_j \beta_j q_j\) (and likewise for Y, Z), with \(q = (\mathrm{Rev1},\ldots,\mathrm{Pris})\). Train and test come from Excel (`traindata1.xlsx`, `testdata1.xlsx`) — **not bundled** in this snapshot; the notebook was executed when those files sat beside it.

## Features

- Load Excel; print shapes **(3998, 9)** train, **(1002, 9)** test, column list.
- `train.describe()` and `train.corr()[['X','Y','Z']]` for joint↔pose correlations.
- Loop `for coord in ['X','Y','Z']`: `LinearRegression().fit(X_train, train[coord])`.
- Print intercepts and coefficient dicts.
- Table of first 10 test actual vs predicted triples.
- Evaluation block: MSE, RMSE (`sqrt(MSE)`), R²; declares Z best.
- `matplotlib.gridspec` 4×3 figure: actual-vs-pred, residuals, first-100 overlay, coefficient bars; saves `MLR_all_joints_XYZ.png` at 150 dpi.
- Prints learned equations.
- Discussion markdown: why Z works (Rev3/Rev5 vs elevation), why MLR fails for FK (sin/cos, coupling, structured residuals, poor extrapolation). Suggests polynomial / MLP / boosting / analytic IK.

## Architecture / design

```
traindata1.xlsx / testdata1.xlsx
        │
   features = Rev1..Rev5, Pris     targets = X, Y, Z columns
        │
   three independent OLS models (no joint multi-output estimator)
        │
   results[coord] = {model, pred, actual, mse, rmse, r2}
        │
   tables + 12-panel figure + equations
```

20 cells. No train/test split function — files are already split. No scaling (joints kept in native units: degrees-like ints and prismatic 0–14).

## Algorithms and data structures

sklearn `LinearRegression` (closed-form OLS with intercept). Multi-output would be equivalent here because axes are fitted separately with the same `X` and no shared regularization.

**Strongest linear correlations (train):**

| Joint | corr(X) | corr(Y) | corr(Z) |
|-------|---------|---------|---------|
| Rev1 | 0.261 | 0.161 | 0.187 |
| Rev2 | −0.153 | **−0.533** | −0.024 |
| Rev3 | **−0.760** | 0.099 | **−0.689** |
| Rev4 | −0.204 | **−0.807** | −0.000 |
| Rev5 | −0.005 | −0.001 | **−0.711** |
| Pris | **−0.472** | 0.086 | 0.002 |

Y is dominated by Rev4/Rev2; Z by Rev5 and Rev3; X by Rev3 and Pris. Rev1 has almost no range (mostly −12; max −4), so its coefficients are weakly identified.

## File-by-file reference

| File | Description |
|------|-------------|
| `MultipleLinearRegression_AllJoints.ipynb` | Entire lab (20 cells, executed). |
| `traindata1.xlsx` | 3998 rows × 9 cols (**referenced, not in repo snapshot**). |
| `testdata1.xlsx` | 1002 rows × 9 cols (**referenced, not in repo snapshot**). |
| `MLR_all_joints_XYZ.png` | Written by `plt.savefig` when the viz cell runs. |

## Data formats / schemas

Excel columns (exact names):

```text
Rev1, Rev2, Rev3, Rev4, Rev5, Pris, X, Y, Z
```

Train statistics (rounded as printed):

| | Rev1 | Rev2 | Rev3 | Rev4 | Rev5 | Pris | X | Y | Z |
|-|------|------|------|------|------|------|---|---|---|
| mean | −11.556 | −0.550 | −0.318 | −0.010 | 89.994 | 7.002 | 22.828 | −4.380 | 35.240 |
| std | 1.832 | 13.867 | 13.611 | 13.668 | 13.664 | 5.716 | 10.553 | 12.531 | 14.901 |
| min | −12 | −20 | −20 | −20 | 70 | 0 | −1.938 | −34.834 | −0.518 |
| max | −4 | 20 | 20 | 20 | 110 | 14 | 54.272 | 29.862 | 68.176 |

Rev2–Rev4 span −20…20; Rev5 70…110; Pris {0,7,14}-like steps (mean 7). Sample row 0: joints (−12, −20, −12, −20, 78, 7) → pose ≈ (42.47, 11.97, 53.56).

## Tech stack

- Python 3 / Jupyter
- pandas (`read_excel` → needs **openpyxl**)
- numpy, matplotlib (`gridspec`)
- sklearn `LinearRegression`, `mean_squared_error`, `r2_score`

## Project structure

```
Linear_Regression/
├── MultipleLinearRegression_AllJoints.ipynb
├── traindata1.xlsx          # required to re-run
├── testdata1.xlsx
└── MLR_all_joints_XYZ.png   # generated
```

## Prerequisites and install

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl jupyter
```

Place the two Excel files next to the notebook (or change the paths in cell 4).

## How to build and run

```bash
cd Linear_Regression
jupyter notebook MultipleLinearRegression_AllJoints.ipynb
```

Run all cells. Without the xlsx files, cell 4 raises `FileNotFoundError`.

## Usage walkthrough

1. Title cell: “All 6 Joints → X, Y, Z”, 22I-2327.
2. Load Excel; confirm 3998 / 1002.
3. Read correlation table (Rev3 vs X/Z, Rev4 vs Y, Rev5 vs Z, Pris vs X).
4. Fit three models; copy intercepts/coefs if you need the equations.
5. Sanity-check first 10 predictions (Z tracks closely; Y sample 2 actual 26.31 vs pred 20.91 is a visible miss).
6. Evaluation printout (see metrics below).
7. Inspect residual plots: non-random structure ⇒ linear misspecification.
8. Coefficient bars: Pris large negative on X (−0.87); Rev5 large negative on Z (−0.78).

## Configuration / constants

| Item | Value |
|------|-------|
| `features` | `['Rev1','Rev2','Rev3','Rev4','Rev5','Pris']` |
| Figure | `figsize=(20,16)`, background `#0f1117` |
| Palette | X `#4fc3f7`, Y `#a5d6a7`, Z `#ff8a65` |
| Overlay length | first **100** test samples |
| Savefig | `MLR_all_joints_XYZ.png`, dpi 150 |
| sklearn intercept | enabled (default) |

No `random_state` (deterministic OLS). No regularization parameter.

## Results / metrics

**Test set (n=1002), from executed cell 14:**

| Coord | MSE | RMSE | R² | Notebook verdict |
|-------|-----|------|----|------------------|
| X | **11.2929** | **3.3605** | **0.8729** | Good |
| Y | **14.1810** | **3.7658** | **0.8822** | Good |
| **Z** | **4.3125** | **2.0767** | **0.9787** | **Best** (lowest MSE, highest R²) |

Discussion cell rounds Z to MSE 4.31, R² **0.979**.

**Learned equations (cell 18):**

```text
X = 29.7374 + 0.0565×Rev1 - 0.0951×Rev2 - 0.5845×Rev3 - 0.1582×Rev4 - 0.0043×Rev5 - 0.8729×Pris
Y = -5.6235 + 0.0268×Rev1 - 0.4833×Rev2 + 0.1079×Rev3 - 0.7391×Rev4 + 0.0000×Rev5 + 0.1874×Pris
Z = 103.9744 - 0.0730×Rev1 - 0.0043×Rev2 - 0.7571×Rev3 - 0.0004×Rev4 - 0.7762×Rev5 + 0.0053×Pris
```

Y’s Rev5 coefficient prints as `0.0` (≈0). Z intercept 103.97 with large negative Rev3/Rev5 matches high Z-correlation.

## Controls / CLI

Notebook only. No sliders or CLI.

## Known limitations / bugs

- **Excel files missing** from the snapshot — notebook is not runnable as-is.
- Linear model **cannot represent FK** (stated in §9); residual plots confirm remaining structure.
- **Rev1 near-constant** → unstable/small β₁.
- Three separate models ignore X–Z correlation (train corr(X,Z)=0.522).
- No feature scaling; not a problem for OLS predictions but coefficient magnitudes are not in comparable units (Pris 0–14 vs Rev5 ~90).
- No cross-validation; single provided split.
- Empty markdown cells (1, 3, 5, 7, 9) are placeholders.

## How to extend

- `LinearRegression` multi-output or `Ridge` for collinear joints.
- Add `sin(q)`, `cos(q)` features (linear in trig — much closer to FK).
- MLP / gradient boosting as the discussion lists.
- Bundle or glob the xlsx files; fail with an explicit message if absent.
- Plot predicted vs analytic FK if DH parameters are known.

## Author

**Mohammad Rohaan** — 22I-2327 · [rohaan2802](https://github.com/rohaan2802)
