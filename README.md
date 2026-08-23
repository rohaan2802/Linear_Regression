# Linear Regression — Robot Joint to End-Effector Mapping

Multiple linear regression mapping **six robot joint variables** to Cartesian end-effector coordinates **(X, Y, Z)**.

## Overview

Lab notebook by **Mohammad Rohaan (22I-2327)** that trains separate OLS models for each spatial axis from manipulator joint readings:

| Features (inputs) | Targets (outputs) |
|-------------------|-------------------|
| `Rev1`, `Rev2`, `Rev3`, `Rev4`, `Rev5`, `Pris` | `X`, `Y`, `Z` |

Five revolute joints + one prismatic joint — a practical test of how well a **linear** model approximates **non-linear forward kinematics**.

## Notebook

| File | Description |
|------|-------------|
| `MultipleLinearRegression_AllJoints.ipynb` | Load Excel data → train MLR per axis → evaluate → visualize → interpret |

## Methodology

1. Load `traindata1.xlsx` / `testdata1.xlsx`  
2. Explore statistics and joint↔coordinate correlations  
3. Fit three `LinearRegression` models (X, Y, Z)  
4. Predict on the test set; compare first 10 samples  
5. Report **MSE**, **RMSE**, **R²**  
6. Multi-panel dark-theme visualizations  
7. Print learned equations and discuss robotics limits of MLR  

### Reported test performance (from notebook discussion)

| Coord | MSE | RMSE | R² | Notes |
|-------|-----|------|----|-------|
| X | ~11.29 | ~3.36 | ~0.873 | Good |
| Y | ~14.18 | ~3.77 | ~0.882 | Good |
| **Z** | **~4.31** | **~2.08** | **~0.979** | Best |

Z is predicted most accurately because elevation depends strongly on vertical joints (`Rev3`, `Rev5`) with a near-linear relationship.

## Why linear models are limited for robot motion

Forward kinematics use trigonometric (sin / cos) transforms. A purely linear model cannot express those mappings in general, so error grows over large joint ranges or strong axis coupling.

## Tech Stack

Python 3 · Jupyter · pandas · NumPy · Matplotlib · scikit-learn · Excel I/O (`openpyxl`)

## Getting Started

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl jupyter
```

Place `traindata1.xlsx` and `testdata1.xlsx` next to the notebook (or update paths), then:

```bash
jupyter notebook MultipleLinearRegression_AllJoints.ipynb
```

## Project Structure

```
Linear_Regression/
└── MultipleLinearRegression_AllJoints.ipynb
```

> Training/test Excel files are referenced by the notebook and may need to be supplied if not present in the repo.

## Author

**Mohammad Rohaan** — 22I-2327 · [rohaan2802](https://github.com/rohaan2802)
