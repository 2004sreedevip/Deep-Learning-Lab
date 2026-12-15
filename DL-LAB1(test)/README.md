# DL-LAB1

Modular Python project created from the supplied `ML_lab2.ipynb`.

## Experiments from the notebook
- Matplotlib line, scatter, histogram and bar plots.
- Two-city daily temperature line plot.
- Iris classification with Decision Tree and 5-fold cross-validation.
- Breast Cancer classification with Logistic Regression.
- Wine classification with K-Nearest Neighbors.
- Diabetes regression with Linear Regression.

## Setup
```bash
python -m venv venv
```
Windows:
```powershell
venv\Scripts\Activate.ps1
```
Install packages:
```bash
pip install -r requirements.txt
```
Run all model experiments from the project root:
```bash
python main.py
```

`src/activations.py` is included because it is part of the requested structure.
The supplied notebook did not contain activation-function exercises, so ReLU,
sigmoid and tanh are provided as basic reusable helpers rather than notebook
experiments. The original notebook is retained as
`notebooks/lab1_exploration.ipynb`.
