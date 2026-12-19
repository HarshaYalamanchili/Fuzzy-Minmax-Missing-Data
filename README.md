# MA-FMNN: Missingness-Aware Fuzzy Min-Max Neural Network

A research implementation of a **Fuzzy Min-Max Neural Network (FMNN) that classifies incomplete data**: records with missing values. Instead of filling gaps with a column mean, MA-FMNN learns hyperboxes from the complete records. It fills each missing value from the **centroid of the hyperbox the record fits best**, using only the features that record actually has.

The repository also includes a full benchmarking pipeline. It compares MA-FMNN against Mean, Median and KNN imputation across three classifiers (FMNN, SVM and Random Forest) with stratified k-fold cross-validation.

## The Method

1. **Mask** the records that contain missing values (NaN).
2. **Stage 1:** train an FMNN (Simpson, 1992) on the complete records to get an initial hyperbox set.
3. For every masked record:
   - compute its membership in each hyperbox using **only the observed features**,
   - pick the hyperbox with the highest membership,
   - fill each missing feature with that hyperbox's centroid, `c = (v + w) / 2`.
4. The filled records plus the complete records form the completed dataset.
5. **Stage 2:** retrain the FMNN on the completed dataset to get the final hyperboxes.
6. **Classify** with the final hyperboxes. Test records that still have missing values are classified directly with observed-feature membership, so no test-time imputation is needed.

Membership over the observed features `O` of a record `x`, for hyperbox `j` with min point `v` and max point `w`:

```
b_j(x) = 1 / (2|O|) * Σ_{i ∈ O} [ max(0, 1 − max(0, γ·min(1, x_i − w_ji)))
                                + max(0, 1 − max(0, γ·min(1, v_ji − x_i))) ]
```

FMNN training uses Simpson's expansion, overlap test and contraction steps, with `θ` (maximum hyperbox size) and `γ` (membership sensitivity) as hyperparameters.

## Features

- **Any dataset:** CSV or Excel, any separator. Missing values can be blank, `?`, `NA`, `NaN`, `null` or `-`.
- **Automatic preprocessing:** finds the class column, drops ID-like columns, encodes text columns and scales features to [0, 1].
- **Valid fills for categorical data:** text and integer-coded columns are always filled with a real category, never a value between two categories.
- **Fallback for sparse data:** when a class has too few complete records, stage 1 is seeded with the least-incomplete records.
- **No data leakage:** every imputer is fitted on the training fold only.
- **Detailed report:** replaced values, normalised imputation RMSE, confusion matrices, per-class precision, recall and F1, and CSV exports.

## Results

5-fold stratified cross-validation accuracy (%) with missing values injected completely at random (MCAR). θ = 0.3, γ = 4.0. The best imputation method in each column is in **bold** (ties included).

**Iris** (150 records, 4 features, 3 classes)

| Classifier | Imputation | 5% | 10% | 20% |
|---|---|---|---|---|
| FMNN | Mean | 92.00 | 87.33 | 88.67 |
| FMNN | KNN (k=5) | **94.00** | **94.00** | 89.33 |
| FMNN | **MA-FMNN** | **94.00** | 92.67 | **90.67** |
| SVM | Mean | 94.67 | **94.00** | 89.33 |
| SVM | KNN (k=5) | **95.33** | **94.00** | 90.67 |
| SVM | **MA-FMNN** | **95.33** | **94.00** | **91.33** |

**Wine** (178 records, 13 features, 3 classes)

| Classifier | Imputation | 5% | 10% | 20% |
|---|---|---|---|---|
| SVM | Mean | 97.21 | **97.76** | 96.62 |
| SVM | KNN (k=5) | **98.32** | 97.75 | 96.62 |
| SVM | **MA-FMNN** | **98.32** | **97.76** | **97.19** |

**Key observations**

- With SVM, MA-FMNN imputation matched or beat every baseline at **every missing rate on Iris and Wine**.
- With FMNN on Iris at 20% missing, MA-FMNN beat mean imputation by 2 points (90.67% vs 88.67%) and built **fewer hyperboxes** (10.0 vs 15.2), giving a more compact model.
- On Breast Cancer (30 features), KNN imputation performed best. MA-FMNN needed its fallback mode there because few records stayed complete after injection. This is a known limitation for high-dimensional data.

Full results for all three classifiers and datasets are in [`results/benchmark_results.csv`](results/benchmark_results.csv).

## Project Structure

```
ma-fmnn/
├── src/
│   └── mafmnn.py               # FMNN, MA-FMNN, baselines, experiments, reports
├── data/
│   └── README.md               # where to put your own datasets
├── results/
│   └── benchmark_results.csv   # Iris, Wine and Breast Cancer benchmark
├── tests/
│   └── test_mafmnn.py          # basic correctness checks
├── requirements.txt
├── LICENSE
└── README.md
```

## How to Run

```bash
git clone https://github.com/HarshaYalamanchili/Fuzzy-Minmax-Missing-Data.git
cd Fuzzy-Minmax-Missing-Data
pip install -r requirements.txt

# Run with the SETTINGS block at the top of src/mafmnn.py (default: Iris)
python src/mafmnn.py

# Benchmark built-in datasets at 5%, 10% and 20% injected missing values
python src/mafmnn.py --data iris wine breast_cancer --rates 0.05 0.10 0.20 --out results.csv

# Your own dataset, using only its real missing values
python src/mafmnn.py --data data/your_dataset.csv --target "Class Column" --rates 0 --detail-rate 0

# Run the tests
python -m pytest tests
```

**Google Colab / Jupyter:** upload `src/mafmnn.py`, then:

```python
from mafmnn import run, run_upload
run("iris")                                   # built-in dataset
run("/content/my_data.csv", target="Outcome") # your file
run_upload()                                  # pick a file to upload and run
```

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--data` | `iris` | Built-in name(s) or CSV/Excel path(s) |
| `--target` | auto | Class column |
| `--rates` | `0.05 0.10 0.20` | Extra missing rates to inject (`0` = only the data's own) |
| `--theta` / `--gamma` | `0.3` / `4.0` | FMNN hyperbox size and membership sensitivity |
| `--classifiers` | `FMNN SVM RF` | Classifiers to run on every imputation |
| `--folds` | `5` | Cross-validation folds |
| `--zero-missing` | none | Columns where `0` means missing |
| `--no-details` | off | Print only the summary tables |

## Tech Stack

Python · NumPy · Pandas · Scikit-learn

## Reference

P. K. Simpson, "Fuzzy min-max neural networks. I. Classification," *IEEE Transactions on Neural Networks*, vol. 3, no. 5, pp. 776–786, 1992.

## Author

**Harsha Vardhan Yalamanchili**, B.Tech CSE, SRM University AP
[GitHub](https://github.com/HarshaYalamanchili) · [LinkedIn](https://www.linkedin.com/in/harsha-yalamanchili31)
