# Data

Put your own datasets (CSV or Excel) in this folder, then run:

```bash
python src/mafmnn.py --data data/your_dataset.csv --target "Class Column" --rates 0
```

- Missing values can be blank, `?`, `NA`, `NaN`, `null` or `-`.
- Use `--zero-missing Col1 Col2` for columns where `0` means "missing".
- `--rates 0` uses only the dataset's own missing values; other rates inject extra missing values at random.

The benchmark datasets (`iris`, `wine`, `breast_cancer`, `digits`) are built into scikit-learn and need no file.
