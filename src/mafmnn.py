"""
Missingness-Aware Fuzzy Min-Max Neural Network (MA-FMNN)
for incomplete data classification.

Proposed method:
  1. Mask records that contain missing values (NaN).
  2. Train FMNN (Simpson, 1992) on the complete (unmasked) records
     -> initial hyperbox set HBS.
  3. For every masked record:
       a. compute membership in every hyperbox H in HBS using ONLY
          the observed features (missing features are skipped),
       b. pick the hyperbox with the highest membership,
       c. fill each missing feature with that hyperbox's centroid
          c_ji = (v_ji + w_ji) / 2.
  4. The filled records + complete records form the decision system.
  5. Retrain FMNN on the completed decision system -> final hyperboxes.
  6. Classify with the final hyperboxes. Test records that still have
     missing values are classified with observed-feature membership.

All features must be scaled to [0, 1] (see MinMaxScalerNaN below).


What is handled automatically:
  * CSV / Excel, any separator; missing values may be blank, "?", "NA", "NaN",
    "null", "-" ("0 = missing" columns via zero_missing)
  * class column chosen automatically if not given (text labels allowed)
  * ID-like columns ignored; rows with no class dropped; classes with 1 record dropped
  * text columns encoded, and every method fills them with a REAL category
    (mode for mean/median, nearest category for KNN and MA-FMNN)
  * integer-coded columns with <= 10 values (e.g. 0/1, 1/2) filled with valid values
  * all features scaled to [0, 1]; fallback when few records are complete
Imputation methods: Mean, Median, KNN and MA-FMNN (hyperbox-centroid filling).
Classifiers on every imputation: FMNN, SVM (RBF kernel) and Random Forest.
MA-FMNN + FMNN is the full proposed method (stage-2 FMNN, test NaNs handled by
observed-feature membership).

Output: one results table for each classifier (FMNN, SVM, RF).
"""

import numpy as np

# =====================================================================
#  SETTINGS - CHANGE ONLY THIS BLOCK
# =====================================================================
DATA_FILE = "iris"        # <- your file, e.g. "data/my_dataset.csv"
                          #    or a built-in name: "iris", "wine", "breast_cancer"
TARGET = None             # <- class column name, e.g. "Outcome"; None = find it automatically
DROP_COLUMNS = []         # columns to ignore, e.g. ["Name"]; ID columns are dropped anyway
ZERO_MEANS_MISSING = []   # columns where 0 means missing, e.g. ["Glucose", "BMI"]
MISSING_RATES = [0.05, 0.10, 0.20]  # extra missing values to add; [0] = only the file's own
DETAIL_RATE = 0.10    # missing rate for replaced values + confusion matrix; 0 = own only
THETA = 0.3               # FMNN maximum hyperbox size
GAMMA = 4.0               # FMNN membership sensitivity
KNN_K = 5                 # neighbours for KNN imputation
CLASSIFIERS = ["FMNN", "SVM", "RF"]   # classifiers run on every imputation
SVM_C = 1.0               # SVM regularisation (RBF kernel)
RF_TREES = 100            # number of trees in the random forest
FOLDS = 5                 # cross-validation folds
SHOW_ROWS = 25            # how many replaced values to print
# =====================================================================


# ---------------------------------------------------------------------
# Scaling to [0, 1] that tolerates NaN
# ---------------------------------------------------------------------
class MinMaxScalerNaN:
    def fit(self, X):
        self.min_ = np.nanmin(X, axis=0)
        rng = np.nanmax(X, axis=0) - self.min_
        self.range_ = np.where(rng == 0, 1.0, rng)
        return self

    def transform(self, X):
        Z = (X - self.min_) / self.range_
        return np.clip(Z, 0.0, 1.0)  # NaN stays NaN

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------
# Simpson's Fuzzy Min-Max Neural Network (expansion, overlap, contraction)
# with membership computed over observed features only
# ---------------------------------------------------------------------
class FuzzyMinMax:
    def __init__(self, theta=0.3, gamma=4.0):
        self.theta = theta   # maximum hyperbox size
        self.gamma = gamma   # sensitivity of membership decay

    # b_j(x) = 1/(2|O|) * sum_{i in O} [ max(0, 1 - max(0, g*min(1, x_i - w_ji)))
    #                                  + max(0, 1 - max(0, g*min(1, v_ji - x_i))) ]
    # O = set of observed (non-NaN) features of x
    def membership(self, x, V=None, W=None):
        V = self.V if V is None else V
        W = self.W if W is None else W
        obs = ~np.isnan(x)
        if not obs.any() or len(V) == 0:
            return np.zeros(len(V))
        xo, Vo, Wo, g = x[obs], V[:, obs], W[:, obs], self.gamma
        above = np.maximum(0, 1 - np.maximum(0, g * np.minimum(1, xo - Wo)))
        below = np.maximum(0, 1 - np.maximum(0, g * np.minimum(1, Vo - xo)))
        return (above + below).sum(axis=1) / (2 * obs.sum())

    def fit(self, X, y, epochs=1):
        X, y = np.asarray(X, float), np.asarray(y)
        if np.isnan(X).any():
            raise ValueError("FuzzyMinMax.fit needs complete data; impute first.")
        self.n_ = X.shape[1]
        self.V = np.empty((0, self.n_))
        self.W = np.empty((0, self.n_))
        self.C = np.empty(0, dtype=y.dtype)
        for _ in range(epochs):
            for x, c in zip(X, y):
                self._learn(x, c)
        return self

    def _learn(self, x, c):
        j = None
        same = np.where(self.C == c)[0]
        if len(same):
            m = self.membership(x, self.V[same], self.W[same])
            for k in same[np.argsort(-m)]:
                v_new = np.minimum(self.V[k], x)
                w_new = np.maximum(self.W[k], x)
                # expansion criterion: sum_i (w_i - v_i) <= n * theta
                if (w_new - v_new).sum() <= self.n_ * self.theta:
                    self.V[k], self.W[k] = v_new, w_new
                    j = k
                    break
        if j is None:  # no box can expand -> create a point hyperbox
            self.V = np.vstack([self.V, x])
            self.W = np.vstack([self.W, x])
            self.C = np.append(self.C, c)
            j = len(self.C) - 1
        self._overlap_and_contract(j)

    def _overlap_and_contract(self, j):
        for k in np.where(self.C != self.C[j])[0]:
            vj, wj, vk, wk = self.V[j], self.W[j], self.V[k], self.W[k]
            delta, dim, case = np.inf, -1, 0
            overlap = True
            for i in range(self.n_):
                if vj[i] < vk[i] < wj[i] < wk[i]:
                    d, cs = wj[i] - vk[i], 1
                elif vk[i] < vj[i] < wk[i] < wj[i]:
                    d, cs = wk[i] - vj[i], 2
                elif vj[i] < vk[i] <= wk[i] < wj[i]:
                    d, cs = min(wk[i] - vj[i], wj[i] - vk[i]), 3
                elif vk[i] < vj[i] <= wj[i] < wk[i]:
                    d, cs = min(wj[i] - vk[i], wk[i] - vj[i]), 4
                else:
                    overlap = False  # separated in this dimension
                    break
                if d < delta:
                    delta, dim, case = d, i, cs
            if not overlap:
                continue
            i = dim  # contract only along the minimum-overlap dimension
            if case == 1:
                mid = (wj[i] + vk[i]) / 2
                self.W[j, i] = self.V[k, i] = mid
            elif case == 2:
                mid = (vj[i] + wk[i]) / 2
                self.V[j, i] = self.W[k, i] = mid
            elif case == 3:
                if wk[i] - vj[i] < wj[i] - vk[i]:
                    self.V[j, i] = wk[i]
                else:
                    self.W[j, i] = vk[i]
            elif case == 4:
                if wk[i] - vj[i] < wj[i] - vk[i]:
                    self.W[k, i] = vj[i]
                else:
                    self.V[k, i] = wj[i]

    def predict(self, X):
        X = np.asarray(X, float)
        return np.array([self.C[np.argmax(self.membership(x))] for x in X])


# ---------------------------------------------------------------------
# Discrete (categorical / integer-coded) columns
# ---------------------------------------------------------------------
def column_levels(X, discrete_idx):
    """Valid values of each discrete column, taken from the observed data."""
    return {c: np.unique(X[~np.isnan(X[:, c]), c]) for c in discrete_idx}


def snap_to_levels(Z, levels, only_mask=None):
    """Move each filled value of a discrete column to the nearest valid value
    (so a filled category is always a real category, e.g. never 0.5 between A and B)."""
    Z = Z.copy()
    for c, lv in levels.items():
        if len(lv) == 0:
            continue
        rows = slice(None) if only_mask is None else only_mask[:, c]
        v = Z[rows, c]
        ok = ~np.isnan(v)
        v[ok] = lv[np.abs(v[ok][:, None] - lv[None, :]).argmin(axis=1)]
        Z[rows, c] = v
    return Z


def column_mode(x):
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    vals, cnt = np.unique(x, return_counts=True)
    return vals[cnt.argmax()]


# ---------------------------------------------------------------------
# Proposed method
# ---------------------------------------------------------------------
class MissingnessAwareFMNN:
    def __init__(self, theta=0.3, gamma=4.0, use_class_label=True,
                 min_membership=0.0, epochs=1, min_complete_per_class=10,
                 discrete_idx=(), text_idx=()):
        self.min_complete_per_class = min_complete_per_class
        self.discrete_idx = list(discrete_idx)   # columns whose fills must be valid levels
        self.text_idx = list(text_idx)           # text (categorical) columns
        self.theta = theta
        self.gamma = gamma
        self.use_class_label = use_class_label  # search only same-class boxes
        self.min_membership = min_membership    # below this -> class-mean fallback
        self.epochs = epochs

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        masked = np.isnan(X).any(axis=1)

        # fallback values (used only in edge cases)
        self.global_mean_ = np.nanmean(X, axis=0)
        self.class_mean_ = {c: np.where(np.isnan(m := np.nanmean(X[y == c], 0)),
                                        self.global_mean_, m)
                            for c in np.unique(y)}
        for c in self.text_idx:               # text columns: use the mode, not the mean
            self.global_mean_[c] = column_mode(X[:, c])
            for k in self.class_mean_:
                md = column_mode(X[y == k, c])
                self.class_mean_[k][c] = self.global_mean_[c] if np.isnan(md) else md
        self.levels_ = column_levels(X, self.discrete_idx)

        # Steps 1-2: train FMNN on unmasked (complete) records -> HBS
        X1, y1 = X[~masked], y[~masked]
        self.stage1_fallback_ = False
        if any((y1 == c).sum() < self.min_complete_per_class for c in np.unique(y)):
            # Too few complete records (high dimension / high missing rate).
            # Fallback: seed stage 1 with the least-incomplete records of each
            # class, their gaps temporarily filled with the class mean.
            self.stage1_fallback_ = True
            n_miss = np.isnan(X).sum(axis=1)
            keep = np.zeros(len(X), bool)
            for c in np.unique(y):
                idx = np.where(y == c)[0]
                k = max(self.min_complete_per_class, (y1 == c).sum())
                keep[idx[np.argsort(n_miss[idx], kind="stable")[:k]]] = True
            X1, y1 = X[keep].copy(), y[keep]
            for r in range(len(X1)):
                gaps = np.isnan(X1[r])
                X1[r, gaps] = self.class_mean_[y1[r]][gaps]
        self.stage1_ = FuzzyMinMax(self.theta, self.gamma).fit(X1, y1, self.epochs)

        # Steps 3-4: impute masked records -> complete decision system
        self.X_filled_ = self.impute(X, y)
        self.n_imputed_records_ = int(masked.sum())

        # Step 5: retrain FMNN on the completed decision system
        self.stage2_ = FuzzyMinMax(self.theta, self.gamma).fit(
            self.X_filled_, y, self.epochs)
        return self

    def impute(self, X, y=None):
        X = np.asarray(X, float)
        Xf = X.copy()
        V, W, C = self.stage1_.V, self.stage1_.W, self.stage1_.C
        for r in np.where(np.isnan(X).any(axis=1))[0]:
            x = X[r]
            miss = np.isnan(x)
            cand = np.arange(len(C))
            if y is not None and self.use_class_label:
                same = cand[C == y[r]]
                cand = same if len(same) else cand
            fallback = (self.class_mean_.get(y[r], self.global_mean_)
                        if y is not None else self.global_mean_)
            if miss.all() or len(cand) == 0:
                Xf[r, miss] = fallback[miss]
                continue
            # (a) membership on observed features only
            m = self.stage1_.membership(x, V[cand], W[cand])
            best = np.argmax(m)
            if m[best] < self.min_membership:
                Xf[r, miss] = fallback[miss]
                continue
            # (b) winning hyperbox, (c) fill with its centroid
            j = cand[best]
            centroid = (V[j] + W[j]) / 2.0
            Xf[r, miss] = centroid[miss]
        # discrete columns: nearest valid category / level
        return snap_to_levels(Xf, getattr(self, "levels_", {}), np.isnan(X))

    # Step 6: classification (NaNs in test data handled by observed-feature membership)
    def predict(self, X):
        return self.stage2_.predict(X)

    @property
    def n_hyperboxes_(self):
        return len(self.stage2_.C)


# ---------------------------------------------------------------------
# Generalised data loading (any dataset)
# ---------------------------------------------------------------------
BUILTIN = ["iris", "wine", "breast_cancer", "digits"]
MISSING_TOKENS = ["?", "", " ", "NA", "N/A", "na", "n/a", "NaN", "nan",
                  "null", "NULL", "None", "-", "missing"]


CLASS_NAMES = ["class", "target", "label", "labels", "y", "outcome", "diagnosis",
               "species", "result", "output", "category_label", "type"]


def _is_text(series):
    import pandas as pd
    num = pd.to_numeric(series, errors="coerce")
    return num.notna().sum() < 0.9 * series.notna().sum()


def _looks_like_class(series, n_rows):
    """A plausible class column: text with few values, or integers with few values."""
    import pandas as pd
    s = series.dropna()
    if len(s) == 0:
        return False
    k = s.nunique()
    if _is_text(series):
        return 2 <= k <= max(20, int(0.05 * n_rows)) and k < len(s)
    num = pd.to_numeric(s, errors="coerce").dropna()
    return 2 <= k <= 10 and np.allclose(num, np.round(num))


def choose_target(df):
    """Pick the class column when the user did not name one."""
    lower = {c.lower(): c for c in df.columns}
    for n in CLASS_NAMES:                                   # 1) a typical class name
        if n in lower and _looks_like_class(df[lower[n]], len(df)):
            return lower[n], f"its name is '{lower[n]}'"
    for c in reversed(df.columns):                          # 2) last class-like column
        if _looks_like_class(df[c], len(df)):
            why = "it is the last column" if c == df.columns[-1] else \
                  "it is the last column with a small number of distinct values"
            return c, why
    raise ValueError("Could not find a class column automatically. "
                     "Name it with --target (or target=...).")


def load_dataset(source, target=None, drop=None, zero_missing=None, verbose=True):
    """Load any dataset for classification.

    Returns X (float, NaN = missing), y (int labels), feature names, class names,
    and info = {discrete_idx, text_idx, cat_labels, target}.

    source       : built-in name (iris, wine, breast_cancer, digits) or a CSV/Excel path
    target       : class column; chosen automatically if not given
    drop         : columns to ignore; ID-like columns are also dropped automatically
    zero_missing : columns where 0 means "missing" (e.g. Glucose, BMI); "all" = every
                   numeric feature column
    """
    import pandas as pd
    say = print if verbose else (lambda *a, **k: None)

    if source.lower() in BUILTIN:
        from sklearn import datasets as skd
        ds = getattr(skd, "load_" + source.lower())()
        names = list(getattr(ds, "feature_names",
                             [f"f{i}" for i in range(ds.data.shape[1])]))
        info = dict(discrete_idx=[], text_idx=[], cat_labels={}, target="target")
        return (ds.data.astype(float), np.asarray(ds.target), names,
                [str(c) for c in ds.target_names], info)

    import os
    if not os.path.exists(source):
        # forgiving: try the name with a file ending added, and in Colab's /content folder
        tries = [source + ext for ext in (".csv", ".xlsx", ".xls", ".txt", ".data")]
        tries += [os.path.join("/content", t) for t in [source] + tries]
        for t in tries:
            if os.path.exists(t):
                print(f"Using file '{t}'")
                source = t
                break
    if not os.path.exists(source):
        folder = os.path.dirname(source) or "."
        found = sorted(f for f in (os.listdir(folder) if os.path.isdir(folder) else [])
                       if f.lower().endswith((".csv", ".xlsx", ".xls", ".txt", ".data")))
        raise FileNotFoundError(
            f"File '{source}' not found. "
            + (f"Data files in '{folder}': {found}. Use one of these names."
               if found else f"No data files in '{folder}'. Upload your file first "
               "(Colab: folder icon on the left, or run_upload()).")
            + f" Built-in datasets: {BUILTIN}")

    if source.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(source, na_values=MISSING_TOKENS)
    else:  # csv / txt / data; separator auto-detected
        df = pd.read_csv(source, sep=None, engine="python",
                         na_values=MISSING_TOKENS, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:                                   # strip spaces in text cells
        if df[c].dtype == object:
            df[c] = df[c].astype("string").str.strip().replace("", pd.NA).astype(object)
            df.loc[df[c].isin(MISSING_TOKENS), c] = np.nan
    if drop:
        df = df.drop(columns=drop)

    # ---- class column ----
    if target:
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found. "
                             f"Columns: {list(df.columns)}")
        if not _looks_like_class(df[target], len(df)):
            nu = df[target].nunique()
            raise ValueError(f"'{target}' has {nu} different values; it looks like a "
                             f"number to predict (regression), not a class. "
                             f"FMNN is a classifier: pick a column with a few classes.")
    else:
        target, why = choose_target(df)
        say(f"Class column chosen automatically: '{target}' ({why}). "
            f"Use --target to change it.")

    n0 = len(df)
    df = df[df[target].notna()]                            # rows without a label
    if len(df) < n0:
        say(f"Dropped {n0 - len(df)} rows with a missing class value.")
    lab = df[target].astype(str).str.strip()
    counts = lab.value_counts()
    rare = counts[counts < 2].index
    if len(rare):
        say(f"Dropped classes with fewer than 2 records: {list(rare)}")
        df, lab = df[~lab.isin(rare)], lab[~lab.isin(rare)]
    y_codes, classes = pd.factorize(lab, sort=True)
    feats = df.drop(columns=[target])

    # ---- ID-like columns (one different value per row) ----
    for c in list(feats.columns):
        s = feats[c].dropna()
        if len(s) == len(feats) and s.nunique() == len(s):
            num = pd.to_numeric(s, errors="coerce")
            is_id = _is_text(feats[c]) or "id" in c.lower() or (
                num.notna().all() and np.allclose(num, np.round(num))
                and (num.is_monotonic_increasing or num.is_monotonic_decreasing))
            if is_id:
                say(f"Ignoring ID-like column '{c}' (a different value in every row).")
                feats = feats.drop(columns=[c])

    # ---- encode features ----
    cols, names, text_idx, discrete_idx, cat_labels = [], [], [], [], {}
    for c in feats.columns:
        if _is_text(feats[c]):
            codes, uniq = pd.factorize(feats[c], sort=True)
            col = codes.astype(float)
            col[codes < 0] = np.nan
            if np.isnan(col).all():
                continue
            j = len(cols)
            text_idx.append(j); discrete_idx.append(j)
            cat_labels[j] = [str(u) for u in uniq]
        else:
            col = pd.to_numeric(feats[c], errors="coerce").astype(float).to_numpy(copy=True)
            if zero_missing and (zero_missing == "all" or c in zero_missing):
                col[col == 0] = np.nan
            if np.isnan(col).all():
                continue
            obs = col[~np.isnan(col)]
            j = len(cols)
            if np.allclose(obs, np.round(obs)) and len(np.unique(obs)) <= 10:
                discrete_idx.append(j)                     # e.g. 0/1 or 1/2 coded features
        cols.append(col); names.append(c)
    if not cols:
        raise ValueError("No usable feature columns.")
    X = np.column_stack(cols)
    info = dict(discrete_idx=discrete_idx, text_idx=text_idx,
                cat_labels=cat_labels, target=target)
    return X, y_codes, names, [str(c) for c in classes], info


def inject_mcar(X, rate, rng):
    """Remove `rate` fraction of the OBSERVED values completely at random,
    keeping at least one observed value per record."""
    X = X.copy()
    if rate <= 0:
        return X
    mask = (rng.random(X.shape) < rate) & ~np.isnan(X)
    for r in np.where((mask | np.isnan(X)).all(axis=1))[0]:
        obs = np.where(~np.isnan(X[r]))[0]
        if len(obs):
            mask[r, rng.choice(obs)] = False
    X[mask] = np.nan
    return X


# ---------------------------------------------------------------------
# Baseline imputation methods
# ---------------------------------------------------------------------
class SimpleImputerNaN:
    """Fill each missing value with the column mean or median of the TRAINING data.
    Text (categorical) columns use the most frequent category (mode) instead."""
    def __init__(self, strategy="mean", discrete_idx=(), text_idx=()):
        self.strategy = strategy
        self.discrete_idx, self.text_idx = list(discrete_idx), list(text_idx)

    def fit(self, X):
        stat = np.nanmean if self.strategy == "mean" else np.nanmedian
        self.fill_ = stat(X, axis=0)
        for c in self.text_idx:
            self.fill_[c] = column_mode(X[:, c])
        self.fill_ = np.nan_to_num(self.fill_, nan=0.5)
        self.levels_ = column_levels(X, self.discrete_idx)
        return self

    def transform(self, X):
        return snap_to_levels(np.where(np.isnan(X), self.fill_, X),
                              self.levels_, np.isnan(X))


class KNNImputerNaN:
    """Fill each missing value with the average of that feature over the k nearest
    training records (distance computed on the features both records have)."""
    def __init__(self, k=5, discrete_idx=(), text_idx=()):
        self.k = k
        self.discrete_idx = list(discrete_idx)

    def fit(self, X):
        from sklearn.impute import KNNImputer
        try:
            self.imp_ = KNNImputer(n_neighbors=self.k, keep_empty_features=True)
        except TypeError:                      # older scikit-learn
            self.imp_ = KNNImputer(n_neighbors=self.k)
        self.imp_.fit(X)
        self.backup_ = np.nan_to_num(np.nanmean(X, axis=0), nan=0.5)
        self.levels_ = column_levels(X, self.discrete_idx)
        return self

    def transform(self, X):
        Z = self.imp_.transform(X)
        Z = np.where(np.isnan(Z), self.backup_, Z)
        return snap_to_levels(Z, self.levels_, np.isnan(X))


def make_baselines(knn_k=5, discrete_idx=(), text_idx=()):
    """name -> factory returning a fresh imputer"""
    kw = dict(discrete_idx=discrete_idx, text_idx=text_idx)
    return {"Mean": lambda: SimpleImputerNaN("mean", **kw),
            "Median": lambda: SimpleImputerNaN("median", **kw),
            f"KNN(k={knn_k})": lambda: KNNImputerNaN(knn_k, **kw)}


PROPOSED = "MA-FMNN"
CLASSIFIER_CHOICES = ["FMNN", "SVM", "RF"]
DEFAULT_CLASSIFIERS = ("FMNN", "SVM", "RF")


def make_classifier(name, theta, gamma, seed=0, svm_c=1.0, rf_trees=100):
    """FMNN = Simpson's fuzzy min-max; SVM = RBF-kernel SVM; RF = random forest."""
    if name == "FMNN":
        return FuzzyMinMax(theta, gamma)
    if name == "SVM":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", C=svm_c, gamma="scale", random_state=seed)
    if name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=rf_trees, random_state=seed, n_jobs=-1)
    raise ValueError(f"Unknown classifier '{name}'. Choose from {CLASSIFIER_CHOICES}")


def fit_predict_all(Xtr, ytr, Xte, theta, gamma, knn_k, discrete_idx=(), text_idx=(),
                    classifiers=DEFAULT_CLASSIFIERS, seed=0, svm_c=1.0, rf_trees=100):
    """Every imputation method x every classifier.
    Imputers are fitted on the training fold only (no test leakage).
    Returns {"<imputation> + <classifier>": (predictions, n_hyperboxes or None, fallback)}."""
    out = {}
    # ---- 1) impute train and test with every method ----
    filled = {}
    for name, make in make_baselines(knn_k, discrete_idx, text_idx).items():
        imp = make().fit(Xtr)
        filled[name] = (imp.transform(Xtr), imp.transform(Xte))
    model = MissingnessAwareFMNN(theta, gamma, discrete_idx=discrete_idx,
                                 text_idx=text_idx).fit(Xtr, ytr)
    # training records: filled from same-class hyperboxes (labels are known);
    # test records: filled from the best hyperbox of ANY class (labels unknown)
    filled[PROPOSED] = (model.X_filled_, model.impute(Xte, y=None))

    # ---- 2) train every classifier on every imputed dataset ----
    for imp_name, (Ftr, Fte) in filled.items():
        for clf_name in classifiers:
            key = f"{imp_name} + {clf_name}"
            if imp_name == PROPOSED and clf_name == "FMNN":
                # the full proposed method: stage-2 FMNN, test NaNs handled by
                # observed-feature membership (no test imputation needed)
                out[key] = (model.predict(Xte), model.n_hyperboxes_,
                            model.stage1_fallback_)
                continue
            clf = make_classifier(clf_name, theta, gamma, seed, svm_c, rf_trees)
            clf.fit(Ftr, ytr)
            boxes = len(clf.C) if clf_name == "FMNN" else None
            out[key] = (clf.predict(Fte), boxes,
                        model.stage1_fallback_ if imp_name == PROPOSED else False)
    return out


def split_key(key):
    imp, clf = key.rsplit(" + ", 1)
    return imp, clf


# ---------------------------------------------------------------------
# Experiment: k-fold CV, every imputation x every classifier
# ---------------------------------------------------------------------
def run_experiment(X, y, rates, theta=0.3, gamma=4.0, folds=5, seed=0, knn_k=5,
                   discrete_idx=(), text_idx=(), classifiers=DEFAULT_CLASSIFIERS,
                   svm_c=1.0, rf_trees=100):
    from sklearn.model_selection import StratifiedKFold

    folds = max(2, min(folds, np.bincount(y).min()))
    rows = []
    for rate in rates:
        acc, hb, miss, fb = {}, {}, [], False
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            rng = np.random.default_rng(seed + fold)
            Xtr = inject_mcar(X[tr], rate, rng)
            Xte = inject_mcar(X[te], rate, rng)
            ytr, yte = y[tr], y[te]
            miss.append(np.isnan(Xtr).mean())

            sc = MinMaxScalerNaN().fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
            order = rng.permutation(len(Xtr))  # FMNN depends on order
            Xtr, ytr = Xtr[order], ytr[order]

            res = fit_predict_all(Xtr, ytr, Xte, theta, gamma, knn_k, discrete_idx,
                                  text_idx, classifiers, seed, svm_c, rf_trees)
            for name, (pred, nb, f) in res.items():
                acc.setdefault(name, []).append((pred == yte).mean())
                if nb is not None:
                    hb.setdefault(name, []).append(nb)
                fb |= bool(f)

        row = dict(rate=rate, actual_missing=np.mean(miss), fallback=fb)
        for name in acc:
            row[name] = np.mean(acc[name]) * 100
            row[name + " std"] = np.std(acc[name]) * 100
            if name in hb:
                row[name + " boxes"] = np.mean(hb[name])
        rows.append(row)
    return rows, folds, list(acc)


def print_summary(rows, methods, k):
    """One separate table per classifier (FMNN, SVM, RF, ...):
    rows = imputation methods, columns = injected missing rates."""
    imps = list(dict.fromkeys(split_key(m)[0] for m in methods))
    clfs = list(dict.fromkeys(split_key(m)[1] for m in methods))
    w0, w, SD = max(12, max(len(i) for i in imps) + 2), 17, " std"

    for c in clfs:                                   # one table per classifier
        print("\n" + "=" * (w0 + w * len(rows)))
        print(f"{c}: {k}-fold CV accuracy (%), mean ± std")
        print("* = best imputation at that missing rate (ties all marked)")
        head1 = "".join(("%.0f%% injected" % (r["rate"] * 100)).rjust(w) for r in rows)
        head2 = "".join(("%.1f%%" % (r["actual_missing"] * 100)).rjust(w) for r in rows)
        print("Imputation".ljust(w0) + head1)
        print("(total missing)".ljust(w0) + head2)
        best = [max(r[f"{i} + {c}"] for i in imps) for r in rows]
        for i in imps:
            m = f"{i} + {c}"
            cells = ""
            for r, b in zip(rows, best):
                txt = f"{r[m]:.2f} ± {r[m + SD]:.1f}" + ("*" if r[m] >= b - 1e-9 else " ")
                cells += txt.rjust(w)
            print(i.ljust(w0) + cells)

    fm = [m for m in methods if m.endswith(" + FMNN")]
    if fm:
        print("\nAverage number of hyperboxes (FMNN classifier)")
        print(f"{'Injected':>9}" + "".join(f"{split_key(m)[0]:>{w}}" for m in fm))
        for r in rows:
            print(f"{r['rate']:>9.0%}" + "".join(
                f"{r.get(m + ' boxes', float('nan')):>{w}.1f}" for m in fm))


# ---------------------------------------------------------------------
# Detailed report: replaced values, accuracy, confusion matrix
# ---------------------------------------------------------------------
def print_confusion(cm, classes, title):
    w = max(8, max(len(c) for c in classes) + 2)
    print(f"\n{title}  (rows = actual, columns = predicted)")
    print(" " * w + "".join(f"{c:>{w}}" for c in classes))
    for c, row in zip(classes, cm):
        print(f"{c:>{w}}" + "".join(f"{v:>{w}}" for v in row))


def per_class_report(cm, classes):
    print(f"{'class':>14}{'precision':>11}{'recall':>9}{'F1':>8}{'support':>9}")
    f1s = []
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i].sum() if cm[i].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        print(f"{c:>14}{prec:>11.3f}{rec:>9.3f}{f1:>8.3f}{cm[i].sum():>9}")
    return float(np.mean(f1s))


def detailed_report(X, y, names, classes, rate, theta=0.3, gamma=4.0,
                    folds=5, seed=0, show=25, save_prefix=None, knn_k=5, info=None,
                    classifiers=DEFAULT_CLASSIFIERS, svm_c=1.0, rf_trees=100):
    """1) Impute the whole dataset with every method and list the replaced values.
       2) k-fold out-of-fold predictions -> accuracy + confusion matrix for every
          imputation x classifier combination."""
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import confusion_matrix, accuracy_score

    info = info or {}
    d_idx, t_idx = info.get("discrete_idx", []), info.get("text_idx", [])
    cat_labels = info.get("cat_labels", {})          # text column -> list of labels

    def decode(c, v):                                 # code -> category name
        if c in cat_labels and not np.isnan(v):
            lab = cat_labels[c]
            return lab[int(np.clip(round(v), 0, len(lab) - 1))]
        return v

    rng = np.random.default_rng(seed)
    X_true = X.copy()                       # values before injection
    Xm = inject_mcar(X, rate, rng)          # data with missing values
    order = rng.permutation(len(Xm))

    # ---------- 1) replaced values ----------
    sc = MinMaxScalerNaN().fit(Xm)
    Z = sc.transform(Xm)
    unscale = lambda A: A * sc.range_ + sc.min_          # back to original units

    filled = {}
    model = MissingnessAwareFMNN(theta, gamma, discrete_idx=d_idx,
                                 text_idx=t_idx).fit(Z[order], y[order])
    Zf = np.empty_like(Z)
    Zf[order] = model.X_filled_
    filled[PROPOSED] = unscale(Zf)
    for name, make in make_baselines(knn_k, d_idx, t_idx).items():
        filled[name] = unscale(make().fit(Z).transform(Z))

    col = {m: m.split("(")[0].lower().replace("-", "_") + "_value" for m in filled}
    miss_r, miss_c = np.where(np.isnan(Xm))
    tab = pd.DataFrame({"record": miss_r,
                        "feature": [names[c] for c in miss_c],
                        "class": [classes[y[r]] for r in miss_r],
                        **{col[m]: [decode(c, v) for c, v in
                                    zip(miss_c, filled[m][miss_r, miss_c])]
                           for m in filled}})

    print(f"\n--- Replaced values ({rate:.0%} injected, "
          f"{len(tab)} values in {tab['record'].nunique() if len(tab) else 0} records) ---")
    if len(tab):
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            head = tab.head(show)
            fmt = lambda v: round(v, 3) if isinstance(v, float) else v
            head = head.map(fmt) if hasattr(head, "map") else head.applymap(fmt)
            print(head.to_string(index=False))
        if len(tab) > show:
            print(f"... {len(tab) - show} more rows (see the saved CSV)")

        known = ~np.isnan(X_true[miss_r, miss_c])
        if known.any():
            span = np.nanmax(X_true, 0) - np.nanmin(X_true, 0)
            span = np.where(span == 0, 1.0, span)[miss_c[known]]
            truth = X_true[miss_r, miss_c][known]
            print("\nImputation error (normalised RMSE, lower is better):")
            for m in filled:
                err = (filled[m][miss_r, miss_c][known] - truth) / span
                print(f"  {m:<12}{np.sqrt(np.mean(err ** 2)):.4f}")

        r0 = int(tab["record"].iloc[0])
        show_row = lambda row: "[" + ", ".join(
            "?" if np.isnan(v) else (str(decode(c, v)) if c in cat_labels else f"{v:.4g}")
            for c, v in enumerate(row)) + "]"
        print(f"\nExample, record {r0} ({classes[y[r0]]}):  columns = {names}")
        print(f"  {'with missing':<14}:", show_row(Xm[r0]))
        for m in filled:
            print(f"  {m + ' fill':<14}:", show_row(filled[m][r0]))

    # ---------- 2) accuracy + confusion matrix (out-of-fold) ----------
    k = max(2, min(folds, np.bincount(y).min()))
    preds = {}
    for fold, (tr, te) in enumerate(StratifiedKFold(k, shuffle=True,
                                                    random_state=seed).split(Xm, y)):
        r2 = np.random.default_rng(seed + fold)
        s2 = MinMaxScalerNaN().fit(Xm[tr])
        Xtr, Xte = s2.transform(Xm[tr]), s2.transform(Xm[te])
        o = r2.permutation(len(tr))
        for name, (pred, _, _) in fit_predict_all(Xtr[o], y[tr][o], Xte, theta, gamma,
                                                  knn_k, d_idx, t_idx, classifiers,
                                                  seed, svm_c, rf_trees).items():
            preds.setdefault(name, np.empty_like(y))[te] = pred

    labels = np.arange(len(classes))
    summary = []
    for name, pred in preds.items():
        cm = confusion_matrix(y, pred, labels=labels)
        acc = accuracy_score(y, pred)
        print(f"\n=== {name}: accuracy = {acc * 100:.2f}% "
              f"({(pred == y).sum()}/{len(y)} correct, {k}-fold out-of-fold) ===")
        print_confusion(cm, classes, "Confusion matrix")
        print()
        f1 = per_class_report(cm, classes)
        summary.append((name, acc * 100, f1))

    # ---------- comparison: one separate table per classifier ----------
    res = {name: (acc, f1) for name, acc, f1 in summary}
    imps = list(dict.fromkeys(split_key(n)[0] for n in res))
    clfs = list(dict.fromkeys(split_key(n)[1] for n in res))
    w0 = max(12, max(len(i) for i in imps) + 2)
    for c in clfs:
        print(f"\n--- {c} at {rate:.0%} injected missing ({k}-fold out-of-fold) ---")
        print(f"{'Imputation':<{w0}}{'Accuracy %':>12}{'Macro F1':>12}")
        top = max(res[f"{i} + {c}"][0] for i in imps)
        for i in imps:
            a, f1 = res[f"{i} + {c}"]
            print(f"{i:<{w0}}{a:>12.2f}{f1:>12.3f}" + ("  *" if a >= top - 1e-9 else ""))
    best = max(res, key=lambda n: res[n][0])
    print(f"\nBest combination: {best} ({res[best][0]:.2f}%)")

    if save_prefix:
        tab.to_csv(f"{save_prefix}_replaced_values.csv", index=False, float_format="%.4f")
        full = pd.DataFrame(filled[PROPOSED], columns=names).round(4).astype(object)
        for c in cat_labels:
            full.iloc[:, c] = [decode(c, v) for v in filled[PROPOSED][:, c]]
        full.assign(**{"class": [classes[i] for i in y]}).to_csv(
            f"{save_prefix}_imputed_dataset.csv", index=False)
        print(f"\nSaved {save_prefix}_replaced_values.csv (all methods) and "
              f"{save_prefix}_imputed_dataset.csv (MA-FMNN)")
    return tab, summary


def main(argv=None):
    """Run from a terminal (python src/mafmnn.py --data iris) or from a
    notebook / Colab cell: main()  or  main(["--data", "wine"])."""
    import argparse
    p = argparse.ArgumentParser(
        description="Missingness-Aware Fuzzy Min-Max NN for incomplete data")
    p.add_argument("--data", nargs="+", default=["iris"],
                   help="built-in name(s) (iris wine breast_cancer digits) "
                        "and/or CSV/Excel file path(s)")
    p.add_argument("--target", help="class column name in the file (default: last column)")
    p.add_argument("--drop", nargs="*", default=None, help="columns to ignore, e.g. ID")
    p.add_argument("--zero-missing", nargs="*", default=None,
                   help="columns where 0 means missing (e.g. Glucose BMI), or 'all'")
    p.add_argument("--rates", nargs="+", type=float, default=[0.05, 0.10, 0.20],
                   help="extra missing rates to inject; use 0 for the data's "
                        "own missing values only")
    p.add_argument("--theta", type=float, default=0.3)
    p.add_argument("--gamma", type=float, default=4.0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--knn-k", type=int, default=5, help="neighbours for KNN imputation")
    p.add_argument("--classifiers", nargs="+", default=["FMNN", "SVM", "RF"],
                   help="classifiers to use on every imputation: FMNN SVM RF")
    p.add_argument("--svm-c", type=float, default=1.0, help="SVM regularisation C")
    p.add_argument("--rf-trees", type=int, default=100, help="number of trees in RF")
    p.add_argument("--out", help="save results to this CSV file")
    p.add_argument("--detail-rate", type=float, default=0.10,
                   help="missing rate used for the detailed report "
                        "(replaced values, accuracy, confusion matrix)")
    p.add_argument("--show", type=int, default=25,
                   help="number of replaced values to print")
    p.add_argument("--no-details", action="store_true",
                   help="only print the summary table")
    # parse_known_args ignores the extra '-f kernel.json' that Colab/Jupyter add
    a, _ = p.parse_known_args(argv)
    a.classifiers = [c.upper() for c in a.classifiers]
    for c in a.classifiers:
        if c not in CLASSIFIER_CHOICES:
            raise ValueError(f"Unknown classifier '{c}'. Choose from {CLASSIFIER_CHOICES}")

    all_rows = []
    for src in a.data:
        print(f"\n=== {src} ===")
        zm = a.zero_missing
        if zm is not None and (zm == [] or zm == ["all"]):
            zm = "all"
        X, y, names, classes, info = load_dataset(src, a.target, a.drop, zm)
        own = np.isnan(X).mean()
        inc = np.isnan(X).any(axis=1).mean()
        if info["text_idx"]:
            print("Text columns (filled with valid categories): "
                  + ", ".join(names[i] for i in info["text_idx"]))
        print(f"class column: '{info['target']}' -> {classes}")
        print(f"{X.shape[0]} records, {X.shape[1]} features, {len(classes)} classes "
              f"| already missing: {own:.1%} of values, {inc:.1%} of records")
        print(f"theta={a.theta}, gamma={a.gamma}, KNN k={a.knn_k}, "
              f"classifiers={a.classifiers} (SVM C={a.svm_c}, RF trees={a.rf_trees})")

        rows, k, methods = run_experiment(X, y, a.rates, a.theta, a.gamma, a.folds,
                                          a.seed, a.knn_k, info["discrete_idx"],
                                          info["text_idx"], a.classifiers,
                                          a.svm_c, a.rf_trees)
        print_summary(rows, methods, k)
        all_rows += [dict(dataset=src, **r) for r in rows]
        if any(r["fallback"] for r in rows):
            print("(fallback) too few complete records per class; MA-FMNN stage 1 "
                  "was seeded with the least-incomplete records")

        if not a.no_details:
            import os
            prefix = os.path.splitext(os.path.basename(src))[0]
            detailed_report(X, y, names, classes, a.detail_rate, a.theta, a.gamma,
                            a.folds, a.seed, a.show, save_prefix=prefix, knn_k=a.knn_k,
                            info=info, classifiers=a.classifiers, svm_c=a.svm_c,
                            rf_trees=a.rf_trees)

    if a.out:
        import pandas as pd
        pd.DataFrame(all_rows).round(4).to_csv(a.out, index=False)
        print(f"\nResults saved to {a.out}")


def run(data="iris", target=None, **options):
    """Easy call for Colab / Jupyter, e.g.
         run("/content/mydata.csv")
         run("/content/diabetes.csv", target="Outcome", zero_missing=["Glucose", "BMI"])
         run("/content/hepatitis.csv", rates=[0], detail_rate=0)
    Any command-line option can be given as a keyword (dashes -> underscores)."""
    argv = ["--data"] + ([data] if isinstance(data, str) else list(data))
    if target:
        argv += ["--target", target]
    for k, v in options.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v is False or v is None:
            continue
        elif isinstance(v, (list, tuple)):
            argv += [flag] + [str(x) for x in v]
        else:
            argv += [flag, str(v)]
    main(argv)


def run_upload(target=None, **options):
    """Colab only: opens a file picker, uploads the file and runs everything on it."""
    from google.colab import files
    uploaded = files.upload()
    if not uploaded:
        print("No file uploaded.")
        return
    for name in uploaded:
        run(name, target, **options)


def run_settings():
    """Run with the values in the SETTINGS block at the top of this file."""
    run(DATA_FILE, TARGET, drop=DROP_COLUMNS or None,
        zero_missing=ZERO_MEANS_MISSING or None, rates=MISSING_RATES,
        detail_rate=DETAIL_RATE, theta=THETA, gamma=GAMMA, knn_k=KNN_K,
        folds=FOLDS, show=SHOW_ROWS, classifiers=CLASSIFIERS, svm_c=SVM_C,
        rf_trees=RF_TREES)


if __name__ == "__main__":
    import sys
    # command-line options given (python mafmnn.py --data ...) -> use them;
    # otherwise (Colab / Jupyter cell, or plain "python mafmnn.py") -> SETTINGS block
    if any(arg.startswith("--") for arg in sys.argv[1:]):
        main()
    else:
        run_settings()