"""Basic checks: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mafmnn import FuzzyMinMax, MinMaxScalerNaN, MissingnessAwareFMNN, inject_mcar


def _iris():
    X, y = load_iris(return_X_y=True)
    return MinMaxScalerNaN().fit_transform(X), y


def test_fmnn_learns_iris():
    X, y = _iris()
    model = FuzzyMinMax(theta=0.3, gamma=4.0).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.9


def test_ma_fmnn_fills_every_missing_value():
    X, y = _iris()
    Xm = inject_mcar(X, 0.2, np.random.default_rng(0))
    assert np.isnan(Xm).any()
    model = MissingnessAwareFMNN(theta=0.3, gamma=4.0).fit(Xm, y)
    assert not np.isnan(model.X_filled_).any()
    assert np.allclose(model.X_filled_[~np.isnan(Xm)], Xm[~np.isnan(Xm)])


def test_ma_fmnn_predicts_records_with_missing_values():
    X, y = _iris()
    Xm = inject_mcar(X, 0.2, np.random.default_rng(1))
    model = MissingnessAwareFMNN(theta=0.3, gamma=4.0).fit(Xm, y)
    assert (model.predict(Xm) == y).mean() > 0.85
