"""tests/test_dataset_builder.py"""
import numpy as np
import pytest

from data_pipeline.dataset_builder import remap_worldcover, split_dataset
import pandas as pd


def test_remap_worldcover_known_codes():
    arr = np.array([[10, 40, 50, 80]], dtype=np.uint8)
    remapped = remap_worldcover(arr)
    assert remapped[0, 0] == 0   # 10 Tree → Forest
    assert remapped[0, 1] == 2   # 40 Cropland → Agriculture
    assert remapped[0, 2] == 3   # 50 Built-up → Urban
    assert remapped[0, 3] == 1   # 80 Water → Water


def test_remap_worldcover_unknown_code():
    arr = np.array([[99]], dtype=np.uint8)
    remapped = remap_worldcover(arr)
    assert remapped[0, 0] == 255   # nodata for unmapped codes


def test_split_dataset_sizes():
    cfg = {
        "project": {"seed": 42},
        "training": {"test_size": 0.2, "val_size": 0.1},
    }
    N = 1000
    X = pd.DataFrame(np.random.rand(N, 5))
    y = pd.Series(np.repeat(np.arange(5), N // 5))

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, cfg)

    assert len(X_test)  == pytest.approx(N * 0.2, abs=5)
    assert len(X_train) + len(X_val) + len(X_test) == N


def test_split_dataset_stratification():
    cfg = {
        "project": {"seed": 42},
        "training": {"test_size": 0.2, "val_size": 0.1},
    }
    N = 700
    X = pd.DataFrame(np.random.rand(N, 4))
    y = pd.Series(np.repeat(np.arange(7), 100))

    _, _, X_test, _, _, y_test = split_dataset(X, y, cfg)

    # Each class should appear in test set
    assert y_test.nunique() == 7
