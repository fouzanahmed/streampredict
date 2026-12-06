"""Tests for model/inference.py, the pyspark-free body of the streaming
job's pandas UDF (streaming/consumer_job.py build_predict_udf)."""
import ast
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "model"))

from inference import build_feature_frame, predict_next_return  # noqa: E402
from train_model import FEATURE_COLS  # noqa: E402


class RecordingModel:
    """Stand-in model that records the frame it was asked to predict on."""

    def __init__(self):
        self.seen = None

    def predict(self, X):
        self.seen = X.copy()
        return np.arange(len(X), dtype=float)


@pytest.fixture
def fitted_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "rolling_mean": rng.normal(100, 5, 100),
        "rolling_std": rng.uniform(0.1, 2.0, 100),
    })[FEATURE_COLS]
    y = 0.001 * X["rolling_mean"] - 0.01 * X["rolling_std"]
    return LinearRegression().fit(X, y)


def test_feature_frame_columns_match_train_feature_cols():
    X = build_feature_frame(pd.Series([100.0]), pd.Series([1.0]))
    assert list(X.columns) == FEATURE_COLS


def test_model_receives_feature_cols_in_order():
    model = RecordingModel()
    predict_next_return(model, pd.Series([100.0, 101.0]), pd.Series([0.5, 0.7]))
    assert list(model.seen.columns) == FEATURE_COLS
    assert model.seen["rolling_mean"].tolist() == [100.0, 101.0]
    assert model.seen["rolling_std"].tolist() == [0.5, 0.7]


def test_single_tick_window_null_std_is_filled_with_zero():
    # Spark's stddev() over a one-row window is NULL, which arrives as NaN.
    model = RecordingModel()
    result = predict_next_return(model, pd.Series([100.0, 101.0]), pd.Series([np.nan, 0.7]))
    assert model.seen["rolling_std"].tolist() == [0.0, 0.7]
    assert not model.seen.isna().any().any()
    assert result.notna().all()


def test_null_std_prediction_equals_explicit_zero_std(fitted_model):
    with_null = predict_next_return(fitted_model, pd.Series([100.0]), pd.Series([np.nan]))
    with_zero = predict_next_return(fitted_model, pd.Series([100.0]), pd.Series([0.0]))
    assert with_null.iloc[0] == pytest.approx(with_zero.iloc[0])


def test_matches_direct_model_predict_without_feature_name_warning(fitted_model):
    rolling_mean = pd.Series([99.0, 100.0, 105.0])
    rolling_std = pd.Series([0.2, 1.0, 1.8])
    with warnings.catch_warnings():
        # sklearn warns if the column names/order differ from training.
        warnings.simplefilter("error", UserWarning)
        result = predict_next_return(fitted_model, rolling_mean, rolling_std)
    expected = fitted_model.predict(
        pd.DataFrame({"rolling_mean": rolling_mean, "rolling_std": rolling_std})[FEATURE_COLS]
    )
    np.testing.assert_allclose(result.to_numpy(), expected)


def test_output_is_float_series_aligned_to_input_index():
    idx = pd.Index([7, 8, 9])
    result = predict_next_return(
        RecordingModel(),
        pd.Series([1.0, 2.0, 3.0], index=idx),
        pd.Series([0.1, 0.2, 0.3], index=idx),
    )
    assert isinstance(result, pd.Series)
    assert result.dtype == np.float64
    assert list(result.index) == list(idx)


def test_momentum_is_not_a_serving_feature():
    # The streaming tumbling window can't compute momentum (see train_model.py).
    assert "momentum" not in FEATURE_COLS


def test_consumer_udf_delegates_to_predict_next_return():
    # consumer_job.py imports pyspark, so inspect its source instead of importing it.
    path = os.path.join(ROOT, "streaming", "consumer_job.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    build = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "build_predict_udf"
    )
    called = {
        n.func.id for n in ast.walk(build)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "predict_next_return" in called
