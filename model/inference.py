"""Pure-pandas inference used by the streaming job's pandas UDF.

streaming/consumer_job.py imports pyspark, so CI can't import or test it.
The model-calling logic lives here, with no pyspark dependency, so the
train/serve feature contract is covered by unit tests:
  - the feature frame passed to the model has exactly train_model.FEATURE_COLS,
    in the same order the model was trained on;
  - a tumbling window holding a single tick has a null stddev (Spark's
    sample stddev over one row is NULL), which is filled with 0.0 so the
    model still gets a prediction rather than a NaN error.
"""
from __future__ import annotations

import pandas as pd
from train_model import FEATURE_COLS


def build_feature_frame(rolling_mean: pd.Series, rolling_std: pd.Series) -> pd.DataFrame:
    """Assemble the model input frame in FEATURE_COLS order, filling nulls with 0.0."""
    columns = {"rolling_mean": rolling_mean, "rolling_std": rolling_std}
    return pd.DataFrame(columns)[FEATURE_COLS].fillna(0.0)


def predict_next_return(model, rolling_mean: pd.Series, rolling_std: pd.Series) -> pd.Series:
    """Predict next-tick return for each (rolling_mean, rolling_std) row.

    The result is a float Series aligned to the index of ``rolling_mean``.
    """
    X = build_feature_frame(rolling_mean, rolling_std)
    return pd.Series(model.predict(X), index=X.index, dtype="float64")
