from datetime import date, datetime

import numpy as np
import pandas as pd


REQUIRED_LOG_COLUMNS = ("timestamp", "level", "service", "duration_ms")


def validate_logs(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required log fields and normalize supported value types."""
    missing_columns = set(REQUIRED_LOG_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required log columns: {sorted(missing_columns)}")
    if df.empty:
        raise ValueError("Log data must contain at least one record")

    logs = df.loc[:, list(REQUIRED_LOG_COLUMNS)].copy()
    if logs.isna().any().any():
        missing_fields = logs.columns[logs.isna().any()].tolist()
        raise ValueError(f"Null values are not allowed in required log fields: {missing_fields}")

    valid_timestamp_types = logs["timestamp"].map(
        lambda value: isinstance(value, (str, date, datetime, np.datetime64, pd.Timestamp))
    )
    if not valid_timestamp_types.all():
        raise ValueError("The timestamp field must contain date/time strings or values")
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], errors="coerce", utc=True)
    if logs["timestamp"].isna().any():
        raise ValueError("The timestamp field contains malformed values")

    for column in ("level", "service"):
        is_string = logs[column].map(lambda value: isinstance(value, str))
        if not is_string.all():
            raise ValueError(f"The {column} field must contain strings")
        logs[column] = logs[column].str.strip()
        if logs[column].eq("").any():
            raise ValueError(f"The {column} field cannot be empty")

    logs["duration_ms"] = pd.to_numeric(logs["duration_ms"], errors="coerce")
    durations = logs["duration_ms"].to_numpy(dtype=float)
    if not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError("The duration_ms field must contain finite, non-negative numbers")

    logs["level"] = logs["level"].str.upper()
    return logs.reset_index(drop=True)


def prepare_log_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate logs and encode their numeric, temporal, and categorical features."""
    logs = validate_logs(df)
    features = logs[["duration_ms"]].copy()
    features["hour"] = logs["timestamp"].dt.hour
    features["day_of_week"] = logs["timestamp"].dt.day_of_week
    categorical = pd.get_dummies(logs[["level", "service"]], dtype=float)
    return pd.concat([features, categorical], axis=1).astype(float)
