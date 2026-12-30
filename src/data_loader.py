from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from data_preprocessing import validate_logs


DEFAULT_LOG_PATH = Path("data/raw/logs.csv")


def load_logs(filepath: Optional[str] = None) -> pd.DataFrame:
    """Load and validate log records from CSV or JSON Lines."""
    path = Path(filepath) if filepath else DEFAULT_LOG_PATH
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".jsonl", ".ndjson"}:
        df = pd.read_json(path, lines=True)
    else:
        raise ValueError("Log input must use .csv, .jsonl, or .ndjson")
    return validate_logs(df)


def generate_synthetic_logs(n: int = 200, random_state: int = 42) -> pd.DataFrame:
    """Create deterministic local log records for tests and CI."""
    if n < 2:
        raise ValueError("Synthetic log data must contain at least two records")

    rng = np.random.default_rng(random_state)
    durations = np.clip(rng.normal(loc=120, scale=25, size=n), 1, None)
    durations[-1] = 900
    timestamps = pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC")
    return validate_logs(
        pd.DataFrame(
            {
                "timestamp": timestamps,
                "level": rng.choice(["INFO", "WARNING", "ERROR"], size=n),
                "service": rng.choice(["api", "worker", "scheduler"], size=n),
                "duration_ms": durations,
            }
        )
    )
