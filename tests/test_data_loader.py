import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import generate_synthetic_logs, load_logs
from data_preprocessing import prepare_log_features, validate_logs


def test_load_logs_reads_valid_csv(tmp_path):
    source = tmp_path / "logs.csv"
    pd.DataFrame(
        {
            "timestamp": ["2025-01-01T00:00:00Z", "2025-01-01T00:01:00Z"],
            "level": ["info", "ERROR"],
            "service": ["api", "worker"],
            "duration_ms": [10, 25],
        }
    ).to_csv(source, index=False)

    logs = load_logs(str(source))

    assert logs.shape == (2, 4)
    assert logs["level"].tolist() == ["INFO", "ERROR"]
    assert str(logs["timestamp"].dt.tz) == "UTC"


def test_load_logs_reads_valid_jsonl(tmp_path):
    source = tmp_path / "logs.jsonl"
    source.write_text(
        '{"timestamp":"2025-01-01T00:00:00Z","level":"INFO","service":"api","duration_ms":10}\n'
        '{"timestamp":"2025-01-01T00:01:00Z","level":"ERROR","service":"worker","duration_ms":25}\n',
        encoding="utf-8",
    )

    logs = load_logs(str(source))

    assert len(logs) == 2
    assert logs["duration_ms"].tolist() == [10, 25]


@pytest.mark.parametrize(
    "row, message",
    [
        (
            {"timestamp": "not-a-time", "level": "INFO", "service": "api", "duration_ms": 10},
            "malformed",
        ),
        (
            {"timestamp": "2025-01-01T00:00:00Z", "level": None, "service": "api", "duration_ms": 10},
            "Null values",
        ),
        (
            {"timestamp": "2025-01-01T00:00:00Z", "level": "INFO", "service": "api", "duration_ms": -1},
            "non-negative",
        ),
    ],
)
def test_validate_logs_rejects_malformed_rows(row, message):
    with pytest.raises(ValueError, match=message):
        validate_logs(pd.DataFrame([row]))


def test_validate_logs_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="Missing required log columns"):
        validate_logs(pd.DataFrame({"timestamp": ["2025-01-01T00:00:00Z"]}))


def test_prepare_log_features_accepts_unknown_categories():
    logs = pd.DataFrame(
        {
            "timestamp": ["2025-01-01T00:00:00Z", "2025-01-01T00:01:00Z"],
            "level": ["INFO", "NOTICE"],
            "service": ["api", "new-service"],
            "duration_ms": [10, 25],
        }
    )

    features = prepare_log_features(logs)

    assert "level_NOTICE" in features.columns
    assert "service_new-service" in features.columns
    assert features.shape[0] == 2


def test_synthetic_fallback_is_deterministic():
    first = generate_synthetic_logs()
    second = generate_synthetic_logs()

    pd.testing.assert_frame_equal(first, second)
