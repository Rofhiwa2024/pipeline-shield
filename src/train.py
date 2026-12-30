import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sklearn.ensemble import IsolationForest

from data_loader import DEFAULT_LOG_PATH, generate_synthetic_logs, load_logs
from data_preprocessing import prepare_log_features


def run_training_pipeline(
    filepath: Optional[str] = None,
    use_synthetic_fallback: bool = False,
) -> dict:
    if filepath:
        logs = load_logs(filepath)
        dataset_source = str(Path(filepath))
    elif use_synthetic_fallback:
        logs = generate_synthetic_logs()
        dataset_source = "synthetic-fallback"
    else:
        logs = load_logs(str(DEFAULT_LOG_PATH))
        dataset_source = str(DEFAULT_LOG_PATH)

    if len(logs) < 2:
        raise ValueError("Anomaly detection requires at least two log records")

    features = prepare_log_features(logs)
    parameters = {
        "contamination": 0.05,
        "n_estimators": 100,
        "random_state": 42,
    }
    detector = IsolationForest(**parameters, n_jobs=1)
    predictions = detector.fit_predict(features)
    flagged_records = int((predictions == -1).sum())
    metrics = {
        "records_total": int(len(logs)),
        "flagged_records": flagged_records,
        "flagged_rate": float(flagged_records / len(logs)),
    }
    run = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_source": dataset_source,
        "parameters": parameters,
        "metrics": metrics,
    }

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = models_dir / "metrics.json"
    metrics_path.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(run, sort_keys=True))
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect anomalous log records.")
    parser.add_argument("filepath", nargs="?", help="CSV or JSON Lines log file")
    parser.add_argument(
        "--synthetic-fallback",
        action="store_true",
        help="Use deterministic synthetic logs for local testing or CI",
    )
    args = parser.parse_args()
    run_training_pipeline(args.filepath, use_synthetic_fallback=args.synthetic_fallback)
