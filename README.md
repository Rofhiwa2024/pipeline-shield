# pipeline-shield

## Problem

Operational logs are often ingested without consistent schema checks, making malformed records and unusual behavior difficult to identify. This project validates structured logs and produces a reproducible baseline anomaly report.

## Architecture

- `src/data_loader.py` reads CSV or JSON Lines input and provides deterministic synthetic logs only as an explicit local-testing fallback.
- `src/data_preprocessing.py` validates required fields and converts timestamps, durations, and categorical features for analysis.
- `src/train.py` fits a seeded Isolation Forest and writes run metadata, parameters, and flagged-record metrics to `models/metrics.json`.
- `tests/test_data_loader.py` covers valid input, malformed rows, missing fields, and previously unseen categories.

## Security

The pipeline does not write or load Python object serialization artifacts. `pickle` and `joblib` files can execute arbitrary code when loaded, so model serialization was removed. The JSON metrics file contains data only and is not a deployable model artifact.

## Run

Install dependencies and run the test suite:

```bash
pip install -r requirements.txt
pytest
```

Provide a CSV or JSON Lines file with `timestamp`, `level`, `service`, and `duration_ms` fields:

```bash
python src/train.py data/raw/logs.csv
```

For local testing or CI without input data:

```bash
python src/train.py --synthetic-fallback
```

## Limitations

The baseline is unsupervised and has no labeled outcomes, so it reports flagged counts and rates rather than precision, recall, or false-positive rates. Its fixed contamination setting may not fit every service. Categorical and duration patterns are considered, but log message content is not analyzed. The metrics file records the run but does not preserve a model for inference.
