# SentinelML — AI Network Intrusion Detection

SentinelML classifies network flows as **Normal** or **Attack** with machine learning models (Random Forest and XGBoost) trained on the UNSW-NB15 dataset. It serves predictions through a FastAPI REST API, stores prediction history in PostgreSQL (or SQLite locally), and ships a small web dashboard.

## Live Demo

- **Dashboard:** https://sentinelml-49na.onrender.com/dashboard
- **API docs (Swagger UI):** https://sentinelml-49na.onrender.com/docs
- **Repository:** https://github.com/ManosLyrantzakis/SentinelML

> The free Render instance may take a short time to wake up after inactivity.

## Features

- **Two live models, Random Forest and XGBoost**: pick one in the dashboard or with `?model=` on the API
- Each model has its own **tuned decision threshold**, chosen to reduce missed attacks
- Reproducible training script that compares **Random Forest vs XGBoost**
- Evaluation with confusion matrix, **ROC-AUC, PR-AUC**, permutation feature importance, and **data-leakage checks**
- FastAPI API with strict input validation (protocol limits and dataset vocabularies)
- Prediction history in Neon PostgreSQL with a connection pool; SQLite fallback for local development
- Private history endpoints protected by a bearer token
- Health endpoint reporting model version, threshold, and database status
- 104 automated tests (API, validation, model loading, database layer, ML pipeline) run in GitHub Actions

## Model Performance

Test set: `UNSW_NB15_testing-set.csv`, 175,341 flows (68.1% attacks). Attack is the positive class.

| Metric | Threshold 0.50 | **Tuned threshold 0.31 (deployed)** |
|---|---:|---:|
| Accuracy | 90.36% | **91.85%** |
| Attack precision | 98.75% | **97.61%** |
| Attack recall | 86.95% | **90.25%** |
| Attack F1 | 92.47% | **93.78%** |
| Missed attacks (false negatives) | 15,578 | **11,641** |
| False alarms (false positives) | 1,317 | **2,641** |
| ROC-AUC | 0.9818 | 0.9818 |
| PR-AUC | 0.9909 | 0.9909 |

**Why the threshold is lower than 0.5.** In intrusion detection a missed attack usually costs more than a false alarm. The threshold maximises the F2 score (recall counts twice as much as precision). It is selected on 5-fold out-of-fold predictions from the **training** set, never on the test set. The lower threshold cuts missed attacks by 25%. The cost is about 1,300 extra false alarms, and the false positive rate rises from 2.4% to 4.7%.

### Random Forest vs XGBoost

| Model | ROC-AUC | PR-AUC | Tuned threshold | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9818 | 0.9909 | 0.310 | **90.25%** | 97.61% | **93.78%** |
| XGBoost | **0.9864** | **0.9934** | 0.212 | 89.07% | **98.25%** | 93.43% |

XGBoost ranks flows slightly better (higher AUCs). At the recall-oriented thresholds the two models are within about one point of each other: Random Forest catches more attacks, XGBoost raises fewer false alarms. Both models are deployed. Random Forest is the default, and the dashboard's **Model** selector switches between them live. Details are in `reports/model_comparison.json`.

### Figures

| | |
|---|---|
| ![Confusion matrix](reports/figures/confusion_matrix.png) | ![Threshold curve](reports/figures/threshold_curve.png) |
| ![ROC curve](reports/figures/roc_curve.png) | ![PR curve](reports/figures/pr_curve.png) |

![Feature importance](reports/figures/feature_importance.png)

The most important features in both models are TTL-based (`sttl`, `ct_state_ttl`, `dttl`). This is a known property of UNSW-NB15: in the capture testbed, attack traffic has characteristic TTL values. It inflates scores on this dataset and probably will not transfer to other networks.

### Data leakage and split checks

From `reports/leakage_report.json`:

- **Preprocessing** (one-hot encoding) is fitted inside the scikit-learn pipeline, on training data only.
- **`id`, `attack_cat`, and `label` are excluded** from the features. `id` alone predicts the label with AUC 0.72, because the rows are ordered by class.
- **The file names are swapped compared with the official partition.** In this copy the "training" file has 82,332 rows and the "testing" file has 175,341; the official sizes are the reverse. The model is trained on the smaller file.
- **Duplicates:** 34% of the training rows are exact duplicates, and 10,279 test rows (5.9%) also appear in the training set. Cross-validation groups identical rows, so a duplicate never sits in both the fitting and the validation fold. On test rows never seen in training, recall is 90.01% and ROC-AUC 0.9827, so the overlap does not inflate the headline numbers.
- **Distribution shift:** cross-validated recall on training data is 96.6%, but 90.3% on the test file. The test file contains categories the training file never had (for example `icmp`, `rtp`, and the states `ECO`, `PAR`, `URN`, `no`).

These results describe one benchmark dataset. They do not guarantee similar performance on real network traffic.

## Architecture

```text
sentinelml/
├── main.py              # app factory + lifespan (loads model, opens DB pool)
├── config.py            # settings from environment variables
├── api/
│   ├── routes.py        # HTTP endpoints only
│   └── dependencies.py  # app-state access, bearer-token auth
├── schemas/traffic.py   # request/response models and validation rules
├── services/prediction.py   # predict with the chosen model + record
├── database/repository.py   # SQLite and PostgreSQL (pooled) repositories
└── ml/
    ├── features.py      # feature list and categorical vocabularies
    ├── model.py         # model loading, threshold, predictions
    ├── registry.py      # all served models, selectable per request
    ├── pipeline.py      # dataset loading, RF / XGBoost pipelines
    └── evaluation.py    # metrics, threshold selection, leakage checks
scripts/
├── train_and_evaluate.py  # train, compare, tune, plot, deploy
├── evaluate_model.py      # evaluate the served models -> reports/metrics/<name>.json
├── inspect_dataset.py
└── plots.py
tests/                     # pytest suite
models/<name>_model.joblib   # served models (random_forest, xgboost)
models/<name>_model.json     # each model's version and decision threshold
reports/                     # per-model metrics, comparison, leakage report, figures
app.py                     # `uvicorn app:app` entry point
dashboard.html
```

Models and the database are initialised in the FastAPI **lifespan** handler, not at import time. Every `models/*_model.joblib` is loaded. If the default model is missing or corrupt, or its features do not match the API schema, startup stops with a single clear error. An optional model that fails to load is skipped and logged, so it cannot take the API down.

## API

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/` | – | Service status |
| GET | `/health` | – | Loaded models, their versions and thresholds, and database status |
| GET | `/models` | – | Models available for `?model=` |
| POST | `/predict?model=xgboost` | – | Classify one flow with the chosen model (default if omitted) and store the result |
| GET | `/metrics?model=xgboost` | – | Test-set report of the chosen model |
| GET | `/history?limit=20` | Bearer token | Recent predictions (1–100) |
| DELETE | `/history` | Bearer token | Delete all prediction history |
| GET | `/dashboard` | – | Web dashboard |

### `POST /predict`

The body is a flat JSON object with all 42 UNSW-NB15 features (see `/docs` for the schema). Validation rejects:

- missing or unknown fields
- `NaN` and `Infinity`
- negative counts, bytes, rates, and times
- values beyond protocol limits (TTL > 255, window or mean packet size > 65,535, TCP sequence numbers > 2³²−1, `ct_*` connection counts > 100)
- `proto`, `service`, or `state` values that do not appear in UNSW-NB15

```json
{
  "id": 1,
  "timestamp": "2026-11-26T19:11:06.477507+00:00",
  "prediction": 1,
  "label": "Attack",
  "attack_probability": 0.84,
  "threshold": 0.31,
  "model": "random_forest",
  "model_version": "20261126-f3f4052"
}
```

`prediction` is 1 when `attack_probability >= threshold`, using the chosen model's own threshold. An unknown `model` returns `422`. A model prediction is not, by itself, confirmation of a real attack.

### History endpoints

Each history row records which model made the prediction. Both history endpoints require `Authorization: Bearer <HISTORY_ADMIN_TOKEN>`. If `HISTORY_ADMIN_TOKEN` is not set, they return `503`. The token is compared in constant time. In the dashboard, the **Unlock History** button asks for the token and keeps it only for the current browser tab.

## Getting Started

```bash
git clone https://github.com/ManosLyrantzakis/SentinelML.git
cd SentinelML
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000/dashboard or http://127.0.0.1:8000/docs.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | – | PostgreSQL connection string. Without it, SQLite (`sentinelml_history.db`) is used. |
| `HISTORY_ADMIN_TOKEN` | – | Token for `/history`. Generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `MODELS_DIR` | `models` | Every `<name>_model.joblib` here is served; its threshold comes from `<name>_model.json` |
| `DEFAULT_MODEL` | `random_forest` | Model used when a request does not choose one |
| `SQLITE_PATH` | `sentinelml_history.db` | Local database file |
| `DB_POOL_MIN_SIZE` / `DB_POOL_MAX_SIZE` | 1 / 5 | PostgreSQL connection pool size |

**Never commit database credentials or tokens.**

## Training and Evaluation

Download UNSW-NB15 (CSV partitions) into `archive/`, then:

```bash
python -m pip install -r requirements-ml.txt
python -m scripts.train_and_evaluate                         # compare models, write reports + figures
python -m scripts.train_and_evaluate --deploy random_forest xgboost  # also replace the served models
python -m scripts.evaluate_model                                     # re-evaluate the served models
```

## Testing

```bash
python -m pytest -v
```

The PostgreSQL round-trip test runs only when `TEST_DATABASE_URL` points to a test database.

## Limitations

- This is an educational portfolio project, not a production intrusion detection system.
- UNSW-NB15 was captured in a lab testbed. TTL-based shortcuts and distribution shift between the files mean the scores are optimistic for real traffic.
- About 1 in 10 attacks in the test set is still missed.
- History records store the model name, but not the input features or the probability.

## Roadmap

- Docker image and container-based deployment
- SHAP explanations per prediction
- Store the probability and input features with each prediction; drift monitoring
- Evaluation on a second dataset (e.g. CIC-IDS2017)

## Author

**Manos Lyrantzakis** — https://github.com/ManosLyrantzakis
