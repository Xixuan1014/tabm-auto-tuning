# TabM Auto-Tuning (AUC / KS Output)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)

Automated hyperparameter tuning for **TabM** on tabular data, with out-of-the-box
**AUC / KS** evaluation. Built around [Optuna](https://optuna.org/) search, this
toolbox covers the full modeling loop: data split, feature selection, model search,
refit, save/load, and grouped performance reporting (AUC, KS, Lift). It also ships
a FastAPI service that runs feature selection asynchronously through an in-process
job queue.

It is designed for binary-classification tasks such as credit scoring and risk
modeling, where KS and AUC are the primary acceptance metrics. Numeric and
categorical features are both supported: numeric inputs are standardized and passed
through piecewise-linear embeddings, while categorical inputs are mapped through
saved vocabularies so that scoring after reload stays consistent with training.

## Features

- **Optuna hyperparameter search** with a fixed seed for reproducible results.
- **Overfitting-aware objective**: trials are scored by validation KS only when
  the train–validation KS gap stays within `gap_limit` (default 0.05).
- **Internal stratified split** (default 70% train / 30% validation), configurable
  via `test_ratio`.
- **Grouped AUC / KS reporting** by any column (`role`, institution, month, OOT, ...).
- **Both numeric and categorical features**, with saved vocabularies for consistent
  inference.
- **Rule-based + LightGBM-gain feature selection** with forced-feature support.
- **Save / load** full model artifacts (weights, scaler, bin edges, config) and score
  new data without rebuilding the searcher.
- **FastAPI async API** for feature-selection jobs, with health and job-status endpoints.
- **Simple wrappers** (`train_and_inference`, `predict_model`) for the common train/score path.

## Contents

- [Requirements](#requirements)
- [Project layout](#project-layout)
- [Quick check (no training required)](#quick-check-no-training-required)
- [Full training pipeline](#full-training-pipeline)
- [Feature selection](#feature-selection)
- [Evaluation plot](#evaluation-plot)
- [FastAPI feature-selection API](#fastapi-feature-selection-api)
- [Tests](#tests)
- [Notes](#notes)

## Requirements

Python 3.10+ is required. A GPU is recommended (`tabm_auto_v5` falls back to CPU if no
GPU is available, but training will be much slower). The pinned requirements below
were verified on Python 3.13.14.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Project layout

| File | Purpose |
| --- | --- |
| `tabm_auto_v5.py` | Core: `TabMAuto`, `run_pipeline`, `load_tabm`, `compute_ks` |
| `tabm_feature_selection.py` | `select_features`: rule-based + LightGBM-gain feature selection |
| `tabm_utils.py` | `batch_group_auc_ks`, `group_auc_ks`, `cut_des`, and other metrics helpers |
| `tabm_model_evaluation.py` | `plot_auc` / `evaluate_model`: ROC plot and AUC / KS / Lift table |
| `tabm_train_and_inference.py` | Training entry point wrapper (fixed `cuda:0`) |
| `tabm_feature_selection_api.py` / `async_job_queue.py` | FastAPI async feature-selection API |
| `test_feature_selection_api.py` | API unit tests |
| `examples/quickstart.py` | Metrics demo that requires neither a GPU nor business data |

> `main_base.py` is internal production glue code. It depends on unpublished internal
> modules (`log_config`, `juicefs_minio_s3`, `ldm_plus`, `ldm_ultra`) and contains
> internal naming, so it is excluded via `.gitignore` and is not part of this repository.

## Quick check (no training required)

```bash
python examples/quickstart.py
```

This prints overall AUC / KS and a grouped metrics table for `train` / `test` on
synthetic data. Verified output:

```
rows=4000, bad rate=0.4492
overall AUC=0.7282, KS=0.3359
test  0.7179 / 0.3348
train 0.7317 / 0.3469
```

## Full training pipeline

`run_pipeline` takes the modeling sample (including the `flagy` label; no `role`
column needed). It performs a stratified 30% internal split, hyperparameter search,
refit, and scoring:

```python
import pandas as pd
from tabm_auto_v5 import run_pipeline
from tabm_utils import batch_group_auc_ks

df = pd.read_csv("your_data.csv")       # must contain the flagy label
feature_cols = [c for c in df.columns if c not in ("flagy",)]

searcher, scored_df, metrics = run_pipeline(
    df,
    feature_cols=feature_cols,
    eval_fn=batch_group_auc_ks,          # train / val AUC + KS
    save_dir="./model_files",
)

print(metrics)
```

- `scored_df` contains `role` and `tabm_prob` and can be passed directly to `batch_group_auc_ks`.
- `searcher.predict(new_df)` scores new samples; `load_tabm("./model_files")` reloads a saved model.
- Model artifacts are `model_state.pth`, `scaler.pkl`, `bins_list.pt`, and `config.pkl`,
  all ignored by `.gitignore`.
- Search defaults: `n_trials=60`, `timeout=7200`, `gap_limit=0.05`. Seeds are fixed
  for reproducibility.

### Categorical features

Numeric columns are cast to `float32`, filled with 0, standardized, and passed
through piecewise-linear embeddings. String / object / category / bool columns are
detected automatically; integer-encoded categorical columns must be listed explicitly:

```python
run_pipeline(
    df,
    feature_cols=feature_cols,
    categorical_cols=["city_code", "product_type"],  # integer-encoded categories
)
```

The training-time vocabularies are saved with the model, so predictions after reload
use the same mapping. Missing and unseen categories share index 0.

### Feature selection

```python
from tabm_feature_selection import select_features

feats = select_features(
    df,                                  # must contain role and flagy
    forced_features=["feat_a", "feat_b"],  # optional: always keep
    total_target=500,
)
```

When candidates exceed `total_target`, numerical features are ranked by LightGBM gain;
otherwise all candidates are kept. Text / non-numeric and forced features are always
retained.

### Evaluation plot

```python
from tabm_model_evaluation import plot_auc

fig, result_df = plot_auc(scored_df)     # works with train/test or train/val roles
```

Returns the ROC figure and a table with AUC / KS / Lift(Top5%).

## FastAPI feature-selection API

```bash
uvicorn tabm_feature_selection_api:app --reload
```

- `GET /health`: queue status
- `POST /feature-selection/jobs`: submit `{ "records": [...] }` (each record needs
  `role` and `flagy`); returns 202 and a `job_id`
- `GET /feature-selection/jobs/{job_id}`: query status and `result.features`

```bash
curl -X POST http://127.0.0.1:8000/feature-selection/jobs \
  -H 'Content-Type: application/json' \
  -d '{"records":[{"role":"train","flagy":0,"f1":1.0},{"role":"test","flagy":1,"f1":2.0}]}'
```

This is an in-process queue: job state is not shared across pods. The internal
production version's RocketMQ / S3 / callback logic is not included here.

## Tests

```bash
python -m pytest test_feature_selection_api.py -q
```

## Notes

- The repository contains no business data, model weights, or `.env` files.
- `lightgbm` is pinned to 4.6.0, matching the `lgb.record_evaluation` /
  `lgb.log_evaluation` callback style used by the scripts. Adjust the callbacks if
  you need to run on the internal 2.3.0 environment.
- License: MIT. Edit `LICENSE` if you need a different copyright holder.
