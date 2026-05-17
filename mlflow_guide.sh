#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# mlflow_guide.sh — How to run and use MLflow for this project
# ─────────────────────────────────────────────────────────────────────────────

# ── 1. Start the MLflow tracking server ───────────────────────────────────────
#
# By default, mlflow stores runs in ./mlruns (local filesystem).
# Run this from the project root (where mlruns/ will be created):

mlflow ui --host 127.0.0.1 --port 5000 &
# Open browser → http://127.0.0.1:5000

# ── 2. Run training (in another terminal) ─────────────────────────────────────
#
# MLflow auto-discovers the server via MLFLOW_TRACKING_URI (default: ./mlruns)
# To point at a remote server: export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

python train.py \
    --model_name distilbert-base-uncased \
    --num_epochs 3 \
    --batch_size 32 \
    --learning_rate 2e-5 \
    --run_name "distilbert-agnews-v1"

# ── 3. Compare runs ───────────────────────────────────────────────────────────
#
# In the MLflow UI (http://127.0.0.1:5000):
#   • Click "ag-news-classification" experiment
#   • Select multiple runs → "Compare" to overlay metrics
#   • Use the "Chart" tab to plot val_f1 vs learning_rate, etc.
#
# Via CLI:
mlflow runs list --experiment-name "ag-news-classification"

# Get metrics for a specific run:
# mlflow runs describe --run-id <RUN_ID>

# ── 4. Model Registry ─────────────────────────────────────────────────────────
#
# After training, the model is auto-registered as "distilbert-ag-news".
# In the UI: click "Models" tab → "distilbert-ag-news" → see all versions.
#
# Transition a version to "Production":
mlflow models transition-model-version-stage \
    --name "distilbert-ag-news" \
    --version 1 \
    --stage "Production"
# Stages: None → Staging → Production → Archived

# ── 5. Load a registered model for inference ──────────────────────────────────
python - <<'EOF'
import mlflow.pytorch

# Load the "Production" stage model
model = mlflow.pytorch.load_model("models:/distilbert-ag-news/Production")
print("Model loaded:", type(model))
EOF

# ── 6. Export run metrics to CSV ──────────────────────────────────────────────
python - <<'EOF'
import mlflow

client = mlflow.tracking.MlflowClient()
exp = client.get_experiment_by_name("ag-news-classification")
runs = client.search_runs(experiment_ids=[exp.experiment_id])

import pandas as pd
rows = []
for r in runs:
    row = {"run_id": r.info.run_id, "run_name": r.info.run_name, **r.data.params, **r.data.metrics}
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("mlflow_runs.csv", index=False)
print(df[["run_name", "learning_rate", "val_f1", "test_accuracy"]].to_string())
EOF

# ── Expected MLflow experiment view ───────────────────────────────────────────
# ┌──────────────────────────────────────────────────────────────────────────┐
# │ Experiment: ag-news-classification                                       │
# ├──────────────────┬──────────┬────────────┬──────────┬────────────────── │
# │ Run Name         │ LR       │ Epochs     │ val_f1   │ test_accuracy      │
# ├──────────────────┼──────────┼────────────┼──────────┼────────────────── │
# │ distilbert-v1    │ 2e-5     │ 3          │ 0.9452   │ 0.9448             │
# │ distilbert-v2    │ 3e-5     │ 3          │ 0.9431   │ 0.9410             │
# └──────────────────┴──────────┴────────────┴──────────┴────────────────── │
#
# Model Registry: distilbert-ag-news
#   Version 1 → Production (run: distilbert-v1)
#   Version 2 → Staging    (run: distilbert-v2)
