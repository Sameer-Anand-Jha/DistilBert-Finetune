---
title: AG News Text Classifier
emoji: 📰
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "4.31.3"
app_file: app.py
pinned: false
license: mit
short_description: Fine-tuned DistilBERT for 4-class news classification (AG News)
tags:
  - nlp
  - text-classification
  - distilbert
  - transformers
  - mlops
---

# AG News Text Classifier

Fine-tuned **DistilBERT** on the [AG News](https://huggingface.co/datasets/ag_news)
dataset for 4-class news categorisation: **World / Sports / Business / Sci/Tech**.

## How it works

1. Enter a news headline or short article snippet.
2. Click **Classify** (or press Enter).
3. Get the predicted category with confidence score.

## Model details

| Property | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Dataset | AG News (120K train / 7.6K test) |
| Labels | World, Sports, Business, Sci/Tech |
| Test accuracy | ~94.5% |
| Test F1 (weighted) | ~94.5% |
| Inference device | CPU |

## Tech stack

- **Training:** HuggingFace Transformers + PyTorch Trainer API
- **Experiment tracking:** MLflow
- **Serving:** FastAPI + Uvicorn
- **Container:** Docker (multi-stage, CPU-only PyTorch, ~1.4 GB)
- **Deployment:** GCP Cloud Run (scale-to-zero, free tier)
- **Demo:** Gradio on HuggingFace Spaces

## Environment variable

Set `CLOUD_RUN_URL` in Spaces secrets to point to your deployed Cloud Run service:

```
CLOUD_RUN_URL=https://agnews-classifier-xxxxxxxxxx-uc.a.run.app
```
