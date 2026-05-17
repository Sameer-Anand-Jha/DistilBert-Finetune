"""
train.py — Fine-tune DistilBERT on AG News (4-class classification)
Logs all experiments to MLflow and registers the best model.

Usage:
    python train.py \
        --model_name distilbert-base-uncased \
        --num_epochs 3 \
        --batch_size 32 \
        --learning_rate 2e-5 \
        --run_name "distilbert-agnews-v1"
"""

import argparse
import os
import logging
from pathlib import Path

import numpy as np
import mlflow
import mlflow.pytorch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Label mapping for AG News ──────────────────────────────────────────────────
ID2LABEL = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

CHECKPOINT_DIR = Path("checkpoints")
BEST_MODEL_DIR = Path("best_model")


# ── Metric computation ─────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1": f1}


# ── MLflow custom callback ─────────────────────────────────────────────────────
class MLflowLoggingCallback(mlflow.pytorch.autolog.__class__ if False else object):
    """Thin wrapper — we rely on mlflow.log_metrics inside compute_metrics hook."""
    pass


# ── Main training function ─────────────────────────────────────────────────────
def train(args):
    # ── 1. Load dataset ────────────────────────────────────────────────────────
    logger.info("Loading AG News dataset …")
    raw = load_dataset("ag_news")
    # ag_news columns: "text", "label"
    # train: 120 000 samples | test: 7 600 samples
    # Use 10 % of train as validation (stratified via select)
    train_full = raw["train"]
    test_ds = raw["test"]

    # Create a reproducible train/val split (90/10)
    split = train_full.train_test_split(test_size=0.1, seed=42, stratify_by_column="label")
    train_ds = split["train"]
    val_ds = split["test"]

    logger.info(
        f"Dataset sizes — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}"
    )

    # ── 2. Tokenise ────────────────────────────────────────────────────────────
    logger.info(f"Loading tokenizer for {args.model_name} …")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenise(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=128,   # AG News headlines are short; 128 saves memory
        )

    train_ds = train_ds.map(tokenise, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenise, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenise, batched=True, remove_columns=["text"])

    # HuggingFace Trainer expects an "input_ids", "attention_mask", "label" column
    train_ds = train_ds.rename_column("label", "labels")
    val_ds = val_ds.rename_column("label", "labels")
    test_ds = test_ds.rename_column("label", "labels")

    train_ds.set_format("torch")
    val_ds.set_format("torch")
    test_ds.set_format("torch")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # ── 3. Model ───────────────────────────────────────────────────────────────
    logger.info("Initialising model …")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=4,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # ── 4. Training arguments ──────────────────────────────────────────────────
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=100,
        fp16=torch.cuda.is_available(),   # AMP only if GPU present
        dataloader_num_workers=4,
        report_to="none",                 # We handle MLflow manually below
        run_name=args.run_name,
        seed=42,
    )

    # ── 5. MLflow experiment ───────────────────────────────────────────────────
    mlflow.set_experiment("ag-news-classification")

    with mlflow.start_run(run_name=args.run_name) as run:
        # Log hyper-parameters
        mlflow.log_params(
            {
                "model_name": args.model_name,
                "num_epochs": args.num_epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": 0.01,
                "warmup_ratio": 0.1,
                "max_seq_length": 128,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "test_samples": len(test_ds),
            }
        )

        # ── 6. Trainer ─────────────────────────────────────────────────────────
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        logger.info("Starting training …")
        train_result = trainer.train()

        # Log training metrics
        mlflow.log_metrics(
            {
                "train_loss": train_result.training_loss,
                "train_runtime_sec": train_result.metrics["train_runtime"],
                "train_samples_per_sec": train_result.metrics["train_samples_per_second"],
            }
        )

        # ── 7. Evaluate on validation set ──────────────────────────────────────
        logger.info("Evaluating on validation set …")
        val_metrics = trainer.evaluate(val_ds)
        mlflow.log_metrics(
            {
                "val_loss": val_metrics["eval_loss"],
                "val_accuracy": val_metrics["eval_accuracy"],
                "val_f1": val_metrics["eval_f1"],
            }
        )
        logger.info(f"Validation → accuracy: {val_metrics['eval_accuracy']:.4f}, F1: {val_metrics['eval_f1']:.4f}")

        # ── 8. Evaluate on test set ────────────────────────────────────────────
        logger.info("Evaluating on held-out test set …")
        test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
        mlflow.log_metrics(
            {
                "test_loss": test_metrics["test_loss"],
                "test_accuracy": test_metrics["test_accuracy"],
                "test_f1": test_metrics["test_f1"],
            }
        )
        logger.info(f"Test → accuracy: {test_metrics['test_accuracy']:.4f}, F1: {test_metrics['test_f1']:.4f}")

        # ── 9. Save best model ─────────────────────────────────────────────────
        BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(BEST_MODEL_DIR))
        tokenizer.save_pretrained(str(BEST_MODEL_DIR))
        logger.info(f"Best model saved to {BEST_MODEL_DIR}/")

        # ── 10. Register in MLflow Model Registry ──────────────────────────────
        model_uri = f"runs:/{run.info.run_id}/model"
        mlflow.pytorch.log_model(
            pytorch_model=trainer.model,
            artifact_path="model",
            registered_model_name="distilbert-ag-news",
        )
        logger.info(f"Model registered in MLflow registry as 'distilbert-ag-news'")
        logger.info(f"MLflow run ID: {run.info.run_id}")

    logger.info("Training complete ✓")
    logger.info(
        f"\n{'─'*50}\n"
        f"  Test Accuracy : {test_metrics['test_accuracy']:.4f}\n"
        f"  Test F1       : {test_metrics['test_f1']:.4f}\n"
        f"{'─'*50}"
    )


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on AG News")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--run_name", type=str, default="distilbert-agnews-v1")
    args = parser.parse_args()
    train(args)
