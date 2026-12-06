"""
Fine-tune a Hugging Face text-classification model on
YangYang-Research/web-attack-detection.

Run examples:
    python fine_tune.py --model_name distilbert/distilbert-base-uncased \
        --output_dir model_distilbert \
        --push_to_hub --hub_repo_id YOUR_HF_USERNAME/web-attack-distilbert

    python fine_tune.py --model_name microsoft/codebert-base \
        --output_dir model_codebert \
        --push_to_hub --hub_repo_id YOUR_HF_USERNAME/web-attack-codebert
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from datasets import ClassLabel, DatasetDict, load_dataset
from huggingface_hub import HfApi
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

PATCH = "Patch v1"
DATASET_ID = "YangYang-Research/web-attack-detection"
TEXT_FIELD_CANDIDATES = ("Sentence", "sentence", "text")
LABEL_FIELD_CANDIDATES = ("Label1", "Label", "label")

# Confirmed by inspecting the dataset: 0 = benign, 1 = payload
ID2LABEL = {0: "benign", 1: "payload"}
LABEL2ID = {"benign": 0, "payload": 1}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a fine-tuning run."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        default="distilbert/distilbert-base-uncased",
        help="Hugging Face Hub model id to fine-tune.",
    )
    parser.add_argument("--output_dir", default="fine_tuned_model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train", type=int, default=50000)
    parser.add_argument("--max_eval", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_repo_id", default=None)
    return parser.parse_args()


def detect_field(columns, candidates, field_kind: str) -> str:
    """Return the first existing field name from a list of candidates."""
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(f"Cannot find {field_kind} field. Columns are: {columns}")


def load_and_split(seed: int, max_train: int, max_eval: int):
    """Load the dataset, map fields, split train/validation, and optionally sample."""
    raw = load_dataset(DATASET_ID)

    if isinstance(raw, DatasetDict):
        split_name = "train" if "train" in raw else list(raw.keys())[0]
        dataset = raw[split_name]
    else:
        dataset = raw

    text_field = detect_field(dataset.column_names, TEXT_FIELD_CANDIDATES, "text")
    label_field = detect_field(dataset.column_names, LABEL_FIELD_CANDIDATES, "label")

    dataset = dataset.select_columns([text_field, label_field])
    dataset = dataset.rename_columns({text_field: "text", label_field: "label"})
    dataset = dataset.map(lambda example: {"label": int(example["label"])})
    dataset = dataset.filter(lambda example: example["label"] in (0, 1))

    # datasets>=5 requires the stratify column to be ClassLabel, not Value.
    features = dataset.features.copy()
    features["label"] = ClassLabel(num_classes=2, names=["benign", "payload"])
    dataset = dataset.cast(features)

    split = dataset.train_test_split(
        test_size=0.2,
        seed=seed,
        stratify_by_column="label",
    )
    train_ds = split["train"]
    val_ds = split["test"]

    if max_train:
        train_ds = train_ds.select(range(min(max_train, len(train_ds))))
    if max_eval:
        val_ds = val_ds.select(range(min(max_eval, len(val_ds))))

    return train_ds, val_ds


def tokenize_dataset(dataset, tokenizer, max_len: int):
    """Tokenize a dataset with truncation."""

    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_len)

    return dataset.map(_tokenize, batched=True)


def compute_metrics(eval_pred):
    """Compute accuracy and positive-class F1 from Trainer predictions."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_payload": f1_score(labels, predictions, pos_label=1),
    }


def upload_model(output_dir: str, repo_id: str) -> None:
    """Upload the locally saved fine-tuned model folder to the Hugging Face Hub."""
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=output_dir,
        ignore_patterns=["checkpoint-*/*", "checkpoint-*", "*.pt"],
    )
    print(f"Uploaded model to https://huggingface.co/{repo_id}")


def main() -> None:
    """Run one fine-tuning experiment and save model, metrics and training log."""
    args = parse_args()
    print(PATCH)
    print(f"CUDA available: {torch.cuda.is_available()}")

    train_ds, val_ds = load_and_split(args.seed, args.max_train, args.max_eval)
    print(f"Training samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")
    print(f"Label mapping: {ID2LABEL}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_tok = tokenize_dataset(train_ds, tokenizer, args.max_len)
    val_tok = tokenize_dataset(val_ds, tokenizer, args.max_len)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    use_cuda = torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
        fp16=use_cuda,
        optim="adamw_torch",
        dataloader_num_workers=2 if use_cuda else 0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("Final validation metrics:", metrics)

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Remove intermediate Trainer checkpoints; they are not needed for inference
    # and would otherwise be uploaded to the Hub.
    for ckpt in output_path.glob("checkpoint-*"):
        shutil.rmtree(ckpt, ignore_errors=True)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(output_path / "training_log.json", "w", encoding="utf-8") as file:
        json.dump(trainer.state.log_history, file, indent=2)

    with open(output_path / "final_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with open(output_path / "label_map.json", "w", encoding="utf-8") as file:
        json.dump({"id2label": ID2LABEL, "label2id": LABEL2ID}, file, indent=2)

    if args.push_to_hub:
        if not args.hub_repo_id:
            raise ValueError("--hub_repo_id is required when --push_to_hub is used.")
        upload_model(args.output_dir, args.hub_repo_id)


if __name__ == "__main__":
    main()