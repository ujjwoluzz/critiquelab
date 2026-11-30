"""
CritiqueLab — Voice Classifier Evaluation
Runs on the held-out test split. Outputs accuracy, macro F1, confusion matrix.

Usage:
    python src/evaluation/eval_classifier.py
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

import sys
from pathlib import Path

def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'config.yaml').exists():
            return p
    raise FileNotFoundError('config.yaml not found')

PROJECT_ROOT = find_project_root(Path(__file__).resolve())
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.io import load_jsonl, load_splits, _resolve_path


class VoiceDataset(Dataset):
    def __init__(self, records, tokenizer, max_length, label2id):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label2id = label2id

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        enc = self.tokenizer(
            r["text"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",      # ← add this line
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.label2id[r["voice"]]),
        }


def main():
    cfg = load_config()
    C = cfg["classifier"]
    labels = C["labels"]   # ['formalist', 'conceptual', 'emotional', 'critical']
    label2id = {l: i for i, l in enumerate(labels)}

    # 1. Load splits and filter test records (handles two splits.json formats)
    splits = load_splits()
    all_records = load_jsonl(cfg["data"]["classifier_file"])

    if isinstance(splits, dict) and all(isinstance(v, str) for v in splits.values()):
        # Format A: {record_id: "train"|"val"|"test", ...}
        test_records = [r for r in all_records if splits.get(r.get("id")) == "test"]
    elif isinstance(splits, dict) and "test" in splits and isinstance(splits["test"], list):
        # Format B: {"train": [ids], "val": [ids], "test": [ids]}
        test_ids = set(splits["test"])
        test_records = [r for r in all_records if r.get("id") in test_ids]
    else:
        raise ValueError(
            f"Unrecognized splits.json format. Keys: {list(splits.keys())[:5]}. "
            f"Expected {{id: split_name}} or {{'train/val/test': [ids]}}."
        )

    print(f"Test examples: {len(test_records)}")
    if len(test_records) == 0:
        raise ValueError(
            "No test records found. Check that splits.json references record ids "
            "that exist in classifier_data.jsonl."
        )

    # 2. Load model — local-first, HF Hub fallback
    hf_token = os.environ.get("HF_TOKEN")
    local_path = _resolve_path(C["output_dir"])
    if local_path.exists():
        source = str(local_path)
        print(f"Loading voice classifier from local: {source}")
    else:
        source = C["output_dir"]
        print(f"Loading voice classifier from HF Hub: {source}")

    tokenizer = AutoTokenizer.from_pretrained(source, token=hf_token)
    model = AutoModelForSequenceClassification.from_pretrained(source, token=hf_token)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Device: {device}")

    # 3. DataLoader
    test_ds = VoiceDataset(test_records, tokenizer, C["max_length"], label2id)
    test_loader = DataLoader(test_ds, batch_size=C["batch_size"])

    # 4. Inference
    all_preds, all_true = [], []
    with torch.no_grad():
        for batch in test_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            out = model(input_ids=ids, attention_mask=mask)
            preds = out.logits.argmax(-1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(batch["labels"].numpy())

    # 5. Report
    print("\n--- Voice Classifier — Test Set Report ---")
    print(classification_report(all_true, all_preds, target_names=labels, zero_division=0))

    # 6. Save metrics JSON
    out_dir = _resolve_path("evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_dict = {
        "test_accuracy": float(accuracy_score(all_true, all_preds)),
        "test_f1_macro": float(f1_score(all_true, all_preds, average="macro", zero_division=0)),
        "chance_level": 1.0 / len(labels),
        "n_test_examples": len(test_records),
        "labels": labels,
        "classification_report": classification_report(
            all_true, all_preds, target_names=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(all_true, all_preds).tolist(),
    }

    metrics_path = out_dir / "classifier_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    # 7. Plot confusion matrix
    cm = confusion_matrix(all_true, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=labels, yticklabels=labels, cmap="Blues"
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Voice Classifier — Confusion Matrix")
    plt.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()

    print(f"\nSaved metrics to {metrics_path}")
    print(f"Saved confusion matrix to {cm_path}")
    print(f"\nAccuracy: {metrics_dict['test_accuracy']:.4f} (chance: {metrics_dict['chance_level']:.4f})")
    print(f"Macro F1: {metrics_dict['test_f1_macro']:.4f}")


if __name__ == "__main__":
    main()