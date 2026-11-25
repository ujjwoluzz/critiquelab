"""
CritiqueLab — Classifier Evaluation
Runs on the held-out test split. Outputs accuracy, macro F1, confusion matrix.

Usage:
    python src/evaluation/eval_classifier.py
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from src.utils.config import load_config
from src.utils.labels import get_labels, get_label2id
from src.utils.io import load_jsonl, load_splits, _resolve_path


class ToneDataset(Dataset):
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
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            # FIXED: Use r["tone"] instead of r["tone_label"]
            "labels": torch.tensor(self.label2id[r["tone"]]),
        }


def main():
    cfg = load_config()
    C = cfg["classifier"]
    labels = get_labels()
    label2id = get_label2id()

    # 1. Load splits and filter test records
    splits = load_splits()
    all_records = load_jsonl(cfg["data"]["classifier_file"])
    
    # FIXED: splits is a dictionary {id: "split_name"}
    test_records = [r for r in all_records if splits.get(r["id"]) == "test"]
    print(f"Test examples: {len(test_records)}")

    if len(test_records) == 0:
        raise ValueError("No test records found! Check your splits.json and classifier_data.jsonl")

    # 2. Load model
    model_dir = _resolve_path(C["output_dir"])
    if not model_dir.exists():
        raise FileNotFoundError(f"Model not found at {model_dir}. Run train.py first.")
        
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # 3. DataLoader
    test_ds = ToneDataset(test_records, tokenizer, C["max_length"], label2id)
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

    # 5. Generate Report
    print("\n--- Test Set Classification Report ---")
    report_str = classification_report(
        all_true, all_preds, target_names=labels, zero_division=0
    )
    print(report_str)

    # 6. Save JSON metrics
    # We save both the string report (for reading) and the dictionary (for processing)
    out_dir = _resolve_path("outputs/logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_dict = {
        "test_accuracy": accuracy_score(all_true, all_preds),
        "test_f1_macro": f1_score(all_true, all_preds, average="macro", zero_division=0),
        "classification_report": classification_report(
            all_true, all_preds, target_names=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(all_true, all_preds).tolist()
    }
    
    with open(out_dir / "classifier_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    # 7. Plot Confusion Matrix
    cm = confusion_matrix(all_true, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=labels, yticklabels=labels, cmap="Blues"
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Tone Classifier — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    
    print(f"\nSaved metrics to {out_dir / 'classifier_metrics.json'}")
    print(f"Saved confusion matrix to {out_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()