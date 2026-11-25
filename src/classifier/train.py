"""
CritiqueLab — Tone Classifier Training Script
Run from the project root: python src/classifier/train.py
"""
import json
import yaml
import sys
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import  AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup, DataCollatorWithPadding
from torch.optim import AdamW
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from src.utils.io import load_splits

# ── Resolve PROJECT_ROOT ──────────────────────────────────────────────────────
def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'config.yaml').exists():
            return p
    raise FileNotFoundError('config.yaml not found')

PROJECT_ROOT = find_project_root(Path(__file__).resolve())
sys.path.insert(0, str(PROJECT_ROOT))

# ── Config ────────────────────────────────────────────────────────────────────
with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

C = cfg["classifier"]
DATA = cfg["data"]
LABELS = C["labels"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(DATA["random_seed"])

# ── Dataset ───────────────────────────────────────────────────────────────────
class ToneDataset(Dataset):
    def __init__(self, records, tokenizer):
        self.records = records
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        enc = self.tokenizer(
            r["text"],
            max_length=self.max_length,
            truncation=True,
            # We remove padding="max_length" here to let the collator pad per batch
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor(self.label2id[r["voice"]]),  # FIXED: 'tone' matches the config/notebooks
        }

def load_records():
    path = PROJECT_ROOT / DATA["classifier_file"]
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

def split_records(records):
    """Load canonical splits from splits.json.

    Do NOT re-derive splits with train_test_split — the canonical splits were
    created by scripts/build_dataset.py and are shared with notebook 03 (LLaMA
    fine-tuning) and every eval script. Re-deriving here would break
    train/test alignment across the pipeline.
    """
    import json as _json
    splits_path = PROJECT_ROOT / cfg["data"]["splits_file"]
    with open(splits_path, encoding="utf-8") as f:
        splits = _json.load(f)

    df = pd.DataFrame(records)
    df["split"] = df["id"].map(splits)
    assert df["split"].notna().all(), (
        f"Some records missing from {splits_path.name} — rerun build_dataset.py"
    )
    train = df[df["split"] == "train"].to_dict("records")
    val   = df[df["split"] == "val"].to_dict("records")
    test  = df[df["split"] == "test"].to_dict("records")
    return train, val, test

def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids=ids, attention_mask=mask)
            preds = out.logits.argmax(-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return np.array(all_preds), np.array(all_labels)

def main():
    records = load_records()
    train_r, val_r, test_r = split_records(records)
    print(f"Split — train:{len(train_r)} val:{len(val_r)} test:{len(test_r)}")

    # FIXED: 'model_name' matches config.yaml
    tokenizer = AutoTokenizer.from_pretrained(C["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        C["model_name"],
        num_labels=C["num_classes"],
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    # FIXED: Use DataCollatorWithPadding to dynamically pad batches
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_loader = DataLoader(
        ToneDataset(train_r, tokenizer), 
        batch_size=C["batch_size"], 
        shuffle=True,
        collate_fn=collator
    )
    val_loader = DataLoader(
        ToneDataset(val_r, tokenizer), 
        batch_size=C["batch_size"],
        collate_fn=collator
    )
    test_loader = DataLoader(
        ToneDataset(test_r, tokenizer), 
        batch_size=C["batch_size"],
        collate_fn=collator
    )

    optimizer = AdamW(model.parameters(), lr=float(C["learning_rate"]))
    total_steps = len(train_loader) * C["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )

    for epoch in range(C["epochs"]):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            # DataCollator moves keys to tensors automatically
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            
            out.loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            total_loss += out.loss.item()
            
        preds, true = evaluate(model, val_loader)
        val_acc = (preds == true).mean()
        val_f1 = f1_score(true, preds, average='macro')
        print(
            f"Epoch {epoch+1}/{C['epochs']}  "
            f"loss={total_loss/len(train_loader):.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}"
        )

    # Test evaluation
    print("\nEvaluating on test set...")
    preds, true = evaluate(model, test_loader)
    
    report_str = classification_report(
        true, preds, labels=list(range(len(LABELS))), target_names=LABELS, zero_division=0
    )
    print('\nTest Set Classification Report:\n')
    print(report_str)

    cm = confusion_matrix(true, preds)
    print('\nConfusion Matrix:\n')
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))

    # FIXED: Save metrics to JSON for the portfolio
    logs_dir = PROJECT_ROOT / 'outputs/logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_dict = {
        'test_accuracy': accuracy_score(true, preds),
        'test_f1_macro': f1_score(true, preds, average='macro'),
        'classification_report': classification_report(
            true, preds, labels=list(range(len(LABELS))), target_names=LABELS, output_dict=True
        ),
        'confusion_matrix': cm.tolist()
    }
    with open(logs_dir / 'classifier_metrics.json', 'w', encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"Metrics saved to {logs_dir / 'classifier_metrics.json'}")

    # Save final model
    out_dir = PROJECT_ROOT / C["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Model saved to {out_dir}")

if __name__ == "__main__":
    main()