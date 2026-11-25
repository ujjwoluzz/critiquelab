"""
Shared I/O helpers: load JSONL, load splits, write CSV rows.
"""
import json
import csv
from pathlib import Path
from datetime import datetime

from src.utils.config import load_config

def _resolve_path(path: str | Path) -> Path:
    """Ensure the path is absolute, resolving relative paths against the project root."""
    p = Path(path)
    if p.is_absolute():
        return p
    # config.py is in src/utils/, so parents[2] is the project root
    project_root = Path(__file__).resolve().parents[2]
    return project_root / p


def load_jsonl(path: str | Path) -> list[dict]:
    resolved = _resolve_path(path)
    records = []
    with open(resolved, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list[dict], path: str | Path) -> None:
    resolved = _resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with open(resolved, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def load_splits(splits_path: str | Path = None) -> dict:
    """
    Load pre-computed split indices.
    Returns {"id_001": "train", "id_002": "val", ...}
    """
    cfg = load_config()
    # Use the path from config.yaml if not explicitly provided
    path = splits_path or cfg["data"]["splits_file"]
    resolved = _resolve_path(path)
    with open(resolved, encoding="utf-8") as f:
        return json.load(f)


def log_experiment_run(metrics: dict, notes: str = "") -> None:
    """
    Append a row to experiment_log.csv.
    """
    cfg = load_config()
    FT = cfg["finetuning"]
    log_path = _resolve_path(cfg["logging"]["experiment_log"])

    # Safely count existing runs using DictReader
    existing = 0
    if log_path.exists() and log_path.stat().st_size > 0:
        with open(log_path, newline='', encoding="utf-8") as f:
            existing = sum(1 for _ in csv.DictReader(f))

    row = {
        "run_id": f"run_{existing + 1:02d}",
        "timestamp": datetime.now().isoformat(),
        "model": FT["base_model"],
        "phase": metrics.get("phase", "finetune"),
        "lora_rank": FT["lora_rank"],
        "lora_alpha": FT["lora_alpha"],
        "lora_dropout": FT["lora_dropout"],
        "learning_rate": FT["learning_rate"],
        "batch_size": FT["batch_size"],
        "grad_accum_steps": FT["gradient_accumulation_steps"],
        "epochs": FT["epochs"],
        "max_seq_length": FT["max_seq_length"],
        "train_loss": round(metrics.get("train_loss", 0), 4),
        "val_loss": round(metrics.get("val_loss", 0), 4) if "val_loss" in metrics else "",
        "bleu4": metrics.get("bleu4", ""),
        "rouge_l": metrics.get("rouge_l", ""),
        "voice_fidelity_score": metrics.get("voice_fidelity_score", ""),
        "hallucination_rate": metrics.get("hallucination_rate", ""),
        "notes": notes,
    }

    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Logged: {row['run_id']}")