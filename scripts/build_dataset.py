"""
scripts/build_dataset.py
CritiqueLab · FGCT6020 · UCA

Merges all run_XX.json files into the pipeline-ready files:
  data/processed/instruction_triples.jsonl
  data/processed/classifier_data.jsonl
  data/processed/critiques.jsonl
  data/processed/splits.json

Usage:
  python scripts/build_dataset.py --runs_dir data/raw/runs --seed 42
"""

import json
import random
import argparse
from pathlib import Path

# ── Signal mappings ───────────────────────────────────────────────────────────
# Exact phrases based on your chat.z.ai prompts.
TONE_SIGNALS = {
    "structure, technique, and formal elements":   "analytical",
    "ideas, meaning, and what the work argues":    "conceptual",
    "emotional register, atmosphere, and feeling": "affective",
    "social context, power, and ideology":         "critical",
}

VOICE_SIGNALS = {
    "Write a Formalist critique":  "formalist",
    "Write a Conceptual critique": "conceptual",
    "Write an Emotional critique": "emotional",
    "Write a Critical critique":   "critical",
}

def detect_tone(instruction: str) -> str:
    for phrase, label in TONE_SIGNALS.items():
        if phrase in instruction:
            return label
    raise ValueError(
        f"\nCannot detect tone from instruction:\n  '{instruction}'\n\n"
        f"Add a matching entry to TONE_SIGNALS in build_dataset.py."
    )

def detect_voice(instruction: str) -> str:
    for phrase, label in VOICE_SIGNALS.items():
        if phrase in instruction:
            return label
    raise ValueError(
        f"\nCannot detect voice from instruction:\n  '{instruction}'\n\n"
        f"Add a matching entry to VOICE_SIGNALS in build_dataset.py."
    )

# ── Main ──────────────────────────────────────────────────────────────────────
def main(runs_dir: str, seed: int):
    runs_path = Path(runs_dir)
    run_files = sorted(runs_path.glob("run_*.json"))

    if not run_files:
        print(f"No run_*.json files found in {runs_path}")
        return

    print(f"Found {len(run_files)} run file(s):")

    all_triples = []
    tone_voice_counts = {}

    for run_file in run_files:
        with open(run_file, encoding="utf-8") as f:
            examples = json.load(f)

        if not isinstance(examples, list):
            print(f"  WARNING: {run_file.name} is not a JSON array — skipping")
            continue

        # Detect tone and voice from first example
        first = examples[0]
        tone_label = detect_tone(first["instruction"])
        voice_label = detect_voice(first["instruction"])
        key = f"{tone_label} × {voice_label}"
        tone_voice_counts[key] = tone_voice_counts.get(key, 0) + len(examples)

        print(f"  {run_file.name}: {len(examples)} examples — {key}")

        for ex in examples:
            if not all(k in ex for k in ("instruction", "input", "output")):
                print(f"    WARNING: example missing keys, skipping: {str(ex)[:60]}")
                continue

            triple = {
                "instruction": ex["instruction"],
                "input":       ex["input"],
                "output":      ex["output"],
                "tone":        tone_label,
                "voice":       voice_label,
            }
            all_triples.append(triple)

    total = len(all_triples)
    print(f"\nTotal examples collected: {total}")

    # ── Balance check ─────────────────────────────────────────────────────────
    print("\nBalance check:")
    for combo, count in sorted(tone_voice_counts.items()):
        print(f"  {combo}: {count}")

    tones_present = {t["tone"] for t in all_triples}
    required_tones = {"analytical", "conceptual", "affective", "critical"}
    missing = required_tones - tones_present
    if missing:
        print(f"\n  WARNING: Missing tone label(s): {missing}")
        print("  The classifier needs all 4 labels. Generate a run for each missing tone before training.")

    # ── Shuffle & split ───────────────────────────────────────────────────────
    random.seed(seed)
    indices = list(range(total))
    random.shuffle(indices)

    n_train = int(total * 0.80)
    n_val   = int(total * 0.10)

    train_idx = indices[:n_train]
    val_idx   = indices[n_train:n_train + n_val]
    test_idx  = indices[n_train + n_val:]

    print(f"\nSplits (seed={seed}):")
    print(f"  Train : {len(train_idx)}")
    print(f"  Val   : {len(val_idx)}")
    print(f"  Test  : {len(test_idx)}")

    # ── Write output files ────────────────────────────────────────────────────
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Assign IDs and build ID-to-split mapping
    id_to_split = {}
    for i, triple in enumerate(all_triples):
        item_id = f"synth_{i:03d}"
        triple["id"] = item_id
        
        if i in train_idx: id_to_split[item_id] = "train"
        elif i in val_idx: id_to_split[item_id] = "val"
        else: id_to_split[item_id] = "test"

    # 2. instruction_triples.jsonl — full triples for LLaMA fine-tuning
    triples_path = out_dir / "instruction_triples.jsonl"
    with open(triples_path, "w", encoding="utf-8") as f:
        for triple in all_triples:
            f.write(json.dumps(triple, ensure_ascii=False) + "\n")
    print(f"\nWrote {total} triples → {triples_path}")

    # 3. classifier_data.jsonl — text + tone for DistilBERT
    clf_path = out_dir / "classifier_data.jsonl"
    with open(clf_path, "w", encoding="utf-8") as f:
        for triple in all_triples:
            record = {
                "id":   triple["id"],
                "text": triple["input"],
                "tone": triple["tone"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {total} classifier records → {clf_path}")

    # 4. critiques.jsonl — full records for exploration
    crit_path = out_dir / "critiques.jsonl"
    with open(crit_path, "w", encoding="utf-8") as f:
        for triple in all_triples:
            record = {
                "id":     triple["id"],
                "text":   triple["input"],
                "tone":   triple["tone"],
                "source": "Synthetic"
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {total} critiques → {crit_path}")

    # 5. splits.json — ID to split mapping
    splits_path = out_dir / "splits.json"
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(id_to_split, f, indent=2)
    print(f"Wrote splits → {splits_path}")

    # ── Sanity check ──────────────────────────────────────────────────────────
    assert len(train_idx) + len(val_idx) + len(test_idx) == total
    print("\nSanity check passed ✓")

    if missing:
        print(f"\nNext step: generate run(s) for missing tone(s): {missing}")
        print("Then rerun this script with all files before training.")
    else:
        print("\nAll 4 tone labels present. Ready for notebook 01_data_exploration.ipynb")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs_dir",
        default="data/raw/runs",
        help="Directory containing run_01.json … run_12.json",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits",
    )
    args = parser.parse_args()
    main(args.runs_dir, args.seed)