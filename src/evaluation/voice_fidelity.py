"""
CritiqueLab — Voice Fidelity Rating Sheet Generator
Produces a CSV for human raters to score 0–5 on how well each generated
critique matches its claimed critical voice.

Usage:
    python src/evaluation/voice_fidelity.py
"""
import csv
import os
import random
import sys
from pathlib import Path

# ── Add project root to sys.path ─────────────────────────────────────────────
def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'config.yaml').exists():
            return p
    raise FileNotFoundError('config.yaml not found')

PROJECT_ROOT = find_project_root(Path(__file__).resolve())
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.io import load_jsonl, load_splits, _resolve_path
from src.model.generate import generate_critique
from src.evaluation.eval_generation import instruction_to_voice


def main():
    cfg = load_config()
    voices = cfg["app"]["voices"]
    n_raters = cfg["evaluation"].get("n_raters", 5)

    # 1. Load splits (handle two formats)
    splits = load_splits()
    all_triples = load_jsonl(cfg["data"]["triples_file"])

    if isinstance(splits, dict) and all(isinstance(v, str) for v in splits.values()):
        test_ids = {tid for tid, split in splits.items() if split == "test"}
        test_triples = [t for t in all_triples if t.get("id") in test_ids]
    elif isinstance(splits, dict) and "test" in splits and isinstance(splits["test"], list):
        test_ids = set(splits["test"])
        test_triples = [t for t in all_triples if t.get("id") in test_ids]
    else:
        raise ValueError(f"Unrecognized splits.json format. Keys: {list(splits.keys())[:5]}")

    print(f"Test triples: {len(test_triples)}")

    # 2. Group by voice (derived from instruction string)
    by_voice = {k: [] for k in voices.keys()}
    for triple in test_triples:
        try:
            voice_key = instruction_to_voice(triple["instruction"], voices)
        except ValueError:
            continue   # skip triples whose instruction doesn't match a configured voice
        by_voice[voice_key].append(triple)

    for voice_key, triples in by_voice.items():
        print(f"  {voice_key}: {len(triples)} test triples")

    # 3. Sample 5 per voice → 20 total rows
    random.seed(cfg["data"]["random_seed"])
    sample_per_voice = 5

    sample_rows = []
    answer_key = []
    row_id = 1
    errors = []

    for voice_key, triples in by_voice.items():
        n_sample = min(sample_per_voice, len(triples))
        if n_sample == 0:
            print(f"  WARNING: no test triples for voice '{voice_key}'")
            continue
        sample = random.sample(triples, n_sample)
        for triple in sample:
            try:
                generated = generate_critique(triple["input"], voice_key)
            except Exception as e:
                errors.append({"row_id": row_id, "voice": voice_key, "error": str(e)[:200]})
                print(f"  [{row_id}] FAILED ({voice_key}): {type(e).__name__}")
                row_id += 1
                continue

            sample_rows.append({
                "row_id": row_id,
                "claimed_voice": voice_key,   # shown to raters so they know what to score against
                "input_excerpt": (triple["input"][:300] + "...") if len(triple["input"]) > 300 else triple["input"],
                "generated_critique": generated,
                **{f"rater_{i}_score_0_5": "" for i in range(1, n_raters + 1)},
                "rater_notes": "",
            })
            answer_key.append({
                "row_id": row_id,
                "voice_key": voice_key,
                "triple_id": triple.get("id"),
            })
            row_id += 1
            print(f"  [{row_id-1}/{n_sample * len(voices)}] generated ({voice_key})")

    print(f"\nGenerated: {len(sample_rows)} rows | Errors: {len(errors)}")
    if len(sample_rows) == 0:
        raise RuntimeError("No critiques generated. Check LLM loading.")

    # 4. Save the rating sheet (for raters)
    out_dir = _resolve_path("evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    sheet_path = out_dir / "voice_fidelity_rating_sheet.csv"
    with open(sheet_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sample_rows)

    # 5. Save the answer key (for your analysis — keep private)
    key_path = out_dir / "voice_fidelity_answer_key.csv"
    with open(key_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(answer_key[0].keys()))
        writer.writeheader()
        writer.writerows(answer_key)

    # 6. Save metadata
    meta = {
        "n_rows": len(sample_rows),
        "n_errors": len(errors),
        "n_raters": n_raters,
        "sample_per_voice": sample_per_voice,
        "voices": list(voices.keys()),
        "errors": errors[:10],
        "scoring_scale": "0 = no voice match, 5 = perfect voice match",
        "instructions_for_raters": "Score each generated critique on how well it embodies its claimed_voice. 0=no match, 5=perfect match. Refer to the voice descriptions in config.yaml -> app.voices for the criteria.",
    }
    meta_path = out_dir / "voice_fidelity_meta.json"
    import json
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nRating sheet saved: {sheet_path}")
    print(f"Answer key saved (keep private): {key_path}")
    print(f"Metadata saved: {meta_path}")
    print(f"\nShare the rating sheet with {n_raters} raters.")
    print(f"Scoring scale: {meta['scoring_scale']}")


if __name__ == "__main__":
    main()