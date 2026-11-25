"""
CritiqueLab — Voice Fidelity Rating Sheet Generator
Produces a blind CSV for human raters to score 0–5.

Usage:
    python src/evaluation/voice_fidelity.py
"""
import csv
import random
from pathlib import Path

from src.utils.config import load_config
from src.utils.io import load_jsonl, load_splits, _resolve_path
from src.classifier.predict import predict_voice
from src.model.generate import generate_critique


def main():
    cfg = load_config()
    # FIXED: Correct config path and access
    voices = cfg["app"]["voices"]

    splits = load_splits()
    all_triples = load_jsonl(cfg["data"]["triples_file"])

    # FIXED: Filter by ID mapping, not list index
    test_triples = [t for t in all_triples if splits.get(t["id"]) == "test"]
    random.seed(cfg["data"]["random_seed"])

    # Group by voice using the stored key
    by_voice = {k: [] for k in voices.keys()}
    for triple in test_triples:
        # FIXED: Use the explicit voice key from the triple
        voice_key = triple.get("voice", "formalist")
        if voice_key in by_voice:
            by_voice[voice_key].append(triple)

    # Sample 5 per voice to get 15 total rows
    sample_rows = []
    answer_key = [] # For your eyes only

    row_id = 1
    for voice_key, triples in by_voice.items():
        sample = random.sample(triples, min(5, len(triples)))
        for triple in sample:
            tone = predict_voice(triple["input"])
            generated = generate_critique(triple["input"], voice_key, tone)
            
            # Blind sheet: No expected voice column!
            sample_rows.append({
                "row_id": row_id,
                "input_excerpt": triple["input"][:300] + "...",
                "generated_critique": generated,
                "rater_1_score (0-5)": "",
                "rater_2_score (0-5)": "",
                "rater_3_score (0-5)": "",
                "rater_4_score (0-5)": "",
                "rater_5_score (0-5)": "",
                "rater_notes": "",
            })
            
            # Answer key for you to calculate the score later
            answer_key.append({
                "row_id": row_id,
                "voice_key": voice_key,
                "detected_tone": tone
            })
            row_id += 1

    # 3. Save the blind sheet for raters
    out_dir = _resolve_path("outputs/logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    sheet_path = out_dir / "voice_fidelity_BLIND.csv"
    with open(sheet_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sample_rows[0].keys())
        writer.writeheader()
        writer.writerows(sample_rows)
        
    # 4. Save the answer key for your analysis
    key_path = out_dir / "voice_fidelity_ANSWER_KEY.csv"
    with open(key_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=answer_key[0].keys())
        writer.writeheader()
        writer.writerows(answer_key)

    print(f"Blind rating sheet saved: {sheet_path}")
    print(f"Answer key saved (keep private): {key_path}")
    print(f"Share the blind sheet with {cfg['evaluation']['n_raters']} raters. Score 0–5 per row.")


if __name__ == "__main__":
    main()