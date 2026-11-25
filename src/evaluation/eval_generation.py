"""
CritiqueLab — Generation Evaluation
Computes BLEU-4 and ROUGE-L on the test split against reference outputs.

Usage:
    python src/evaluation/eval_generation.py
"""
import json
import numpy as np
from pathlib import Path
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer

from src.utils.config import load_config
from src.utils.io import load_jsonl, load_splits, _resolve_path
from src.model.generate import generate_critique
from src.classifier.predict import predict_voice


def compute_bleu(references: list[str], hypotheses: list[str]) -> float:
    tokenised_refs = [[r.split()] for r in references]
    tokenised_hyps = [h.split() for h in hypotheses]
    smoothie = SmoothingFunction().method4
    return corpus_bleu(tokenised_refs, tokenised_hyps, smoothing_function=smoothie)


def compute_rouge_l(references: list[str], hypotheses: list[str]) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [
        scorer.score(ref, hyp)["rougeL"].fmeasure
        for ref, hyp in zip(references, hypotheses)
    ]
    return float(np.mean(scores))


def main():
    cfg = load_config()

    # 1. Load canonical splits
    splits = load_splits()
    all_triples = load_jsonl(cfg["data"]["triples_file"])
    
    # FIXED: Filter by ID mapping
    test_triples = [t for t in all_triples if splits.get(t["id"]) == "test"]
    print(f"Test triples: {len(test_triples)}")

    if len(test_triples) == 0:
        raise ValueError("No test triples found! Check your splits.json.")

    references, hypotheses = [], []

    for triple in test_triples:
        # Predict tone from input
        tone = predict_voice(triple["input"])
        
        # FIXED: Use the exact voice stored in the triple, fallback to formalist
        voice_key = triple.get("voice", "formalist")
        
        # Generate
        generated = generate_critique(triple["input"], voice_key, tone)
        references.append(triple["output"])
        hypotheses.append(generated)

    # 2. Compute Metrics
    bleu4 = compute_bleu(references, hypotheses)
    rouge_l = compute_rouge_l(references, hypotheses)

    print(f"\nBLEU-4:  {bleu4:.4f}")
    print(f"ROUGE-L: {rouge_l:.4f}")

    # 3. Save Metrics
    out_dir = _resolve_path("outputs/logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        "bleu4": bleu4, 
        "rouge_l": rouge_l, 
        "n_examples": len(test_triples)
    }
    with open(out_dir / "generation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_dir / 'generation_metrics.json'}")


if __name__ == "__main__":
    main()