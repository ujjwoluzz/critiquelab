"""
CritiqueLab — Generation Evaluation
Computes BLEU-4 and ROUGE-L on the test split against reference outputs.

Usage:
    python src/evaluation/eval_generation.py
"""
import json
import sys
from pathlib import Path
import numpy as np
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer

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


def instruction_to_voice(instruction: str, voices: dict) -> str:
    """Reverse-lookup: find which voice key matches this instruction string."""
    for voice_key, voice_instruction in voices.items():
        if instruction.strip() == voice_instruction.strip():
            return voice_key
    raise ValueError(
        f"Instruction does not match any voice in config.yaml.\n"
        f"Instruction (first 100 chars): {instruction[:100]}"
    )


def compute_bleu(references: list, hypotheses: list) -> float:
    tokenised_refs = [[r.split()] for r in references]
    tokenised_hyps = [h.split() for h in hypotheses]
    smoothie = SmoothingFunction().method4
    return float(corpus_bleu(tokenised_refs, tokenised_hyps, smoothing_function=smoothie))


def compute_rouge_l(references: list, hypotheses: list) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [
        scorer.score(ref, hyp)["rougeL"].fmeasure
        for ref, hyp in zip(references, hypotheses)
    ]
    return float(np.mean(scores))


def main():
    cfg = load_config()
    voices = cfg["app"]["voices"]

    # 1. Load canonical splits (handle two formats)
    splits = load_splits()
    all_triples = load_jsonl(cfg["data"]["triples_file"])

    if isinstance(splits, dict) and all(isinstance(v, str) for v in splits.values()):
        # Format A: {id: "train"|"val"|"test"}
        test_ids = {tid for tid, split in splits.items() if split == "test"}
        test_triples = [t for t in all_triples if t.get("id") in test_ids]
    elif isinstance(splits, dict) and "test" in splits and isinstance(splits["test"], list):
        # Format B: {"train": [...], "val": [...], "test": [...]}
        test_ids = set(splits["test"])
        test_triples = [t for t in all_triples if t.get("id") in test_ids]
    else:
        raise ValueError(f"Unrecognized splits.json format. Keys: {list(splits.keys())[:5]}")

    print(f"Test triples: {len(test_triples)}")
    if len(test_triples) == 0:
        raise ValueError("No test triples found. Check splits.json and instruction_triples.jsonl.")

    # 2. Generate critiques + collect references (with error handling + progress)
    results_list = []
    errors = []
    for i, triple in enumerate(test_triples):
        voice_key = instruction_to_voice(triple["instruction"], voices)
        try:
            generated = generate_critique(triple["input"], voice_key)
            results_list.append({
                "id": triple.get("id"),
                "voice": voice_key,
                "input": triple["input"],
                "reference": triple["output"],
                "generated": generated,
            })
        except Exception as e:
            errors.append({
                "id": triple.get("id"),
                "voice": voice_key,
                "error": f"{type(e).__name__}: {str(e)[:200]}",
            })
            print(f"  [{i+1}/{len(test_triples)}] FAILED ({voice_key}): {type(e).__name__}")
            continue
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(test_triples)}] generated ({voice_key})")

    print(f"\nGenerated: {len(results_list)}/{len(test_triples)} | Errors: {len(errors)}")
    if len(results_list) == 0:
        raise RuntimeError("No critiques generated successfully. Check LLM loading.")

    references = [r["reference"] for r in results_list]
    hypotheses = [r["generated"] for r in results_list]

    # 3. Compute metrics
    bleu4 = compute_bleu(references, hypotheses)
    rouge_l = compute_rouge_l(references, hypotheses)

    print(f"\nBLEU-4:  {bleu4:.4f}")
    print(f"ROUGE-L: {rouge_l:.4f}")

    # 4. Save metrics + samples
    out_dir = _resolve_path("evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "bleu4": bleu4,
        "rouge_l": rouge_l,
        "n_examples": len(results_list),
        "n_errors": len(errors),
        "errors": errors[:10],
    }
    with open(out_dir / "generation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save first 5 generated vs reference pairs for qualitative review
    samples = results_list[:5]
    with open(out_dir / "generation_samples.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    print(f"\nSaved metrics to {out_dir / 'generation_metrics.json'}")
    print(f"Saved samples to {out_dir / 'generation_samples.json'}")


if __name__ == "__main__":
    main()