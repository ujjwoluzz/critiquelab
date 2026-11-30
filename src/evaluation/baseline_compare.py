"""
CritiqueLab — Baseline Comparison
Tests the core hypothesis: does fine-tuning improve critique quality
over the base LLaMA 3.2 1B with no fine-tuning?

Usage:
    python src/evaluation/baseline_compare.py
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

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
from src.utils.prompts import format_critique_prompt
from src.evaluation.eval_generation import compute_bleu, compute_rouge_l, instruction_to_voice


def generate_with_model(model, tokenizer, prompt, max_new_tokens, device):
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    torch.manual_seed(42)   # seeded for fair base vs fine-tuned comparison
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_ids = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def run_evaluation(model, tokenizer, test_triples, voices, device, label, max_tokens=300):
    references, hypotheses, errors = [], [], []
    for i, triple in enumerate(test_triples):
        voice_key = instruction_to_voice(triple["instruction"], voices)
        try:
            prompt = format_critique_prompt(triple["input"], voice_key)
            generated = generate_with_model(model, tokenizer, prompt, max_tokens, device)
            references.append(triple["output"])
            hypotheses.append(generated)
        except Exception as e:
            errors.append({"id": triple.get("id"), "voice": voice_key, "error": str(e)[:200]})
            print(f"  [{label}] [{i+1}/{len(test_triples)}] FAILED: {type(e).__name__}")
            continue
        if (i + 1) % 10 == 0:
            print(f"  [{label}] [{i+1}/{len(test_triples)}] generated ({voice_key})")

    if len(hypotheses) == 0:
        return {"bleu4": 0.0, "rouge_l": 0.0, "n_examples": 0, "n_errors": len(errors), "errors": errors[:10]}

    bleu4 = compute_bleu(references, hypotheses)
    rouge_l = compute_rouge_l(references, hypotheses)
    print(f"  [{label}] Generated: {len(hypotheses)}/{len(test_triples)} | Errors: {len(errors)}")
    return {
        "bleu4": float(bleu4),
        "rouge_l": float(rouge_l),
        "n_examples": len(hypotheses),
        "n_errors": len(errors),
        "errors": errors[:10],
    }


def main():
    cfg = load_config()
    FT = cfg["finetuning"]
    voices = cfg["app"]["voices"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_token = os.environ.get("HF_TOKEN")

    # 1. Quantization (only on GPU)
    bnb = None
    if device == "cuda" and FT.get("load_in_4bit", True):
        bnb = BitsAndBytesConfig(
            load_in_4bit=FT["load_in_4bit"],
            bnb_4bit_quant_type=FT["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, FT["bnb_4bit_compute_dtype"]),
        )

    # 2. Load test split (handle two formats)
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

    print(f"Test examples: {len(test_triples)}")
    if len(test_triples) == 0:
        raise ValueError("No test triples found.")

    # 3. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(FT["base_model"], token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    # 4. Load base model ONCE
    print(f"Loading base model {FT['base_model']} on {device}...")
    base = AutoModelForCausalLM.from_pretrained(
        FT["base_model"],
        quantization_config=bnb,
        device_map="auto" if device == "cuda" else None,
        token=hf_token,
    )
    if device == "cpu":
        base = base.to("cpu")
    base.eval()

    results = {}

    # 5. Evaluate base model (zero-shot, no adapter)
    print("\n--- Evaluating: Base Model (Zero-Shot) ---")
    results["base"] = run_evaluation(base, tokenizer, test_triples, voices, device, label="base")
    print(f"  BLEU-4: {results['base']['bleu4']:.4f}  |  ROUGE-L: {results['base']['rouge_l']:.4f}  |  n={results['base']['n_examples']}")

    # 6. Attach adapter → fine-tuned model (reuses same base, just adds LoRA layers)
    print("\n--- Attaching LoRA adapter ---")
    local_adapter = _resolve_path(FT["output_dir"])
    if local_adapter.exists():
        adapter_source = str(local_adapter)
        print(f"Loading adapter from local: {adapter_source}")
    else:
        adapter_source = FT.get("hub_adapter_id") or FT["output_dir"]
        print(f"Loading adapter from HF Hub: {adapter_source}")

    model = PeftModel.from_pretrained(base, adapter_source, token=hf_token)
    model.eval()

    # 7. Evaluate fine-tuned model
    print("\n--- Evaluating: Fine-Tuned Adapter ---")
    results["finetuned"] = run_evaluation(model, tokenizer, test_triples, voices, device, label="finetuned")
    print(f"  BLEU-4: {results['finetuned']['bleu4']:.4f}  |  ROUGE-L: {results['finetuned']['rouge_l']:.4f}  |  n={results['finetuned']['n_examples']}")

    # 8. Delta
    delta_bleu = results["finetuned"]["bleu4"] - results["base"]["bleu4"]
    delta_rouge = results["finetuned"]["rouge_l"] - results["base"]["rouge_l"]
    results["delta"] = {
        "bleu4": round(delta_bleu, 4),
        "rouge_l": round(delta_rouge, 4),
    }
    print(f"\nImprovement — BLEU-4: {delta_bleu:+.4f}  |  ROUGE-L: {delta_rouge:+.4f}")

    # 9. Save
    out_dir = _resolve_path("evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "baseline_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_dir / 'baseline_comparison.json'}")


if __name__ == "__main__":
    main()