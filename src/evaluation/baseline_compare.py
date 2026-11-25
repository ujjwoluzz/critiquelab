"""
CritiqueLab — Baseline Comparison
Tests the core hypothesis: does fine-tuning improve critique quality
over the base LLaMA 3.2 1B with no fine-tuning?

Usage:
    python src/evaluation/baseline_compare.py
"""
import json
import numpy as np
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from src.utils.config import load_config
from src.utils.io import load_jsonl, load_splits, _resolve_path
from src.utils.prompts import format_critique_prompt
from src.classifier.predict import predict_voice
from src.evaluation.eval_generation import compute_bleu, compute_rouge_l


def generate_with_model(model, tokenizer, prompt: str, max_new_tokens: int, device: str) -> str:
    enc = tokenizer(prompt, return_tensors="pt").to(device)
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


def run_evaluation(model, tokenizer, test_triples, device, max_tokens=300):
    references, hypotheses = [], []
    for triple in test_triples:
        tone = predict_voice(triple["input"])
        # FIXED: Use the stored voice key
        voice_key = triple.get("voice", "formalist")
        
        prompt = format_critique_prompt(triple["input"], voice_key, tone)
        generated = generate_with_model(model, tokenizer, prompt, max_tokens, device)
        
        references.append(triple["output"])
        hypotheses.append(generated)
        
    bleu4 = compute_bleu(references, hypotheses)
    rouge_l = compute_rouge_l(references, hypotheses)
    return {"bleu4": bleu4, "rouge_l": rouge_l}


def main():
    cfg = load_config()
    FT = cfg["finetuning"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Setup Quantization
    bnb = BitsAndBytesConfig(
        load_in_4bit=FT["load_in_4bit"],
        bnb_4bit_quant_type=FT["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, FT["bnb_4bit_compute_dtype"]),
    )

    # 2. Load test split
    splits = load_splits()
    all_triples = load_jsonl(cfg["data"]["triples_file"])
    # FIXED: Filter by ID mapping
    test_triples = [t for t in all_triples if splits.get(t["id"]) == "test"]
    print(f"Test examples: {len(test_triples)}")

    # 3. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(FT["base_model"])
    tokenizer.pad_token = tokenizer.eos_token

    # 4. Load Base Model ONCE
    print(f"Loading base model on {device}...")
    base = AutoModelForCausalLM.from_pretrained(
        FT["base_model"], 
        quantization_config=bnb, 
        device_map="auto" if device == "cuda" else None
    )
    if device == "cpu":
        base = base.to("cpu")
    base.eval()

    results = {}

    # 5. Evaluate Base Model
    print("\n--- Evaluating: Base Model (Zero-Shot) ---")
    results["base"] = run_evaluation(base, tokenizer, test_triples, device)
    print(f"  BLEU-4: {results['base']['bleu4']:.4f}  |  ROUGE-L: {results['base']['rouge_l']:.4f}")

    # 6. Attach Adapter and Evaluate Fine-Tuned Model
    print("\n--- Evaluating: Fine-Tuned Adapter ---")
    adapter_path = _resolve_path(FT["output_dir"])
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter not found at {adapter_path}. Run finetune.py first.")
        
    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.eval()
    
    results["finetuned"] = run_evaluation(model, tokenizer, test_triples, device)
    print(f"  BLEU-4: {results['finetuned']['bleu4']:.4f}  |  ROUGE-L: {results['finetuned']['rouge_l']:.4f}")

    # 7. Calculate Delta
    delta_bleu = results["finetuned"]["bleu4"] - results["base"]["bleu4"]
    delta_rouge = results["finetuned"]["rouge_l"] - results["base"]["rouge_l"]
    results["delta"] = {"bleu4": round(delta_bleu, 4), "rouge_l": round(delta_rouge, 4)}
    print(f"\nImprovement — BLEU-4: {delta_bleu:+.4f}  |  ROUGE-L: {delta_rouge:+.4f}")

    # 8. Save
    out_dir = _resolve_path("outputs/logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "baseline_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_dir / 'baseline_comparison.json'}")


if __name__ == "__main__":
    main()