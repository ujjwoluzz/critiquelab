# scripts/test_pipeline.py
import sys
import yaml
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier.train import main as train_classifier
from src.classifier.predict import predict_tone_with_probs
from src.model.generate import generate_critique

def run_test():
    print("--- 1. Testing Classifier Training (Dummy Data) ---")
    # Ensure config is set to a fast model for testing
    # (This requires distilbert-base-uncased to be in your config.yaml)
    train_classifier()

    print("\n--- 2. Testing Classifier Inference ---")
    test_text = "This is a test input to see what tone the model predicts."
    tone_res = predict_tone_with_probs(test_text)
    print(f"Predicted Tone: {tone_res['predicted']}")
    print(f"Scores: {tone_res['scores']}")

    print("\n--- 3. Testing Generation Pipeline (using tiny-gpt2) ---")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    print("Loading tiny-gpt2 as a stand-in for LLaMA...")
    tokenizer = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained("sshleifer/tiny-gpt2")
    
    # Patch the global variables in generate.py
    import src.model.generate as gen_module
    gen_module._tokenizer = tokenizer
    gen_module._model = model
    gen_module._cfg = yaml.safe_load(open(PROJECT_ROOT / "config.yaml"))

    model.to("cpu")

    critique = generate_critique(
        text=test_text,
        voice_name="formalist",
        tone_label=tone_res['predicted'],
        max_new_tokens=20 # Keep it short for testing
    )
    
    print(f"\nGenerated Critique:\n{critique}")
    print("\n--- End-to-End Test Complete! ---")

if __name__ == "__main__":
    run_test()