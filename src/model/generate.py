"""
CritiqueLab — Generation Wrapper
Loads the fine-tuned LLaMA adapter and generates critiques.
Local adapter takes priority; HF Hub adapter is the fallback (for Spaces).
"""
import os
import sys
from pathlib import Path
import yaml
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from src.utils.prompts import format_critique_prompt

_model = None
_tokenizer = None
_cfg = None


def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'config.yaml').exists():
            return p
    raise FileNotFoundError('config.yaml not found')


# Local dev: walk up to config.yaml.
# HF Spaces: config.yaml sits in cwd (or doesn't exist — fall back to env).
try:
    PROJECT_ROOT = find_project_root(Path(__file__).resolve())
except FileNotFoundError:
    PROJECT_ROOT = Path.cwd()

sys.path.insert(0, str(PROJECT_ROOT))


def _load():
    global _model, _tokenizer, _cfg
    if _model is not None:
        return

    cfg_path = PROJECT_ROOT / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}
    _cfg = cfg

    FT = cfg.get("finetuning", {})
    base_model_id = FT.get("base_model") or os.environ.get("CRITIQUE_LAB_BASE_MODEL")
    if not base_model_id:
        raise RuntimeError("No base_model in config.yaml and no CRITIQUE_LAB_BASE_MODEL env var.")

    hub_adapter_id = FT.get("hub_adapter_id") or os.environ.get("CRITIQUE_LAB_ADAPTER_ID")
    local_adapter = PROJECT_ROOT / FT.get("output_dir", "models/llama_lora")

    hf_token = os.environ.get("HF_TOKEN")

    # 1. Device & Quantization
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bnb = None
    if device == "cuda" and FT.get("load_in_4bit", True):
        bnb = BitsAndBytesConfig(
            load_in_4bit=FT["load_in_4bit"],
            bnb_4bit_quant_type=FT["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, FT["bnb_4bit_compute_dtype"]),
        )

    # 2. Tokenizer
    _tokenizer = AutoTokenizer.from_pretrained(base_model_id, token=hf_token)
    _tokenizer.pad_token = _tokenizer.eos_token

    # 3. Base model
    print(f"Loading base model {base_model_id} on {device}...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb,
        device_map="auto" if device == "cuda" else None,
        token=hf_token,
    )
    if device == "cpu":
        base = base.to("cpu")

    # 4. Adapter — local first, then HF Hub fallback
    if local_adapter.exists():
        adapter_source = str(local_adapter)
        print(f"Loading LoRA adapter from local path: {adapter_source}")
    elif hub_adapter_id:
        adapter_source = hub_adapter_id
        print(f"Loading LoRA adapter from HF Hub: {adapter_source}")
    else:
        raise FileNotFoundError(
            f"No adapter at {local_adapter} and no hub_adapter_id in config.yaml. "
            "Run 03_finetune_llama.ipynb locally, or push the adapter to HF Hub and set finetuning.hub_adapter_id."
        )

    _model = PeftModel.from_pretrained(base, adapter_source, token=hf_token)
    _model.eval()


def generate_critique(
    text: str,
    voice_name: str,
    max_new_tokens: int = 300,
) -> str:
    """
    Generate a critique for the given text in the chosen critical voice.
    Deterministic per call (seeded) so Phase 6 eval numbers are reproducible.
    """
    _load()

    # Use the shared prompt builder — guarantees train/inference format match.
    # Voice validation happens inside format_critique_prompt.
    prompt = format_critique_prompt(text, voice_name)

    model_device = next(_model.parameters()).device
    enc = _tokenizer(prompt, return_tensors="pt").to(model_device)

    # Seeded sampling — same prompt → same output across runs (Phase 6 reproducibility).
    # Different prompts still get varied outputs because the RNG state advances.
    torch.manual_seed(42)
    with torch.no_grad():
        out = _model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=_tokenizer.eos_token_id,
        )

    generated_ids = out[0][enc["input_ids"].shape[1]:]
    return _tokenizer.decode(generated_ids, skip_special_tokens=True).strip()