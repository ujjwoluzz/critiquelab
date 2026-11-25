"""
CritiqueLab — Voice Classifier Inference Wrapper
Used by the Gradio app to predict the critical voice that best fits the input
text before generation. Option B reframing: voice recommender, not tone detector.
"""
import os
import sys
from pathlib import Path
import yaml
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Globals for singleton caching ─────────────────────────────────────────────
_model = None
_tokenizer = None
_cfg = None
_device = None


def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'config.yaml').exists():
            return p
    raise FileNotFoundError('config.yaml not found')


# Local dev: walk up to config.yaml.
# HF Spaces: config.yaml in cwd, or absent — fall back to env.
try:
    PROJECT_ROOT = find_project_root(Path(__file__).resolve())
except FileNotFoundError:
    PROJECT_ROOT = Path.cwd()

sys.path.insert(0, str(PROJECT_ROOT))


def _load():
    global _model, _tokenizer, _cfg, _device
    if _model is not None:
        return

    cfg_path = PROJECT_ROOT / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}

    _cfg = cfg.get("classifier", {})
    _device = "cuda" if torch.cuda.is_available() else "cpu"

    # Local path: PROJECT_ROOT / output_dir.
    # Hub fallback: explicit hub_model_id, else reuse output_dir as repo id.
    hub_model_id = (
        _cfg.get("hub_model_id")
        or _cfg.get("output_dir")
        or os.environ.get("CRITIQUE_LAB_CLASSIFIER_ID")
    )
    local_path = PROJECT_ROOT / _cfg.get("output_dir", "models/classifier")
    hf_token = os.environ.get("HF_TOKEN")

    if local_path.exists():
        source = str(local_path)
        print(f"Loading voice classifier from local path: {source}")
    elif hub_model_id:
        source = hub_model_id
        print(f"Loading voice classifier from HF Hub: {source}")
    else:
        raise FileNotFoundError(
            f"No classifier at {local_path} and no hub_model_id in config. "
            "Run src/classifier/train.py locally, or push the classifier to HF Hub "
            "and set classifier.output_dir (or hub_model_id) to the repo id."
        )

    _tokenizer = AutoTokenizer.from_pretrained(source, token=hf_token)
    _model = AutoModelForSequenceClassification.from_pretrained(
        source, token=hf_token
    ).to(_device)
    _model.eval()


def predict_voice(text: str) -> str:
    """Return the predicted critical voice label for the given text."""
    _load()
    enc = _tokenizer(
        text,
        max_length=_cfg["max_length"],
        truncation=True,
        return_tensors="pt",
    ).to(_device)

    with torch.no_grad():
        logits = _model(**enc).logits

    label_id = int(logits.argmax(-1).item())
    # Config is the source of truth — _model.config.id2label keys are strings
    # in HF and may be stale from pre-Option-B training. Use _cfg["labels"] directly.
    return _cfg["labels"][label_id]


def predict_voice_with_probs(text: str) -> dict:
    """Return the predicted voice label plus per-class confidence scores."""
    _load()
    enc = _tokenizer(
        text,
        max_length=_cfg["max_length"],
        truncation=True,
        return_tensors="pt",
    ).to(_device)

    with torch.no_grad():
        logits = _model(**enc).logits

    probs = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()
    labels = _cfg["labels"]

    return {
        "predicted": labels[int(torch.tensor(probs).argmax())],
        "scores": {l: round(p, 4) for l, p in zip(labels, probs)},
    }