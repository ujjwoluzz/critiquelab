"""
Single source of truth for all prompt templates.
Used by finetune.py, generate.py, and the evaluation scripts.
"""
from src.utils.config import load_config


def format_instruction_prompt(instruction: str, input_text: str, response: str = "") -> str:
    """
    Alpaca-style prompt. During training, include the response.
    During inference, leave response empty — the model completes it.
    """
    return (
        f"### Instruction:\n{instruction}\n\n"
        f"### Input:\n{input_text}\n\n"
        f"### Response:\n{response}"
    )


def format_critique_prompt(input_text: str, voice: str) -> str:
    """
    Build the full inference prompt for a given critical voice.

    Option B reframing: voice is chosen by the user (or recommended by the
    voice classifier), not derived from a tone detector — so no tone context
    is appended to the instruction. The voice's instruction string stands alone.
    """
    cfg = load_config()
    voices = cfg["app"]["voices"]
    if voice not in voices:
        raise ValueError(f"Unknown voice '{voice}'. Choose from: {list(voices.keys())}")

    instruction = voices[voice]
    return format_instruction_prompt(instruction, input_text, response="")


def format_triple(triple: dict) -> str:
    """
    Format a stored instruction triple (with response) for training.
    """
    return format_instruction_prompt(
        triple["instruction"], triple["input"], triple["output"]
    )