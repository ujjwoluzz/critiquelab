"""
CritiqueLab — Gradio App
Deploy to Hugging Face Spaces. All inference runs in-process.
"""
import sys
from pathlib import Path
import yaml
import gradio as gr

# ── Resolve PROJECT_ROOT robustly ─────────────────────────────────────────────
def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'config.yaml').exists():
            return p
    raise FileNotFoundError('config.yaml not found')

# If running on HF Spaces, the root is the current directory.
# If running locally from src/app/, we walk up to find config.yaml
PROJECT_ROOT = find_project_root(Path(__file__).resolve())
sys.path.insert(0, str(PROJECT_ROOT))

# ── Import our custom modules ─────────────────────────────────────────────────
# Fix 5: predict_tone_with_probs → predict_voice_with_probs
from src.classifier.predict import predict_voice_with_probs
from src.model.generate import generate_critique

# ── Load Config ───────────────────────────────────────────────────────────────
# encoding="utf-8" — same Windows fix as everywhere else
with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

APP_CFG = cfg["app"]

# config.yaml should now carry 4 voices: formalist, conceptual, emotional, critical
VOICES = APP_CFG.get("voices", {})
VOICE_CHOICES = list(VOICES.keys())


def run_critique(text: str, voice_name: str) -> tuple[str, str]:
    """
    Full pipeline: predict critical voice → generate critique in chosen voice.
    """
    if not text.strip():
        return "Please enter some text to critique.", ""

    # Stage 1: Voice prediction (Option B reframing — was "tone detection")
    voice_result = predict_voice_with_probs(text)
    predicted_voice = voice_result["predicted"]
    scores = voice_result["scores"]

    voice_info = (
        f"**Predicted critical voice:** `{predicted_voice}`\n\n"
        + "\n".join(f"- {k}: {v:.2%}" for k, v in scores.items())
    )

    # Stage 2: Generate critique
    # Fix 6: tone_label= removed from generate_critique signature
    critique = generate_critique(
        text=text,
        voice_name=voice_name,
    )

    return critique, voice_info


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(title="CritiqueLab", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # CritiqueLab
        **AI-powered creative critique assistant**

        Paste a creative writing excerpt and choose a critical voice.
        CritiqueLab predicts the critical voice that best fits the text and generates a critique in that voice.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Creative writing excerpt",
                placeholder="Paste your poem, prose, or creative text here...",
                lines=10,
            )
            voice_dropdown = gr.Dropdown(
                choices=VOICE_CHOICES,
                value=VOICE_CHOICES[0] if VOICE_CHOICES else None,
                label="Critical voice",
            )
            gr.Markdown(
                """
                - **Formalist** — focuses on structure, technique, formal elements
                - **Conceptual** — focuses on ideas, meaning, what the work argues
                - **Emotional** — focuses on emotional register, atmosphere, feeling
                - **Critical** — focuses on social context, power, and ideology
                """
            )
            submit_btn = gr.Button("Generate Critique", variant="primary")

        with gr.Column(scale=2):
            critique_output = gr.Textbox(
                label="Generated critique",
                lines=15,
                interactive=False,
            )
            voice_output = gr.Markdown(label="Voice prediction")

    submit_btn.click(
        fn=run_critique,
        inputs=[text_input, voice_dropdown],
        outputs=[critique_output, voice_output],
    )

    gr.Markdown(
        """
        ---
        *CritiqueLab · FGCT6020 · UCA · 2026*
        """
    )

if __name__ == "__main__":
    demo.launch()