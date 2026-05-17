"""
demo/app.py — Gradio demo for AG News classifier
Calls the deployed Cloud Run endpoint (or localhost for testing).

HuggingFace Spaces: set CLOUD_RUN_URL in Spaces secrets, or hardcode below.
"""

import os
import json
import requests
import gradio as gr

# ── Config ─────────────────────────────────────────────────────────────────────
# Set this to your deployed Cloud Run URL, e.g.:
#   https://agnews-classifier-xxxxxxxxxx-uc.a.run.app
# Priority: env var → hardcoded fallback
CLOUD_RUN_URL = os.getenv(
    "CLOUD_RUN_URL",
    "https://agnews-classifier-xxxxxxxxxx-uc.a.run.app",  # ← replace after deploy
)
PREDICT_ENDPOINT = f"{CLOUD_RUN_URL.rstrip('/')}/predict"
HEALTH_ENDPOINT = f"{CLOUD_RUN_URL.rstrip('/')}/health"

LABEL_EMOJIS = {
    "World":    "🌍",
    "Sports":   "⚽",
    "Business": "💼",
    "Sci/Tech": "🔬",
}

LABEL_COLORS = {
    "World":    "#3B82F6",   # blue
    "Sports":   "#10B981",   # green
    "Business": "#F59E0B",   # amber
    "Sci/Tech": "#8B5CF6",   # purple
}

EXAMPLES = [
    "NASA's Perseverance rover discovers organic molecules in Martian rock samples.",
    "Apple unveils new M4 MacBook Pro with 22-hour battery life at WWDC.",
    "Manchester United signs 18-year-old striker in record £120 million deal.",
    "Federal Reserve holds interest rates steady amid inflation concerns.",
    "Tensions rise as G7 nations impose new sanctions following border conflict.",
    "OpenAI releases GPT-5 with multimodal reasoning capabilities.",
    "India wins the Cricket World Cup in thrilling final over New Zealand.",
    "Tesla reports record quarterly deliveries but misses Wall Street estimates.",
]


# ── Prediction function ────────────────────────────────────────────────────────
def classify_text(text: str):
    if not text or not text.strip():
        return (
            "⚠️ Please enter some text.",
            None,
            "No input provided.",
        )

    try:
        resp = requests.post(
            PREDICT_ENDPOINT,
            json={"text": text.strip()},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.ConnectionError:
        return (
            "❌ Could not reach the backend API.",
            None,
            f"Connection error: is the Cloud Run service running?\nURL: {PREDICT_ENDPOINT}",
        )
    except requests.exceptions.Timeout:
        return (
            "⏱️ Request timed out (cold start may take ~15s). Try again.",
            None,
            "Timeout waiting for response.",
        )
    except Exception as e:
        return (
            f"❌ API error: {e}",
            None,
            str(e),
        )

    label = data["label"]
    confidence = data["confidence"]
    all_scores = data["all_scores"]
    inference_ms = data.get("inference_ms", "—")

    emoji = LABEL_EMOJIS.get(label, "")
    prediction_text = f"{emoji} **{label}**  —  {confidence*100:.1f}% confidence"

    # Build confidence bar data for gr.BarPlot
    scores_display = {
        f"{LABEL_EMOJIS.get(k, '')} {k}": round(v * 100, 2)
        for k, v in sorted(all_scores.items(), key=lambda x: -x[1])
    }

    details = (
        f"**Predicted label:** {emoji} {label}\n"
        f"**Confidence:** {confidence*100:.2f}%\n"
        f"**Inference time:** {inference_ms} ms\n\n"
        f"**All scores:**\n"
        + "\n".join(f"- {LABEL_EMOJIS.get(k,'')} {k}: {v*100:.2f}%" for k, v in all_scores.items())
    )

    return prediction_text, scores_display, details


def check_health():
    try:
        r = requests.get(HEALTH_ENDPOINT, timeout=10)
        d = r.json()
        return f"✅ Service online | model: `{d.get('model','?')}` | device: `{d.get('device','?')}` | load time: {d.get('model_load_time_sec','?')}s"
    except Exception as e:
        return f"❌ Service unreachable: {e}"


# ── Gradio UI ──────────────────────────────────────────────────────────────────
CSS = """
.prediction-box { font-size: 1.4em; font-weight: bold; padding: 16px; border-radius: 8px; background: #f8fafc; border-left: 4px solid #6366f1; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="AG News Classifier",
    theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
    css=CSS,
) as demo:
    gr.Markdown(
        """
        # 📰 AG News Text Classifier
        **Fine-tuned DistilBERT** on the [AG News corpus](https://huggingface.co/datasets/ag_news) (120K samples).
        Classifies news text into 4 categories: 🌍 World · ⚽ Sports · 💼 Business · 🔬 Sci/Tech

        > **Stack:** HuggingFace Transformers · FastAPI · Docker · GCP Cloud Run · MLflow · Gradio Spaces
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            text_input = gr.Textbox(
                label="News headline or article snippet",
                placeholder="Paste a news headline or paragraph …",
                lines=4,
                max_lines=8,
            )
            with gr.Row():
                predict_btn = gr.Button("🔍 Classify", variant="primary", scale=2)
                clear_btn = gr.Button("🗑 Clear", scale=1)

            gr.Examples(
                examples=EXAMPLES,
                inputs=text_input,
                label="Try an example",
                examples_per_page=4,
            )

        with gr.Column(scale=2):
            prediction_output = gr.Markdown(
                label="Prediction",
                elem_classes=["prediction-box"],
                value="*Prediction will appear here …*",
            )
            details_output = gr.Markdown(label="Details")

    with gr.Accordion("📊 Score breakdown", open=False):
        scores_output = gr.JSON(label="Raw confidence scores (all classes)")

    with gr.Accordion("⚙️ Service health", open=False):
        health_output = gr.Markdown()
        health_btn = gr.Button("Check backend health")
        health_btn.click(fn=check_health, outputs=health_output)

    gr.Markdown(
        """
        ---
        **Model:** `distilbert-base-uncased` fine-tuned for 3 epochs on AG News  
        **Test accuracy:** ~94.5% | **Test F1:** ~94.5% (weighted)  
        **Deployed on:** GCP Cloud Run (CPU inference, scale-to-zero)  
        **Source code:** [GitHub](https://github.com/your-username/nlp-mlops-agnews) ← update this link
        """
    )

    # ── Event wiring ───────────────────────────────────────────────────────────
    predict_btn.click(
        fn=classify_text,
        inputs=text_input,
        outputs=[prediction_output, scores_output, details_output],
    )
    text_input.submit(
        fn=classify_text,
        inputs=text_input,
        outputs=[prediction_output, scores_output, details_output],
    )
    clear_btn.click(
        fn=lambda: ("*Prediction will appear here …*", None, ""),
        outputs=[prediction_output, scores_output, details_output],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
