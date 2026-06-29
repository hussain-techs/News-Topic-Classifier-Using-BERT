"""
News Topic Classifier — Gradio Demo
====================================
Run:  python app.py
Opens a browser UI at http://localhost:7860

Works in THREE modes (auto-detected):
  1. Fine-tuned model found in ./model/   → uses your trained weights
  2. No model folder, internet available  → downloads bert-base-uncased
  3. No model, no internet                → keyword-based fallback (always works)
"""

import os, re, json, traceback
import gradio as gr

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_DIR   = "./model"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_EMOJI = {"World": "🌍", "Sports": "⚽", "Business": "💼", "Sci/Tech": "🔬"}
MAX_LENGTH  = 128

# ─── Globals ──────────────────────────────────────────────────────────────────
tokenizer   = None
model       = None
mode        = "unloaded"   # "bert" | "keyword"

# ─── Keyword fallback (zero-dependency) ───────────────────────────────────────
KEYWORDS = {
    0: ["war","peace","president","minister","government","election","military",
        "un ","nato","diplomat","sanction","treaty","vote","parliament","senate",
        "congress","troops","missile","nuclear","ceasefire","refugee","crisis",
        "united nations","security council","tension","middle east","ukraine",
        "russia","china","israel","gaza","conflict","policy","foreign"],
    1: ["football","soccer","tennis","basketball","cricket","golf","baseball",
        "hockey","nba","nfl","nhl","mlb","fifa","olympic","athlete","champion",
        "league","tournament","match","score","goal","win","defeat","season",
        "player","coach","transfer","stadium","world cup","premier","formula"],
    2: ["stock","market","economy","gdp","inflation","fed","interest rate","bank",
        "investment","profit","revenue","earnings","merger","acquisition","ipo",
        "startup","venture","trade","tariff","dow","nasdaq","s&p","financial",
        "billion","million","quarter","ceo","company","corporate","business",
        "fund","shares","dollar","euro","currency","retail","consumer"],
    3: ["technology","tech","ai","artificial intelligence","robot","software",
        "hardware","chip","processor","space","nasa","spacex","satellite","rocket",
        "telescope","planet","climate","science","research","study","scientist",
        "gene","dna","vaccine","drug","cancer","quantum","5g","cyber","hack",
        "data","privacy","app","smartphone","electric","autonomous","innovation"],
}

def keyword_classify(text: str):
    t = text.lower()
    scores = [0.0] * 4
    for label_id, words in KEYWORDS.items():
        for w in words:
            if w in t:
                scores[label_id] += 1.0
    total = sum(scores)
    if total == 0:
        scores = [0.25, 0.25, 0.25, 0.25]
        total  = 1.0
    probs = [s / total for s in scores]
    return probs


# ─── BERT loader ──────────────────────────────────────────────────────────────
def try_load_bert():
    """Try to load BERT. Returns True on success, False on any failure."""
    global tokenizer, model, mode
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        if os.path.isdir(MODEL_DIR):
            src = MODEL_DIR
            print(f"[app] Loading fine-tuned model from {MODEL_DIR} …")
        else:
            src = "bert-base-uncased"
            print("[app] No ./model/ found — downloading bert-base-uncased …")

        tokenizer = AutoTokenizer.from_pretrained(src, use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            src,
            num_labels=4,
            ignore_mismatched_sizes=True,
        )
        model.eval()
        mode = "bert"
        print("[app] BERT loaded OK ✓")
        return True

    except Exception as e:
        print(f"[app] BERT load failed → falling back to keyword mode.\n  Reason: {e}")
        traceback.print_exc()
        mode = "keyword"
        return False


# ─── Initialise on startup ────────────────────────────────────────────────────
try_load_bert()


# ─── Inference ────────────────────────────────────────────────────────────────
def classify(text: str):
    if not text or not text.strip():
        return {}, "⚠️ Please enter a headline or news text."

    try:
        if mode == "bert":
            import torch
            import torch.nn.functional as F

            inputs = tokenizer(
                text.strip(),
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
            )
            with torch.no_grad():
                logits = model(**inputs).logits
            probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()

        else:
            # keyword fallback
            probs = keyword_classify(text)

        top_i     = probs.index(max(probs))
        top_label = LABEL_NAMES[top_i]
        emoji     = LABEL_EMOJI[top_label]

        confidence_dict = {
            f"{LABEL_EMOJI[l]} {l}": round(p, 4)
            for l, p in zip(LABEL_NAMES, probs)
        }

        tag = "" if mode == "bert" else " *(keyword fallback — run train.py for BERT)*"
        summary = f"{emoji} **{top_label}** ({probs[top_i]*100:.1f}% confidence){tag}"
        return confidence_dict, summary

    except Exception as e:
        traceback.print_exc()
        return {}, f"❌ Error: {e}"


# ─── Examples ────────────────────────────────────────────────────────────────
EXAMPLES = [
    ["NASA's James Webb telescope captures stunning new images of distant galaxies"],
    ["Manchester United defeats Arsenal 3-1 in Premier League clash"],
    ["Federal Reserve raises interest rates by 25 basis points amid inflation concerns"],
    ["Apple unveils new M4 chip with breakthrough AI processing capabilities"],
    ["UN Security Council meets to discuss escalating tensions in the Middle East"],
    ["LeBron James breaks all-time NBA scoring record in Los Angeles"],
    ["Tesla reports record quarterly earnings driven by strong EV demand"],
    ["Breakthrough gene-editing therapy offers hope for rare genetic disorders"],
]

# ─── UI ───────────────────────────────────────────────────────────────────────
css = """
#title    { text-align: center; }
#subtitle { text-align: center; color: #555; margin-bottom: 8px; }
#mode-tag { text-align: center; font-size: 0.82em; color: #888; margin-top: -8px; }
"""

mode_label = "🤖 BERT model" if mode == "bert" else "🔑 Keyword fallback (run train.py to enable BERT)"

with gr.Blocks(
    title="AG News Classifier — BERT",
    theme=gr.themes.Soft(primary_hue="blue"),
    css=css,
) as demo:

    gr.Markdown("# 📰 News Topic Classifier", elem_id="title")
    gr.Markdown(
        "Fine-tuned **BERT** on the AG News dataset · "
        "4 categories: 🌍 World · ⚽ Sports · 💼 Business · 🔬 Sci/Tech",
        elem_id="subtitle",
    )
    gr.Markdown(f"**Inference mode:** {mode_label}", elem_id="mode-tag")

    with gr.Row():
        with gr.Column(scale=3):
            text_input = gr.Textbox(
                label="News headline or article snippet",
                placeholder="e.g. SpaceX successfully launches Starship into orbit …",
                lines=3,
            )
            with gr.Row():
                submit_btn = gr.Button("Classify", variant="primary")
                clear_btn  = gr.Button("Clear")

            gr.Examples(examples=EXAMPLES, inputs=text_input, label="Try an example →")

        with gr.Column(scale=2):
            result_label   = gr.Label(label="Confidence per category", num_top_classes=4)
            result_summary = gr.Markdown(label="Top prediction")

    with gr.Accordion("ℹ️  Model info", open=False):
        info_md = f"""
| Property | Value |
|----------|-------|
| Base model | `bert-base-uncased` |
| Dataset | AG News (120 K train / 7.6 K test) |
| Max sequence length | {MAX_LENGTH} tokens |
| Categories | World, Sports, Business, Sci/Tech |
| Framework | Hugging Face Transformers |
| Current mode | {mode_label} |
"""
        metrics_path = "./results/metrics.json"
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                m = json.load(f)
            info_md += f"""
**Evaluation on test set**

| Metric | Score |
|--------|-------|
| Accuracy | {m['accuracy']:.4f} |
| F1 macro | {m['f1_macro']:.4f} |
| F1 weighted | {m['f1_weighted']:.4f} |
"""
        gr.Markdown(info_md)

    submit_btn.click(fn=classify, inputs=text_input, outputs=[result_label, result_summary])
    text_input.submit(fn=classify, inputs=text_input, outputs=[result_label, result_summary])
    clear_btn.click(fn=lambda: ("", {}, ""), outputs=[text_input, result_label, result_summary])


if __name__ == "__main__":
    print(f"\nStarting Gradio app (mode={mode}) →  http://localhost:7860\n")
    demo.launch(share=False, server_port=7860)
