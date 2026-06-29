"""
News Topic Classifier — Streamlit App
=======================================
Run:  streamlit run streamlit_app.py
Opens browser at http://localhost:8501
"""

import os, re, json, traceback
import streamlit as st

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="News Topic Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_DIR   = "./model"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_EMOJI = ["🌍", "⚽", "💼", "🔬"]
LABEL_COLOR = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
MAX_LENGTH  = 128

EXAMPLES = [
    "NASA's James Webb telescope captures stunning new images of distant galaxies",
    "Manchester United defeats Arsenal 3-1 in Premier League clash",
    "Federal Reserve raises interest rates by 25 basis points amid inflation concerns",
    "Apple unveils new M4 chip with breakthrough AI processing capabilities",
    "UN Security Council meets to discuss escalating tensions in the Middle East",
    "LeBron James breaks all-time NBA scoring record in Los Angeles",
    "Tesla reports record quarterly earnings driven by strong EV demand",
    "Breakthrough gene-editing therapy offers hope for rare genetic disorders",
]

# ─── Keyword fallback ─────────────────────────────────────────────────────────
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
        "startup","venture","trade","tariff","dow","nasdaq","financial",
        "billion","million","quarter","ceo","company","corporate","business",
        "fund","shares","dollar","euro","currency","retail","consumer"],
    3: ["technology","tech","ai","artificial intelligence","robot","software",
        "hardware","chip","processor","space","nasa","spacex","satellite","rocket",
        "telescope","planet","climate","science","research","study","scientist",
        "gene","dna","vaccine","drug","cancer","quantum","5g","cyber","hack",
        "data","privacy","app","smartphone","electric","autonomous","innovation"],
}

def keyword_classify(text):
    t = text.lower()
    scores = [0.0] * 4
    for lid, words in KEYWORDS.items():
        for w in words:
            if w in t:
                scores[lid] += 1.0
    total = sum(scores) or 1.0
    return [s / total for s in scores]

# ─── Model loader (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load BERT model once and cache it. Returns (tokenizer, model, mode_str)."""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        src = MODEL_DIR if os.path.isdir(MODEL_DIR) else "bert-base-uncased"
        label = "fine-tuned" if os.path.isdir(MODEL_DIR) else "base (random head)"

        tokenizer = AutoTokenizer.from_pretrained(src, use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            src, num_labels=4, ignore_mismatched_sizes=True
        )
        model.eval()
        return tokenizer, model, f"🤖 BERT ({label})"

    except Exception as e:
        return None, None, f"🔑 Keyword fallback  *(BERT unavailable: {e})*"

# ─── Inference ────────────────────────────────────────────────────────────────
def classify(text, tokenizer, model, mode):
    if "Keyword" in mode:
        return keyword_classify(text)

    import torch, torch.nn.functional as F
    inputs = tokenizer(
        text.strip(), return_tensors="pt",
        truncation=True, max_length=MAX_LENGTH, padding=True,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    return F.softmax(logits, dim=-1).squeeze().cpu().tolist()

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Header */
.main-title {
    font-size: 2.6rem; font-weight: 800;
    background: linear-gradient(135deg, #1a73e8, #6c3fc5);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0;
}
.subtitle {
    text-align: center; color: #666; font-size: 1rem; margin-top: 4px;
}
/* Result card */
.result-card {
    background: linear-gradient(135deg, #f8f9ff, #f0f4ff);
    border-radius: 16px; padding: 24px 28px;
    border: 1.5px solid #dde3ff; margin-top: 16px;
}
.result-label {
    font-size: 2rem; font-weight: 700; margin: 0;
}
.result-conf {
    font-size: 1rem; color: #555; margin-top: 4px;
}
/* Confidence bars */
.bar-row { margin: 10px 0; }
.bar-label { font-size: 0.95rem; font-weight: 600; margin-bottom: 3px; }
.bar-bg {
    background: #e8eaf6; border-radius: 8px;
    height: 22px; width: 100%; position: relative; overflow: hidden;
}
.bar-fill {
    height: 100%; border-radius: 8px;
    transition: width 0.5s ease;
    display: flex; align-items: center; padding-left: 10px;
    color: white; font-size: 0.82rem; font-weight: 600;
}
/* Example pills */
.example-pill {
    display: inline-block; background: #f0f4ff;
    border: 1px solid #c5cef7; border-radius: 20px;
    padding: 4px 14px; margin: 4px; font-size: 0.82rem;
    cursor: pointer; color: #3a4abf;
}
/* Mode badge */
.mode-badge {
    display:inline-block; padding: 3px 12px; border-radius:12px;
    font-size:0.8rem; font-weight:600;
    background:#e8f5e9; color:#2e7d32;
}
.mode-badge.keyword {
    background:#fff3e0; color:#e65100;
}
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    show_all = st.toggle("Show all category scores", value=True)
    show_info = st.toggle("Show model info", value=True)

    st.markdown("---")
    st.markdown("## 📋 About")
    st.markdown("""
**Model:** `bert-base-uncased`  
**Dataset:** AG News (120K samples)  
**Categories:** 4  
**Max tokens:** 128  
**Framework:** HuggingFace 🤗

---
**Run training first:**
```bash
python train.py
```
Then restart this app.
    """)

    st.markdown("---")
    if os.path.exists("./results/metrics.json"):
        with open("./results/metrics.json") as f:
            m = json.load(f)
        st.markdown("## 📊 Model Metrics")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy",   f"{m['accuracy']*100:.1f}%")
        c2.metric("F1 Macro",   f"{m['f1_macro']*100:.1f}%")
        c1.metric("F1 Weighted",f"{m['f1_weighted']*100:.1f}%")

# ─── Main UI ──────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">📰 News Topic Classifier</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Fine-tuned <b>BERT</b> on AG News &nbsp;·&nbsp; '
    '🌍 World &nbsp;⚽ Sports &nbsp;💼 Business &nbsp;🔬 Sci/Tech</p>',
    unsafe_allow_html=True,
)

# Load model
with st.spinner("⏳ Loading model…"):
    tokenizer, model, mode_str = load_model()

badge_class = "mode-badge keyword" if "Keyword" in mode_str else "mode-badge"
st.markdown(f'<span class="{badge_class}">{mode_str}</span>', unsafe_allow_html=True)
st.markdown("")

# ─── Input area ───────────────────────────────────────────────────────────────
col_input, col_result = st.columns([1.1, 1], gap="large")

with col_input:
    st.markdown("### ✍️ Enter News Text")

    # Example selector
    selected_example = st.selectbox(
        "Or pick an example:", ["— type your own —"] + EXAMPLES, index=0
    )

    default_text = "" if selected_example == "— type your own —" else selected_example
    user_text = st.text_area(
        "News headline or article snippet:",
        value=default_text,
        height=120,
        placeholder="e.g. SpaceX successfully launches Starship into orbit…",
        label_visibility="collapsed",
    )

    char_count = len(user_text)
    st.caption(f"{char_count} characters")

    classify_btn = st.button("🔍  Classify", type="primary", use_container_width=True)

# ─── Result area ──────────────────────────────────────────────────────────────
with col_result:
    st.markdown("### 📊 Prediction")

    if classify_btn or (selected_example != "— type your own —"):
        text_to_classify = user_text.strip()
        if not text_to_classify:
            st.warning("⚠️ Please enter some text first.")
        else:
            with st.spinner("Classifying…"):
                try:
                    probs    = classify(text_to_classify, tokenizer, model, mode_str)
                    top_i    = probs.index(max(probs))
                    top_prob = probs[top_i]
                    top_name = LABEL_NAMES[top_i]
                    top_emoji= LABEL_EMOJI[top_i]
                    top_color= LABEL_COLOR[top_i]

                    # Result card
                    st.markdown(f"""
<div class="result-card">
  <p class="result-label">{top_emoji} {top_name}</p>
  <p class="result-conf">Confidence: <b>{top_prob*100:.1f}%</b></p>
</div>
""", unsafe_allow_html=True)

                    st.markdown("")

                    # Confidence bars
                    if show_all:
                        st.markdown("**Confidence per category:**")
                        sorted_idx = sorted(range(4), key=lambda i: probs[i], reverse=True)
                        for i in sorted_idx:
                            pct = probs[i] * 100
                            st.markdown(f"""
<div class="bar-row">
  <div class="bar-label">{LABEL_EMOJI[i]} {LABEL_NAMES[i]}</div>
  <div class="bar-bg">
    <div class="bar-fill" style="width:{pct:.1f}%; background:{LABEL_COLOR[i]}">
      {pct:.1f}%
    </div>
  </div>
</div>""", unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"❌ Classification failed: {e}")
                    st.code(traceback.format_exc())
    else:
        st.info("👈 Enter a headline and click **Classify**")

# ─── Batch mode ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🗂️ Batch Classification")

batch_text = st.text_area(
    "Enter multiple headlines (one per line):",
    height=130,
    placeholder="NASA discovers water on Mars\nFed raises rates by 0.5%\nReal Madrid wins Champions League",
)

if st.button("🔍  Classify All", use_container_width=False):
    lines = [l.strip() for l in batch_text.strip().splitlines() if l.strip()]
    if not lines:
        st.warning("Please enter at least one headline.")
    else:
        results = []
        prog = st.progress(0, text="Classifying…")
        for idx, line in enumerate(lines):
            try:
                probs  = classify(line, tokenizer, model, mode_str)
                top_i  = probs.index(max(probs))
                results.append({
                    "Headline": line,
                    "Category": f"{LABEL_EMOJI[top_i]} {LABEL_NAMES[top_i]}",
                    "Confidence": f"{probs[top_i]*100:.1f}%",
                    "World %":    f"{probs[0]*100:.1f}",
                    "Sports %":   f"{probs[1]*100:.1f}",
                    "Business %": f"{probs[2]*100:.1f}",
                    "Sci/Tech %": f"{probs[3]*100:.1f}",
                })
            except Exception as e:
                results.append({"Headline": line, "Category": f"Error: {e}",
                                 "Confidence": "-"})
            prog.progress((idx+1)/len(lines), text=f"{idx+1}/{len(lines)} classified")

        prog.empty()
        import pandas as pd
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download CSV",
            df.to_csv(index=False),
            file_name="classifications.csv",
            mime="text/csv",
        )

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with 🤗 Hugging Face Transformers · Streamlit · BERT · AG News Dataset")
