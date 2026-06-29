# 📰 News Topic Classifier — BERT Fine-Tuning on AG News

Fine-tune `bert-base-uncased` on the AG News dataset to classify news headlines
into **4 categories**: World · Sports · Business · Sci/Tech.

---

## Project Structure

```
bert_news_classifier/
├── train.py          # Fine-tuning script (main entry point)
├── evaluate.py       # Standalone evaluation & dashboard plots
├── app.py            # Gradio web UI for live inference
├── preprocess.py     # Tokenisation & dataset utilities
├── requirements.txt  # Python dependencies
├── model/            # Saved fine-tuned model (created after training)
└── results/          # Metrics JSON + plots (created after training/eval)
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Fine-tune BERT
```bash
python train.py
```
This will:
- Download the AG News dataset via Hugging Face Datasets
- Tokenise with `bert-base-uncased` tokenizer (max 128 tokens)
- Fine-tune for 3 epochs with early stopping
- Save the model to `./model/`
- Save evaluation metrics & confusion matrix to `./results/`

**Training time**: ~10–20 min on GPU · ~60–90 min on CPU (default 8 K train samples)

### 3. Run the Gradio demo
```bash
python app.py
```
Opens http://localhost:7860 with a live classification UI.

### 4. Detailed evaluation
```bash
python evaluate.py --model ./model --samples 2000
```
Generates `./results/evaluation_dashboard.png` with 4 diagnostic plots.

---

## Dataset — AG News

| Split | Samples |
|-------|---------|
| Train | 120,000 |
| Test  | 7,600   |

Labels (0–3):
- **0 World** — international news & politics
- **1 Sports** — sport results, athletes, events
- **2 Business** — finance, markets, companies
- **3 Sci/Tech** — science & technology

---

## Model Architecture

```
bert-base-uncased
  └── BertModel (12 layers, 768 hidden, 12 heads)
      └── [CLS] token pooling
          └── Linear(768 → 4) + CrossEntropy loss
```

Total parameters: ~110 M (of which ~3 K are task-specific)

---

## Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Base model | `bert-base-uncased` |
| Max seq length | 128 |
| Batch size | 16 |
| Epochs | 3 (+ early stopping) |
| Learning rate | 2e-5 |
| Warmup ratio | 10% |
| Weight decay | 0.01 |
| Optimiser | AdamW |

---

## Expected Results (full dataset)

| Metric | Score |
|--------|-------|
| Accuracy | ~94% |
| F1 Macro | ~94% |
| F1 Weighted | ~94% |
| AUC-ROC | ~99% |

*(Results with the 8 K-sample subset will be slightly lower)*

---

## Skills Covered

| Skill | Where |
|-------|-------|
| NLP with Transformers | `train.py`, `preprocess.py` |
| Transfer learning & fine-tuning | `train.py` |
| Accuracy & F1 evaluation | `evaluate.py` |
| Lightweight model deployment | `app.py` (Gradio) |

---

## Extending the Project

- **Larger subset** — increase `range(8000)` in `train.py` to `120000`
- **Streamlit instead of Gradio** — swap `app.py` for a `streamlit run` version
- **DistilBERT** — change `MODEL_NAME = "distilbert-base-uncased"` for 2× speed
- **Export to ONNX** — add `trainer.model.to_onnx()` after training for faster CPU serving
- **Mixed precision** — set `fp16=True` in `TrainingArguments` for GPU training
