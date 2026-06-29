"""
News Topic Classifier — Fine-tune BERT on AG News Dataset
==========================================================
Run:  python train.py
Outputs:
  - ./model/          fine-tuned model + tokenizer
  - ./results/        evaluation metrics & confusion-matrix plot
"""

import os, json, time, warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_NAME   = "bert-base-uncased"
OUTPUT_DIR   = "./model"
RESULTS_DIR  = "./results"
MAX_LENGTH   = 128
BATCH_SIZE   = 16
EPOCHS       = 3
LR           = 2e-5
SEED         = 42

LABEL_NAMES  = ["World", "Sports", "Business", "Sci/Tech"]

os.makedirs(OUTPUT_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n{'='*60}")
print(f"  BERT News Classifier — Training")
print(f"  Device : {device.upper()}")
print(f"  Model  : {MODEL_NAME}")
print(f"{'='*60}\n")


# ─── 1. Load Dataset ──────────────────────────────────────────────────────────
print("[1/5] Loading AG News dataset …")
raw = load_dataset("ag_news")

# Subsample for faster demo (remove/increase for full training)
train_data = raw["train"].shuffle(seed=SEED).select(range(8000))
test_data  = raw["test"].shuffle(seed=SEED).select(range(2000))

print(f"  Train samples : {len(train_data)}")
print(f"  Test  samples : {len(test_data)}")
print(f"  Labels        : {LABEL_NAMES}\n")


# ─── 2. Tokenise ──────────────────────────────────────────────────────────────
print("[2/5] Tokenising …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

def tokenise(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,          # DataCollator handles dynamic padding
    )

train_tok = train_data.map(tokenise, batched=True, remove_columns=["text"])
test_tok  = test_data.map(tokenise,  batched=True, remove_columns=["text"])

# Rename HF column → labels (Trainer expects this)
train_tok = train_tok.rename_column("label", "labels")
test_tok  = test_tok.rename_column("label",  "labels")
train_tok.set_format("torch")
test_tok.set_format("torch")

collator = DataCollatorWithPadding(tokenizer=tokenizer)
print("  Done.\n")


# ─── 3. Load Model ────────────────────────────────────────────────────────────
print("[3/5] Loading pre-trained BERT …")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=4,
    id2label={i: l for i, l in enumerate(LABEL_NAMES)},
    label2id={l: i for i, l in enumerate(LABEL_NAMES)},
)
model.to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters : {total_params:,}")
print("  Done.\n")


# ─── 4. Training ──────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LR,
    weight_decay=0.01,
    warmup_ratio=0.1,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    logging_dir=f"{RESULTS_DIR}/logs",
    logging_steps=50,
    seed=SEED,
    fp16=(device == "cuda"),
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=test_tok,
    tokenizer=tokenizer,
    data_collator=collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

print("[4/5] Fine-tuning BERT …")
t0 = time.time()
trainer.train()
elapsed = time.time() - t0
print(f"  Training time : {elapsed/60:.1f} min\n")

# Save model
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"  Model saved → {OUTPUT_DIR}/\n")


# ─── 5. Evaluation ────────────────────────────────────────────────────────────
print("[5/5] Evaluating …")
preds_out  = trainer.predict(test_tok)
y_pred     = np.argmax(preds_out.predictions, axis=-1)
y_true     = preds_out.label_ids

acc        = accuracy_score(y_true, y_pred)
f1_macro   = f1_score(y_true, y_pred, average="macro")
f1_weighted = f1_score(y_true, y_pred, average="weighted")
report     = classification_report(y_true, y_pred, target_names=LABEL_NAMES)

print(f"\n  Accuracy   : {acc:.4f}")
print(f"  F1 (macro) : {f1_macro:.4f}")
print(f"  F1 (wtd)   : {f1_weighted:.4f}")
print(f"\n{report}")

# Persist metrics
metrics = {
    "accuracy":    round(acc, 4),
    "f1_macro":    round(f1_macro, 4),
    "f1_weighted": round(f1_weighted, 4),
    "classification_report": report,
    "training_time_min": round(elapsed / 60, 2),
}
with open(f"{RESULTS_DIR}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\n  Metrics saved → {RESULTS_DIR}/metrics.json")

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
    ax=ax,
)
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("True",      fontsize=12)
ax.set_title("Confusion Matrix — AG News (BERT)", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{RESULTS_DIR}/confusion_matrix.png", dpi=150)
print(f"  Confusion matrix → {RESULTS_DIR}/confusion_matrix.png")

print(f"\n{'='*60}")
print("  Training complete!")
print(f"{'='*60}\n")
