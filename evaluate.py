"""
evaluate.py — Evaluate a trained model checkpoint and produce a detailed report
================================================================================
Run:  python evaluate.py [--model ./model] [--samples 2000]
"""

import argparse, json, os, warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch.nn.functional as F

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",   default="./model",  help="Path to fine-tuned model dir")
    p.add_argument("--samples", type=int, default=2000, help="Test samples to evaluate")
    return p.parse_args()


def run_evaluation(model_dir: str, n_samples: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  Evaluating model: {model_dir}")
    print(f"  Device          : {device.upper()}")
    print(f"{'='*60}\n")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model     = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device).eval()

    # Load data
    print("Loading AG News test split …")
    test_raw = load_dataset("ag_news", split="test").shuffle(seed=42).select(range(n_samples))

    texts  = test_raw["text"]
    labels = test_raw["label"]

    # Batched inference
    all_probs, all_preds, all_labels = [], [], []
    batch_size = 32
    print(f"Running inference on {n_samples} samples …")
    for i in range(0, n_samples, batch_size):
        batch_texts  = texts[i : i + batch_size]
        batch_labels = labels[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=-1)
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(batch_labels)
        if (i // batch_size) % 10 == 0:
            print(f"  {i}/{n_samples}")

    y_true  = np.array(all_labels)
    y_pred  = np.array(all_preds)
    y_proba = np.array(all_probs)

    # ── Metrics ──────────────────────────────────────────────────────────────
    acc    = accuracy_score(y_true, y_pred)
    f1_m   = f1_score(y_true, y_pred, average="macro")
    f1_w   = f1_score(y_true, y_pred, average="weighted")
    f1_per = f1_score(y_true, y_pred, average=None)

    # AUC-ROC (one-vs-rest)
    y_bin  = label_binarize(y_true, classes=list(range(4)))
    auc    = roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")

    report = classification_report(y_true, y_pred, target_names=LABEL_NAMES)

    print(f"\n{'─'*40}")
    print(f"  Accuracy       : {acc:.4f}")
    print(f"  F1 (macro)     : {f1_m:.4f}")
    print(f"  F1 (weighted)  : {f1_w:.4f}")
    print(f"  AUC-ROC (macro): {auc:.4f}")
    print(f"{'─'*40}")
    print(f"\n{report}")

    # ── Save metrics ─────────────────────────────────────────────────────────
    metrics = {
        "accuracy":     round(acc, 4),
        "f1_macro":     round(f1_m, 4),
        "f1_weighted":  round(f1_w, 4),
        "auc_roc":      round(auc, 4),
        "f1_per_class": {l: round(s, 4) for l, s in zip(LABEL_NAMES, f1_per)},
        "classification_report": report,
        "n_samples":    n_samples,
    }
    out_path = f"{RESULTS_DIR}/metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {out_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.4)

    # 1. Confusion matrix
    ax1 = fig.add_subplot(gs[0, 0])
    cm  = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax1)
    ax1.set_title("Confusion Matrix", fontweight="bold")
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True")

    # 2. Per-class F1
    ax2 = fig.add_subplot(gs[0, 1])
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    bars = ax2.bar(LABEL_NAMES, f1_per, color=colors, edgecolor="white", linewidth=1.2)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("F1-Score per Class", fontweight="bold")
    ax2.set_ylabel("F1-Score")
    for bar, v in zip(bars, f1_per):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=10)

    # 3. Confidence distribution (correct vs wrong)
    ax3 = fig.add_subplot(gs[1, 0])
    conf_correct = y_proba[np.arange(len(y_true)), y_pred][y_true == y_pred]
    conf_wrong   = y_proba[np.arange(len(y_true)), y_pred][y_true != y_pred]
    ax3.hist(conf_correct, bins=30, alpha=0.6, label="Correct", color="#55A868")
    ax3.hist(conf_wrong,   bins=30, alpha=0.6, label="Wrong",   color="#C44E52")
    ax3.set_title("Confidence Distribution", fontweight="bold")
    ax3.set_xlabel("Max Softmax Probability")
    ax3.set_ylabel("Count")
    ax3.legend()

    # 4. Summary metrics bar
    ax4 = fig.add_subplot(gs[1, 1])
    metric_names  = ["Accuracy", "F1 Macro", "F1 Weighted", "AUC-ROC"]
    metric_values = [acc, f1_m, f1_w, auc]
    bars2 = ax4.bar(metric_names, metric_values, color="#4C72B0", edgecolor="white")
    ax4.set_ylim(0, 1.12)
    ax4.set_title("Summary Metrics", fontweight="bold")
    for bar, v in zip(bars2, metric_values):
        ax4.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=10)

    fig.suptitle("BERT News Classifier — Evaluation Dashboard", fontsize=15, fontweight="bold")
    out_fig = f"{RESULTS_DIR}/evaluation_dashboard.png"
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Dashboard plot saved → {out_fig}\n")


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args.model, args.samples)
