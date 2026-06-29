"""
preprocess.py — Tokenisation & dataset helpers for the AG News classifier
"""

from __future__ import annotations
import re
from typing import Dict, List

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer


LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


# ── Text cleaning ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Light cleaning: collapse whitespace, remove HTML artefacts."""
    text = re.sub(r"<[^>]+>", " ", text)           # strip HTML tags
    text = re.sub(r"&[a-z]+;", " ", text)           # HTML entities
    text = re.sub(r"\s+", " ", text)                # collapse spaces
    return text.strip()


# ── Dataset loading ────────────────────────────────────────────────────────────
def load_ag_news(
    train_size: int | None = None,
    test_size:  int | None = None,
    seed: int = 42,
) -> DatasetDict:
    """
    Load and optionally subsample the AG News dataset.

    Returns a DatasetDict with 'train' and 'test' splits, each having
    columns: text (str), label (int 0-3).
    """
    raw = load_dataset("ag_news")

    if train_size:
        raw["train"] = raw["train"].shuffle(seed=seed).select(range(train_size))
    if test_size:
        raw["test"] = raw["test"].shuffle(seed=seed).select(range(test_size))

    # Apply light text cleaning
    raw = raw.map(lambda ex: {"text": clean_text(ex["text"])})
    return raw


# ── Tokenisation ──────────────────────────────────────────────────────────────
def build_tokenised_datasets(
    dataset_dict: DatasetDict,
    tokenizer_name: str = "bert-base-uncased",
    max_length: int = 128,
) -> tuple[DatasetDict, AutoTokenizer]:
    """
    Tokenise all splits and return (tokenised_dataset_dict, tokenizer).
    The returned datasets have columns suitable for the HF Trainer:
      input_ids, attention_mask, token_type_ids, labels
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)

    def tokenise(batch: Dict[str, List]) -> Dict:
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        return enc

    tokenised = dataset_dict.map(tokenise, batched=True, remove_columns=["text"])
    tokenised = tokenised.rename_column("label", "labels")
    tokenised.set_format("torch")
    return tokenised, tokenizer


# ── Quick preview ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading AG News …")
    ds = load_ag_news(train_size=100, test_size=20)
    print(f"Train: {len(ds['train'])} | Test: {len(ds['test'])}")
    print(f"Example: {ds['train'][0]}")

    tok_ds, tok = build_tokenised_datasets(ds, max_length=64)
    print(f"\nTokenised train[0]: {tok_ds['train'][0]}")
    print("\nPreprocessing OK ✓")
