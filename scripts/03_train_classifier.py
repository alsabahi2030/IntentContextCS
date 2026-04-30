#!/usr/bin/env python3
"""Step 3: Train the CodeBERT-based intent classifier."""

import os
import json
import pandas as pd
from src.intent_classification.classifier import IntentClassifier


def load_labeled_data():
    """Load and merge the two manually-labeled intent datasets."""
    # Chen et al. (2021) - 20K samples from Hu et al.'s Java dataset
    # Mu et al. (2023) - 20K samples from Funcom + TLC
    # After dedup and conflict resolution: 32,282 verified pairs

    chen_path = "data/raw/chen_et_al_labels.csv"
    mu_path = "data/raw/mu_et_al_labels.csv"

    datasets = []
    for path, source in [(chen_path, "chen"), (mu_path, "mu")]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["source"] = source
            datasets.append(df)
            print(f"  Loaded {len(df)} samples from {source}")
        else:
            print(f"  Warning: {path} not found")

    if not datasets:
        print("\nNo labeled data found. Please place the labeled datasets in data/raw/")
        print("Expected format: CSV with columns 'code', 'comment', 'intent'")
        print("\nSource datasets:")
        print("  - Chen et al. (2021): https://doi.org/10.1145/3439800")
        print("  - Mu et al. (2023): DOME dataset from ICSE'23")
        return [], [], []

    df = pd.concat(datasets, ignore_index=True)

    # Deduplicate by code+comment
    df["key"] = df["code"].astype(str) + "|||" + df["comment"].astype(str)
    # For duplicate keys with conflicting labels, keep the first (or resolve manually)
    df = df.drop_duplicates(subset="key", keep="first")
    df = df.drop(columns=["key"])

    # Normalize intent labels
    label_map = {
        "what": "what", "What": "what",
        "why": "why", "Why": "why",
        "how-to-use": "how-to-use", "usage": "how-to-use", "Usage": "how-to-use",
        "how-it-is-done": "how-it-is-done", "done": "how-it-is-done", "Done": "how-it-is-done",
        "property": "property", "Property": "property",
        "others": "others", "Others": "others", "other": "others",
    }
    df["intent"] = df["intent"].map(label_map).fillna("others")

    # Filter out "others" (too few and ambiguous)
    df = df[df["intent"] != "others"]

    print(f"\n  Final dataset: {len(df)} samples")
    print(f"  Intent distribution:")
    for intent, count in df["intent"].value_counts().items():
        print(f"    {intent}: {count} ({count/len(df)*100:.1f}%)")

    return df["code"].tolist(), df["comment"].tolist(), df["intent"].tolist()


def main():
    print("=== Intent Classifier Training ===\n")

    codes, comments, labels = load_labeled_data()
    if not codes:
        return

    classifier = IntentClassifier(model_name="microsoft/codebert-base")
    classifier.train(
        codes, comments, labels,
        epochs=10,
        batch_size=32,
        lr=2e-5,
        num_folds=10,
        save_dir="models/intent_classifier",
    )


if __name__ == "__main__":
    main()
