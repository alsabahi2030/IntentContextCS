#!/usr/bin/env python3
"""Step 4: Label the test set with predicted intents using the trained classifier."""

import os
import json
import glob
from tqdm import tqdm
from src.intent_classification.classifier import IntentClassifier


def main():
    print("=== Intent Labeling ===\n")

    input_path = "data/processed/test_with_contexts.jsonl"
    output_path = "data/processed/test_with_intents.jsonl"

    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found. Run 02_extract_contexts.py first.")
        return

    # Find best model checkpoint
    model_dir = "models/intent_classifier"
    checkpoints = glob.glob(os.path.join(model_dir, "best_fold*.pt"))
    if not checkpoints:
        print(f"Error: No trained model found in {model_dir}. Run 03_train_classifier.py first.")
        return

    # Use fold 0 by default
    model_path = os.path.join(model_dir, "best_fold0.pt")
    if not os.path.exists(model_path):
        model_path = checkpoints[0]
    print(f"Using model: {model_path}")

    classifier = IntentClassifier()
    classifier.load(model_path)

    # Load data
    with open(input_path) as f:
        samples = [json.loads(line) for line in f]
    print(f"Loaded {len(samples)} samples")

    # Predict intents
    results = []
    for sample in tqdm(samples, desc="Predicting intents"):
        code = sample.get("method_body", "")
        comment = sample.get("reference_comment", "")
        intent = classifier.predict(code, comment)
        sample["predicted_intent"] = intent
        results.append(sample)

    # Save
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Summary
    from collections import Counter
    intent_counts = Counter(s["predicted_intent"] for s in results)
    print(f"\nLabeled {len(results)} samples:")
    for intent, count in intent_counts.most_common():
        print(f"  {intent}: {count} ({count/len(results)*100:.1f}%)")
    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
