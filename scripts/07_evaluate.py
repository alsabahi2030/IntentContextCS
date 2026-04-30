#!/usr/bin/env python3
"""Step 7: Evaluate generated comments."""

import json
import argparse
import pandas as pd
from src.evaluation.metrics import evaluate_corpus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/test_with_comments.jsonl")
    parser.add_argument("--output", default="results/evaluation_results.json")
    parser.add_argument("--no-use", action="store_true", help="Skip USE metric")
    parser.add_argument("--no-side", action="store_true", help="Skip SIDE metric")
    args = parser.parse_args()

    with open(args.input) as f:
        samples = [json.loads(line) for line in f]
    print(f"Loaded {len(samples)} samples for evaluation")

    references = [s["reference_comment"] for s in samples]
    hypotheses = [s["generated_comment"] for s in samples]
    codes = [s["method_body"] for s in samples]
    intents = [s.get("predicted_intent", "unknown") for s in samples]

    # Overall metrics
    print("\nComputing metrics (this may take a while for USE/SIDE)...")
    avg_metrics, per_sample = evaluate_corpus(
        references, hypotheses, codes,
        use_use=not args.no_use,
        use_side=not args.no_side,
    )

    print("\n=== Overall Results ===")
    for metric, value in avg_metrics.items():
        print(f"  {metric.upper():10s}: {value:.4f}")

    # Per-intent breakdown
    print("\n=== Per-Intent Results ===")
    intent_groups = {}
    for i, intent in enumerate(intents):
        if intent not in intent_groups:
            intent_groups[intent] = []
        intent_groups[intent].append(per_sample[i])

    intent_results = {}
    for intent, metrics_list in sorted(intent_groups.items()):
        avg = {}
        for key in metrics_list[0]:
            avg[key] = sum(m[key] for m in metrics_list) / len(metrics_list)
        intent_results[intent] = avg
        print(f"  {intent:15s} (n={len(metrics_list):4d}): " +
              ", ".join(f"{k}={v:.4f}" for k, v in avg.items()))

    # Save results
    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    results = {"overall": avg_metrics, "per_intent": intent_results}
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")

if __name__ == "__main__":
    main()
