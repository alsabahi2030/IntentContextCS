#!/usr/bin/env python3
"""Step 6: Generate intent-specific comments using LLM with selected contexts."""

import os
import json
import argparse
from tqdm import tqdm
from src.generation.generator import CommentGenerator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/test_with_selection.jsonl")
    parser.add_argument("--output", default="data/processed/test_with_comments.jsonl")
    parser.add_argument("--model", default="deepseek-reasoner",
                        help="LLM model for generation (deepseek-reasoner, o1, etc.)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit number of samples (for testing)")
    args = parser.parse_args()

    print(f"=== Comment Generation (model={args.model}) ===\n")

    if not os.path.exists(args.input):
        print(f"Error: {args.input} not found. Run 05_context_selection.py first.")
        return

    with open(args.input) as f:
        samples = [json.loads(line) for line in f]
    print(f"Loaded {len(samples)} samples")

    if args.max_samples:
        samples = samples[:args.max_samples]
        print(f"  Limited to {len(samples)} samples")

    generator = CommentGenerator(model=args.model)
    results = []
    errors = 0

    for sample in tqdm(samples, desc="Generating comments"):
        method_code = sample.get("method_body", "")
        intent = sample.get("predicted_intent", "what")
        selected_contexts = sample.get("selected_context_data", {})

        comment = generator.generate(method_code, intent, selected_contexts)

        if not comment:
            errors += 1
            comment = ""

        sample["generated_comment"] = comment
        results.append(sample)

    # Save
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"\nGenerated {len(results) - errors} comments ({errors} errors)")
    print(f"Output: {args.output}")

    # Show a few examples
    print("\n=== Sample Outputs ===")
    for sample in results[:3]:
        print(f"\n  Intent: {sample.get('predicted_intent', '?')}")
        print(f"  Reference:  {sample.get('reference_comment', '')[:100]}...")
        print(f"  Generated:  {sample.get('generated_comment', '')[:100]}...")
        print(f"  Contexts:   {list(sample.get('selected_context_data', {}).keys())}")


if __name__ == "__main__":
    main()
