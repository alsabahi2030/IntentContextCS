#!/usr/bin/env python3
"""Step 5: Run context selection strategies and fusion."""

import os
import json
import argparse
from tqdm import tqdm
from src.context_selection.token_overlap import token_overlap_selection
from src.context_selection.embedding_similarity import EmbeddingSelector
from src.context_selection.reasoning_llm import ReasoningLLMSelector
from src.context_selection.fusion import fuse_selections, get_precomputed_selection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["token", "embed", "reason", "all", "precomputed"],
                        default="all")
    parser.add_argument("--input", default="data/processed/test_with_contexts.jsonl")
    parser.add_argument("--output", default="data/processed/test_with_selection.jsonl")
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()

    print(f"Running context selection: strategy={args.strategy}, k={args.top_k}")

    # Load data
    with open(args.input) as f:
        samples = [json.loads(line) for line in f]
    print(f"  Loaded {len(samples)} samples")

    # Initialize selectors
    embed_selector = None
    reason_selector = None
    if args.strategy in ("embed", "all"):
        embed_selector = EmbeddingSelector()
    if args.strategy in ("reason", "all"):
        reason_selector = ReasoningLLMSelector()

    results = []
    for sample in tqdm(samples, desc="Selecting contexts"):
        contexts = sample["contexts"]
        comment = sample.get("reference_comment", "")
        method = sample.get("method_body", "")
        intent = sample.get("predicted_intent", "what")

        if args.strategy == "precomputed":
            selected = get_precomputed_selection(intent)
        elif args.strategy == "token":
            selected = token_overlap_selection(comment, method, contexts, args.top_k)
        elif args.strategy == "embed":
            selected = embed_selector.select_top_k(comment, contexts, args.top_k)
        elif args.strategy == "reason":
            selected = reason_selector.select(method, intent, comment, contexts)
        else:  # all -> fusion
            tok_sel = token_overlap_selection(comment, method, contexts, args.top_k)
            emb_sel = embed_selector.select_top_k(comment, contexts, args.top_k)
            rsn_sel = reason_selector.select(method, intent, comment, contexts)
            selected = fuse_selections(tok_sel, emb_sel, rsn_sel, args.top_k)

        sample["selected_contexts"] = selected
        sample["selected_context_data"] = {k: contexts[k] for k in selected if k in contexts}
        results.append(sample)

    # Save
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"\nSaved {len(results)} samples to {args.output}")

if __name__ == "__main__":
    main()
