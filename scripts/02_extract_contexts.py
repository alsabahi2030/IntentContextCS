#!/usr/bin/env python3
"""Step 2: Clone CodeSearchNet repos and extract contexts via srcML."""

import os
import json
from tqdm import tqdm
from src.context_extraction.extractor import ContextExtractor


def main():
    print("=== Context Extraction Pipeline ===")

    # Load CSN Java data to get repo URLs
    data_path = "data/raw/csn_java_test.jsonl"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run 01_download_data.py first.")
        return

    with open(data_path) as f:
        samples = [json.loads(line) for line in f]
    print(f"Loaded {len(samples)} test samples")

    # Get unique repo URLs
    repo_urls = list(set(s.get("repo", s.get("repository_name", "")) for s in samples))
    repo_urls = [u for u in repo_urls if u]
    # Convert repo names to GitHub URLs if needed
    repo_urls = [
        f"https://github.com/{u}" if not u.startswith("http") else u
        for u in repo_urls
    ]
    print(f"Found {len(repo_urls)} unique repositories")

    extractor = ContextExtractor(clone_dir="data/raw/repos")

    # Clone and extract
    all_contexts = {}
    for repo_url in tqdm(repo_urls, desc="Processing repos"):
        repo_path = extractor.clone_repo(repo_url)
        if repo_path is None:
            continue

        methods = extractor.process_repository(repo_path)
        for m in methods:
            key = f"{m['file_path']}::{m['method_name']}"
            all_contexts[key] = m

    print(f"\nExtracted contexts for {len(all_contexts)} methods")

    # Match with CSN test samples
    output_path = "data/processed/test_with_contexts.jsonl"
    os.makedirs("data/processed", exist_ok=True)
    matched = 0

    with open(output_path, "w") as fout:
        for sample in samples:
            func_name = sample.get("func_name", "")
            method_name = func_name.split(".")[-1] if "." in func_name else func_name

            # Try to find matching context
            ctx = None
            for key, val in all_contexts.items():
                if val["method_name"] == method_name:
                    ctx = val
                    break

            record = {
                "method_name": method_name,
                "method_body": sample.get("code", sample.get("whole_func_string", "")),
                "reference_comment": sample.get("summary", sample.get("docstring", "")),
                "func_name": func_name,
                "contexts": ctx["contexts"] if ctx else {
                    "caller": "N/A", "callee": "N/A", "sibling": "N/A",
                    "class_attribute": "N/A", "project": "N/A"
                },
            }
            fout.write(json.dumps(record) + "\n")
            if ctx:
                matched += 1

    print(f"Matched {matched}/{len(samples)} samples with contexts")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
