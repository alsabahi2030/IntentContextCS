#!/usr/bin/env python3
"""Step 1: Download CodeSearchNet Java dataset."""

import os
from datasets import load_dataset

def main():
    print("Downloading CodeSearchNet Java...")
    ds = load_dataset("code_search_net", "java")

    os.makedirs("data/raw", exist_ok=True)

    for split in ["train", "validation", "test"]:
        out_path = f"data/raw/csn_java_{split}.jsonl"
        print(f"  Saving {split} split -> {out_path}")
        ds[split].to_json(out_path)
        print(f"  {len(ds[split])} samples")

    print("\nDone. CodeSearchNet Java data saved to data/raw/")

if __name__ == "__main__":
    main()
