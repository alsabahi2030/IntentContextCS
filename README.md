# IntentContextCS

**Intent-Specific Context-Aware Multi-Intent Code Comment Generation**

This repository contains the implementation of **IntentContextCS**, a framework that enhances multi-intent code comment generation by dynamically selecting intent-specific program contexts through a multi-strategy context selection pipeline.

## Overview

IntentContextCS combines three complementary context selection strategies:
1. **Token Overlap-based Selection** — lexical alignment between comments and contexts
2. **Embedding-based Similarity Selection** — semantic similarity via CodeBERT embeddings
3. **Reasoning-LLM-based Selection** — higher-order reasoning via DeepSeek-R1 / GPT-o1

These strategies are fused via **majority voting** to select the top-2 most relevant context types per developer intent, then passed to an LLM for intent-specific comment generation.

## Setup

```bash
git clone https://github.com/yk-ahead/IntentContextCS.git
cd IntentContextCS
pip install -r requirements.txt
```

### Prerequisites
- Python 3.9+
- [srcML](https://www.srcml.org/) installed and on PATH
- Git (for cloning CodeSearchNet repositories)

### API Keys (for LLM steps only)
Create a `.env` file:
```
DEEPSEEK_API_KEY=your_key
OPENAI_API_KEY=your_key
```

## Pipeline

```bash
python scripts/01_download_data.py        # Download CodeSearchNet Java
python scripts/02_extract_contexts.py     # Extract contexts via srcML
python scripts/03_train_classifier.py     # Train intent classifier (CodeBERT)
python scripts/04_label_intents.py        # Label test set intents
python scripts/05_context_selection.py    # Run selection strategies + fusion
python scripts/06_generate_comments.py    # Generate intent-specific comments
python scripts/07_evaluate.py             # Compute BLEU, ROUGE, METEOR, USE, SIDE
```

Steps 1-4 require no API keys. Steps 5-6 require DeepSeek/OpenAI API access.

## Citation

```bibtex
@article{alsabahi2026intentcontextcs,
  title={Intent-Specific Context-Aware Multi-Intent Code Comment Generation},
  author={Al-Sabahi, Kamal and Yang, Kang},
}
```

## License
MIT License
