"""
Embedding-based Similarity Context Selection Strategy
Computes semantic similarity between comments and contexts using CodeBERT.
"""

import torch
import numpy as np
from typing import Dict, List
from transformers import RobertaTokenizer, RobertaModel


class EmbeddingSelector:
    """Select contexts based on CodeBERT embedding similarity."""

    def __init__(self, model_name: str = "microsoft/codebert-base", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        self.model = RobertaModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode(self, text: str) -> np.ndarray:
        """Encode text to a fixed-size vector using [CLS] token."""
        inputs = self.tokenizer(
            text, truncation=True, max_length=512,
            padding="max_length", return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
        return cls_embedding

    def cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def compute_similarities(self, comment: str,
                             contexts: Dict[str, str]) -> Dict[str, float]:
        """Compute cosine similarity between comment and each context type."""
        comment_emb = self.encode(comment)
        similarities = {}
        for ctx_type, ctx_text in contexts.items():
            if ctx_text == "N/A" or not ctx_text.strip():
                similarities[ctx_type] = 0.0
            else:
                ctx_emb = self.encode(ctx_text)
                similarities[ctx_type] = self.cosine_similarity(comment_emb, ctx_emb)
        return similarities

    def select_top_k(self, comment: str, contexts: Dict[str, str],
                     k: int = 2) -> List[str]:
        """Select top-K context types by embedding similarity."""
        sims = self.compute_similarities(comment, contexts)
        ranked = sorted(sims.items(), key=lambda x: x[1], reverse=True)
        return [ctx_type for ctx_type, _ in ranked[:k]]
