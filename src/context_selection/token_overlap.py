"""
Token Overlap-based Context Selection Strategy
Computes lexical overlap between reference comments and context types.
"""

from typing import Dict, List, Tuple
from collections import Counter
import re


def tokenize(text: str) -> List[str]:
    """Simple tokenization: split on non-alphanumeric, lowercase, filter short."""
    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower())
    return [t for t in tokens if len(t) > 1]


def compute_overlap_ratio(comment_tokens: set, context_tokens: set,
                          method_tokens: set) -> float:
    """
    Compute D_type: fraction of comment tokens that appear in context
    but NOT in the method body.

    D_type = |set(y) - set(x)) ∩ set(c_type)| / |set(y)|
    """
    if not comment_tokens:
        return 0.0
    exclusive = (comment_tokens - method_tokens) & context_tokens
    return len(exclusive) / len(comment_tokens)


def compute_all_overlaps(comment: str, method_body: str,
                         contexts: Dict[str, str]) -> Dict[str, float]:
    """Compute token overlap for all context types."""
    y = set(tokenize(comment))
    x = set(tokenize(method_body))

    overlaps = {}
    for ctx_type, ctx_text in contexts.items():
        c = set(tokenize(ctx_text))
        overlaps[ctx_type] = compute_overlap_ratio(y, c, x)

    return overlaps


def select_top_k(overlaps: Dict[str, float], k: int = 2) -> List[str]:
    """Select top-K context types by overlap score."""
    ranked = sorted(overlaps.items(), key=lambda x: x[1], reverse=True)
    return [ctx_type for ctx_type, _ in ranked[:k]]


def token_overlap_selection(comment: str, method_body: str,
                            contexts: Dict[str, str], k: int = 2) -> List[str]:
    """Full token overlap selection pipeline."""
    overlaps = compute_all_overlaps(comment, method_body, contexts)
    return select_top_k(overlaps, k)
