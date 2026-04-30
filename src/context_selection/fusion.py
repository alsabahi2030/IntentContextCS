"""
Majority-Vote Fusion of Three Context Selection Strategies

Combines token overlap, embedding similarity, and reasoning-LLM selections
into a unified context set via frequency-based voting.
"""

from typing import Dict, List, Tuple
from collections import Counter


def fuse_selections(
    token_selection: List[str],
    embedding_selection: List[str],
    reasoning_selection: List[str],
    k: int = 2
) -> List[str]:
    """
    Fuse three strategies' selections via majority voting.

    Each strategy nominates its top-K context types. We compute a selection
    frequency for each context type across the three strategies. The final
    selected contexts are those with the highest frequency, with ties broken
    by the order: reasoning > embedding > token (prioritizing higher-order
    reasoning when statistical signals are tied).

    Args:
        token_selection: Top-K from token overlap strategy
        embedding_selection: Top-K from embedding similarity strategy
        reasoning_selection: Top-K from reasoning-LLM strategy
        k: Number of final contexts to select

    Returns:
        List of k context type names, ranked by selection frequency
    """
    # Count frequency across all three strategies
    all_selections = token_selection + embedding_selection + reasoning_selection
    freq = Counter(all_selections)

    # Build ranked list with tie-breaking
    # Priority order for tie-breaking: reasoning > embedding > token
    priority = {}
    for rank, ctx in enumerate(reasoning_selection):
        priority[ctx] = min(priority.get(ctx, 99), rank)
    for rank, ctx in enumerate(embedding_selection):
        priority[ctx] = min(priority.get(ctx, 99), rank + 0.1)
    for rank, ctx in enumerate(token_selection):
        priority[ctx] = min(priority.get(ctx, 99), rank + 0.2)

    # Sort by frequency (desc), then priority (asc)
    candidates = sorted(
        freq.keys(),
        key=lambda c: (-freq[c], priority.get(c, 99))
    )

    return candidates[:k]


# Pre-computed selection policy from validation set analysis (Table 6)
# Used as fallback when per-sample selection is unavailable
PRECOMPUTED_POLICY = {
    "what":           ["callee", "sibling"],
    "why":            ["class_attribute", "sibling"],
    "how-to-use":     ["caller", "callee"],
    "how-it-is-done": ["callee", "sibling"],
    "property":       ["class_attribute", "sibling"],
}


def get_precomputed_selection(intent: str) -> List[str]:
    """Get pre-computed context selection for a given intent (fallback)."""
    return PRECOMPUTED_POLICY.get(intent, ["callee", "sibling"])
