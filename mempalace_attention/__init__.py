"""
mempalace-attention: Attention-weighted spreading activation for memory retrieval.

Finds what vector search misses by propagating signal through a message graph
with query-aware attention weighting.
"""

__version__ = "0.1.0"

from mempalace_attention.spreading import (
    build_message_graph,
    attention_spread,
    extract_content_keywords,
    has_preference_signal,
    is_recommendation_query,
    PREFERENCE_WORDS,
    RECOMMENDATION_WORDS,
)

__all__ = [
    "build_message_graph",
    "attention_spread",
    "extract_content_keywords",
    "has_preference_signal",
    "is_recommendation_query",
    "PREFERENCE_WORDS",
    "RECOMMENDATION_WORDS",
]
