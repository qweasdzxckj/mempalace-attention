"""
Attention-Weighted Spreading Activation for Memory Retrieval.

Core idea: vector search finds topically similar messages, but misses
messages that are *relationally* relevant (e.g., user preferences that
should inform recommendations). Spreading activation bridges this gap
by propagating signal through a message graph.

The attention mechanism is edge-aware: the query determines which types
of connections are worth following, not just which nodes are similar.
"""

import re
import math
import networkx as nx
import numpy as np
from collections import defaultdict


PREFERENCE_WORDS = {
    "prefer", "like", "love", "enjoy", "hate", "dislike", "avoid",
    "usually", "always", "never", "favorite", "best", "worst",
    "comfortable", "uncomfortable", "rather", "tend", "habit",
    "routine", "ritual", "style", "type", "kind", "fond",
    "passion", "interest", "hobby", "fan", "allergic", "sensitive",
}

RECOMMENDATION_WORDS = {
    "suggest", "recommend", "should", "could", "what", "which",
    "any", "some", "good", "best", "try", "idea", "tip", "advice",
    "option", "alternative", "how about", "what about",
}


def extract_content_keywords(text):
    """Extract meaningful keywords from text (lowercase, 3+ chars, no stopwords)."""
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "out", "off", "over", "under", "again",
        "further", "then", "once", "here", "there", "when", "where",
        "why", "how", "all", "both", "each", "few", "more", "most",
        "other", "some", "such", "no", "nor", "not", "only", "own",
        "same", "so", "than", "too", "very", "just", "don", "now",
        "and", "but", "or", "if", "that", "this", "these", "those",
        "it", "its", "you", "your", "i", "my", "me", "we", "our",
        "they", "their", "them", "he", "his", "him", "she", "her",
        "what", "which", "who", "whom", "whose",
    }
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    return {w for w in words if w not in STOPWORDS}


def has_preference_signal(text):
    """Check if text contains preference/trait indicators."""
    text_lower = text.lower()
    return any(w in text_lower for w in PREFERENCE_WORDS)


def is_recommendation_query(text):
    """Check if query is asking for recommendations/suggestions."""
    text_lower = text.lower()
    return any(w in text_lower for w in RECOMMENDATION_WORDS)


def build_message_graph(corpus, speakers):
    """
    Build a graph over messages with three types of edges:
    1. Keyword co-occurrence (shared meaningful words)
    2. Speaker identity (same speaker, proximity-weighted)
    3. Sequential adjacency (temporal)

    Args:
        corpus: list of message texts
        speakers: list of speaker labels (same length as corpus)

    Returns:
        networkx.Graph with nodes msg_0..msg_N, each annotated with
        idx, speaker, keywords, is_preference
    """
    G = nx.Graph()
    keyword_index = defaultdict(list)

    for i, (text, speaker) in enumerate(zip(corpus, speakers)):
        node_id = f"msg_{i}"
        keywords = extract_content_keywords(text)
        is_pref = has_preference_signal(text)

        G.add_node(node_id, idx=i, speaker=speaker,
                   keywords=keywords, is_preference=is_pref)

        for kw in keywords:
            keyword_index[kw].append(i)

    n = len(corpus)

    for kw, indices in keyword_index.items():
        if len(indices) < 2 or len(indices) > max(5, n * 0.15):
            continue
        for j in range(len(indices)):
            for k in range(j + 1, min(j + 10, len(indices))):
                n1, n2 = f"msg_{indices[j]}", f"msg_{indices[k]}"
                if G.has_edge(n1, n2):
                    data = G[n1][n2]
                    data["weight"] = min(data["weight"] + 0.15, 1.0)
                    data.setdefault("shared_keywords", set()).add(kw)
                else:
                    G.add_edge(n1, n2, type="keyword", weight=0.3,
                               shared_keywords={kw})

    speaker_groups = defaultdict(list)
    for i, s in enumerate(speakers):
        speaker_groups[s].append(i)

    for speaker, indices in speaker_groups.items():
        for j in range(len(indices)):
            for k in range(j + 1, min(j + 8, len(indices))):
                n1, n2 = f"msg_{indices[j]}", f"msg_{indices[k]}"
                dist = indices[k] - indices[j]
                weight = 0.2 * math.exp(-dist / 20.0)
                if not G.has_edge(n1, n2):
                    G.add_edge(n1, n2, type="speaker", weight=weight)

    for i in range(n - 1):
        n1, n2 = f"msg_{i}", f"msg_{i + 1}"
        if not G.has_edge(n1, n2):
            G.add_edge(n1, n2, type="temporal", weight=0.15)

    return G


def attention_spread(query_text, G, seed_results, max_hops=2,
                     min_activation=0.005, top_k_spread=20):
    """
    Spread activation from seed nodes through the graph.

    Attention is edge-aware:
    - If query keywords overlap with edge's shared keywords -> high attention
    - If query is recommendation-type and neighbor is a preference message -> boost
    - Speaker edges get moderate attention (user context is often relevant)

    Uses ADDITIVE accumulation: multiple paths reaching a node stack,
    making high-connectivity nodes (likely evidence) float up.

    Args:
        query_text: the query string
        G: message graph (from build_message_graph)
        seed_results: list of (node_id, distance) from vector search
        max_hops: maximum propagation depth
        min_activation: threshold below which propagation stops
        top_k_spread: max new nodes to return from spreading

    Returns:
        dict of {node_id: activation_score} for all activated nodes
    """
    query_keywords = extract_content_keywords(query_text)
    query_is_rec = is_recommendation_query(query_text)

    seed_set = set()
    activations = {}
    for node_id, distance in seed_results:
        activations[node_id] = 1.0 / (1.0 + distance)
        seed_set.add(node_id)

    visited_as_source = set()

    for hop in range(max_hops):
        decay = 0.65 ** (hop + 1)
        new_acts = {}

        for node, act in sorted(activations.items(), key=lambda x: -x[1]):
            if act < min_activation or node in visited_as_source:
                continue
            if node not in G:
                continue

            visited_as_source.add(node)

            for nb in G.neighbors(node):
                edge = G[node][nb]
                edge_type = edge.get("type", "unknown")
                base_weight = edge.get("weight", 0.2)

                attention = base_weight

                shared_kw = edge.get("shared_keywords", set())
                kw_overlap = len(query_keywords & shared_kw) if shared_kw else 0
                if kw_overlap > 0:
                    attention *= (1.0 + 0.8 * kw_overlap)

                nb_data = G.nodes.get(nb, {})
                if query_is_rec and nb_data.get("is_preference", False):
                    attention *= 3.0

                if edge_type == "speaker" and nb_data.get("is_preference", False):
                    attention *= 2.0

                nb_keywords = nb_data.get("keywords", set())
                nb_query_overlap = len(query_keywords & nb_keywords)
                if nb_query_overlap > 0:
                    attention *= (1.0 + 0.5 * nb_query_overlap)

                propagated = act * attention * decay
                if propagated > min_activation:
                    new_acts[nb] = new_acts.get(nb, 0) + propagated

        for node, act in new_acts.items():
            activations[node] = activations.get(node, 0) + act

    return activations
