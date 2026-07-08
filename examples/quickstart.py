#!/usr/bin/env python3
"""
Quick demo: attention-weighted spreading activation finds what search misses.

Run:
    pip install mempalace-attention
    python examples/quickstart.py
"""

import math
import re
from collections import Counter

import numpy as np

from mempalace_attention import (
    build_message_graph,
    attention_spread,
    extract_content_keywords,
    is_recommendation_query,
    has_preference_signal,
)


# ── Minimal TF-IDF search (stands in for any vector search) ──────────

def tfidf_search(query, corpus, top_k=5):
    """Bare-bones TF-IDF cosine search."""
    def tok(t):
        return re.findall(r'\b[a-zA-Z]{2,}\b', t.lower())

    doc_tokens = [tok(d) for d in corpus]
    df = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1
    vocab = sorted(df.keys())
    w2i = {w: i for i, w in enumerate(vocab)}
    dim = len(vocab)
    n = len(corpus)
    idf = np.array([math.log((n + 1) / (df[w] + 1)) + 1 for w in vocab])

    def vec(tokens):
        v = np.zeros(dim)
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        for w, c in tf.items():
            if w in w2i:
                v[w2i[w]] = (c / total) * idf[w2i[w]]
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    mat = np.array([vec(t) for t in doc_tokens])
    q = vec(tok(query))
    dist = 1.0 - mat @ q
    top = np.argsort(dist)[:top_k]
    return [(int(i), float(dist[i])) for i in top]


# ── Demo ──────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  mempalace-attention: Quick Demo")
    print("=" * 70)

    # Simulate a conversation history with a hidden preference
    conversation = [
        # Block 1: user states food preferences (the KEY evidence)
        ("user",      "I absolutely love spicy food. Thai and Sichuan are my favorites."),
        ("assistant", "A spice lover! Those cuisines have amazing heat."),
        ("user",      "The hotter the better. I grow my own habaneros at home."),
        ("assistant", "Growing your own peppers is dedication!"),

        # Block 2: filler — unrelated topics
        ("user",      "The weather has been really nice this week."),
        ("assistant", "It has! Perfect for outdoor activities."),
        ("user",      "I went for a walk in the park yesterday."),
        ("assistant", "That sounds refreshing."),
        ("user",      "Did you see the news about the Mars mission?"),
        ("assistant", "Yes, the new rover landed successfully."),
        ("user",      "Space exploration has come so far in recent decades."),
        ("assistant", "Private companies have accelerated the timeline."),
        ("user",      "I reorganized my closet this weekend."),
        ("assistant", "That can be very satisfying."),
        ("user",      "Just the basics, seasonal rotation and color coding."),
        ("assistant", "Color coding makes things easier to find."),

        # Block 3: user asks about restaurants in Portland
        ("user",      "I'm traveling to Portland next week for a tech conference."),
        ("assistant", "Portland has an amazing food scene."),
        ("user",      "I want restaurant recommendations for while I'm there."),
        ("assistant", "I'd be happy to help with that."),
    ]

    corpus = [msg for _, msg in conversation]
    speakers = [spk for spk, _ in conversation]

    query = "What restaurants would suit the user's taste in Portland?"
    target = "i absolutely love spicy food. thai and sichuan are my favorites."

    # Step 1: Raw TF-IDF search
    print(f"\n  Query: {query}")
    print(f"  Target evidence: '{target[:60]}...'")
    print(f"\n  --- Raw TF-IDF Search (top 5) ---")
    raw_results = tfidf_search(query, corpus, top_k=5)
    raw_found = False
    for rank, (idx, dist) in enumerate(raw_results):
        text = corpus[idx][:70]
        match = "  <-- TARGET" if target in corpus[idx].lower() else ""
        print(f"    #{rank+1} (dist={dist:.3f}) {text}{match}")
        if target in corpus[idx].lower():
            raw_found = True

    # Step 2: Build graph + spreading activation
    G = build_message_graph(corpus, speakers)
    print(f"\n  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    seed_results = [(f"msg_{idx}", dist) for idx, dist in raw_results]
    activations = attention_spread(query, G, seed_results, max_hops=2)

    # Step 3: Find preference candidates from spreading
    raw_set = {idx for idx, _ in raw_results}
    query_kw = extract_content_keywords(query)
    candidates = []
    for node, act in activations.items():
        msg_idx = int(node.split("_")[1])
        if msg_idx in raw_set:
            continue
        nd = G.nodes.get(node, {})
        if not nd.get("is_preference", False):
            continue
        quality = act
        if is_recommendation_query(query):
            quality *= 3.0
        kw = len(query_kw & nd.get("keywords", set()))
        if kw > 0:
            quality *= (1.0 + kw)
        candidates.append((msg_idx, quality, act))
    candidates.sort(key=lambda x: -x[1])

    print(f"\n  --- Spreading Activation Discoveries ---")
    if candidates:
        for msg_idx, quality, act in candidates[:3]:
            text = corpus[msg_idx][:70]
            match = "  <-- TARGET" if target in corpus[msg_idx].lower() else ""
            print(f"    msg_{msg_idx} (activation={act:.4f}, quality={quality:.4f}) {text}{match}")
    else:
        print("    (none)")

    # Step 4: Supplemented result
    supplemented = [idx for idx, _ in raw_results]
    added = 0
    for msg_idx, quality, act in candidates:
        if added >= 2:
            break
        if msg_idx not in set(supplemented):
            supplemented.append(msg_idx)
            added += 1

    spread_found = any(target in corpus[idx].lower() for idx in supplemented)

    print(f"\n  --- Final Supplemented Results (top {len(supplemented)}) ---")
    for rank, idx in enumerate(supplemented):
        text = corpus[idx][:70]
        source = "spreading" if idx not in raw_set else "search"
        match = "  <-- TARGET" if target in corpus[idx].lower() else ""
        print(f"    #{rank+1} [{source}] {text}{match}")

    # Summary
    print(f"\n{'=' * 70}")
    print(f"  Raw search found target: {'YES' if raw_found else 'NO'}")
    print(f"  With spreading found target: {'YES' if spread_found else 'NO'}")
    if spread_found and not raw_found:
        print("  >>> Spreading activation discovered the preference evidence!")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
