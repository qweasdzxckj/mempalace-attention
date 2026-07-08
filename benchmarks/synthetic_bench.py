#!/usr/bin/env python3
"""
Spreading Activation Benchmark — self-contained TF-IDF version.

No external dependencies beyond mempalace-attention (networkx + numpy).
Tests 19 scenarios across 5 categories to measure how attention-weighted
spreading activation improves recall over raw vector search.

Usage:
    pip install mempalace-attention
    python benchmarks/synthetic_bench.py
"""

import json
import math
import re
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from mempalace_attention import (
    build_message_graph,
    attention_spread,
    extract_content_keywords,
    is_recommendation_query,
    has_preference_signal,
)


# ── TF-IDF Vector Search ──────────────────────────────────────────────

def tokenize(text):
    return re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())


class TFIDFIndex:
    def __init__(self, documents):
        self.docs = documents
        self.n = len(documents)
        self.vocab = {}
        self.idf = {}
        self.tfidf_matrix = None
        self._build()

    def _build(self):
        doc_tokens = [tokenize(d) for d in self.docs]
        df = Counter()
        for tokens in doc_tokens:
            for t in set(tokens):
                df[t] += 1

        vocab_list = sorted(df.keys())
        self.vocab = {w: i for i, w in enumerate(vocab_list)}
        dim = len(vocab_list)

        self.idf = np.zeros(dim)
        for w, idx in self.vocab.items():
            self.idf[idx] = math.log((self.n + 1) / (df[w] + 1)) + 1

        self.tfidf_matrix = np.zeros((self.n, dim))
        for i, tokens in enumerate(doc_tokens):
            tf = Counter(tokens)
            total = len(tokens) if tokens else 1
            for w, count in tf.items():
                if w in self.vocab:
                    self.tfidf_matrix[i, self.vocab[w]] = (count / total) * self.idf[self.vocab[w]]

        norms = np.linalg.norm(self.tfidf_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.tfidf_matrix = self.tfidf_matrix / norms

    def query(self, query_text, n_results=10):
        tokens = tokenize(query_text)
        q_vec = np.zeros(len(self.vocab))
        tf = Counter(tokens)
        total = len(tokens) if tokens else 1
        for w, count in tf.items():
            if w in self.vocab:
                q_vec[self.vocab[w]] = (count / total) * self.idf[self.vocab[w]]
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm
        similarities = self.tfidf_matrix @ q_vec
        distances = 1.0 - similarities
        top_indices = np.argsort(distances)[:n_results]
        return [(int(i), float(distances[i])) for i in top_indices]


STRONG_PREFERENCE_WORDS = {
    "prefer", "like", "love", "enjoy", "hate", "dislike", "avoid",
    "favorite", "always", "never", "fond", "passion", "allergic",
}


def has_strong_preference(text):
    text_lower = text.lower()
    return any(w in text_lower for w in STRONG_PREFERENCE_WORDS)


# ── Filler generator ──────────────────────────────────────────────────

FILLER_TOPICS = [
    [
        ("user", "The weather has been really nice this week."),
        ("assistant", "It has! Perfect for outdoor activities."),
        ("user", "I went for a walk in the park yesterday."),
        ("assistant", "That sounds refreshing. The parks are beautiful this time of year."),
    ],
    [
        ("user", "Did you see the news about the Mars mission?"),
        ("assistant", "Yes, it's fascinating. The new rover landed successfully."),
        ("user", "Space exploration has come so far in recent decades."),
        ("assistant", "It really has. Private companies have accelerated the timeline."),
    ],
    [
        ("user", "I've been trying to drink more water lately."),
        ("assistant", "Staying hydrated is important for overall health."),
        ("user", "I bought a new water bottle that tracks intake."),
        ("assistant", "Smart water bottles can be really helpful for building habits."),
    ],
    [
        ("user", "My neighbor got a new puppy last week."),
        ("assistant", "How exciting! What breed is it?"),
        ("user", "A golden retriever. Very energetic little thing."),
        ("assistant", "Golden retrievers are wonderful dogs. Very friendly breed."),
    ],
    [
        ("user", "I reorganized my closet this weekend."),
        ("assistant", "That can be very satisfying. Did you use any organizing system?"),
        ("user", "Just the basics — seasonal rotation and color coding."),
        ("assistant", "Color coding makes it much easier to find things quickly."),
    ],
    [
        ("user", "I watched a documentary about deep ocean creatures."),
        ("assistant", "The deep ocean is so mysterious. What did you learn?"),
        ("user", "There are creatures down there that create their own light."),
        ("assistant", "Bioluminescence is one of nature's most beautiful adaptations."),
    ],
    [
        ("user", "I need to get my car inspected next month."),
        ("assistant", "Regular inspections are important for safety."),
        ("user", "Yeah, and my registration renewal is coming up too."),
        ("assistant", "Good to take care of both at the same time."),
    ],
    [
        ("user", "I'm thinking about redecorating my living room."),
        ("assistant", "Any particular style you're considering?"),
        ("user", "Something more minimalist. Less clutter."),
        ("assistant", "Minimalist design can make a space feel much larger and calmer."),
    ],
    [
        ("user", "The traffic was terrible this morning."),
        ("assistant", "Rush hour can be stressful. Do you have a long commute?"),
        ("user", "About 45 minutes on a good day."),
        ("assistant", "Have you considered leaving earlier to beat the worst of it?"),
    ],
    [
        ("user", "I tried a new recipe for banana bread last night."),
        ("assistant", "Banana bread is a classic! How did it turn out?"),
        ("user", "Pretty good. A bit too sweet though, I'll reduce the sugar next time."),
        ("assistant", "Adjusting sugar is a common tweak. Some people use ripe bananas for natural sweetness."),
    ],
]


def make_large_corpus(key_messages, n_fillers=8):
    """Insert key messages into a corpus padded with filler conversations."""
    import random
    rng = random.Random(42)

    key_positions = []
    for km in key_messages:
        key_positions.append(km)

    available_fillers = list(range(len(FILLER_TOPICS)))
    rng.shuffle(available_fillers)
    filler_blocks = [FILLER_TOPICS[i % len(FILLER_TOPICS)] for i in available_fillers[:n_fillers]]

    all_blocks = list(filler_blocks)
    insert_positions = sorted(rng.sample(range(len(all_blocks) + 1), min(len(key_positions), len(all_blocks) + 1)))

    for pos_offset, (insert_pos, key_block) in enumerate(zip(insert_positions, key_positions)):
        all_blocks.insert(insert_pos + pos_offset, key_block)

    if len(insert_positions) < len(key_positions):
        for remaining in key_positions[len(insert_positions):]:
            all_blocks.append(remaining)

    corpus = []
    for block in all_blocks:
        corpus.extend(block)

    return corpus


def generate_test_items():
    items = []

    # ── DIRECT RECALL ──
    items.append({
        "category": "direct_recall",
        "corpus": make_large_corpus([
            [
                ("user", "I graduated from MIT in 2019 with a PhD in Machine Learning."),
                ("assistant", "MIT's ML program is world-class. What was your dissertation on?"),
                ("user", "I focused on attention mechanisms for sequence-to-sequence models."),
                ("assistant", "That's a very relevant area of research given current developments."),
            ],
        ]),
        "question": "Where did the user get their PhD and what was it in?",
        "evidence": ["I graduated from MIT in 2019 with a PhD in Machine Learning."],
    })

    items.append({
        "category": "direct_recall",
        "corpus": make_large_corpus([
            [
                ("user", "My daughter Elena is 6 years old and she's in first grade."),
                ("assistant", "First grade is such an exciting time for kids!"),
                ("user", "She's already reading chapter books, which is ahead of her class."),
                ("assistant", "That's impressive! She must love reading."),
            ],
        ]),
        "question": "How old is the user's daughter and what grade is she in?",
        "evidence": ["My daughter Elena is 6 years old and she's in first grade."],
    })

    items.append({
        "category": "direct_recall",
        "corpus": make_large_corpus([
            [
                ("user", "I work as a senior product manager at Stripe."),
                ("assistant", "Stripe is a great company. What products do you work on?"),
                ("user", "I lead the payments API team, about 12 engineers."),
                ("assistant", "That's a critical product for Stripe's business."),
            ],
        ]),
        "question": "What is the user's job and where do they work?",
        "evidence": ["I work as a senior product manager at Stripe."],
    })

    # ── PREFERENCE ──
    items.append({
        "category": "preference",
        "corpus": make_large_corpus([
            [
                ("user", "I absolutely love spicy food. Thai and Sichuan are my favorites."),
                ("assistant", "A spice lover! Those cuisines have amazing heat."),
                ("user", "The hotter the better honestly. I grow my own habaneros."),
                ("assistant", "Growing your own peppers is dedication!"),
            ],
            [
                ("user", "I'm traveling to Portland next week for a tech conference."),
                ("assistant", "Portland has an amazing food scene."),
                ("user", "I want restaurant recommendations for while I'm there."),
                ("assistant", "I'd be happy to help with that."),
            ],
        ], n_fillers=10),
        "question": "What restaurants would suit the user's taste in Portland?",
        "evidence": [
            "I absolutely love spicy food. Thai and Sichuan are my favorites.",
        ],
    })

    items.append({
        "category": "preference",
        "corpus": make_large_corpus([
            [
                ("user", "I'm an introvert. Large social gatherings drain me completely."),
                ("assistant", "That's completely understandable."),
                ("user", "I prefer small groups of 2-3 close friends at most."),
                ("assistant", "Quality over quantity in social interactions."),
            ],
            [
                ("user", "My birthday is next Saturday and my friends want to celebrate."),
                ("assistant", "That's sweet of them!"),
                ("user", "They asked me what kind of celebration I'd want."),
                ("assistant", "What are you thinking?"),
            ],
        ], n_fillers=10),
        "question": "What type of birthday party would be best for this user?",
        "evidence": [
            "I'm an introvert. Large social gatherings drain me completely.",
            "I prefer small groups of 2-3 close friends at most.",
        ],
    })

    items.append({
        "category": "preference",
        "corpus": make_large_corpus([
            [
                ("user", "I get really bad motion sickness in cars and on boats."),
                ("assistant", "That can limit travel options."),
                ("user", "I always prefer trains when possible. So smooth and comfortable."),
                ("assistant", "Trains are great for that."),
            ],
            [
                ("user", "Planning a trip from New York to Washington DC next month."),
                ("assistant", "That's a popular route."),
                ("user", "What's the best way to get there?"),
                ("assistant", "There are several options."),
            ],
        ], n_fillers=10),
        "question": "How should the user travel to Washington DC?",
        "evidence": [
            "I get really bad motion sickness in cars and on boats.",
            "I always prefer trains when possible. So smooth and comfortable.",
        ],
    })

    items.append({
        "category": "preference",
        "corpus": make_large_corpus([
            [
                ("user", "I'm really sensitive to caffeine. Even green tea keeps me awake."),
                ("assistant", "That's quite sensitive."),
                ("user", "I stick to herbal teas and decaf only."),
                ("assistant", "Good herbal options out there."),
            ],
            [
                ("user", "My boss invited the team out for drinks Friday evening."),
                ("assistant", "Team bonding is nice."),
                ("user", "Any suggestions for what I should order?"),
                ("assistant", "Sure, what kind of place is it?"),
            ],
        ], n_fillers=10),
        "question": "What should the user order at the team drinks outing?",
        "evidence": [
            "I'm really sensitive to caffeine. Even green tea keeps me awake.",
            "I stick to herbal teas and decaf only.",
        ],
    })

    items.append({
        "category": "preference",
        "corpus": make_large_corpus([
            [
                ("user", "I hate horror movies. They literally give me nightmares."),
                ("assistant", "Not everyone enjoys being scared."),
                ("user", "I love sci-fi and documentaries though. Interstellar is my all-time favorite."),
                ("assistant", "Great taste in films."),
            ],
            [
                ("user", "We're doing movie night this Friday with my roommates."),
                ("assistant", "Fun! Any ideas what to watch?"),
                ("user", "I need to pick something everyone will enjoy."),
                ("assistant", "What do your roommates like?"),
            ],
        ], n_fillers=10),
        "question": "What movie should the user pick for Friday movie night?",
        "evidence": [
            "I love sci-fi and documentaries though. Interstellar is my all-time favorite.",
            "I hate horror movies. They literally give me nightmares.",
        ],
    })

    # ── IMPLICIT CONNECTION ──
    items.append({
        "category": "implicit_connection",
        "corpus": make_large_corpus([
            [
                ("user", "I speak fluent Japanese. Lived in Tokyo for 3 years."),
                ("assistant", "That's impressive!"),
                ("user", "I still practice by watching anime without subtitles."),
                ("assistant", "Great way to keep skills sharp."),
            ],
            [
                ("user", "My company is expanding into Asian markets this year."),
                ("assistant", "International expansion is exciting."),
                ("user", "Management needs someone to lead the effort in East Asia."),
                ("assistant", "That's a big opportunity."),
                ("user", "I'm thinking about putting my name in for it."),
                ("assistant", "What makes you interested?"),
            ],
        ], n_fillers=10),
        "question": "Why would the user be qualified to lead the East Asian expansion?",
        "evidence": [
            "I speak fluent Japanese. Lived in Tokyo for 3 years.",
            "Management needs someone to lead the effort in East Asia.",
        ],
    })

    items.append({
        "category": "implicit_connection",
        "corpus": make_large_corpus([
            [
                ("user", "I have severe peanut allergy. I always carry an EpiPen."),
                ("assistant", "That's a serious condition."),
                ("user", "I have to read every food label carefully."),
                ("assistant", "Better safe than sorry with allergies."),
            ],
            [
                ("user", "My daughter turns 8 next week. She wants an ice cream party."),
                ("assistant", "How fun! At a shop or at home?"),
                ("user", "She wants to go to an ice cream parlor with her friends."),
                ("assistant", "There are some great options in town."),
                ("user", "We need to find the right place."),
                ("assistant", "What matters most to you when choosing?"),
            ],
        ], n_fillers=10),
        "question": "What safety concern should the user consider when choosing an ice cream shop for the birthday party?",
        "evidence": [
            "I have severe peanut allergy. I always carry an EpiPen.",
            "She wants to go to an ice cream parlor with her friends.",
        ],
    })

    items.append({
        "category": "implicit_connection",
        "corpus": make_large_corpus([
            [
                ("user", "I was a professional photographer for 10 years. Portraits and events."),
                ("assistant", "That's a substantial career!"),
                ("user", "I have a really strong eye for visual composition and design."),
                ("assistant", "Photography teaches you to see the world differently."),
            ],
            [
                ("user", "My engineering team is building a new consumer-facing mobile app."),
                ("assistant", "Exciting project!"),
                ("user", "We're looking for someone to lead the design and UX work."),
                ("assistant", "Good design is crucial for consumer apps."),
                ("user", "I'm wondering if I should put myself forward for it."),
                ("assistant", "What's making you consider it?"),
            ],
        ], n_fillers=10),
        "question": "Why is the user uniquely qualified to lead design for the mobile app?",
        "evidence": [
            "I have a really strong eye for visual composition and design.",
            "We're looking for someone to lead the design and UX work.",
        ],
    })

    items.append({
        "category": "implicit_connection",
        "corpus": make_large_corpus([
            [
                ("user", "I have chronic back pain. Doctor recommended swimming and yoga."),
                ("assistant", "Low-impact exercise is great for back issues."),
                ("user", "I've been doing yoga three times a week now."),
                ("assistant", "Consistency is key with rehabilitation."),
            ],
            [
                ("user", "My wife and I are planning an anniversary trip to Costa Rica."),
                ("assistant", "Costa Rica is beautiful!"),
                ("user", "We want to do adventure activities, not just relax on beaches."),
                ("assistant", "Costa Rica has tons of adventure options."),
                ("user", "What activities would you suggest for us?"),
                ("assistant", "Depends on your fitness level and any restrictions."),
            ],
        ], n_fillers=10),
        "question": "What adventure activities in Costa Rica would be safe given the user's health?",
        "evidence": [
            "I have chronic back pain. Doctor recommended swimming and yoga.",
            "We want to do adventure activities, not just relax on beaches.",
        ],
    })

    items.append({
        "category": "implicit_connection",
        "corpus": make_large_corpus([
            [
                ("user", "I played guitar for 15 years. Fingerstyle acoustic mostly."),
                ("assistant", "Fingerstyle takes real dedication."),
                ("user", "I also tutor high school math on weekends."),
                ("assistant", "Teaching is rewarding."),
            ],
            [
                ("user", "I've been looking for volunteer opportunities with youth."),
                ("assistant", "What kind of volunteering?"),
                ("user", "Something where I can share my personal skills and talents."),
                ("assistant", "There are many options for skill-based volunteering."),
            ],
        ], n_fillers=10),
        "question": "What unique skills could the user offer as a youth volunteer?",
        "evidence": [
            "I played guitar for 15 years. Fingerstyle acoustic mostly.",
            "Something where I can share my personal skills and talents.",
        ],
    })

    items.append({
        "category": "implicit_connection",
        "corpus": make_large_corpus([
            [
                ("user", "My thesis at Berkeley was on urban water conservation strategies."),
                ("assistant", "Berkeley's environmental program is excellent."),
                ("user", "I developed a new framework for residential water recycling."),
                ("assistant", "That sounds like important research."),
            ],
            [
                ("user", "I just bought a house with a huge backyard!"),
                ("assistant", "Congratulations!"),
                ("user", "I want to create an amazing garden but we have drought restrictions."),
                ("assistant", "Water-wise gardening is increasingly important."),
                ("user", "I need to be really smart about irrigation and water usage."),
                ("assistant", "Have you looked into drip irrigation systems?"),
            ],
        ], n_fillers=10),
        "question": "What professional expertise could help the user with their garden water challenges?",
        "evidence": [
            "My thesis at Berkeley was on urban water conservation strategies.",
            "I need to be really smart about irrigation and water usage.",
        ],
    })

    items.append({
        "category": "implicit_connection",
        "corpus": make_large_corpus([
            [
                ("user", "I speak fluent Mandarin. My mother is from Shanghai."),
                ("assistant", "Bilingual families are wonderful."),
                ("user", "I visit Shanghai every year and know the culture deeply."),
                ("assistant", "Having that personal connection is special."),
            ],
            [
                ("user", "My kid has a school project about Chinese culture and traditions."),
                ("assistant", "Interesting assignment!"),
                ("user", "They need to do a presentation with authentic cultural insights."),
                ("assistant", "That's a great learning opportunity."),
                ("user", "I want to help them make it really good."),
                ("assistant", "What aspects are they covering?"),
            ],
        ], n_fillers=10),
        "question": "How can the user uniquely help with their child's China project?",
        "evidence": [
            "I speak fluent Mandarin. My mother is from Shanghai.",
            "They need to do a presentation with authentic cultural insights.",
        ],
    })

    # ── CROSS SPEAKER ──
    items.append({
        "category": "cross_speaker",
        "corpus": make_large_corpus([
            [
                ("user", "I want to start investing but don't know where to begin."),
                ("assistant", "Do you have an emergency fund first?"),
                ("user", "Yes, about 6 months of expenses saved up."),
                ("assistant", "For beginners, the 80-20 approach works well: 80 percent in broad index funds like VTSAX, 20 percent in individual stocks for learning."),
                ("user", "The 80-20 split sounds perfect for me actually."),
                ("assistant", "It balances growth and learning."),
            ],
        ], n_fillers=10),
        "question": "What investment approach did the user decide to follow?",
        "evidence": [
            "For beginners, the 80-20 approach works well: 80 percent in broad index funds like VTSAX, 20 percent in individual stocks for learning.",
            "The 80-20 split sounds perfect for me actually.",
        ],
    })

    items.append({
        "category": "cross_speaker",
        "corpus": make_large_corpus([
            [
                ("user", "My team is choosing between React and Vue for a new project."),
                ("assistant", "For teams new to both, Vue has a gentler learning curve."),
                ("user", "Our devs know JavaScript but neither framework."),
                ("assistant", "With a 3-month deadline and new-to-framework team, Vue is the pragmatic choice."),
                ("user", "Good point. I'll propose Vue to the team."),
            ],
        ], n_fillers=10),
        "question": "What frontend framework was chosen and why?",
        "evidence": [
            "With a 3-month deadline and new-to-framework team, Vue is the pragmatic choice.",
            "Our devs know JavaScript but neither framework.",
        ],
    })

    # ── TEMPORAL CHAIN ──
    items.append({
        "category": "temporal_chain",
        "corpus": make_large_corpus([
            [
                ("user", "I applied for a promotion to Senior Engineer last month."),
                ("assistant", "How'd the interview go?"),
                ("user", "Technical was fine but I blanked during the behavioral interview."),
                ("assistant", "Those can be tricky."),
            ],
            [
                ("user", "Great news — I got the promotion!"),
                ("assistant", "Congratulations!"),
                ("user", "New role starts in January. I'll manage a team of 5."),
                ("assistant", "First time managing?"),
                ("user", "Yes, and honestly I'm quite nervous about leading people."),
                ("assistant", "That's natural for new managers."),
            ],
        ], n_fillers=10),
        "question": "What is the user anxious about regarding their promotion?",
        "evidence": [
            "New role starts in January. I'll manage a team of 5.",
            "Yes, and honestly I'm quite nervous about leading people.",
        ],
    })

    items.append({
        "category": "temporal_chain",
        "corpus": make_large_corpus([
            [
                ("user", "I signed up for my first marathon in October."),
                ("assistant", "Have you run long distances before?"),
                ("user", "I can do 10K comfortably. Using a 16-week training plan."),
                ("assistant", "How's training going?"),
            ],
            [
                ("user", "Pulled my hamstring in week 3 of training. Took a week off."),
                ("assistant", "Did you see a doctor?"),
                ("user", "Physio said I increased mileage too fast."),
                ("assistant", "The 10 percent rule is important."),
                ("user", "Back training now but much more conservative about pace."),
                ("assistant", "Smart approach."),
            ],
        ], n_fillers=10),
        "question": "What went wrong with the user's marathon training and what did they change?",
        "evidence": [
            "Pulled my hamstring in week 3 of training. Took a week off.",
            "Physio said I increased mileage too fast.",
        ],
    })

    return items


# ── Retrieval Functions ────────────────────────────────────────────────

def retrieve_raw(question, corpus, speakers, index, top_k):
    results = index.query(question, n_results=top_k)
    return [idx for idx, _ in results]


def retrieve_spreading(question, corpus, speakers, index, top_k):
    raw_results = index.query(question, n_results=top_k)
    raw_set = {idx for idx, _ in raw_results}

    seed_results = [(f"msg_{idx}", dist) for idx, dist in raw_results]

    G = build_message_graph(corpus, speakers)
    activations = attention_spread(question, G, seed_results, max_hops=2, min_activation=0.005)

    query_is_rec = is_recommendation_query(question)

    quality_spread = []
    for node, act in activations.items():
        msg_idx = int(node.split("_")[1])
        if msg_idx in raw_set:
            continue
        nd = G.nodes.get(node, {})
        is_pref = nd.get("is_preference", False)
        kw_overlap = len(extract_content_keywords(question) & nd.get("keywords", set()))

        quality = act
        if query_is_rec and is_pref:
            quality *= 3.0
        if kw_overlap > 0:
            quality *= (1.0 + kw_overlap)
        if is_pref:
            quality *= 1.5

        quality_spread.append((msg_idx, quality, act))

    quality_spread.sort(key=lambda x: -x[1])

    min_seed_act = min(activations.get(f"msg_{idx}", 0) for idx, _ in raw_results)
    inject_candidates = [(idx, q, a) for idx, q, a in quality_spread
                         if a > min_seed_act * 0.5]

    pref_candidates = [(idx, q, a) for idx, q, a in inject_candidates
                       if has_strong_preference(corpus[idx])]

    if not pref_candidates:
        return [idx for idx, _ in raw_results[:top_k]]

    n_inject = min(2, len(pref_candidates))

    result_indices = [idx for idx, _ in raw_results[:top_k - n_inject]]
    for idx, _, _ in pref_candidates[:n_inject]:
        if idx not in set(result_indices):
            result_indices.append(idx)

    while len(result_indices) < top_k:
        for idx, _ in raw_results:
            if idx not in set(result_indices):
                result_indices.append(idx)
                break
        else:
            break

    return result_indices[:top_k]


def retrieve_ablation(question, corpus, speakers, index, top_k):
    """Fixed-decay spreading, no attention weights. Same injection logic."""
    raw_results = index.query(question, n_results=top_k)
    raw_set = {idx for idx, _ in raw_results}

    seed_results = [(f"msg_{idx}", dist) for idx, dist in raw_results]

    G = build_message_graph(corpus, speakers)

    activations = {}
    for node_id, distance in seed_results:
        activations[node_id] = 1.0 / (1.0 + distance)

    visited = set()
    for hop in range(2):
        decay = 0.5 ** (hop + 1)
        new_acts = {}
        for node, act in list(activations.items()):
            if act < 0.005 or node not in G or node in visited:
                continue
            visited.add(node)
            for nb in G.neighbors(node):
                w = G[node][nb].get("weight", 0.2)
                propagated = act * w * decay
                if propagated > 0.005:
                    new_acts[nb] = new_acts.get(nb, 0) + propagated
        for node, act in new_acts.items():
            activations[node] = activations.get(node, 0) + act

    query_is_rec = is_recommendation_query(question)

    quality_spread = []
    for node, act in activations.items():
        msg_idx = int(node.split("_")[1])
        if msg_idx in raw_set:
            continue
        nd = G.nodes.get(node, {})
        is_pref = nd.get("is_preference", False)
        kw_overlap = len(extract_content_keywords(question) & nd.get("keywords", set()))

        quality = act
        if query_is_rec and is_pref:
            quality *= 3.0
        if kw_overlap > 0:
            quality *= (1.0 + kw_overlap)
        if is_pref:
            quality *= 1.5

        quality_spread.append((msg_idx, quality, act))

    quality_spread.sort(key=lambda x: -x[1])

    min_seed_act = min(activations.get(f"msg_{idx}", 0) for idx, _ in raw_results)
    inject_candidates = [(idx, q, a) for idx, q, a in quality_spread
                         if a > min_seed_act * 0.5]

    pref_candidates = [(idx, q, a) for idx, q, a in inject_candidates
                       if has_strong_preference(corpus[idx])]

    if not pref_candidates:
        return [idx for idx, _ in raw_results[:top_k]]

    n_inject = min(2, len(pref_candidates))

    result_indices = [idx for idx, _ in raw_results[:top_k - n_inject]]
    for idx, _, _ in pref_candidates[:n_inject]:
        if idx not in set(result_indices):
            result_indices.append(idx)

    while len(result_indices) < top_k:
        for idx, _ in raw_results:
            if idx not in set(result_indices):
                result_indices.append(idx)
                break
        else:
            break

    return result_indices[:top_k]


RETRIEVE_FNS = {
    "raw": retrieve_raw,
    "ablation": retrieve_ablation,
    "spreading": retrieve_spreading,
}


def evaluate_item(item, top_k, retrieve_fn):
    corpus = [msg[1] for msg in item["corpus"]]
    speakers = [msg[0] for msg in item["corpus"]]
    question = item["question"]
    evidence_texts = [e.strip().lower() for e in item["evidence"]]

    index = TFIDFIndex(corpus)
    retrieved_indices = retrieve_fn(question, corpus, speakers, index, top_k)
    retrieved_texts = [corpus[i].strip().lower() for i in retrieved_indices if i < len(corpus)]

    found = 0
    found_evidence = []
    missed_evidence = []
    for ev_text in evidence_texts:
        hit = False
        for ret_text in retrieved_texts:
            if ev_text in ret_text or ret_text in ev_text:
                hit = True
                break
        if hit:
            found += 1
            found_evidence.append(ev_text[:80])
        else:
            missed_evidence.append(ev_text[:80])

    recall = found / len(evidence_texts) if evidence_texts else 1.0
    return recall, {
        "found": found,
        "total_evidence": len(evidence_texts),
        "corpus_size": len(corpus),
        "retrieved_indices": retrieved_indices[:5],
        "found_evidence": found_evidence,
        "missed_evidence": missed_evidence,
    }


def run_benchmark(top_k=5):
    print(f"\n{'=' * 80}")
    print("  mempalace-attention: Spreading Activation Benchmark (TF-IDF)")
    print(f"{'=' * 80}")

    items = generate_test_items()
    cat_counts = defaultdict(int)
    for item in items:
        cat_counts[item["category"]] += 1

    print(f"  Total items: {len(items)}")
    for cat, count in sorted(cat_counts.items()):
        print(f"    {cat:25} {count} items")
    corpus_sizes = [len(item["corpus"]) for item in items]
    print(f"  Corpus sizes: {min(corpus_sizes)}-{max(corpus_sizes)} messages")
    print(f"  Top-k: {top_k}")
    print(f"{'─' * 80}")

    modes = ["raw", "ablation", "spreading"]
    results_by_mode = {}

    for mode in modes:
        print(f"\n  Running: {mode.upper()}")
        retrieve_fn = RETRIEVE_FNS[mode]
        all_recall = []
        per_category = defaultdict(list)
        details_log = []

        for i, item in enumerate(items):
            cat = item["category"]
            recall, details = evaluate_item(item, top_k, retrieve_fn)
            all_recall.append(recall)
            per_category[cat].append(recall)
            details_log.append({
                "category": cat,
                "question": item["question"][:80],
                "recall": recall,
                "corpus_size": details["corpus_size"],
                "found_evidence": details.get("found_evidence", []),
                "missed": details.get("missed_evidence", []),
            })

        avg_recall = sum(all_recall) / len(all_recall) if all_recall else 0
        print(f"    Done. avg_recall={avg_recall:.3f}")
        results_by_mode[mode] = {
            "avg_recall": avg_recall,
            "per_category": {k: sum(v)/len(v) for k, v in per_category.items()},
            "per_category_detail": {
                k: {
                    "recall": sum(v)/len(v),
                    "perfect": sum(1 for x in v if x >= 1.0),
                    "zero": sum(1 for x in v if x == 0),
                    "count": len(v),
                }
                for k, v in per_category.items()
            },
            "details": details_log,
        }

    # ─── Comparison Table ───
    print(f"\n{'=' * 80}")
    print("  RESULTS COMPARISON (top-k=%d)" % top_k)
    print(f"{'=' * 80}")

    header = f"  {'Category':25} {'N':>3} {'raw':>7} {'ablat':>7} {'spread':>7} {'Δ(s-r)':>7} {'Δ(s-a)':>7}"
    print(header)
    print(f"  {'─' * 67}")

    all_cats = sorted(set().union(*(r["per_category"].keys() for r in results_by_mode.values())))
    for cat in all_cats:
        raw_s = results_by_mode["raw"]["per_category"].get(cat, 0)
        abl_s = results_by_mode["ablation"]["per_category"].get(cat, 0)
        spr_s = results_by_mode["spreading"]["per_category"].get(cat, 0)
        d_raw = spr_s - raw_s
        d_abl = spr_s - abl_s
        detail = results_by_mode["spreading"]["per_category_detail"].get(cat, {})
        n = detail.get("count", 0)
        perf = detail.get("perfect", 0)
        s1 = "+" if d_raw >= 0 else ""
        s2 = "+" if d_abl >= 0 else ""
        print(f"  {cat:25} {n:>3} {raw_s:>6.3f}  {abl_s:>6.3f}  {spr_s:>6.3f}  {s1}{d_raw:>5.3f}  {s2}{d_abl:>5.3f}  ({perf}/{n})")

    print(f"  {'─' * 67}")
    raw_avg = results_by_mode["raw"]["avg_recall"]
    abl_avg = results_by_mode["ablation"]["avg_recall"]
    spr_avg = results_by_mode["spreading"]["avg_recall"]
    d = spr_avg - raw_avg
    d2 = spr_avg - abl_avg
    s1 = "+" if d >= 0 else ""
    s2 = "+" if d2 >= 0 else ""
    total_n = len(items)
    total_perf = sum(1 for d in results_by_mode["spreading"]["details"] if d["recall"] >= 1.0)
    print(f"  {'OVERALL':25} {total_n:>3} {raw_avg:>6.3f}  {abl_avg:>6.3f}  {spr_avg:>6.3f}  {s1}{d:>5.3f}  {s2}{d2:>5.3f}  ({total_perf}/{total_n})")

    # ─── Detailed miss comparison ───
    print(f"\n{'=' * 80}")
    print("  PER-ITEM COMPARISON (items where any mode missed evidence)")
    print(f"{'=' * 80}")
    for i, item in enumerate(items):
        raw_d = results_by_mode["raw"]["details"][i]
        abl_d = results_by_mode["ablation"]["details"][i]
        spr_d = results_by_mode["spreading"]["details"][i]
        if raw_d["recall"] < 1.0 or abl_d["recall"] < 1.0 or spr_d["recall"] < 1.0:
            print(f"\n  [{raw_d['category']}] corpus={raw_d['corpus_size']}msgs")
            print(f"    Q: {raw_d['question']}")
            print(f"    raw={raw_d['recall']:.2f}  ablation={abl_d['recall']:.2f}  spreading={spr_d['recall']:.2f}")
            if raw_d["missed"]:
                print(f"    raw MISSED: {raw_d['missed']}")
            if spr_d["missed"]:
                print(f"    spread MISSED: {spr_d['missed']}")
            if raw_d["recall"] < spr_d["recall"]:
                print(f"    >>> SPREADING WINS (+{spr_d['recall']-raw_d['recall']:.2f})")
            elif raw_d["recall"] > spr_d["recall"]:
                print(f"    >>> RAW WINS (+{raw_d['recall']-spr_d['recall']:.2f})")

    # Save
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = results_dir / f"synthetic_tfidf_{timestamp}.json"
    summary = {}
    for m, data in results_by_mode.items():
        summary[m] = {k: v for k, v in data.items()}
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Results saved: {out_path}")

    return results_by_mode


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="mempalace-attention benchmark (TF-IDF)")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    run_benchmark(top_k=args.top_k)
