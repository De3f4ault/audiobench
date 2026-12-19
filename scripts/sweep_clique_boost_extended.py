"""Extended Empirical Parameter Sweep: Triadic Clique Confidence Boost (20 Held-Out Queries).

Expands the evaluation set from 5 queries (20 slots) to 20 queries (80 slots)
across the entire library's topical breadth to break metric ties and provide
fine-grained statistical discrimination across:
  clique_boost in [0.00, 0.04, 0.08, 0.10, 0.12, 0.16, 0.20]

Metrics tracked:
  1. Clique Surfacing Count: Total clique slots occupied across 80 slots (granularity: 1.25%).
  2. Clique Rank Elevation: Average rank of clique members (1.0 = top, 4.0 = bottom).
  3. Query Relevance Delta: Mean Q-sim delta vs baseline (boost = 0.00).
  4. Author Diversity: Percentage of queries returning 4/4 distinct authors.
  5. High-Relevance Non-Clique Retention: Tracks whether non-clique thoughts with
     Q-sim >= 0.78 are preserved or crowded out by graph density.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np

from audiobench.memory.graph_linker import ensure_hnsw_ready
from audiobench.memory.synthesis_retriever import (
    retrieve_synthesis_context,
    SynthesisFragment,
    DEFAULT_LAMBDA,
    DEFAULT_ALPHA,
    DEFAULT_EDGE_THRESHOLD,
    DEFAULT_RELEVANCE_FLOOR,
)

# 20 Held-Out Conceptual Queries across different philosophical, psychological, and literary domains
EXTENDED_QUERIES = [
    # Ethics, Guilt, & Conscience
    "The psychological breakdown caused by guilt, secrecy, and the desire for confession or redemption",
    "Mortal guilt, divine retribution, and the soul facing justice for conscience violations",
    "Moral responsibility, duty, and the choice between personal survival and ethical conviction",
    "The conflict between institutional dogma and authentic personal conscience",
    
    # Suffering, Resilience, & Meaning
    "How can an individual find meaning, dignity, and inner freedom when subjected to intense suffering and despair?",
    "Mental endurance, physical discipline, and refusing to surrender to bodily agony or defeat",
    "Accepting mortality, grief, and the transience of human life without falling into nihilism",
    "Finding purpose and responsibility when all external circumstances are stripped away",

    # Ego, Identity, & Consciousness
    "The illusion of the separate ego, identity, and the nature of conscious awareness",
    "Mindfulness, detachment from inner chatter, and observing thoughts without judgment",
    "The distinction between intellectual knowledge and experiential spiritual awakening",
    "Social conditioning, the false persona, and waking up from societal illusions",

    # Human Nature, Psychology, & Rationality
    "Human nature, emotional irrationality, and the mental discipline to master external adversity",
    "The psychological mechanisms of self-deception, projection, and denial in human conflict",
    "Cognitive biases, misjudgment tendencies, and the evolutionary roots of human error",
    "Negotiation, empathy, and uncovering hidden emotional drivers in high-stakes conversations",

    # Classical Literature & Philosophical Conflict
    "Hubris, fatal ambition, and the tragic downfall of characters who overreach mortal bounds",
    "Solitude versus belonging: the existential isolation of the individual in society",
    "The tension between faith, doubt, and philosophical skepticism across generations",
    "Power, corruption, and the erosion of character in the pursuit of dominance",
]

BOOST_VALUES = [0.00, 0.04, 0.08, 0.10, 0.12, 0.16, 0.20]


def run_extended_sweep():
    index = ensure_hnsw_ready()
    total_queries = len(EXTENDED_QUERIES)
    total_slots = total_queries * 4

    print("=" * 90)
    print(f"EXTENDED CLIQUE BOOST SWEEP: 20 HELD-OUT QUERIES (80 EVALUATION SLOTS)")
    print(f"Index items: {index.count()} | Lambda: {DEFAULT_LAMBDA} | Alpha: {DEFAULT_ALPHA}")
    print(f"Edge Cutoff: {DEFAULT_EDGE_THRESHOLD} | Relevance Floor: {DEFAULT_RELEVANCE_FLOOR}")
    print("=" * 90)

    # boost -> metrics
    results: dict[float, dict[str, Any]] = {
        b: {
            "clique_slots": 0,
            "clique_ranks": [],
            "q_sims": [],
            "author_counts": [],
            "high_rel_displaced": 0,  # non-clique Q >= 0.78 dropped vs baseline
            "baseline_high_rel_ids": set(),
        }
        for b in BOOST_VALUES
    }

    # Baseline run to capture high-relevance non-clique items (Q >= 0.78)
    baseline_high_rel_per_query: list[set[int]] = []
    for q in EXTENDED_QUERIES:
        frags_base, _meta = retrieve_synthesis_context(
            query=q, top_k=4, clique_boost=0.00, index=index
        )
        high_rel = {f.expression_id for f in frags_base if f.q_sim >= 0.78 and not f.is_clique_partner}
        baseline_high_rel_per_query.append(high_rel)

    t_start = time.perf_counter()

    for q_idx, query in enumerate(EXTENDED_QUERIES, 1):
        base_high = baseline_high_rel_per_query[q_idx - 1]

        for boost in BOOST_VALUES:
            frags, _meta = retrieve_synthesis_context(
                query=query, top_k=4, clique_boost=boost, index=index
            )

            distinct_authors = len(set(f.author for f in frags))
            results[boost]["author_counts"].append(distinct_authors)

            curr_ids = {f.expression_id for f in frags}
            displaced = len(base_high - curr_ids)
            results[boost]["high_rel_displaced"] += displaced

            for rank, f in enumerate(frags, 1):
                results[boost]["q_sims"].append(f.q_sim)
                if f.is_clique_partner:
                    results[boost]["clique_slots"] += 1
                    results[boost]["clique_ranks"].append(rank)

    elapsed_s = time.perf_counter() - t_start

    print("\n" + "=" * 90)
    print(f"{'Boost':>6} | {'Clique Slots':>13} | {'Avg Q-Sim':>10} | {'Delta Q':>9} | "
          f"{'Avg Authors':>12} | {'Avg Clique Rank':>16} | {'High-Rel Loss':>13}")
    print("-" * 90)

    base_avg_q = np.mean(results[0.00]["q_sims"])

    for boost in BOOST_VALUES:
        r = results[boost]
        slots = r["clique_slots"]
        pct_slots = (slots / total_slots) * 100.0
        avg_q = np.mean(r["q_sims"])
        delta_q = avg_q - base_avg_q
        avg_auth = np.mean(r["author_counts"])
        avg_crank = np.mean(r["clique_ranks"]) if r["clique_ranks"] else float("nan")
        displaced = r["high_rel_displaced"]

        rank_str = f"{avg_crank:4.2f} / 4.0" if not np.isnan(avg_crank) else "N/A"

        print(
            f"{boost:6.2f} | {slots:3d}/80 ({pct_slots:4.1f}%) | {avg_q:10.4f} | "
            f"{delta_q:+8.4f} | {avg_auth:10.2f}/4.0 | {rank_str:>16} | "
            f"{displaced:4d} dropped"
        )

    print("=" * 90)
    print(f"Sweep across 20 queries (140 retrievals) completed in {elapsed_s:.2f}s")
    print("=" * 90)


if __name__ == "__main__":
    run_extended_sweep()
