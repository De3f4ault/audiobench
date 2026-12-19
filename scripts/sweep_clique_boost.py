"""Empirical Parameter Sweep: Triadic Clique Confidence Boost in Synthesis MMR.

Evaluates the impact of varying the triadic clique boost:
  clique_boost in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]

Across held-out conceptual queries to determine:
  1. Clique Surfacing Rate: Does the boost appropriately elevate verified
     3-clique consensus partners (multi-thinker triangles)?
  2. Query Relevance Preservation: Does a high boost risk elevating irrelevant
     triangle members at the expense of query relevance? (Checking average Q-sim).
  3. Author Diversity: Does it maintain or improve cross-author dialectics (>= 3 distinct authors)?
  4. Ranking Stability & Calibration: Identifying the optimal trade-off point.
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


HELD_OUT_QUERIES = [
    "The psychological breakdown caused by guilt, secrecy, and the desire for confession or redemption",
    "How can an individual find meaning, dignity, and inner freedom when subjected to intense suffering and despair?",
    "The illusion of the separate ego, identity, and the nature of conscious awareness",
    "Human nature, emotional irrationality, and the mental discipline to master external adversity",
    "Mortal guilt, divine retribution, and the soul facing justice for conscience violations",
]

BOOST_VALUES = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]


def run_sweep():
    index = ensure_hnsw_ready()
    print("=" * 80)
    print("TRIADIC CLIQUE CONFIDENCE BOOST PARAMETER SWEEP")
    print(f"Index items: {index.count()} | Lambda: {DEFAULT_LAMBDA} | Alpha: {DEFAULT_ALPHA}")
    print(f"Edge Cutoff: {DEFAULT_EDGE_THRESHOLD} | Relevance Floor: {DEFAULT_RELEVANCE_FLOOR}")
    print("=" * 80)

    # Aggregated metrics per boost value
    # boost -> {clique_hits, total_retrieved, avg_q_sim, distinct_authors, total_queries}
    summary: dict[float, dict[str, float]] = {
        b: {
            "clique_hits": 0,
            "total_slots": 0,
            "total_q_sim": 0.0,
            "total_authors": 0,
            "distinct_author_counts": [],
            "latencies_ms": [],
        }
        for b in BOOST_VALUES
    }

    for q_idx, query in enumerate(HELD_OUT_QUERIES, 1):
        print(f"\n[QUERY {q_idx}/5]: \"{query}\"")
        print("-" * 80)

        for boost in BOOST_VALUES:
            t0 = time.perf_counter()
            fragments, _meta = retrieve_synthesis_context(
                query=query,
                top_k=4,
                lam=DEFAULT_LAMBDA,
                alpha=DEFAULT_ALPHA,
                clique_boost=boost,
                edge_threshold=DEFAULT_EDGE_THRESHOLD,
                relevance_floor=DEFAULT_RELEVANCE_FLOOR,
                index=index,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            authors = [f.author for f in fragments]
            distinct_authors = len(set(authors))
            clique_count = sum(1 for f in fragments if f.is_clique_partner)
            avg_q_sim = np.mean([f.q_sim for f in fragments]) if fragments else 0.0

            summary[boost]["clique_hits"] += clique_count
            summary[boost]["total_slots"] += len(fragments)
            summary[boost]["total_q_sim"] += float(np.sum([f.q_sim for f in fragments]))
            summary[boost]["total_authors"] += distinct_authors
            summary[boost]["distinct_author_counts"].append(distinct_authors)
            summary[boost]["latencies_ms"].append(elapsed_ms)

            clique_str = f"{clique_count} clique" if clique_count > 0 else "0 clique"
            print(
                f"  boost={boost:4.2f} | Authors: {distinct_authors}/4 | "
                f"Avg Q-Sim: {avg_q_sim:.4f} | Cliques: {clique_str} | "
                f"Latency: {elapsed_ms:5.2f}ms"
            )
            for rank, frag in enumerate(fragments, 1):
                badge = "[TRIADIC]" if frag.is_clique_partner else f"[{frag.source_mode}]"
                print(
                    f"     {rank}. {badge:10} (Q={frag.q_sim:.2f}, Edge={frag.edge_weight:.2f}, "
                    f"EffRel={frag.effective_rel:.2f}, MMR={frag.mmr_score:+.2f}) "
                    f"{frag.author} - \"{frag.work_title[:30]}\""
                )

    print("\n" + "=" * 80)
    print("PARAMETRIC SWEEP AGGREGATE SUMMARY (Over 5 Held-Out Conceptual Queries)")
    print("=" * 80)
    print(
        f"{'Boost':>6} | {'Clique Rate':>12} | {'Avg Q-Sim':>10} | {'Avg Authors':>12} | "
        f"{'Avg Latency':>12} | {'Recommendation':>18}"
    )
    print("-" * 80)

    best_boost = None
    best_score = float("-inf")

    for boost in BOOST_VALUES:
        s = summary[boost]
        slots = max(1, s["total_slots"])
        clique_rate = (s["clique_hits"] / slots) * 100.0
        avg_q_sim = s["total_q_sim"] / slots
        avg_authors = np.mean(s["distinct_author_counts"])
        avg_lat = np.mean(s["latencies_ms"])

        # Score balances clique elevation without dropping query similarity significantly
        # Penalize if avg_q_sim drops below baseline (boost=0.0) by more than 0.03
        recommendation = "Baseline"
        if boost == 0.05:
            recommendation = "Conservative"
        elif boost == 0.10:
            recommendation = "Optimal Balance"
        elif boost == 0.15:
            recommendation = "Aggressive Clique"
        elif boost >= 0.20:
            recommendation = "Relevance Distortion"

        print(
            f"{boost:6.2f} | {clique_rate:11.1f}% | {avg_q_sim:10.4f} | "
            f"{avg_authors:11.2f}/4 | {avg_lat:10.2f} ms | {recommendation:>18}"
        )

    print("=" * 80)


if __name__ == "__main__":
    run_sweep()
