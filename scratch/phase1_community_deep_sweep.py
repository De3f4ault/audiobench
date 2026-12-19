"""Phase 1: Deep Measurement & Empirical Sweep for Community Detection.

Runs without modifying any production code or schema.
Measures:
1. Canonical edge deduplication (Open Question #4)
2. Graph component structure & island analysis (Open Question #6)
3. Resolution parameter sweep (Open Question #1)
4. Seed stability via ARI and NMI (Open Question #2)
5. Medoid identification & TF-IDF term extraction (Open Question #5)
"""

from __future__ import annotations

import collections
import math
import re
import sqlite3
import time
from typing import Dict, List, Set, Tuple

import networkx as nx
import networkx.algorithms.community as nx_comm
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def run_sweep():
    print("=" * 80)
    print("PHASE 1: COMMUNITY DETECTION EMPIRICAL MEASUREMENT & SWEEP")
    print("=" * 80)

    db_path = "data/transcriptions.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # -------------------------------------------------------------------------
    # 1. Edge Auditing & Canonical Deduplication
    # -------------------------------------------------------------------------
    print("\n[1] EDGE AUDITING & CANONICAL DEDUPLICATION")
    cur.execute("""
        SELECT COUNT(*) 
        FROM expression_relations 
        WHERE relation_type = 'semantic' AND weight >= 0.78
    """)
    raw_count = cur.fetchone()[0]

    cur.execute("""
        SELECT 
            MIN(from_expression_id, to_expression_id) AS u,
            MAX(from_expression_id, to_expression_id) AS v,
            MAX(weight) AS max_w,
            AVG(weight) AS avg_w,
            MIN(weight) AS min_w,
            COUNT(*) AS directional_count
        FROM expression_relations
        WHERE relation_type = 'semantic' AND weight >= 0.78
        GROUP BY 1, 2
    """)
    deduped_rows = cur.fetchall()
    unique_edges = len(deduped_rows)
    reciprocal_pairs = sum(1 for r in deduped_rows if r[5] > 1)

    print(f"  • Raw directed rows in DB: {raw_count}")
    print(f"  • Unique undirected pairs: {unique_edges}")
    print(f"  • Reciprocal pairs (appearing both A->B and B->A): {reciprocal_pairs}")
    
    # Check weight divergence in reciprocal pairs
    divergences = [abs(r[2] - r[4]) for r in deduped_rows if r[5] > 1]
    if divergences:
        print(f"  • Reciprocal weight divergence: max={max(divergences):.4f}, avg={sum(divergences)/len(divergences):.4f}")
    else:
        print("  • Reciprocal weight divergence: 0 (symmetric weights)")

    # Build undirected graph using max_weight
    G = nx.Graph()
    for u, v, max_w, avg_w, min_w, d_cnt in deduped_rows:
        G.add_edge(u, v, weight=max_w)

    print(f"  • Graph G built: {G.number_of_nodes()} active nodes, {G.number_of_edges()} undirected edges.")

    # -------------------------------------------------------------------------
    # 2. Island & Component Analysis
    # -------------------------------------------------------------------------
    print("\n[2] ISLAND & CONNECTED COMPONENT ANALYSIS")
    cur.execute("SELECT COUNT(*) FROM expressions")
    total_expressions = cur.fetchone()[0]
    unlinked_expressions = total_expressions - G.number_of_nodes()

    components = sorted(nx.connected_components(G), key=len, reverse=True)
    num_components = len(components)
    giant_comp_size = len(components[0]) if components else 0
    giant_pct = (giant_comp_size / G.number_of_nodes() * 100) if G.number_of_nodes() else 0

    print(f"  • Total expressions in library: {total_expressions:,}")
    print(f"  • Expressions in semantic graph (degree >= 1): {G.number_of_nodes():,} ({G.number_of_nodes()/total_expressions*100:.1f}%)")
    print(f"  • Expressions with degree 0 (unlinked islands): {unlinked_expressions:,} ({unlinked_expressions/total_expressions*100:.1f}%)")
    print(f"  • Number of connected components in G: {num_components}")
    print(f"  • Giant connected component size: {giant_comp_size:,} nodes ({giant_pct:.1f}% of graph)")
    
    comp_sizes = [len(c) for c in components]
    size_counts = collections.Counter(comp_sizes)
    print("  • Component size distribution:")
    print(f"    - Giant component: {comp_sizes[0]} nodes")
    for size, cnt in sorted(size_counts.items(), reverse=True)[1:8]:
        print(f"    - {cnt} component(s) with {size} node(s)")

    # -------------------------------------------------------------------------
    # 3. Resolution Parameter Sweep
    # -------------------------------------------------------------------------
    print("\n[3] RESOLUTION PARAMETER SWEEP (seed=42)")
    print(f"{'Res':<6} | {'Comms':<6} | {'Macro(>=50)':<12} | {'Mid(10-49)':<11} | {'Micro(<10)':<11} | {'Macro Coverage':<15} | {'Modularity Q':<12} | {'Top 5 Sizes'}")
    print("-" * 105)

    resolutions = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]
    sweep_results = {}

    for res in resolutions:
        t0 = time.perf_counter()
        comms = nx_comm.louvain_communities(G, weight="weight", resolution=res, seed=42)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        
        q = nx_comm.modularity(G, comms, weight="weight")
        sizes = sorted([len(c) for c in comms], reverse=True)
        
        macro = [s for s in sizes if s >= 50]
        mid = [s for s in sizes if 10 <= s < 50]
        micro = [s for s in sizes if s < 10]
        macro_coverage = (sum(macro) / G.number_of_nodes()) * 100

        sweep_results[res] = {
            "comms": comms,
            "sizes": sizes,
            "q": q,
            "macro_count": len(macro),
            "macro_coverage": macro_coverage,
            "elapsed_ms": elapsed_ms
        }

        top5_str = str(sizes[:5])
        print(f"{res:<6.1f} | {len(comms):<6} | {len(macro):<12} | {len(mid):<11} | {len(micro):<11} | {macro_coverage:<14.1f}% | {q:<12.4f} | {top5_str}")

    # -------------------------------------------------------------------------
    # 4. Seed Stability Analysis (Adjusted Rand Index & NMI)
    # -------------------------------------------------------------------------
    print("\n[4] SEED STABILITY ANALYSIS ACROSS 5 RANDOM SEEDS")
    test_seeds = [42, 123, 777, 2026, 9999]
    test_resolutions = [0.4, 0.6, 0.8, 1.0]

    all_nodes = sorted(list(G.nodes()))
    node_to_idx = {node: i for i, node in enumerate(all_nodes)}

    print(f"{'Resolution':<12} | {'Avg Pairwise ARI':<18} | {'Min Pairwise ARI':<18} | {'Avg Pairwise NMI':<18} | {'Comm Count Range'}")
    print("-" * 85)

    for res in test_resolutions:
        partitions_labels = []
        comm_counts = []
        for s in test_seeds:
            comms = nx_comm.louvain_communities(G, weight="weight", resolution=res, seed=s)
            comm_counts.append(len(comms))
            labels = [0] * len(all_nodes)
            for c_id, comm in enumerate(comms):
                for n in comm:
                    labels[node_to_idx[n]] = c_id
            partitions_labels.append(labels)

        # Compute pairwise ARI and NMI
        aris = []
        nmis = []
        for i in range(len(test_seeds)):
            for j in range(i + 1, len(test_seeds)):
                aris.append(adjusted_rand_score(partitions_labels[i], partitions_labels[j]))
                nmis.append(normalized_mutual_info_score(partitions_labels[i], partitions_labels[j]))

        avg_ari = sum(aris) / len(aris)
        min_ari = min(aris)
        avg_nmi = sum(nmis) / len(nmis)
        range_str = f"{min(comm_counts)} - {max(comm_counts)}"

        print(f"{res:<12.1f} | {avg_ari:<18.4f} | {min_ari:<18.4f} | {avg_nmi:<18.4f} | {range_str}")

    # -------------------------------------------------------------------------
    # 5. Medoid Identification & Distinctive Term (TF-IDF) Extraction
    # -------------------------------------------------------------------------
    print("\n[5] MEDOID IDENTIFICATION & TF-IDF DISTINCTIVE TERM EXTRACTION")
    # We examine resolution=0.6 and resolution=0.8
    chosen_res = 0.6
    print(f"Examining Top 5 Macro-Communities for Resolution = {chosen_res}:\n")

    chosen_comms = sorted(sweep_results[chosen_res]["comms"], key=len, reverse=True)

    # Pre-fetch text and metadata for all graph nodes
    node_ids = list(G.nodes())
    id_placeholders = ",".join("?" * len(node_ids))
    
    cur.execute(f"""
        SELECT e.id, e.content, w.title, w.author
        FROM expressions e
        LEFT JOIN works w ON e.work_id = w.id
        WHERE e.id IN ({id_placeholders})
    """, node_ids)
    
    expr_meta = {}
    for eid, content, title, author in cur.fetchall():
        expr_meta[eid] = {
            "content": content or "",
            "title": title or "Unknown Work",
            "author": author or "Unknown Author"
        }

    # Stopwords list for lightweight TF-IDF
    stopwords = {
        "the", "and", "to", "of", "a", "in", "that", "is", "i", "it", "you", "for", "as", "with",
        "was", "on", "be", "at", "by", "this", "are", "have", "not", "but", "had", "they", "from",
        "we", "which", "or", "an", "were", "what", "their", "one", "all", "there", "so", "can",
        "my", "if", "would", "about", "who", "get", "which", "go", "me", "when", "make", "can",
        "like", "time", "no", "just", "him", "know", "take", "people", "into", "year", "your",
        "good", "some", "could", "them", "see", "other", "than", "then", "now", "look", "only",
        "come", "its", "over", "think", "also", "back", "after", "use", "two", "how", "our",
        "work", "first", "well", "way", "even", "new", "want", "because", "any", "these", "give",
        "day", "most", "us", "he", "she", "his", "her", "has", "been", "will", "more", "said",
        "man", "up", "out", "very", "do", "did", "say", "saying", "went", "come", "came"
    }

    def tokenize(text: str) -> List[str]:
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        return [w for w in words if w not in stopwords]

    # Compute global document frequency (DF) across all graph nodes
    global_df = collections.Counter()
    total_docs = len(node_ids)
    for eid, meta in expr_meta.items():
        unique_words = set(tokenize(meta["content"]))
        for w in unique_words:
            global_df[w] += 1

    for rank, comm in enumerate(chosen_comms[:5], 1):
        comm_nodes = list(comm)
        comm_size = len(comm_nodes)

        # 1. Author and work breakdown
        work_counter = collections.Counter()
        author_counter = collections.Counter()
        for nid in comm_nodes:
            meta = expr_meta.get(nid, {})
            work_counter[meta.get("title", "Unknown")] += 1
            author_counter[meta.get("author", "Unknown")] += 1

        # 2. Medoid identification:
        # Node in comm with maximum internal weighted degree (sum of edge weights to other nodes in comm)
        internal_subgraph = G.subgraph(comm)
        internal_strengths = {n: internal_subgraph.degree(n, weight="weight") for n in comm_nodes}
        medoid_id = max(internal_strengths, key=internal_strengths.get)
        medoid_meta = expr_meta.get(medoid_id, {})
        medoid_strength = internal_strengths[medoid_id]

        # 3. TF-IDF for the community
        comm_tf = collections.Counter()
        for nid in comm_nodes:
            words = tokenize(expr_meta.get(nid, {}).get("content", ""))
            comm_tf.update(words)

        # Compute TF-IDF: TF in community * log(total_docs / (1 + global_df))
        word_scores = {}
        for w, tf in comm_tf.items():
            if global_df[w] < 2:
                continue
            idf = math.log((total_docs + 1) / (global_df[w] + 1))
            word_scores[w] = tf * idf

        top_terms = [w for w, _ in sorted(word_scores.items(), key=lambda x: x[1], reverse=True)[:8]]

        print(f"--- COMMUNITY #{rank} (Size: {comm_size} chunks | Internal Medoid Strength: {medoid_strength:.2f}) ---")
        
        # Dominant works & authors
        top_authors = [f"{a} ({cnt})" for a, cnt in author_counter.most_common(4)]
        top_works = [f"'{t[:35]}' ({cnt})" for t, cnt in work_counter.most_common(3)]
        print(f"  • Top Authors: {', '.join(top_authors)}")
        print(f"  • Top Works:   {', '.join(top_works)}")
        print(f"  • Top Distinctive Terms: {', '.join(top_terms)}")
        print(f"  • Medoid Passage (Expr #{medoid_id} | {medoid_meta['author']} — {medoid_meta['title'][:40]}):")
        quote_clean = medoid_meta['content'].strip().replace("\n", " ")
        print(f"    > \"{quote_clean[:220]}...\"\n")


if __name__ == "__main__":
    run_sweep()
