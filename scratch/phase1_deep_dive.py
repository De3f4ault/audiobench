"""Phase 1 Deep Dive:
1. Medoid Investigation of Community #4 (why Alan Watts appeared in 19th c. fiction).
2. Real Jaccard-alignment between Seed 42 and Seed 123 / 777 to measure exact node drift.
3. Full TF-IDF and deterministic naming audit across ALL 19 macro-clusters at Resolution 0.6.
"""

from __future__ import annotations

import collections
import math
import re
import sqlite3
import numpy as np
import networkx as nx
import networkx.algorithms.community as nx_comm
from scipy.optimize import linear_sum_assignment


def run_deep_dive():
    print("=" * 80)
    print("PHASE 1 DEEP DIVE: JACCARD DRIFT, MEDOID ANOMALY & FULL 19 CLUSTERS")
    print("=" * 80)

    db_path = "data/transcriptions.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Load canonical deduped graph
    cur.execute("""
        SELECT 
            MIN(from_expression_id, to_expression_id) AS u,
            MAX(from_expression_id, to_expression_id) AS v,
            MAX(weight) AS max_w
        FROM expression_relations
        WHERE relation_type = 'semantic' AND weight >= 0.78
        GROUP BY 1, 2
    """)
    rows = cur.fetchall()
    G = nx.Graph()
    for u, v, w in rows:
        G.add_edge(u, v, weight=w)

    print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.\n")

    # Pre-fetch metadata
    all_nodes = list(G.nodes())
    cur.execute(f"""
        SELECT e.id, e.content, w.title, w.author
        FROM expressions e
        LEFT JOIN works w ON e.work_id = w.id
        WHERE e.id IN ({','.join('?' * len(all_nodes))})
    """, all_nodes)
    expr_meta = {}
    for eid, content, title, author in cur.fetchall():
        expr_meta[eid] = {
            "content": content or "",
            "title": title or "Unknown Work",
            "author": author or "Unknown Author"
        }

    # =========================================================================
    # PART 1: JACCARD ALIGNMENT & NODE DRIFT TEST ACROSS SEEDS
    # =========================================================================
    print("-" * 80)
    print("[PART 1] EMPIRICAL JACCARD ALIGNMENT & REASSIGNMENT TEST")
    print("-" * 80)

    comms_42 = sorted(nx_comm.louvain_communities(G, weight="weight", resolution=0.6, seed=42), key=len, reverse=True)
    comms_123 = sorted(nx_comm.louvain_communities(G, weight="weight", resolution=0.6, seed=123), key=len, reverse=True)
    comms_777 = sorted(nx_comm.louvain_communities(G, weight="weight", resolution=0.6, seed=777), key=len, reverse=True)

    def evaluate_alignment(run_a, run_b, name_a="Seed 42", name_b="Seed 123"):
        # We focus on macro-clusters (>= 50 nodes)
        macro_a = [c for c in run_a if len(c) >= 50]
        macro_b = [c for c in run_b if len(c) >= 50]

        print(f"\nComparing {name_a} ({len(macro_a)} macro clusters) vs {name_b} ({len(macro_b)} macro clusters):")

        # Build Jaccard similarity matrix (size len(macro_a) x len(macro_b))
        n_a, n_b = len(macro_a), len(macro_b)
        cost_matrix = np.zeros((n_a, n_b))
        jaccard_matrix = np.zeros((n_a, n_b))

        for i, ca in enumerate(macro_a):
            for j, cb in enumerate(macro_b):
                intersection = len(ca & cb)
                union = len(ca | cb)
                jacc = intersection / union if union > 0 else 0.0
                jaccard_matrix[i, j] = jacc
                cost_matrix[i, j] = -jacc  # Hungarian minimizes cost

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        aligned_pairs = []
        total_macro_nodes_a = sum(len(c) for c in macro_a)
        nodes_retained = 0
        jaccards = []

        print(f"{'Cluster A':<12} | {'Size A':<8} | {'Matched B':<12} | {'Size B':<8} | {'Intersection':<14} | {'Jaccard Sim'}")
        print("-" * 75)

        for i, j in zip(row_ind, col_ind):
            jacc = jaccard_matrix[i, j]
            inter = len(macro_a[i] & macro_b[j])
            nodes_retained += inter
            jaccards.append(jacc)
            print(f"Cluster #{i+1:<4} | {len(macro_a[i]):<8} | Cluster #{j+1:<4} | {len(macro_b[j]):<8} | {inter:<14} | {jacc:.4f}")

        overall_jaccard = np.mean(jaccards)
        node_retention_pct = (nodes_retained / total_macro_nodes_a) * 100
        node_reassignment_pct = 100.0 - node_retention_pct

        print("-" * 75)
        print(f"  • Mean Jaccard across aligned macro clusters: {overall_jaccard:.4f}")
        print(f"  • Total nodes in macro-clusters ({name_a}): {total_macro_nodes_a}")
        print(f"  • Nodes retained in exact aligned cluster: {nodes_retained} ({node_retention_pct:.1f}%)")
        print(f"  • Nodes REASSIGNED / DRIFTED: {total_macro_nodes_a - nodes_retained} ({node_reassignment_pct:.1f}%)")

        # Now evaluate Core vs Periphery drift
        # Core = nodes with internal degree >= 4; Periphery = nodes with internal degree <= 2
        core_total, core_retained = 0, 0
        peri_total, peri_retained = 0, 0

        for i, j in zip(row_ind, col_ind):
            ca, cb = macro_a[i], macro_b[j]
            subg = G.subgraph(ca)
            for n in ca:
                deg = subg.degree(n)
                in_both = n in cb
                if deg >= 4:
                    core_total += 1
                    if in_both:
                        core_retained += 1
                elif deg <= 2:
                    peri_total += 1
                    if in_both:
                        peri_retained += 1

        core_ret_pct = (core_retained / core_total * 100) if core_total else 0
        peri_ret_pct = (peri_retained / peri_total * 100) if peri_total else 0

        print(f"  • CORE Node Retention (internal deg >= 4): {core_retained}/{core_total} ({core_ret_pct:.1f}%) -> {100-core_ret_pct:.1f}% drift")
        print(f"  • PERIPHERY Node Retention (internal deg <= 2): {peri_retained}/{peri_total} ({peri_ret_pct:.1f}%) -> {100-peri_ret_pct:.1f}% drift")

    evaluate_alignment(comms_42, comms_123, "Seed 42", "Seed 123")
    evaluate_alignment(comms_42, comms_777, "Seed 42", "Seed 777")

    # =========================================================================
    # PART 2: THE COMMUNITY #4 MEDOID ANOMALY DISSECTION
    # =========================================================================
    print("\n" + "-" * 80)
    print("[PART 2] DISSECTING THE COMMUNITY #4 MEDOID ANOMALY")
    print("-" * 80)
    
    c4 = list(comms_42[3])  # Community #4 in seed 42
    subG_c4 = G.subgraph(c4)
    
    # Author counts
    author_counts = collections.Counter(expr_meta[nid]["author"] for nid in c4)
    work_counts = collections.Counter(expr_meta[nid]["title"] for nid in c4)
    print("Community #4 Author Breakdown:")
    for a, cnt in author_counts.most_common(6):
        print(f"  {cnt:3d} chunks ({cnt/len(c4)*100:.1f}%) | {a}")

    # Inspect node 54361
    print("\nWhy did Expr #54361 (Alan Watts) become the unconstrained medoid?")
    deg_54361 = subG_c4.degree(54361)
    str_54361 = subG_c4.degree(54361, weight="weight")
    print(f"  • Expr #54361 internal edges: {deg_54361}, internal strength: {str_54361:.2f}")
    
    neighbors_54361 = list(subG_c4.neighbors(54361))
    neighbor_authors = collections.Counter(expr_meta[nbr]["author"] for nbr in neighbors_54361)
    neighbor_works = collections.Counter(expr_meta[nbr]["title"] for nbr in neighbors_54361)
    print(f"  • Who does Expr #54361 connect to within Community #4?")
    for a, cnt in neighbor_authors.items():
        print(f"    - {cnt} edges to {a}")
    for t, cnt in neighbor_works.items():
        print(f"    - {cnt} edges to '{t[:40]}'")

    # Constrained medoid: find medoid among TOP AUTHORS only (authors with >= 10% of cluster)
    top_dominant_authors = {a for a, cnt in author_counts.items() if cnt >= len(c4) * 0.10}
    dominant_nodes = [nid for nid in c4 if expr_meta[nid]["author"] in top_dominant_authors]
    
    best_dom_node = max(dominant_nodes, key=lambda n: subG_c4.degree(n, weight="weight"))
    dom_str = subG_c4.degree(best_dom_node, weight="weight")
    dom_meta = expr_meta[best_dom_node]

    print(f"\nUnconstrained Medoid: Expr #54361 | {expr_meta[54361]['author']} (Strength: {str_54361:.2f})")
    print(f"Constrained Medoid (restricted to dominant authors {top_dominant_authors}):")
    print(f"  • Expr #{best_dom_node} | {dom_meta['author']} — {dom_meta['title'][:40]} (Strength: {dom_str:.2f})")
    print(f"  • Quote: \"{dom_meta['content'][:180].strip()}...\"")

    # =========================================================================
    # PART 3: FULL TF-IDF & DETERMINISTIC NAMING AUDIT ON ALL 19 MACRO-CLUSTERS
    # =========================================================================
    print("\n" + "-" * 80)
    print("[PART 3] FULL AUDIT OF ALL 19 MACRO-CLUSTERS (Resolution 0.6, Seed 42)")
    print("-" * 80)

    # Stopwords list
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
        "man", "up", "out", "very", "do", "did", "say", "saying", "went", "come", "came", "got",
        "told", "made", "much", "many", "never", "must", "thought", "see", "saw", "going", "down",
        "before", "upon", "though", "myself", "himself", "herself", "themselves", "without", "again",
        "where", "why", "while", "still", "might", "shall", "should", "those", "thing", "things"
    }

    def tokenize(text: str) -> list[str]:
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        return [w for w in words if w not in stopwords and len(w) > 2]

    # Global DF
    global_df = collections.Counter()
    total_docs = len(all_nodes)
    for eid, meta in expr_meta.items():
        unique_words = set(tokenize(meta["content"]))
        for w in unique_words:
            global_df[w] += 1

    macro_comms = [c for c in comms_42 if len(c) >= 50]

    print(f"Total macro-clusters (>= 50 nodes): {len(macro_comms)}\n")

    for idx, comm in enumerate(macro_comms, 1):
        comm_nodes = list(comm)
        size = len(comm_nodes)
        subg = G.subgraph(comm_nodes)

        author_counter = collections.Counter(expr_meta[n]["author"] for n in comm_nodes)
        work_counter = collections.Counter(expr_meta[n]["title"] for n in comm_nodes)

        # Top 2 dominant authors
        top_authors_raw = [a for a, _ in author_counter.most_common(2) if a != "Unknown Author"]
        if not top_authors_raw:
            top_authors_raw = [work_counter.most_common(1)[0][0][:25]]
        author_header = " & ".join(top_authors_raw)

        # TF-IDF
        comm_tf = collections.Counter()
        for n in comm_nodes:
            comm_tf.update(tokenize(expr_meta[n]["content"]))

        word_scores = {}
        for w, tf in comm_tf.items():
            if global_df[w] < 3:
                continue
            # TF-IDF with log scaling
            idf = math.log((total_docs + 1) / (global_df[w] + 1))
            word_scores[w] = (1 + math.log(tf)) * idf

        top_terms = [w for w, _ in sorted(word_scores.items(), key=lambda x: x[1], reverse=True)[:6]]

        # Constrained medoid (restricted to top authors having >= 15% share or top 1 author)
        dom_threshold = max(size * 0.15, 5)
        dominant_nodes = [n for n in comm_nodes if author_counter[expr_meta[n]["author"]] >= dom_threshold]
        if not dominant_nodes:
            dominant_nodes = comm_nodes

        best_medoid = max(dominant_nodes, key=lambda n: subg.degree(n, weight="weight"))
        medoid_str = subg.degree(best_medoid, weight="weight")
        med_meta = expr_meta[best_medoid]

        # Deterministic title
        title_terms = ", ".join(top_terms[:3]).title()
        deterministic_title = f"{author_header} — {title_terms}"

        print(f"[{idx:02d}] {deterministic_title} (Size: {size})")
        print(f"     Top Authors: {', '.join(f'{a} ({c})' for a, c in author_counter.most_common(3))}")
        print(f"     Top Works:   {', '.join(f'{t[:30]} ({c})' for t, c in work_counter.most_common(2))}")
        print(f"     Key Terms:   {', '.join(top_terms)}")
        print(f"     Core Anchor: Expr #{best_medoid} ({med_meta['author']} — {med_meta['title'][:30]}) (Str: {medoid_str:.2f})")
        print()


if __name__ == "__main__":
    run_deep_dive()
