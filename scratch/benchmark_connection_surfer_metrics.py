#!/usr/bin/env python3
"""scratch/benchmark_connection_surfer_metrics.py

Comprehensive empirical benchmark and audit suite for ConnectionSurfer
semantic precision hardening (Section 6).

Covers 5 core metric dimensions:
1. Cosine Inversion and Text Length Dynamics (short vs. substantive, literal strings).
2. Threshold Sensitivity and Pair Yields ([0.70 .. 0.90]).
3. Multi-Tier Guard Rejection Breakdown / Waterfall (Guards 0, 1, 2, 3).
4. Metric Space Parity: InCoreHNSWIndex (1.0 - d) vs. Exact Pairwise Cosine.
5. Production Knowledge Graph Topography and Degree Distribution.

Strictly read-only against data/transcriptions.db and data/hnsw/expression_index.bin.
Zero emojis across all output and logs.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from audiobench.daemon.index import InCoreHNSWIndex
from audiobench.daemon.intelligence.math_utils import pairwise_cosine_above_threshold
from audiobench.memory.boilerplate import is_pure_boilerplate

DB_PATH = "data/transcriptions.db"
HNSW_DIR = "data/hnsw"


def connect_readonly() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


# ==============================================================================
# Suite 1: Cosine Inversion and Text Length Dynamics
# ==============================================================================

def run_suite_1_length_dynamics(idx: InCoreHNSWIndex) -> dict[str, Any]:
    print("--- [Suite 1] Text Length Dynamics & Cosine Inversion ---")
    conn = connect_readonly()
    c = conn.cursor()

    # 1. Length distribution of sweep_chunk expressions
    c.execute("""
        SELECT 
            CASE 
                WHEN LENGTH(TRIM(content)) < 40 THEN '< 40'
                WHEN LENGTH(TRIM(content)) < 80 THEN '40-79'
                WHEN LENGTH(TRIM(content)) < 120 THEN '80-119'
                WHEN LENGTH(TRIM(content)) < 200 THEN '120-199'
                WHEN LENGTH(TRIM(content)) < 500 THEN '200-499'
                ELSE '500+'
            END AS length_bucket,
            COUNT(*) AS count
        FROM expressions
        WHERE graph_role = 'sweep_chunk'
        GROUP BY length_bucket
        ORDER BY MIN(LENGTH(TRIM(content)))
    """)
    length_buckets = {row[0]: row[1] for row in c.fetchall()}
    total_sweep_chunks = sum(length_buckets.values())

    # 2. Sample short expressions (< 120 chars) and substantive expressions (>= 120 chars)
    # Filter to those present in HNSW index
    c.execute("""
        SELECT id, TRIM(content)
        FROM expressions
        WHERE graph_role = 'sweep_chunk' AND LENGTH(TRIM(content)) < 120
    """)
    short_rows = [(r[0], r[1]) for r in c.fetchall() if idx.has_item(r[0])]

    c.execute("""
        SELECT id, TRIM(content)
        FROM expressions
        WHERE graph_role = 'sweep_chunk' AND LENGTH(TRIM(content)) >= 120
        LIMIT 2000
    """)
    subst_rows = [(r[0], r[1]) for r in c.fetchall() if idx.has_item(r[0])]

    conn.close()

    # Sample subsets for pairwise evaluation
    rng = np.random.default_rng(42)
    sample_size = min(300, len(short_rows), len(subst_rows))
    short_sample = [short_rows[i] for i in rng.choice(len(short_rows), sample_size, replace=False)]
    subst_sample = [subst_rows[i] for i in rng.choice(len(subst_rows), sample_size, replace=False)]

    short_ids = [r[0] for r in short_sample]
    subst_ids = [r[0] for r in subst_sample]

    short_vecs = idx.get_items(short_ids)
    subst_vecs = idx.get_items(subst_ids)

    # Normalize vectors
    def norm_vecs(v: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return v / norms

    s_norm = norm_vecs(short_vecs)
    b_norm = norm_vecs(subst_vecs)

    # Within short
    sim_short_short = (s_norm @ s_norm.T)[np.triu_indices(sample_size, k=1)]
    # Within substantive
    sim_subst_subst = (b_norm @ b_norm.T)[np.triu_indices(sample_size, k=1)]
    # Cross short vs substantive
    sim_cross = (s_norm @ b_norm.T).flatten()

    def stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr)),
            "pct_above_078": float(np.mean(arr >= 0.78) * 100),
            "pct_above_082": float(np.mean(arr >= 0.82) * 100),
            "pct_above_085": float(np.mean(arr >= 0.85) * 100),
            "pct_above_090": float(np.mean(arr >= 0.90) * 100),
        }

    # 3. Check literal short production strings in SQLite
    conn = connect_readonly()
    c = conn.cursor()
    c.execute("""
        SELECT id, content, LENGTH(TRIM(content))
        FROM expressions
        WHERE graph_role = 'sweep_chunk'
          AND TRIM(content) IN ('.', '. . . .', 'So.', 'So, also. .', 'Well,', 'Right. Right. Right.', 'That''s right.')
    """)
    literal_matches = c.fetchall()
    conn.close()

    return {
        "total_sweep_chunks": total_sweep_chunks,
        "length_buckets": length_buckets,
        "short_count_available": len(short_rows),
        "subst_count_available": len(subst_rows),
        "sample_size": sample_size,
        "within_short_stats": stats(sim_short_short),
        "within_subst_stats": stats(sim_subst_subst),
        "cross_stats": stats(sim_cross),
        "literal_matches": literal_matches,
    }


# ==============================================================================
# Suite 2 & 3: Candidate Yield across Thresholds & Multi-Guard Rejection Breakdown
# ==============================================================================

def run_suite_2_and_3_yield_and_guards(
    idx: InCoreHNSWIndex,
    sample_size: int = 2000,
    min_len: int = 120,
) -> dict[str, Any]:
    print("--- [Suite 2 & 3] Candidate Yield & Guard Waterfall ---")
    conn = connect_readonly()
    c = conn.cursor()

    # Step 1: Execute sampling query matching ConnectionSurfer
    # Using uq_expression_relation_edge to avoid SQLite planner pathology
    t0 = time.perf_counter()
    c.execute("""
        SELECT e.id, e.work_id, af.id AS audio_file_id, af.file_name, e.content
        FROM expressions e
        JOIN transcriptions tx ON e.source_id = tx.id AND e.source_type = 'audio_transcript'
        JOIN audio_files af ON tx.audio_file_id = af.id
        WHERE e.graph_role = 'sweep_chunk'
          AND LENGTH(TRIM(e.content)) >= ?
        ORDER BY (
            CASE WHEN EXISTS (
                SELECT 1 FROM expression_relations er INDEXED BY uq_expression_relation_edge
                WHERE er.from_expression_id = e.id AND er.relation_type = 'semantic'
            ) THEN 1 ELSE 0 END
        ) ASC, e.id DESC
        LIMIT ?
    """, (min_len, sample_size))
    rows = [
        {
            "id": r[0],
            "work_id": r[1],
            "audio_file_id": r[2],
            "file_name": r[3],
            "content": r[4],
        }
        for r in c.fetchall()
    ]
    query_time = time.perf_counter() - t0
    print(f"Sampled {len(rows)} expressions in {query_time:.3f}s")

    # Step 2: Fetch vectors from HNSW
    valid_rows = [r for r in rows if idx.has_item(r["id"])]
    id_list = [r["id"] for r in valid_rows]
    vec_array = idx.get_items(id_list)
    vec_list = [vec_array[i].tolist() for i in range(len(id_list))]
    row_map = {r["id"]: r for r in valid_rows}

    # Fetch existing semantic degrees from SQLite for Guard 3
    # Both inbound and outbound
    degree_map: dict[int, int] = {}
    placeholders = ",".join("?" for _ in id_list)
    c.execute(f"""
        SELECT node_id, COUNT(*) FROM (
            SELECT from_expression_id AS node_id FROM expression_relations
            WHERE from_expression_id IN ({placeholders}) AND relation_type = 'semantic'
            UNION ALL
            SELECT to_expression_id AS node_id FROM expression_relations
            WHERE to_expression_id IN ({placeholders}) AND relation_type = 'semantic'
        ) GROUP BY node_id
    """, id_list + id_list)
    for nid, cnt in c.fetchall():
        degree_map[nid] = cnt

    conn.close()

    # Step 3: Compute exact pairwise cosine similarities
    t_mat_0 = time.perf_counter()
    A = vec_array
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    A_norm = A / norms
    sim_matrix = A_norm @ A_norm.T
    t_mat = time.perf_counter() - t_mat_0
    print(f"Exact pairwise matrix {A_norm.shape[0]}x{A_norm.shape[0]} computed in {t_mat:.3f}s")

    # Evaluate across thresholds
    thresholds = [0.70, 0.72, 0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90]
    yield_by_threshold: dict[float, dict[str, Any]] = {}

    triu_r, triu_c = np.triu_indices(len(id_list), k=1)
    all_sims = sim_matrix[triu_r, triu_c]

    for th in thresholds:
        mask = all_sims > th
        pair_count = int(np.sum(mask))
        yield_by_threshold[th] = {
            "pair_count": pair_count,
            "pct_of_all_pairs": float(pair_count / len(all_sims) * 100),
        }

    # Step 4: Multi-guard waterfall at th = 0.78 (default) and th = 0.85 (strict)
    def simulate_pipeline(
        th: float,
        cap: int = 5,
        min_char_len: int = 120,
    ) -> dict[str, Any]:
        match_indices = np.where(all_sims > th)[0]
        # Extract pairs sorted descending by similarity
        raw_pairs = []
        for idx_pair in match_indices:
            r = triu_r[idx_pair]
            c_idx = triu_c[idx_pair]
            raw_pairs.append((id_list[r], id_list[c_idx], float(all_sims[idx_pair])))
        raw_pairs.sort(key=lambda t: t[2], reverse=True)

        cycle_degrees = dict(degree_map)  # local copy
        edges_written = 0
        skipped_short = 0
        skipped_same_work = 0
        skipped_same_file_null_work = 0
        skipped_boilerplate = 0
        skipped_cap = 0

        for id_a, id_b, sim in raw_pairs:
            row_a = row_map[id_a]
            row_b = row_map[id_b]

            # Guard 0: Length
            c_a = (row_a.get("content") or "").strip()
            c_b = (row_b.get("content") or "").strip()
            if len(c_a) < min_char_len or len(c_b) < min_char_len:
                skipped_short += 1
                continue

            # Guard 1: Work / file
            wid_a = row_a.get("work_id")
            wid_b = row_b.get("work_id")
            if wid_a is not None and wid_b is not None:
                if wid_a == wid_b:
                    skipped_same_work += 1
                    continue
            elif row_a["audio_file_id"] == row_b["audio_file_id"]:
                skipped_same_file_null_work += 1
                continue

            # Guard 2: Boilerplate
            if is_pure_boilerplate(row_a["content"]) or is_pure_boilerplate(row_b["content"]):
                skipped_boilerplate += 1
                continue

            # Guard 3: Degree Cap
            deg_a = cycle_degrees.get(id_a, 0)
            deg_b = cycle_degrees.get(id_b, 0)
            if deg_a >= cap or deg_b >= cap:
                skipped_cap += 1
                continue

            # Edge passed
            edges_written += 1
            cycle_degrees[id_a] = deg_a + 1
            cycle_degrees[id_b] = deg_b + 1

        total_raw = len(raw_pairs)
        return {
            "threshold": th,
            "cap": cap,
            "total_raw_pairs": total_raw,
            "skipped_short": skipped_short,
            "skipped_same_work": skipped_same_work,
            "skipped_same_file_null_work": skipped_same_file_null_work,
            "skipped_same_source_total": skipped_same_work + skipped_same_file_null_work,
            "skipped_boilerplate": skipped_boilerplate,
            "skipped_cap": skipped_cap,
            "edges_written": edges_written,
            "survival_rate_pct": float(edges_written / total_raw * 100) if total_raw > 0 else 0.0,
        }

    waterfall_078 = simulate_pipeline(0.78, cap=5)
    waterfall_085 = simulate_pipeline(0.85, cap=5)
    waterfall_078_cap3 = simulate_pipeline(0.78, cap=3)
    waterfall_078_nocap = simulate_pipeline(0.78, cap=999999)

    return {
        "sample_size": len(valid_rows),
        "query_time_sec": query_time,
        "matrix_time_sec": t_mat,
        "yield_by_threshold": yield_by_threshold,
        "waterfall_078": waterfall_078,
        "waterfall_085": waterfall_085,
        "waterfall_078_cap3": waterfall_078_cap3,
        "waterfall_078_nocap": waterfall_078_nocap,
        "id_list": id_list,
        "vec_list": vec_list,
        "row_map": row_map,
    }


# ==============================================================================
# Suite 4: Metric Space Parity: InCoreHNSWIndex vs. Exact Pairwise
# ==============================================================================

def run_suite_4_hnsw_parity(
    idx: InCoreHNSWIndex,
    vec_list: list[list[float]],
    id_list: list[int],
    row_map: dict[int, dict[str, Any]],
    threshold: float = 0.78,
) -> dict[str, Any]:
    print("--- [Suite 4] HNSW Metric Parity (1.0 - d vs. Exact Cosine) ---")
    k_query = min(11, idx.item_count())
    max_dist = 1.0 - threshold

    # 1. Benchmark HNSW query_batch
    t_hnsw_0 = time.perf_counter()
    labels, dists = idx.query_batch(vec_list, k=k_query, chunk_size=50)
    t_hnsw = time.perf_counter() - t_hnsw_0

    hnsw_pairs: dict[tuple[int, int], float] = {}
    for row_idx, id_a in enumerate(id_list):
        for col_idx in range(labels.shape[1]):
            id_b = int(labels[row_idx, col_idx])
            dist = float(dists[row_idx, col_idx])
            if id_b == id_a or dist > max_dist:
                continue
            pair_key = (min(id_a, id_b), max(id_a, id_b))
            sim = 1.0 - dist
            if pair_key not in hnsw_pairs or sim > hnsw_pairs[pair_key]:
                hnsw_pairs[pair_key] = sim

    # 2. Benchmark exact pairwise
    t_exact_0 = time.perf_counter()
    exact_raw = pairwise_cosine_above_threshold(vec_list, id_list, threshold)
    t_exact = time.perf_counter() - t_exact_0

    exact_pairs: dict[tuple[int, int], float] = {
        (min(p[0], p[1]), max(p[0], p[1])): p[2] for p in exact_raw
    }

    # Compare pair overlap among pairs where BOTH endpoints are in id_list
    id_set = set(id_list)
    hnsw_within_sample = {k: v for k, v in hnsw_pairs.items() if k[0] in id_set and k[1] in id_set}
    hnsw_external = {k: v for k, v in hnsw_pairs.items() if k[0] not in id_set or k[1] not in id_set}

    set_exact = set(exact_pairs.keys())
    set_hnsw_sample = set(hnsw_within_sample.keys())

    intersection = set_exact.intersection(set_hnsw_sample)
    missed_by_hnsw = set_exact - set_hnsw_sample  # Pairs in sample that exact found but HNSW k=11 didn't return
    extra_in_hnsw = set_hnsw_sample - set_exact   # Shouldn't happen unless precision diff

    diffs = []
    for k in intersection:
        diffs.append(abs(exact_pairs[k] - hnsw_within_sample[k]))

    return {
        "threshold": threshold,
        "sample_size": len(id_list),
        "k_query": k_query,
        "hnsw_latency_sec": t_hnsw,
        "exact_latency_sec": t_exact,
        "speedup_ratio": t_exact / t_hnsw if t_hnsw > 0 else 0.0,
        "exact_pairs_within_sample": len(exact_pairs),
        "hnsw_pairs_within_sample": len(hnsw_within_sample),
        "hnsw_pairs_external_neighbors": len(hnsw_external),
        "total_hnsw_pairs_found": len(hnsw_pairs),
        "intersection_count": len(intersection),
        "missed_by_hnsw_count": len(missed_by_hnsw),
        "recall_within_sample_pct": float(len(intersection) / len(exact_pairs) * 100) if exact_pairs else 100.0,
        "mean_abs_sim_diff": float(np.mean(diffs)) if diffs else 0.0,
        "max_abs_sim_diff": float(np.max(diffs)) if diffs else 0.0,
    }


# ==============================================================================
# Suite 5: Production Graph Topography & Degree Distribution
# ==============================================================================

def run_suite_5_graph_topography() -> dict[str, Any]:
    print("--- [Suite 5] Production Graph Topography & Degree Distribution ---")
    conn = connect_readonly()
    c = conn.cursor()

    # 1. Total SEMANTIC edges
    c.execute("SELECT COUNT(*) FROM expression_relations WHERE relation_type = 'semantic'")
    total_semantic_edges = c.fetchone()[0]

    # 2. Node degree distribution
    c.execute("""
        SELECT node_id, SUM(inbound) as in_deg, SUM(outbound) as out_deg, COUNT(*) as total_deg
        FROM (
            SELECT from_expression_id AS node_id, 0 as inbound, 1 as outbound
            FROM expression_relations WHERE relation_type = 'semantic'
            UNION ALL
            SELECT to_expression_id AS node_id, 1 as inbound, 0 as outbound
            FROM expression_relations WHERE relation_type = 'semantic'
        )
        GROUP BY node_id
    """)
    node_degrees = c.fetchall()
    total_distinct_nodes = len(node_degrees)

    in_degs = np.array([r[1] for r in node_degrees], dtype=int)
    out_degs = np.array([r[2] for r in node_degrees], dtype=int)
    tot_degs = np.array([r[3] for r in node_degrees], dtype=int)

    def deg_stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "min": int(np.min(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": int(np.max(arr)),
        }

    # 3. Top 10 super-attractor hubs (highest total degree)
    c.execute("""
        SELECT 
            node_id, 
            COUNT(*) as deg, 
            e.graph_role, 
            LENGTH(TRIM(e.content)) as char_len,
            SUBSTR(TRIM(e.content), 1, 80) as snippet,
            w.title as work_title
        FROM (
            SELECT from_expression_id AS node_id FROM expression_relations WHERE relation_type = 'semantic'
            UNION ALL
            SELECT to_expression_id AS node_id FROM expression_relations WHERE relation_type = 'semantic'
        )
        JOIN expressions e ON e.id = node_id
        LEFT JOIN works w ON e.work_id = w.id
        GROUP BY node_id
        ORDER BY deg DESC
        LIMIT 10
    """)
    top_hubs = [
        {
            "node_id": r[0],
            "degree": r[1],
            "graph_role": r[2],
            "char_len": r[3],
            "snippet": r[4],
            "work_title": r[5],
        }
        for r in c.fetchall()
    ]

    # 4. Intra-work vs. Cross-work semantic edges in live DB
    c.execute("""
        SELECT 
            COUNT(*) as total,
            SUM(CASE WHEN ea.work_id IS NOT NULL AND eb.work_id IS NOT NULL AND ea.work_id = eb.work_id THEN 1 ELSE 0 END) as same_work,
            SUM(CASE WHEN txa.audio_file_id IS NOT NULL AND txb.audio_file_id IS NOT NULL AND txa.audio_file_id = txb.audio_file_id THEN 1 ELSE 0 END) as same_audio_file
        FROM expression_relations er
        JOIN expressions ea ON er.from_expression_id = ea.id
        JOIN expressions eb ON er.to_expression_id = eb.id
        LEFT JOIN transcriptions txa ON ea.source_id = txa.id AND ea.source_type = 'audio_transcript'
        LEFT JOIN transcriptions txb ON eb.source_id = txb.id AND eb.source_type = 'audio_transcript'
        WHERE er.relation_type = 'semantic'
    """)
    work_file_stats = c.fetchone()

    # 5. Boilerplate edge count in live DB
    c.execute("""
        SELECT er.id, ea.content, eb.content
        FROM expression_relations er
        JOIN expressions ea ON er.from_expression_id = ea.id
        JOIN expressions eb ON er.to_expression_id = eb.id
        WHERE er.relation_type = 'semantic'
    """)
    boilerplate_edge_count = 0
    all_edges = c.fetchall()
    for eid, ca, cb in all_edges:
        if is_pure_boilerplate(ca) or is_pure_boilerplate(cb):
            boilerplate_edge_count += 1

    conn.close()

    return {
        "total_semantic_edges": total_semantic_edges,
        "total_distinct_nodes": total_distinct_nodes,
        "total_degree_stats": deg_stats(tot_degs),
        "inbound_degree_stats": deg_stats(in_degs),
        "outbound_degree_stats": deg_stats(out_degs),
        "top_10_hubs": top_hubs,
        "same_work_edge_count": work_file_stats[1],
        "same_audio_file_edge_count": work_file_stats[2],
        "same_work_pct": float(work_file_stats[1] / work_file_stats[0] * 100) if work_file_stats[0] else 0.0,
        "same_audio_file_pct": float(work_file_stats[2] / work_file_stats[0] * 100) if work_file_stats[0] else 0.0,
        "boilerplate_edge_count": boilerplate_edge_count,
        "boilerplate_edge_pct": float(boilerplate_edge_count / total_semantic_edges * 100) if total_semantic_edges else 0.0,
    }


# ==============================================================================
# Main Runner & Formatter
# ==============================================================================

def main():
    print("==================================================================")
    print("AUDIOBENCH CONNECTIONSURFER EMPIRICAL METRIC AUDIT")
    print("==================================================================")
    t_start = time.perf_counter()

    # Initialize HNSW index
    print("Loading InCoreHNSWIndex snapshot...")
    idx = InCoreHNSWIndex()
    loaded = idx.load_snapshot(validate_against_lancedb=False)
    if not loaded:
        print("ERROR: Failed to load HNSW snapshot from disk!")
        return
    print(f"HNSW Index loaded: {idx.item_count()} items ready.")

    # Run Suite 1
    s1 = run_suite_1_length_dynamics(idx)

    # Run Suite 2 & 3
    s23 = run_suite_2_and_3_yield_and_guards(idx, sample_size=2000, min_len=120)

    # Run Suite 4
    s4 = run_suite_4_hnsw_parity(
        idx,
        s23["vec_list"],
        s23["id_list"],
        s23["row_map"],
        threshold=0.78,
    )

    # Run Suite 5
    s5 = run_suite_5_graph_topography()

    t_total = time.perf_counter() - t_start
    print(f"\nAll benchmark suites completed in {t_total:.2f}s.")

    # Save raw results to JSON
    out_path = Path("scratch/connection_surfer_benchmark_results.json")
    results = {
        "suite_1_length_dynamics": s1,
        "suite_2_yield_by_threshold": s23["yield_by_threshold"],
        "suite_3_waterfall": {
            "default_078_cap5": s23["waterfall_078"],
            "strict_085_cap5": s23["waterfall_085"],
            "default_078_cap3": s23["waterfall_078_cap3"],
            "default_078_nocap": s23["waterfall_078_nocap"],
        },
        "suite_4_hnsw_parity": s4,
        "suite_5_graph_topography": s5,
        "total_runtime_seconds": t_total,
    }
    # Clean non-serializable objects
    del s23["vec_list"]
    del s23["id_list"]
    del s23["row_map"]

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote full results to {out_path}")


if __name__ == "__main__":
    main()
