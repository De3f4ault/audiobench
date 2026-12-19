"""Comprehensive Empirical Comparison:
Mode A: Seeds=3 (1-hop, current production)
Mode B: Seeds=8 (1-hop, widened seed radius)
Mode C: 2-hop closure from top 3 seeds
Mode D: 2-hop closure from top 8 seeds

Evaluates all 20 EXTENDED_QUERIES to determine if 2-hop closure is genuinely needed
or if seeds=8 1-hop solves the pool starvation problem.
"""

import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, ".")

import numpy as np
from sqlalchemy import text

from audiobench.core.db_session import get_session
from audiobench.memory.graph_linker import ensure_hnsw_ready
from audiobench.memory.synthesis_retriever import embed_query, is_linkable_chunk
from scripts.sweep_clique_boost_extended import EXTENDED_QUERIES


def run_matrix_test():
    hnsw = ensure_hnsw_ready()
    print("=" * 100)
    print("TEST MATRIX: 1-HOP (SEEDS=3 vs SEEDS=8) vs 2-HOP CLOSURE (SEEDS=3 vs SEEDS=8)")
    print(f"Total Held-Out Queries: {len(EXTENDED_QUERIES)}")
    print("=" * 100)

    # Pre-load full cross-work graph for microsecond 2-hop evaluation
    t0 = time.perf_counter()
    with get_session() as s:
        edge_rows = s.execute(text("""
            SELECT r.from_expression_id, r.to_expression_id, r.weight, e1.work_id, e2.work_id,
                   w1.author, w1.title, w2.author, w2.title
            FROM expression_relations r
            JOIN expressions e1 ON r.from_expression_id = e1.id
            JOIN expressions e2 ON r.to_expression_id = e2.id
            LEFT JOIN works w1 ON e1.work_id = w1.id
            LEFT JOIN works w2 ON e2.work_id = w2.id
            WHERE r.relation_type IN ('semantic', 'thematic')
              AND r.weight >= 0.78
              AND e1.work_id IS NOT NULL AND e2.work_id IS NOT NULL
              AND e1.work_id != e2.work_id
        """)).fetchall()

    adj = defaultdict(dict)  # u -> {v: weight}
    eid_to_wid = {}
    eid_meta = {}

    for u, v, w, w1, w2, a1, t1, a2, t2 in edge_rows:
        adj[u][v] = float(w)
        adj[v][u] = float(w)
        eid_to_wid[u] = w1
        eid_to_wid[v] = w2
        if u not in eid_meta:
            eid_meta[u] = {"author": a1 or "Unknown", "title": t1 or "Unknown"}
        if v not in eid_meta:
            eid_meta[v] = {"author": a2 or "Unknown", "title": t2 or "Unknown"}

    print(f"Loaded in-memory undirected graph: {len(adj)} active nodes, {len(edge_rows)} edges in {(time.perf_counter()-t0)*1000:.1f}ms\n")

    summary = {
        "mode_a_triangles": 0,
        "mode_b_triangles": 0,
        "mode_c_triangles": 0,
        "mode_d_triangles": 0,
        "mode_a_query_hits": 0,
        "mode_b_query_hits": 0,
        "mode_c_query_hits": 0,
        "mode_d_query_hits": 0,
    }

    per_query_results = []

    for q_idx, query in enumerate(EXTENDED_QUERIES, 1):
        q_vec = embed_query(query)
        # Pull 25 ANN hits
        raw_hits = hnsw.query(q_vec, k=25)
        ann_eids = [int(eid) for eid, _ in raw_hits]

        # Fetch expression metadata for ANN hits
        ph = ", ".join(f":id{i}" for i in range(len(ann_eids)))
        pm = {f"id{i}": eid for i, eid in enumerate(ann_eids)}
        with get_session() as s:
            rows = s.execute(text(f"""
                SELECT e.id, e.work_id, e.content, w.author, w.title
                FROM expressions e
                LEFT JOIN works w ON e.work_id = w.id
                WHERE e.id IN ({ph})
            """), pm).fetchall()

        linkable_rows = [r for r in rows if is_linkable_chunk(r[2])]
        for r in linkable_rows:
            if r[1]:
                eid_to_wid[r[0]] = r[1]
                eid_meta[r[0]] = {"author": r[3] or "Unknown", "title": r[4] or "Unknown"}

        valid_ann_eids = [r[0] for r in linkable_rows]

        # -------------------------------------------------------------
        # 1. Helper to compute undirected triangles within a pool
        # -------------------------------------------------------------
        def find_pool_triangles(pool_nodes):
            pool_set = set(pool_nodes)
            found = set()
            sorted_nodes = sorted(pool_nodes)
            for i, u in enumerate(sorted_nodes):
                u_nbrs = set(adj[u].keys()) & pool_set
                for v in u_nbrs:
                    if v > u:
                        common = u_nbrs & set(adj[v].keys()) & pool_set
                        for w in common:
                            if w > v:
                                wu, wv, ww = eid_to_wid.get(u), eid_to_wid.get(v), eid_to_wid.get(w)
                                if wu and wv and ww and wu != wv and wv != ww and wu != ww:
                                    found.add((u, v, w))
            return found

        # -------------------------------------------------------------
        # Mode A: Seeds = 3 (1-Hop expansion, limit 25 edges)
        # -------------------------------------------------------------
        seeds_3 = valid_ann_eids[:3]
        pool_a = list(seeds_3)
        for s in seeds_3:
            # take top edges by weight
            nbrs = sorted(adj[s].items(), key=lambda x: x[1], reverse=True)[:25]
            for nbr, _ in nbrs:
                if nbr not in pool_a:
                    pool_a.append(nbr)
        triangles_a = find_pool_triangles(pool_a)

        # -------------------------------------------------------------
        # Mode B: Seeds = 8 (1-Hop expansion, limit 25 edges per seed)
        # -------------------------------------------------------------
        seeds_8 = valid_ann_eids[:8]
        pool_b = list(seeds_8)
        for s in seeds_8:
            nbrs = sorted(adj[s].items(), key=lambda x: x[1], reverse=True)[:25]
            for nbr, _ in nbrs:
                if nbr not in pool_b:
                    pool_b.append(nbr)
        triangles_b = find_pool_triangles(pool_b)

        # -------------------------------------------------------------
        # Mode C: 2-Hop Closure from Top 3 Seeds
        # Path: seed A -> B -> C such that direct edge seed A -> C exists
        # -------------------------------------------------------------
        triangles_c = set()
        for a in seeds_3:
            for b in adj[a]:
                # b is 1-hop from a
                for c in adj[b]:
                    # c is 2-hop from a via b
                    if c in adj[a] and c != a and b != a:
                        # Triangle {a, b, c} closes directly with seed a!
                        tri = tuple(sorted([a, b, c]))
                        wu, wv, ww = eid_to_wid.get(tri[0]), eid_to_wid.get(tri[1]), eid_to_wid.get(tri[2])
                        if wu and wv and ww and wu != wv and wv != ww and wu != ww:
                            triangles_c.add(tri)

        # -------------------------------------------------------------
        # Mode D: 2-Hop Closure from Top 8 Seeds
        # -------------------------------------------------------------
        triangles_d = set()
        for a in seeds_8:
            for b in adj[a]:
                for c in adj[b]:
                    if c in adj[a] and c != a and b != a:
                        tri = tuple(sorted([a, b, c]))
                        wu, wv, ww = eid_to_wid.get(tri[0]), eid_to_wid.get(tri[1]), eid_to_wid.get(tri[2])
                        if wu and wv and ww and wu != wv and wv != ww and wu != ww:
                            triangles_d.add(tri)

        cnt_a, cnt_b, cnt_c, cnt_d = len(triangles_a), len(triangles_b), len(triangles_c), len(triangles_d)

        summary["mode_a_triangles"] += cnt_a
        summary["mode_b_triangles"] += cnt_b
        summary["mode_c_triangles"] += cnt_c
        summary["mode_d_triangles"] += cnt_d

        if cnt_a > 0: summary["mode_a_query_hits"] += 1
        if cnt_b > 0: summary["mode_b_query_hits"] += 1
        if cnt_c > 0: summary["mode_c_query_hits"] += 1
        if cnt_d > 0: summary["mode_d_query_hits"] += 1

        b_unique = len(triangles_b - triangles_a)
        c_unique = len(triangles_c - triangles_b)
        d_unique = len(triangles_d - triangles_b)

        per_query_results.append({
            "idx": q_idx,
            "query": query,
            "a": cnt_a,
            "b": cnt_b,
            "c": cnt_c,
            "d": cnt_d,
            "c_uncovered_beyond_b": c_unique,
            "d_uncovered_beyond_b": d_unique,
            "triangles_d": triangles_d,
        })

    print(f"{'#':>2} | {'Query (Truncated)':<46} | {'A (1H s=3)':>10} | {'B (1H s=8)':>10} | {'C (2H s=3)':>10} | {'D (2H s=8)':>10} | {'D beyond B':>10}")
    print("-" * 110)
    for r in per_query_results:
        print(f"{r['idx']:2d} | {r['query'][:46]:<46} | {r['a']:10d} | {r['b']:10d} | {r['c']:10d} | {r['d']:10d} | {r['d_uncovered_beyond_b']:10d}")

    print("=" * 110)
    print("TOTALS & QUERY COVERAGE:")
    print(f"Mode A (1-Hop Seeds=3 - Current Prod) : {summary['mode_a_triangles']:3d} triangles across {summary['mode_a_query_hits']:2d}/20 queries ({summary['mode_a_query_hits']/20*100:4.1f}%)")
    print(f"Mode B (1-Hop Seeds=8 - Config Widened): {summary['mode_b_triangles']:3d} triangles across {summary['mode_b_query_hits']:2d}/20 queries ({summary['mode_b_query_hits']/20*100:4.1f}%)")
    print(f"Mode C (2-Hop Closure Seeds=3)        : {summary['mode_c_triangles']:3d} triangles across {summary['mode_c_query_hits']:2d}/20 queries ({summary['mode_c_query_hits']/20*100:4.1f}%)")
    print(f"Mode D (2-Hop Closure Seeds=8)        : {summary['mode_d_triangles']:3d} triangles across {summary['mode_d_query_hits']:2d}/20 queries ({summary['mode_d_query_hits']/20*100:4.1f}%)")
    print("=" * 110)

    # Inspect some triangles in D that were completely missed by B
    missed_by_b = []
    for r in per_query_results:
        if r["b"] == 0 and r["d"] > 0:
            missed_by_b.append(r)

    print(f"\nQUERIES WITH ZERO TRIANGLES AT 1-HOP (SEEDS=8) BUT RESCUED BY 2-HOP CLOSURE: {len(missed_by_b)} queries")
    for r in missed_by_b[:3]:
        print(f"\nQuery #{r['idx']}: \"{r['query']}\"")
        for idx, tri in enumerate(list(r["triangles_d"])[:2], 1):
            a_meta, b_meta, c_meta = eid_meta.get(tri[0], {}), eid_meta.get(tri[1], {}), eid_meta.get(tri[2], {})
            print(f"  [Rescued Triangle #{idx}]:")
            print(f"    - {a_meta.get('author')} ({a_meta.get('title')[:30]})")
            print(f"    - {b_meta.get('author')} ({b_meta.get('title')[:30]})")
            print(f"    - {c_meta.get('author')} ({c_meta.get('title')[:30]})")


if __name__ == "__main__":
    run_matrix_test()
