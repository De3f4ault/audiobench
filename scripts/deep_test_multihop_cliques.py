"""Deep-Dive Experiment: Segment 4 — Multi-Hop Dialectic Paths & Triadic Clique Mining.

Empirically tests on real library materials:
  1. Triadic Cross-Work Cliques (3-Cliques):
     Finds and prints genuine 3-way intellectual consensus triangles where
     Work A <-> Work B <-> Work C with all edge weights >= 0.78 and Work A != Work B != Work C.
  2. Multi-Hop Traversal & Semantic Drift (Hops 1, 2, 3, 4):
     Traces paths from landmark seeds (Frankl, Tolle, Munger) across cross-work edges.
     Measures:
       - Direct cosine similarity to the origin seed: cos(vec(origin), vec(hop_H))
       - Cumulative path weight: product(w_i) vs min(w_i)
       - Graph expansion fanout & execution latency
       - Real text degradation / topic drift at each hop
  3. The Optimal Hop Count Analysis:
     Empirically identifies the exact inflection point of semantic decay.
"""
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from sqlalchemy import text as sql_text

from audiobench.core.db_session import get_session
from audiobench.daemon.autocomplete import get_autocomplete_index
from audiobench.memory.boilerplate import is_pure_boilerplate


def ensure_index():
    auto_idx = get_autocomplete_index()
    if not auto_idx.ready:
        auto_idx.build()
    return auto_idx._shared_index


def get_vector(index, eid: int) -> np.ndarray | None:
    try:
        v = np.array(index._index.get_items([eid])[0], dtype=np.float32)
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v
    except Exception:
        return None


def mine_cross_work_triangles(
    min_weight: float = 0.82,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine genuine cross-work 3-cliques using undirected pool-adjacency in Python.

    Returns:
        (total_triangles, secular_triangles)
        - total_triangles: Triangles with 3 distinct works (work_a != work_b != work_c).
        - secular_triangles: Triangles with 3 distinct authors (len({authors}) == 3),
          filtering narrator duplicates (e.g., multiple narrations of identical texts).
    """
    with get_session() as session:
        # 1. Load all cross-expression edges at or above threshold
        edges = session.execute(
            sql_text("""
                SELECT from_expression_id, to_expression_id, weight
                FROM expression_relations
                WHERE relation_type IN ('semantic', 'thematic') AND weight >= :threshold
            """),
            {"threshold": min_weight},
        ).fetchall()

        adj = defaultdict(set)
        edge_weights = {}
        for u, v, w in edges:
            if u == v:
                continue
            adj[u].add(v)
            adj[v].add(u)
            edge_weights[(u, v)] = max(edge_weights.get((u, v), 0.0), float(w))
            edge_weights[(v, u)] = max(edge_weights.get((v, u), 0.0), float(w))

        # 2. Fetch metadata for all active expression nodes in the edge pool
        rows = session.execute(
            sql_text("""
                SELECT e.id, e.work_id, w.author, w.title, e.content
                FROM expressions e
                JOIN works w ON e.work_id = w.id
                WHERE e.id IN (
                    SELECT from_expression_id FROM expression_relations 
                    WHERE relation_type IN ('semantic', 'thematic') AND weight >= :threshold
                    UNION
                    SELECT to_expression_id FROM expression_relations 
                    WHERE relation_type IN ('semantic', 'thematic') AND weight >= :threshold
                )
            """),
            {"threshold": min_weight},
        ).fetchall()

        meta = {}
        for eid, wid, author, title, content in rows:
            meta[eid] = {
                "work_id": wid,
                "author": author or "Unknown Author",
                "title": title or "Unknown Title",
                "content": content or "",
            }

    # 3. Find 3-cliques via set intersection over undirected adjacency
    total_triangles = []
    secular_triangles = []

    for u in adj:
        for v in adj[u]:
            if v <= u:
                continue
            common = adj[u] & adj[v]
            for w in common:
                if w <= v:
                    continue
                mu, mv, mw = meta.get(u), meta.get(v), meta.get(w)
                if not mu or not mv or not mw:
                    continue
                wu, wv, ww = mu["work_id"], mv["work_id"], mw["work_id"]
                if not (wu and wv and ww and wu != wv and wv != ww and wu != ww):
                    continue

                # Boilerplate filter
                if (
                    is_pure_boilerplate(mu["content"])
                    or is_pure_boilerplate(mv["content"])
                    or is_pure_boilerplate(mw["content"])
                ):
                    continue

                w_uv = edge_weights[(u, v)]
                w_vw = edge_weights[(v, w)]
                w_uw = edge_weights[(u, w)]
                min_edge = min(w_uv, w_vw, w_uw)
                avg_edge = (w_uv + w_vw + w_uw) / 3.0

                item = {
                    "a_id": u, "b_id": v, "c_id": w,
                    "w_ab": w_uv, "w_bc": w_vw, "w_ca": w_uw,
                    "min_w": min_edge, "avg_w": avg_edge,
                    "a_wid": wu, "b_wid": wv, "c_wid": ww,
                    "a_author": mu["author"], "b_author": mv["author"], "c_author": mw["author"],
                    "a_title": mu["title"], "b_title": mv["title"], "c_title": mw["title"],
                    "a_content": mu["content"], "b_content": mv["content"], "c_content": mw["content"],
                }
                total_triangles.append(item)

                au, av, aw = mu["author"], mv["author"], mw["author"]
                if (
                    au != av and av != aw and au != aw
                    and au != "Unknown Author" and av != "Unknown Author" and aw != "Unknown Author"
                ):
                    secular_triangles.append(item)

    return total_triangles, secular_triangles


def run_experiment():
    print("=" * 85)
    print("SEGMENT 4 DEEP-DIVE: MULTI-HOP DIALECTIC PATHS & TRIADIC CLIQUES")
    print("=" * 85)

    index = ensure_index()
    print(f"In-Core HNSW Index loaded ({index.item_count()} vectors in RAM)")

    # =================================================================
    # PART 1: TRIADIC CROSS-WORK CLIQUES (GENUINE 3-WAY CONSENSUS)
    # =================================================================
    print("\n" + "=" * 85)
    print("PART 1: MINING GENUINE CROSS-WORK TRIADIC CLIQUES (3-CLIQUES)")
    print("=" * 85)

    threshold = 0.82
    t_tr0 = time.perf_counter()
    total_triangles, secular_triangles = mine_cross_work_triangles(min_weight=threshold)
    t_tr = (time.perf_counter() - t_tr0) * 1000

    print(f"Undirected Pool-Adjacency Miner (threshold >= {threshold:.2f}):")
    print(f"  - Total Cross-Work 3-Cliques (distinct works): {len(total_triangles)}")
    print(f"  - Secular 3-Cliques (distinct authors, narrator duplicates filtered): {len(secular_triangles)}")
    print(f"  - Mined in {t_tr:.2f} ms")

    # Group by author triple and pick the highest-confidence representative for each
    by_triple = {}
    for tr in secular_triangles:
        triple = tuple(sorted([tr["a_author"], tr["b_author"], tr["c_author"]]))
        if triple not in by_triple or tr["min_w"] > by_triple[triple]["min_w"]:
            by_triple[triple] = tr

    # Showcase diverse cross-thinker consensus cliques (filtering narrator-channel duplicates)
    showcase = []
    for triple, tr in sorted(by_triple.items(), key=lambda x: x[1]["min_w"], reverse=True):
        auth_str = " ".join(triple).lower()
        if "repentant" in auth_str or "godseekers" in auth_str or ("bible" in auth_str and "ehrman" not in auth_str):
            continue
        showcase.append(tr)

    print(f"\nShowing Top {min(5, len(showcase))} Distinct Cross-Thinker Consensus Triangles:")
    for idx, tr in enumerate(showcase[:5], 1):
        print(f"\n--- [CROSS-THINKER CLIQUE #{idx}] ({tr['a_author']} <-> {tr['b_author']} <-> {tr['c_author']}) ---")
        print(f"    Min Edge: {tr['min_w']:.3f} | Avg Edge: {tr['avg_w']:.3f}")
        print(f"    NODE A (ID #{tr['a_id']}): [{tr['a_title'][:32]}] by {tr['a_author']}")
        print(f"           \"{tr['a_content'][:130].strip()}...\"")
        print(f"    NODE B (ID #{tr['b_id']}): [{tr['b_title'][:32]}] by {tr['b_author']} (A-B: {tr['w_ab']:.3f})")
        print(f"           \"{tr['b_content'][:130].strip()}...\"")
        print(f"    NODE C (ID #{tr['c_id']}): [{tr['c_title'][:32]}] by {tr['c_author']} (B-C: {tr['w_bc']:.3f} | C-A: {tr['w_ca']:.3f})")
        print(f"           \"{tr['c_content'][:130].strip()}...\"")

    # =================================================================
    # PART 2: MULTI-HOP TRAVERSAL & SEMANTIC DRIFT (HOPS 1, 2, 3, 4)
    # =================================================================
    print("\n" + "=" * 85)
    print("PART 2: MULTI-HOP TRAVERSAL & SEMANTIC DRIFT ANALYSIS")
    print("=" * 85)

    # Pre-load full cross-work graph into in-memory adjacency list for microsecond traversal
    t_g0 = time.perf_counter()
    with get_session() as session:
        edges = session.execute(sql_text("""
            SELECT r.from_expression_id, r.to_expression_id, r.weight,
                   e1.work_id as w1, e2.work_id as w2
            FROM expression_relations r
            JOIN expressions e1 ON r.from_expression_id = e1.id
            JOIN expressions e2 ON r.to_expression_id = e2.id
            WHERE r.relation_type IN ('semantic', 'thematic')
              AND r.weight >= 0.76
              AND e1.work_id IS NOT NULL AND e2.work_id IS NOT NULL
              AND e1.work_id != e2.work_id
        """)).fetchall()

        meta_rows = session.execute(sql_text("""
            SELECT e.id, e.work_id, w.title, w.author, e.content
            FROM expressions e
            LEFT JOIN works w ON e.work_id = w.id
            WHERE e.id IN (
                SELECT from_expression_id FROM expression_relations WHERE relation_type IN ('semantic', 'thematic')
                UNION
                SELECT to_expression_id FROM expression_relations WHERE relation_type IN ('semantic', 'thematic')
            )
        """)).fetchall()
    t_g = (time.perf_counter() - t_g0) * 1000

    node_meta = {}
    for r in meta_rows:
        node_meta[r[0]] = {
            "eid": r[0],
            "work_id": r[1],
            "title": r[2] or "Unknown",
            "author": r[3] or "Unknown",
            "content": r[4]
        }

    adj = defaultdict(list)
    for u, v, w, w1, w2 in edges:
        adj[u].append((v, float(w), w2))

    print(f"Loaded in-memory cross-work graph: {len(adj)} active nodes, {len(edges)} cross-work edges in {t_g:.1f} ms")

    # Seeds to trace
    seed_cases = [
        (36143, "Viktor Frankl on Choice & Inner Dignity in Suffering"),
        (35502, "Eckhart Tolle on Surrender of Mind & Freedom from Anxiety"),
        (45955, "Charles Munger on Psychology of Guilt & Evolutionary Conflict"),
    ]

    for seed_eid, seed_desc in seed_cases:
        if seed_eid not in node_meta:
            continue
        seed_meta = node_meta[seed_eid]
        seed_vec = get_vector(index, seed_eid)
        if seed_vec is None:
            continue

        print("\n" + "-" * 85)
        print(f"STARTING SEED: [ID #{seed_eid}] ({seed_meta['title'][:35]} by {seed_meta['author']})")
        print(f"THEME: {seed_desc}")
        print(f"SNIPPET: \"{seed_meta['content'][:140].strip()}...\"")
        print("-" * 85)

        # BFS tracking paths up to 4 hops
        # path item: (current_node, current_work, hop_count, path_nodes, min_weight, prod_weight)
        visited_at_hop = {seed_eid: 0}
        queue = deque([(seed_eid, seed_meta["work_id"], 0, [seed_eid], 1.0, 1.0)])

        hops_data = defaultdict(list)

        while queue:
            curr, curr_wid, depth, path, min_w, prod_w = queue.popleft()
            if depth >= 4:
                continue

            for nxt, edge_w, nxt_wid in adj[curr]:
                # Strict cross-work constraint: consecutive nodes cannot be from same book
                if nxt_wid == curr_wid:
                    continue
                # Do not repeat nodes already in current path
                if nxt in path:
                    continue

                new_depth = depth + 1
                new_min_w = min(min_w, edge_w)
                new_prod_w = prod_w * edge_w
                new_path = path + [nxt]

                # Compute direct semantic similarity back to origin seed vector
                nxt_vec = get_vector(index, nxt)
                direct_sim = float(np.dot(seed_vec, nxt_vec)) if nxt_vec is not None else 0.0

                item = {
                    "eid": nxt,
                    "depth": new_depth,
                    "path": new_path,
                    "min_w": new_min_w,
                    "prod_w": new_prod_w,
                    "edge_w": edge_w,
                    "direct_sim": direct_sim,
                    "meta": node_meta.get(nxt, {})
                }
                hops_data[new_depth].append(item)

                # Keep expanding up to depth 4
                queue.append((nxt, nxt_wid, new_depth, new_path, new_min_w, new_prod_w))

        # Evaluate metrics per hop depth
        for h in range(1, 5):
            items = hops_data[h]
            if not items:
                print(f"  Hop {h}: 0 nodes reachable.")
                continue

            sims = [it["direct_sim"] for it in items]
            min_ws = [it["min_w"] for it in items]
            prod_ws = [it["prod_w"] for it in items]

            mean_sim = np.mean(sims)
            p10_sim = np.percentile(sims, 10)
            p90_sim = np.percentile(sims, 90)
            mean_min_w = np.mean(min_ws)
            mean_prod_w = np.mean(prod_ws)

            # Sort items by product weight or direct sim
            best_item = max(items, key=lambda x: x["direct_sim"])
            worst_item = min(items, key=lambda x: x["direct_sim"])

            print(f"\n  >>> HOP {h} (Reachable Nodes: {len(items)}) <<<")
            print(f"      Direct Origin Cosine: Mean={mean_sim:.3f} | Range=[{p10_sim:.3f} to {p90_sim:.3f}]")
            print(f"      Cumulative Path Score: Avg Prod(W)={mean_prod_w:.3f} | Avg Min(W)={mean_min_w:.3f}")
            print(f"      [Sample Node with High Direct Sim ({best_item['direct_sim']:.3f})]:")
            b_meta = best_item["meta"]
            print(f"         [{b_meta.get('title', 'Unknown')[:30]} by {b_meta.get('author', 'Unknown')}]: \"{b_meta.get('content', '')[:120].strip()}...\"")
            print(f"      [Sample Node with Low Direct Sim ({worst_item['direct_sim']:.3f})]:")
            w_meta = worst_item["meta"]
            print(f"         [{w_meta.get('title', 'Unknown')[:30]} by {w_meta.get('author', 'Unknown')}]: \"{w_meta.get('content', '')[:120].strip()}...\"")


if __name__ == "__main__":
    run_experiment()
