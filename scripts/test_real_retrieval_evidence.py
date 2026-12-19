"""Practical empirical test of proposed algorithms against real library material
(transcripts, audio files, book authors, and expression relations).
"""
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from sqlalchemy import text as sql_text

from audiobench.core.db_session import get_session
from audiobench.daemon.index import get_shared_hnsw_index
from audiobench.daemon.autocomplete import get_autocomplete_index
from audiobench.memory.singletons import get_primary_embedder, get_primary_inference_lock


def load_index_if_needed():
    index = get_shared_hnsw_index()
    if not index.is_ready():
        print("Warming shared HNSW index...")
        auto_idx = get_autocomplete_index()
        auto_idx.build()
    return index


def embed_query_text(query: str) -> np.ndarray:
    model = get_primary_embedder()
    with get_primary_inference_lock():
        vec = model.encode(f"search_query: {query}")
    v = np.array(vec, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def test_1_smart_contextual_bookmarking():
    print("\n" + "="*80)
    print("TEST 1: SMART CONTEXTUAL BOOKMARKING (Real Material & Timestamps)")
    print("="*80)

    # Let's find real expressions with strong cross-work connections in major works
    with get_session() as session:
        samples = session.execute(sql_text("""
            SELECT e.id, af.file_name, af.track_title, e.content, tx.id as tx_id,
                   s.start_time, s.end_time, count(r.id) as edge_count
            FROM expressions e
            JOIN transcriptions tx ON e.source_id = tx.id
            JOIN audio_files af ON tx.audio_file_id = af.id
            JOIN expression_relations r ON e.id = r.from_expression_id
            LEFT JOIN expression_segment_map esm ON e.id = esm.expression_id
            LEFT JOIN segments s ON esm.segment_id = s.id
            WHERE r.relation_type = 'semantic'
              AND r.weight >= 0.82
              AND (af.file_name LIKE '%Crime%' OR af.file_name LIKE '%Zen%' OR af.file_name LIKE '%Meaning%' OR af.file_name LIKE '%Expectations%' OR af.file_name LIKE '%Meditations%')
            GROUP BY e.id
            HAVING edge_count >= 2
            ORDER BY RANDOM()
            LIMIT 3
        """)).fetchall()

    for idx, (expr_id, fname, track, content, tx_id, start_t, end_t, edge_count) in enumerate(samples, 1):
        ts_str = f"{int(start_t // 60)}:{int(start_t % 60):02d}" if start_t else "N/A"
        print(f"\n--- Bookmark Scenario {idx}: [{track or fname}] @ timestamp {ts_str} (Expr #{expr_id}) ---")
        print(f"Bookmarked Passage: \"{content[:180].strip()}...\"")

        # Now query SQLite for the outbound semantic cross-file edges
        t0 = time.perf_counter()
        with get_session() as session:
            related = session.execute(sql_text("""
                SELECT r.to_expression_id, r.weight, e2.content, af2.file_name, af2.track_title, s2.start_time
                FROM expression_relations r
                JOIN expressions e2 ON r.to_expression_id = e2.id
                JOIN transcriptions tx2 ON e2.source_id = tx2.id
                JOIN audio_files af2 ON tx2.audio_file_id = af2.id
                LEFT JOIN expression_segment_map esm2 ON e2.id = esm2.expression_id
                LEFT JOIN segments s2 ON esm2.segment_id = s2.id
                WHERE r.from_expression_id = :eid
                  AND r.relation_type = 'semantic'
                  AND tx2.audio_file_id != (SELECT tx3.audio_file_id FROM expressions e3 JOIN transcriptions tx3 ON e3.source_id = tx3.id WHERE e3.id = :eid)
                ORDER BY r.weight DESC
                LIMIT 3
            """), {"eid": expr_id}).fetchall()
        t_el = (time.perf_counter() - t0) * 1000

        print(f"Retrieved {len(related)} contextual bridges in {t_el:.2f} ms:")
        for r_id, w, r_content, r_file, r_track, r_start in related:
            r_ts = f"{int(r_start // 60)}:{int(r_start % 60):02d}" if r_start else "N/A"
            print(f"  -> [Sim {w:.3f}] {r_track or r_file} @ {r_ts}")
            print(f"     \"{r_content[:150].strip()}...\"")


def test_2_graph_augmented_synthesis_mmr():
    print("\n" + "="*80)
    print("TEST 2: GRAPH-AUGMENTED SYNTHESIS (MMR + GRAPH EXPANSION) vs PURE VECTOR")
    print("="*80)

    index = load_index_if_needed()

    test_queries = [
        "How does awareness of the present moment free a person from anxiety, fear, and suffering?",
        "Guilt, moral conscience, and the psychological burden of wrongdoing and confession",
        "Finding purpose, meaning, and resilience in the face of suffering and tragedy"
    ]

    for q_idx, query in enumerate(test_queries, 1):
        print(f"\n{'='*70}")
        print(f"QUERY {q_idx}: \"{query}\"")
        print(f"{'='*70}")

        q_vec = embed_query_text(query)

        # 1. Pure ANN: Top 6 hits
        raw_hits = index.query(q_vec, k=8)
        hit_ids = [eid for eid, _ in raw_hits]

        ids_str = ",".join(str(int(i)) for i in hit_ids)
        with get_session() as session:
            rows = session.execute(sql_text(f"""
                SELECT e.id, af.file_name, af.track_title, e.content, af.id as af_id
                FROM expressions e
                JOIN transcriptions tx ON e.source_id = tx.id
                JOIN audio_files af ON tx.audio_file_id = af.id
                WHERE e.id IN ({ids_str})
            """)).fetchall()
            id_to_meta = {r[0]: {"file": r[2] or r[1], "content": r[3], "af_id": r[4]} for r in rows}

        print("\n--- Strategy A: Pure Vector ANN (Top 5) ---")
        for rank, (eid, dist) in enumerate(raw_hits[:5], 1):
            meta = id_to_meta.get(eid, {})
            sim = 1.0 - dist
            print(f"  {rank}. [Sim: {sim:.3f}] {meta.get('file', 'Unknown')}")
            print(f"     \"{meta.get('content', '')[:130].strip()}...\"")

        # 2. Extract vectors for candidates
        cand_vecs = {}
        for eid in hit_ids:
            v = index._index.get_items([eid])[0]
            cand_vecs[eid] = np.array(v, dtype=np.float32)

        # 3. Standard Vector MMR on the ANN candidates
        def run_mmr(candidate_pool: list[tuple[int, np.ndarray, str, float]], top_k=5, lam=0.5):
            selected = []
            selected_vecs = []
            selected_files = set()
            pool = list(candidate_pool)

            while len(selected) < top_k and pool:
                best_idx = None
                best_score = float("-inf")
                for i, (eid, vec, fname, seed_rel) in enumerate(pool):
                    rel = float(np.dot(q_vec, vec))
                    red = max([float(np.dot(vec, sv)) for sv in selected_vecs]) if selected_vecs else 0.0
                    div_bonus = 0.25 if fname not in selected_files else -0.15
                    score = lam * rel - (1 - lam) * red + div_bonus
                    if score > best_score:
                        best_score = score
                        best_idx = i

                if best_idx is None:
                    break

                eid, vec, fname, _ = pool.pop(best_idx)
                selected.append((eid, fname, best_score))
                selected_vecs.append(vec)
                selected_files.add(fname)
            return selected

        # Standard pool
        std_pool = [(eid, cand_vecs[eid], id_to_meta[eid]["file"], 1.0 - dist) for eid, dist in raw_hits if eid in id_to_meta and eid in cand_vecs]
        std_mmr_selected = run_mmr(std_pool, top_k=5, lam=0.5)

        print("\n--- Strategy B: Standard Vector MMR (λ=0.5, No Graph) ---")
        for rank, (eid, fname, score) in enumerate(std_mmr_selected, 1):
            c = id_to_meta.get(eid, {}).get("content", "")
            print(f"  {rank}. [MMR Score: {score:.3f}] {fname}")
            print(f"     \"{c[:130].strip()}...\"")

        # 4. Graph-Augmented MMR: Take top 3 seeds, expand 1-hop cross-work edges
        seed_ids = hit_ids[:3]
        seeds_str = ",".join(str(int(i)) for i in seed_ids)
        with get_session() as session:
            graph_edges = session.execute(sql_text(f"""
                SELECT r.from_expression_id, r.to_expression_id, r.weight,
                       e.content, af.file_name, af.track_title, af.id as af_id
                FROM expression_relations r
                JOIN expressions e ON r.to_expression_id = e.id
                JOIN transcriptions tx ON e.source_id = tx.id
                JOIN audio_files af ON tx.audio_file_id = af.id
                WHERE r.from_expression_id IN ({seeds_str})
                  AND r.relation_type = 'semantic'
                  AND r.weight >= 0.80
                ORDER BY r.weight DESC
            """)).fetchall()

        # Add graph neighbors to candidate pool if cross-file
        expanded_pool = list(std_pool)
        existing_eids = set(hit_ids)
        graph_added = 0

        for from_id, to_id, w, g_content, g_file, g_track, g_afid in graph_edges:
            if to_id in existing_eids:
                continue
            # Check if to_id is in hnsw index
            try:
                g_vec = np.array(index._index.get_items([to_id])[0], dtype=np.float32)
            except Exception:
                continue

            # Check relevance floor to prevent total drift
            q_sim = float(np.dot(q_vec, g_vec))
            if q_sim < 0.45:
                continue

            id_to_meta[to_id] = {"file": g_track or g_file, "content": g_content, "af_id": g_afid}
            expanded_pool.append((to_id, g_vec, g_track or g_file, q_sim))
            existing_eids.add(to_id)
            graph_added += 1

        print(f"\n--- Strategy C: Graph-Augmented MMR (Expanded with {graph_added} cross-work edges) ---")
        for test_lam in [0.4, 0.6]:
            g_mmr_selected = run_mmr(expanded_pool, top_k=5, lam=test_lam)
            print(f"\n  >> Results with λ={test_lam}:")
            for rank, (eid, fname, score) in enumerate(g_mmr_selected, 1):
                is_graph = eid not in hit_ids
                badge = "[GRAPH BRIDGE]" if is_graph else "[DIRECT SEED]"
                c = id_to_meta.get(eid, {}).get("content", "")
                q_cos = float(np.dot(q_vec, index._index.get_items([eid])[0]))
                print(f"    {rank}. {badge} {fname} (MMR={score:.3f}, Cosine(Q)={q_cos:.3f})")
                print(f"       \"{c[:140].strip()}...\"")


def test_3_real_3_author_cliques():
    print("\n" + "="*80)
    print("TEST 3: REAL 3-AUTHOR CLIQUES (Triangles Spanning 3 Distinct Audio Files)")
    print("="*80)

    import networkx as nx

    with get_session() as session:
        edges = session.execute(sql_text("""
            SELECT r.from_expression_id, r.to_expression_id, r.weight,
                   af1.file_name as f1, af1.track_title as t1,
                   af2.file_name as f2, af2.track_title as t2
            FROM expression_relations r
            JOIN expressions e1 ON r.from_expression_id = e1.id
            JOIN transcriptions tx1 ON e1.source_id = tx1.id
            JOIN audio_files af1 ON tx1.audio_file_id = af1.id
            JOIN expressions e2 ON r.to_expression_id = e2.id
            JOIN transcriptions tx2 ON e2.source_id = tx2.id
            JOIN audio_files af2 ON tx2.audio_file_id = af2.id
            WHERE r.relation_type IN ('semantic', 'thematic')
              AND af1.id != af2.id
        """)).fetchall()

        expr_meta = {
            r[0]: (r[1], r[2], r[3])
            for r in session.execute(sql_text("""
                SELECT e.id, (CASE WHEN af.track_title IS NOT NULL AND af.track_title != '' THEN af.track_title ELSE af.file_name END), e.content, af.id
                FROM expressions e
                JOIN transcriptions tx ON e.source_id = tx.id
                JOIN audio_files af ON tx.audio_file_id = af.id
            """)).fetchall()
        }

    G = nx.Graph()
    for u, v, w, f1, t1, f2, t2 in edges:
        G.add_edge(u, v, weight=float(w))

    cross_file_triangles = []
    for clique in nx.enumerate_all_cliques(G):
        if len(clique) == 3:
            u, v, w = clique
            if u in expr_meta and v in expr_meta and w in expr_meta:
                f_u = expr_meta[u][2]  # af_id
                f_v = expr_meta[v][2]
                f_w = expr_meta[w][2]
                # Distinct audio files
                if f_u != f_v and f_v != f_w and f_u != f_w:
                    cross_file_triangles.append(clique)
                    if len(cross_file_triangles) >= 3:
                        break
        elif len(clique) > 3:
            break

    print(f"Examining {len(cross_file_triangles)} actual multi-author 3-cliques:\n")
    for c_idx, clique in enumerate(cross_file_triangles, 1):
        u, v, w = clique
        w_uv = G[u][v].get("weight", 0.0)
        w_vw = G[v][w].get("weight", 0.0)
        w_wu = G[w][u].get("weight", 0.0)
        print(f"--- Clique {c_idx}: Mutual Sim (A-B: {w_uv:.3f}, B-C: {w_vw:.3f}, C-A: {w_wu:.3f}) ---")
        for node_id in [u, v, w]:
            title, content, _ = expr_meta[node_id]
            print(f"  * Node #{node_id} from [{title}]:")
            print(f"    \"{content[:150].strip()}...\"")
        print()


def test_4_hubs_and_islands_inspection():
    print("\n" + "="*80)
    print("TEST 4: HUBS VS ISLANDS REALITY CHECK (What do they actually say?)")
    print("="*80)

    with get_session() as session:
        # High degree hubs
        hubs = session.execute(sql_text("""
            SELECT e.id, count(r.id) as deg, af.track_title, af.file_name, e.content
            FROM expressions e
            JOIN expression_relations r ON e.id = r.from_expression_id
            JOIN transcriptions tx ON e.source_id = tx.id
            JOIN audio_files af ON tx.audio_file_id = af.id
            WHERE r.relation_type = 'semantic'
            GROUP BY e.id
            ORDER BY deg DESC
            LIMIT 3
        """)).fetchall()

        # Zero degree islands
        islands = session.execute(sql_text("""
            SELECT e.id, af.track_title, af.file_name, e.content
            FROM expressions e
            JOIN transcriptions tx ON e.source_id = tx.id
            JOIN audio_files af ON tx.audio_file_id = af.id
            WHERE e.graph_role = 'sweep_chunk'
              AND e.id NOT IN (
                  SELECT from_expression_id FROM expression_relations WHERE relation_type IN ('semantic', 'thematic')
              )
              AND e.id NOT IN (
                  SELECT to_expression_id FROM expression_relations WHERE relation_type IN ('semantic', 'thematic')
              )
            ORDER BY RANDOM()
            LIMIT 3
        """)).fetchall()

    print("--- Top 3 Connected Hubs (The Busiest Nodes) ---")
    for eid, deg, track, fname, content in hubs:
        print(f"Hub #{eid} [Out-Degree: {deg}] from [{track or fname}]:")
        print(f"  \"{content[:180].strip()}...\"\n")

    print("--- 3 Random Zero-Degree Islands (The Isolated Nodes) ---")
    for eid, track, fname, content in islands:
        print(f"Island #{eid} from [{track or fname}]:")
        print(f"  \"{content[:180].strip()}...\"\n")


if __name__ == "__main__":
    test_1_smart_contextual_bookmarking()
    test_2_graph_augmented_synthesis_mmr()
    test_3_real_3_author_cliques()
    test_4_hubs_and_islands_inspection()
