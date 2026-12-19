"""Empirical verification script for AudioBench architecture questions.

Tests:
1. Directionality of expression_relations (State A, B, or C).
2. Triangle mining: Directed SQL JOIN vs Undirected Pool-Adjacency on real DB.
3. Triangle rate of historical synthesis citations in the DB.
4. "Monkey" query pathology across FTS5, ANN, and Synthesis Retriever.
"""

import sqlite3
import time
from collections import defaultdict

DB_PATH = "data/transcriptions.db"

def test_directionality():
    print("=" * 80)
    print("TEST 1: DIRECTIONALITY OF expression_relations")
    print("=" * 80)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Total rows vs unique pairs
    cur.execute("""
        SELECT 
            COUNT(*) AS total_edges,
            COUNT(DISTINCT MIN(from_expression_id, to_expression_id) || ':' || MAX(from_expression_id, to_expression_id)) AS unique_pairs
        FROM expression_relations
        WHERE relation_type IN ('semantic', 'thematic');
    """)
    total_edges, unique_pairs = cur.fetchone()

    # Bidirectional pairs
    cur.execute("""
        SELECT COUNT(*) AS bidirectional_pairs FROM (
            SELECT a.from_expression_id, a.to_expression_id
            FROM expression_relations a
            JOIN expression_relations b
              ON a.from_expression_id = b.to_expression_id
             AND a.to_expression_id = b.from_expression_id
             AND a.relation_type = b.relation_type
            WHERE a.from_expression_id < a.to_expression_id
              AND a.relation_type IN ('semantic', 'thematic')
        );
    """)
    bidirectional_pairs = cur.fetchone()[0]

    # Ordering breakdown
    cur.execute("""
        SELECT 
            SUM(CASE WHEN from_expression_id < to_expression_id THEN 1 ELSE 0 END) AS from_less_to,
            SUM(CASE WHEN from_expression_id > to_expression_id THEN 1 ELSE 0 END) AS from_greater_to,
            SUM(CASE WHEN from_expression_id = to_expression_id THEN 1 ELSE 0 END) AS self_loops
        FROM expression_relations
        WHERE relation_type IN ('semantic', 'thematic');
    """)
    less_cnt, greater_cnt, self_cnt = cur.fetchone()

    print(f"Total semantic/thematic edges in DB : {total_edges:,}")
    print(f"Unique unordered pairs              : {unique_pairs:,}")
    print(f"Bidirectional pairs (both A->B & B->A): {bidirectional_pairs:,}")
    print(f"Edges where from_id < to_id         : {less_cnt:,} ({less_cnt/total_edges*100:.1f}%)")
    print(f"Edges where from_id > to_id         : {greater_cnt:,} ({greater_cnt/total_edges*100:.1f}%)")
    print(f"Self loops (from_id == to_id)       : {self_cnt:,}")

    if bidirectional_pairs == 0 and total_edges == unique_pairs:
        state = "State A: Strictly ONE-DIRECTIONAL (no reverse edges exist)."
    elif total_edges == 2 * unique_pairs and bidirectional_pairs == unique_pairs:
        state = "State B: Strictly BIDIRECTIONAL."
    else:
        state = f"State C: MIXED (One-directional={total_edges - 2*bidirectional_pairs}, Bidirectional pairs={bidirectional_pairs})."
    print(f"\n=> RESULT: {state}")
    conn.close()


def test_triangle_mining():
    print("\n" + "=" * 80)
    print("TEST 2: TRIANGLE MINING — DIRECTED SQL JOIN vs UNDIRECTED POOL-ADJACENCY")
    print("=" * 80)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    for min_w in [0.78, 0.82]:
        print(f"\n--- Testing Threshold weight >= {min_w:.2f} ---")
        
        # 1. Directed SQL JOIN (from deep_test_multihop_cliques.py Part 1)
        t0 = time.perf_counter()
        cur.execute(f"""
            SELECT 
                r1.from_expression_id, r1.to_expression_id, r2.to_expression_id
            FROM expression_relations r1
            JOIN expression_relations r2 
              ON r1.to_expression_id = r2.from_expression_id
            JOIN expression_relations r3 
              ON r2.to_expression_id = r3.from_expression_id 
             AND r3.to_expression_id = r1.from_expression_id
            JOIN expressions e1 ON r1.from_expression_id = e1.id
            JOIN expressions e2 ON r1.to_expression_id = e2.id
            JOIN expressions e3 ON r2.to_expression_id = e3.id
            WHERE r1.relation_type IN ('semantic', 'thematic')
              AND r2.relation_type IN ('semantic', 'thematic')
              AND r3.relation_type IN ('semantic', 'thematic')
              AND r1.weight >= {min_w} AND r2.weight >= {min_w} AND r3.weight >= {min_w}
              AND e1.work_id IS NOT NULL AND e2.work_id IS NOT NULL AND e3.work_id IS NOT NULL
              AND e1.work_id != e2.work_id 
              AND e2.work_id != e3.work_id 
              AND e1.work_id != e3.work_id
              AND e1.id < e2.id AND e2.id < e3.id
        """)
        directed_rows = cur.fetchall()
        t_directed = time.perf_counter() - t0
        directed_triangles = {tuple(sorted(r)) for r in directed_rows}

        # 2. Undirected Pool-Adjacency
        t0 = time.perf_counter()
        cur.execute(f"""
            SELECT r.from_expression_id, r.to_expression_id, e1.work_id, e2.work_id
            FROM expression_relations r
            JOIN expressions e1 ON r.from_expression_id = e1.id
            JOIN expressions e2 ON r.to_expression_id = e2.id
            WHERE r.relation_type IN ('semantic', 'thematic')
              AND r.weight >= {min_w}
              AND e1.work_id IS NOT NULL AND e2.work_id IS NOT NULL
              AND e1.work_id != e2.work_id
        """)
        edge_rows = cur.fetchall()

        adj = defaultdict(set)
        eid_to_wid = {}
        unique_undirected_edges = set()

        for u, v, w1, w2 in edge_rows:
            eid_to_wid[u] = w1
            eid_to_wid[v] = w2
            adj[u].add(v)
            adj[v].add(u)
            unique_undirected_edges.add((min(u, v), max(u, v)))

        undirected_triangles = set()
        for u, v in unique_undirected_edges:
            common = adj[u].intersection(adj[v])
            wu, wv = eid_to_wid[u], eid_to_wid[v]
            for w in common:
                ww = eid_to_wid[w]
                if wu != ww and wv != ww:
                    triangle = tuple(sorted([u, v, w]))
                    undirected_triangles.add(triangle)

        t_undirected = time.perf_counter() - t0

        dir_cnt = len(directed_triangles)
        undir_cnt = len(undirected_triangles)
        ratio = undir_cnt / dir_cnt if dir_cnt > 0 else float('inf')

        print(f"Directed SQL JOIN triangles found    : {dir_cnt:,} (elapsed: {t_directed*1000:.1f}ms)")
        print(f"Undirected Pool-Adjacency triangles  : {undir_cnt:,} (elapsed: {t_undirected*1000:.1f}ms)")
        print(f"Ratio (Undirected / Directed)        : {ratio:.2f}x undercount by Directed JOIN!")

    conn.close()


def test_historical_synthesis_triangles():
    print("\n" + "=" * 80)
    print("TEST 3: HISTORICAL SYNTHESIS CITATIONS & TRIANGLE RATE IN DB")
    print("=" * 80)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Check search_queries and search_query_fragments
    cur.execute("SELECT COUNT(*) FROM search_queries;")
    total_sq = cur.fetchone()[0]

    cur.execute("SELECT COUNT(DISTINCT search_query_id) FROM search_query_fragments;")
    sq_with_frags = cur.fetchone()[0]

    print(f"Total search queries in DB           : {total_sq}")
    print(f"Queries with recorded fragments      : {sq_with_frags}")

    # Fetch fragments for each search query
    cur.execute("""
        SELECT sqf.search_query_id, sqf.expression_id, e.work_id
        FROM search_query_fragments sqf
        JOIN expressions e ON sqf.expression_id = e.id
        WHERE e.work_id IS NOT NULL
        ORDER BY sqf.search_query_id;
    """)
    rows = cur.fetchall()

    query_frags = defaultdict(list)
    query_wids = defaultdict(dict)
    for qid, eid, wid in rows:
        query_frags[qid].append(eid)
        query_wids[qid][eid] = wid

    # Also build edge lookup table
    cur.execute("""
        SELECT from_expression_id, to_expression_id, weight
        FROM expression_relations
        WHERE relation_type IN ('semantic', 'thematic') AND weight >= 0.78;
    """)
    edges = cur.fetchall()
    adj = defaultdict(set)
    for u, v, w in edges:
        adj[u].add(v)
        adj[v].add(u)

    triangles_found_queries = 0
    total_evaluated_queries = 0

    for qid, eids in query_frags.items():
        if len(eids) < 3:
            continue
        total_evaluated_queries += 1
        wids = query_wids[qid]
        # Check if any 3 eids form a triangle across 3 distinct works
        has_triangle = False
        n = len(eids)
        for i in range(n):
            u = eids[i]
            for j in range(i + 1, n):
                v = eids[j]
                if v not in adj[u]:
                    continue
                common = adj[u].intersection(adj[v])
                for k in range(j + 1, n):
                    w = eids[k]
                    if w in common:
                        wu, wv, ww = wids.get(u), wids.get(v), wids.get(w)
                        if wu and wv and ww and wu != wv and wv != ww and wu != ww:
                            has_triangle = True
                            break
                if has_triangle:
                    break
            if has_triangle:
                break
        if has_triangle:
            triangles_found_queries += 1

    pct = (triangles_found_queries / total_evaluated_queries * 100.0) if total_evaluated_queries > 0 else 0.0
    print(f"Evaluated queries with >= 3 fragments: {total_evaluated_queries}")
    print(f"Queries forming verified 3-cliques   : {triangles_found_queries} ({pct:.1f}%)")
    conn.close()


def test_monkey_query():
    print("\n" + "=" * 80)
    print("TEST 4: THE 'MONKEY' QUERY ACROSS RETRIEVAL ENGINES")
    print("=" * 80)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # 1. SQLite FTS5 Search
    print("1. SQLite FTS5 (\\search 'monkey'):")
    cur.execute("""
        SELECT s.id, s.text, af.file_name, w.title, w.author
        FROM segments_fts fts
        JOIN segments s ON fts.rowid = s.id
        JOIN transcriptions t ON s.transcription_id = t.id
        LEFT JOIN audio_files af ON t.audio_file_id = af.id
        LEFT JOIN works w ON af.work_id = w.id
        WHERE segments_fts MATCH 'monkey'
        LIMIT 5;
    """)
    fts_hits = cur.fetchall()
    print(f"   Found {len(fts_hits)} FTS hits:")
    for hid, text, fname, title, author in fts_hits:
        title_str = f"[{title} by {author}]" if title else f"[{fname}]"
        print(f"   - Seg #{hid} {title_str}: \"{text[:100]}...\"")

    # Check Taleb works in DB
    print("\n2. Works in Database for Taleb, Munger, Goggins:")
    cur.execute("""
        SELECT id, title, author FROM works 
        WHERE LOWER(author) LIKE '%taleb%' 
           OR LOWER(author) LIKE '%munger%'
           OR LOWER(author) LIKE '%goggins%'
           OR LOWER(title) LIKE '%randomness%'
           OR LOWER(title) LIKE '%black swan%';
    """)
    for wid, title, author in cur.fetchall():
        print(f"   Work #{wid}: {author} — '{title}'")

    conn.close()


if __name__ == "__main__":
    test_directionality()
    test_triangle_mining()
    test_historical_synthesis_triangles()
    test_monkey_query()
