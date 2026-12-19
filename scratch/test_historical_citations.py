"""Test historical search query citations and the 'monkey' query."""

import sqlite3
from collections import defaultdict

DB_PATH = "data/transcriptions.db"

def test_historical_synthesis_triangles():
    print("=" * 80)
    print("HISTORICAL SEARCH QUERY FRAGMENTS & TRIANGLE RATE IN DB")
    print("=" * 80)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # In search_query_fragments: query_id, segment_id, etc.
    # Map segment_id -> expression_id via expression_segment_map, or segment -> transcription -> audio_file -> work_id
    cur.execute("""
        SELECT sqf.query_id, COALESCE(esm.expression_id, 0), af.work_id, w.author, w.title
        FROM search_query_fragments sqf
        JOIN segments s ON sqf.segment_id = s.id
        JOIN transcriptions t ON s.transcription_id = t.id
        LEFT JOIN audio_files af ON t.audio_file_id = af.id
        LEFT JOIN works w ON af.work_id = w.id
        LEFT JOIN expression_segment_map esm ON s.id = esm.segment_id
        WHERE af.work_id IS NOT NULL
        ORDER BY sqf.query_id;
    """)
    rows = cur.fetchall()

    query_eids = defaultdict(set)
    query_wids = defaultdict(set)
    query_eid_to_wid = {}

    for qid, eid, wid, author, title in rows:
        if eid != 0:
            query_eids[qid].add(eid)
            query_eid_to_wid[eid] = wid
        query_wids[qid].add(wid)

    # Load undirected graph of semantic edges >= 0.78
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

    total_queries_with_3_eids = 0
    queries_with_triangles = 0
    triangle_details = []

    for qid, eids_set in query_eids.items():
        eids = list(eids_set)
        if len(eids) < 3:
            continue
        total_queries_with_3_eids += 1

        # Check for 3-clique with 3 distinct works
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
                        wu, wv, ww = query_eid_to_wid.get(u), query_eid_to_wid.get(v), query_eid_to_wid.get(w)
                        if wu and wv and ww and wu != wv and wv != ww and wu != ww:
                            has_triangle = True
                            triangle_details.append((qid, (u, v, w), (wu, wv, ww)))
                            break
                if has_triangle:
                    break
            if has_triangle:
                break
        if has_triangle:
            queries_with_triangles += 1

    pct = (queries_with_triangles / total_queries_with_3_eids * 100.0) if total_queries_with_3_eids > 0 else 0.0
    print(f"Total historical search queries with fragments: {len(query_eids)}")
    print(f"Queries with >= 3 mapped expressions           : {total_queries_with_3_eids}")
    print(f"Queries forming verified 3-cliques in DB       : {queries_with_triangles} ({pct:.1f}%)")

    # Also check: what percentage of queries span >= 2 works vs >= 3 works?
    span_gte_2 = sum(1 for qid, wids in query_wids.items() if len(wids) >= 2)
    span_gte_3 = sum(1 for qid, wids in query_wids.items() if len(wids) >= 3)
    print(f"Queries spanning >= 2 distinct works           : {span_gte_2} ({span_gte_2/len(query_wids)*100:.1f}%)")
    print(f"Queries spanning >= 3 distinct works           : {span_gte_3} ({span_gte_3/len(query_wids)*100:.1f}%)")

    conn.close()


def test_monkey_and_goggins():
    print("\n" + "=" * 80)
    print("TESTING THE 'MONKEY' QUERY AND GOGGINS VS TALEB/MUNGER")
    print("=" * 80)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # 1. FTS search for "monkey"
    print("1. FTS5 Query: 'monkey'")
    cur.execute("""
        SELECT s.id, s.text, af.file_name, w.title, w.author
        FROM segments_fts fts
        JOIN segments s ON fts.rowid = s.id
        JOIN transcriptions t ON s.transcription_id = t.id
        LEFT JOIN audio_files af ON t.audio_file_id = af.id
        LEFT JOIN works w ON af.work_id = w.id
        WHERE segments_fts MATCH 'monkey'
        LIMIT 10;
    """)
    rows = cur.fetchall()
    print(f"   Total FTS hits: {len(rows)}")
    for sid, text, fname, title, author in rows[:5]:
        print(f"   - [{author} — {title}]: \"{text.strip()[:100]}...\"")

    # 2. Check Goggins works and segments mentioning "paycheck" or "10 years"
    print("\n2. Checking Goggins in Library:")
    cur.execute("""
        SELECT w.id, w.title, w.author, COUNT(s.id)
        FROM works w
        JOIN audio_files af ON af.work_id = w.id
        JOIN transcriptions t ON t.audio_file_id = af.id
        JOIN segments s ON s.transcription_id = t.id
        WHERE LOWER(w.author) LIKE '%goggins%' OR LOWER(w.title) LIKE '%goggins%' OR LOWER(w.title) LIKE '%can''t hurt me%'
        GROUP BY w.id;
    """)
    goggins_works = cur.fetchall()
    for wid, title, author, seg_cnt in goggins_works:
        print(f"   Work #{wid}: {author} — '{title}' ({seg_cnt} segments)")

    # 3. Check Taleb and Munger in Library
    print("\n3. Checking Taleb & Munger in Library:")
    cur.execute("""
        SELECT w.id, w.title, w.author, COUNT(s.id)
        FROM works w
        JOIN audio_files af ON af.work_id = w.id
        JOIN transcriptions t ON t.audio_file_id = af.id
        JOIN segments s ON s.transcription_id = t.id
        WHERE LOWER(w.author) LIKE '%taleb%' OR LOWER(w.author) LIKE '%munger%'
        GROUP BY w.id;
    """)
    for wid, title, author, seg_cnt in cur.fetchall():
        print(f"   Work #{wid}: {author} — '{title}' ({seg_cnt} segments)")

    conn.close()


if __name__ == "__main__":
    test_historical_synthesis_triangles()
    test_monkey_and_goggins()
