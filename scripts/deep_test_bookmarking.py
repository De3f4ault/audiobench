"""Concentrated Deep-Dive Test: Smart Contextual Bookmarking.

Focus:
1. Timestamp -> Segment -> Expression resolution.
2. Intra-Work Narrative Callbacks (Same book, different chapters).
3. Cross-Work Philosophical Bridges (Different authors).
4. Dynamic HNSW Fallback for Zero-Degree Islands (Instant on-the-fly linking).
5. Weight threshold calibration: 0.76, 0.80, 0.84 (signal vs noise).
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


def ensure_hnsw_index():
    index = get_shared_hnsw_index()
    if not index.is_ready():
        print("Warming shared HNSW index...")
        auto_idx = get_autocomplete_index()
        auto_idx.build()
    return index


def resolve_timestamp_to_expression(session, audio_file_id: int, timestamp_seconds: float):
    """Resolve an audio file ID and timestamp to the exact segment and expression."""
    # 1. Find segment
    seg = session.execute(sql_text("""
        SELECT s.id, s.start_time, s.end_time, s.text, tx.id as tx_id
        FROM segments s
        JOIN transcriptions tx ON s.transcription_id = tx.id
        WHERE tx.audio_file_id = :af_id
          AND :ts >= s.start_time AND :ts <= s.end_time
        LIMIT 1
    """), {"af_id": audio_file_id, "ts": timestamp_seconds}).fetchone()

    if not seg:
        # Fallback to closest segment
        seg = session.execute(sql_text("""
            SELECT s.id, s.start_time, s.end_time, s.text, tx.id as tx_id
            FROM segments s
            JOIN transcriptions tx ON s.transcription_id = tx.id
            WHERE tx.audio_file_id = :af_id
            ORDER BY ABS(s.start_time - :ts) ASC
            LIMIT 1
        """), {"af_id": audio_file_id, "ts": timestamp_seconds}).fetchone()

    if not seg:
        return None, None

    seg_id, s_start, s_end, s_text, tx_id = seg

    # 2. Find mapped expression
    expr = session.execute(sql_text("""
        SELECT e.id, e.content
        FROM expression_segment_map esm
        JOIN expressions e ON esm.expression_id = e.id
        WHERE esm.segment_id = :seg_id
        LIMIT 1
    """), {"seg_id": seg_id}).fetchone()

    if not expr:
        # Check expression directly on transcription
        expr = session.execute(sql_text("""
            SELECT e.id, e.content
            FROM expressions e
            WHERE e.source_id = :tx_id AND e.graph_role = 'sweep_chunk'
            LIMIT 1
        """), {"tx_id": tx_id}).fetchone()

    return seg, expr


def analyze_bookmark_context(audio_file_id: int, timestamp_seconds: float, scenario_name: str):
    print("\n" + "="*85)
    print(f"SCENARIO: {scenario_name}")
    print("="*85)

    index = ensure_hnsw_index()

    t_start = time.perf_counter()
    with get_session() as session:
        # Audio file details
        af = session.execute(sql_text("""
            SELECT af.id, af.file_name, af.track_title, w.id as work_id, w.title as work_title, w.author
            FROM audio_files af
            LEFT JOIN works w ON af.work_id = w.id
            WHERE af.id = :af_id
        """), {"af_id": audio_file_id}).fetchone()

        if not af:
            print(f"Audio file #{audio_file_id} not found.")
            return

        af_id, fname, track, work_id, work_title, author = af
        title = track or work_title or fname
        ts_m, ts_s = int(timestamp_seconds // 60), int(timestamp_seconds % 60)

        seg, expr = resolve_timestamp_to_expression(session, af_id, timestamp_seconds)
        if not seg or not expr:
            print(f"Could not resolve timestamp {ts_m}:{ts_s:02d} to segment/expression.")
            return

        seg_id, s_start, s_end, s_text, tx_id = seg
        expr_id, expr_content = expr

        resolve_time = (time.perf_counter() - t_start) * 1000
        print(f"Bookmarked Track: [{title}] (Author: {author or 'Unknown'})")
        print(f"Timestamp: {ts_m}:{ts_s:02d} (Segment: {s_start:.1f}s - {s_end:.1f}s, Seg #{seg_id}, Expr #{expr_id})")
        print(f"Resolution Time: {resolve_time:.2f} ms")
        print(f"Excerpt at Bookmark:\n  \"{s_text.strip()[:200]}...\"\n")

        # -------------------------------------------------------------
        # 1. Existing Graph Edges in SQLite
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        edges = session.execute(sql_text("""
            SELECT r.to_expression_id, r.weight, r.relation_type,
                   e2.content, af2.id as target_af_id, af2.file_name, af2.track_title,
                   w2.id as target_work_id, w2.title as target_work_title, w2.author as target_author,
                   s2.start_time
            FROM expression_relations r
            JOIN expressions e2 ON r.to_expression_id = e2.id
            JOIN transcriptions tx2 ON e2.source_id = tx2.id
            JOIN audio_files af2 ON tx2.audio_file_id = af2.id
            LEFT JOIN works w2 ON af2.work_id = w2.id
            LEFT JOIN expression_segment_map esm2 ON e2.id = esm2.expression_id
            LEFT JOIN segments s2 ON esm2.segment_id = s2.id
            WHERE r.from_expression_id = :eid
              AND r.relation_type IN ('semantic', 'thematic', 'elaborates')
              AND af2.id != :curr_af_id
            ORDER BY r.weight DESC
        """), {"eid": expr_id, "curr_af_id": af_id}).fetchall()
        t_graph = (time.perf_counter() - t0) * 1000

        intra_book_callbacks = []
        cross_author_bridges = []

        seen_eids = set()
        for row in edges:
            to_eid, w, r_type, c, t_afid, t_fname, t_track, t_wid, t_wtitle, t_author, t_start = row
            if to_eid in seen_eids:
                continue
            seen_eids.add(to_eid)

            item = {
                "eid": to_eid,
                "weight": float(w),
                "type": r_type,
                "content": c,
                "target_title": t_track or t_wtitle or t_fname,
                "target_author": t_author,
                "timestamp": t_start,
                "is_same_work": (work_id is not None and t_wid == work_id)
            }
            if item["is_same_work"]:
                intra_book_callbacks.append(item)
            else:
                cross_author_bridges.append(item)

        print(f"--- [MODE 1] Pre-Existing Graph Connections ({len(edges)} total edges, query: {t_graph:.2f} ms) ---")
        if intra_book_callbacks:
            print(f"  A. Intra-Book Narrative Callbacks (Same book, different chapters):")
            for c in intra_book_callbacks[:3]:
                ts_str = f"{int(c['timestamp'] // 60)}:{int(c['timestamp'] % 60):02d}" if c['timestamp'] else "N/A"
                print(f"     -> [Sim {c['weight']:.3f}] Chapter/Track: [{c['target_title']}] @ {ts_str}")
                print(f"        \"{c['content'][:140].strip()}...\"")
        else:
            print("  A. Intra-Book Callbacks: None found in pre-computed graph.")

        if cross_author_bridges:
            print(f"\n  B. Cross-Author Conceptual Bridges (Different thinkers):")
            for b in cross_author_bridges[:3]:
                ts_str = f"{int(b['timestamp'] // 60)}:{int(b['timestamp'] % 60):02d}" if b['timestamp'] else "N/A"
                author_str = f" by {b['target_author']}" if b['target_author'] else ""
                print(f"     -> [Sim {b['weight']:.3f}] [{b['target_title']}{author_str}] @ {ts_str}")
                print(f"        \"{b['content'][:140].strip()}...\"")
        else:
            print("\n  B. Cross-Author Bridges: None found in pre-computed graph.")

        # -------------------------------------------------------------
        # 2. Dynamic HNSW Fallback (Instant on-the-fly nearest neighbor)
        # -------------------------------------------------------------
        # What if the node is an island, or we want the freshest / highest cosine match across all 21.6k vectors?
        t_hnsw_0 = time.perf_counter()
        try:
            expr_vec = np.array(index._index.get_items([expr_id])[0], dtype=np.float32)
            has_vector = True
        except Exception:
            has_vector = False

        if has_vector:
            # Query top 10 nearest neighbors from entire library
            hnsw_hits = index.query(expr_vec, k=12)
            t_hnsw = (time.perf_counter() - t_hnsw_0) * 1000

            # Filter out self and same audio file
            hit_ids = [eid for eid, dist in hnsw_hits if eid != expr_id]
            ids_str = ",".join(str(int(i)) for i in hit_ids)

            dyn_rows = session.execute(sql_text(f"""
                SELECT e.id, af.id as af_id, af.file_name, af.track_title,
                       w.id as work_id, w.title as work_title, w.author,
                       e.content, s.start_time
                FROM expressions e
                JOIN transcriptions tx ON e.source_id = tx.id
                JOIN audio_files af ON tx.audio_file_id = af.id
                LEFT JOIN works w ON af.work_id = w.id
                LEFT JOIN expression_segment_map esm ON e.id = esm.expression_id
                LEFT JOIN segments s ON esm.segment_id = s.id
                WHERE e.id IN ({ids_str})
                  AND af.id != :curr_af_id
            """), {"curr_af_id": af_id}).fetchall()

            dist_map = dict(hnsw_hits)
            dyn_results = []
            seen_dyn_eids = set()
            for r in dyn_rows:
                deid, d_afid, d_fname, d_track, d_wid, d_wtitle, d_author, d_content, d_start = r
                if deid in seen_dyn_eids:
                    continue
                seen_dyn_eids.add(deid)
                sim = 1.0 - dist_map.get(deid, 0.0)
                dyn_results.append({
                    "eid": deid,
                    "sim": sim,
                    "title": d_track or d_wtitle or d_fname,
                    "author": d_author,
                    "content": d_content,
                    "timestamp": d_start,
                    "is_same_work": (work_id is not None and d_wid == work_id)
                })

            dyn_results.sort(key=lambda x: x["sim"], reverse=True)

            print(f"\n--- [MODE 2] Dynamic In-Memory HNSW Fallback (21,651 vectors queried in {t_hnsw:.2f} ms) ---")
            print(f"  (This demonstrates how Zero-Degree Islands get instant 100% library coverage on-the-fly):")
            for d in dyn_results[:4]:
                ts_str = f"{int(d['timestamp'] // 60)}:{int(d['timestamp'] % 60):02d}" if d['timestamp'] else "N/A"
                tag = "[Same Work]" if d['is_same_work'] else "[Cross-Author]"
                author_str = f" by {d['author']}" if d['author'] else ""
                print(f"     -> {tag} [Sim {d['sim']:.3f}] [{d['title']}{author_str}] @ {ts_str}")
                print(f"        \"{d['content'][:140].strip()}...\"")

        # -------------------------------------------------------------
        # 3. Calibration / Threshold Analysis
        # -------------------------------------------------------------
        print(f"\n--- [MODE 3] Weight Calibration for this Bookmark ---")
        if has_vector:
            sims = [d["sim"] for d in dyn_results]
            for thr in [0.76, 0.80, 0.84]:
                matching = [d for d in dyn_results if d["sim"] >= thr]
                print(f"  Threshold >= {thr:.2f}: {len(matching)} candidates qualify")
                if matching:
                    best = matching[0]
                    print(f"    Top match: [{best['title']}] (Sim {best['sim']:.3f})")


def run_all_deep_bookmark_tests():
    # Pick 4 contrasting scenarios:
    # 1. Dostoyevsky: Crime and Punishment (Psychological guilt / confession)
    # 2. Viktor Frankl: Man's Search for Meaning (Suffering and concentration camp resilience)
    # 3. Alan Watts: The Way of Zen (Ego, silence, and the present moment)
    # 4. Robert Solomon: No Excuses (Existential responsibility)

    with get_session() as session:
        # Find audio_file_id for each work
        scenarios = [
            ("Crime and Punishment", "Crime and Punishment (Dostoyevsky on Confession & Guilt)"),
            ("Experiences in a Concentration Camp", "Viktor Frankl (Concentration Camp Suffering & Meaning)"),
            ("Philosophy of the Tao", "Alan Watts (Tao & Nature of Awareness)"),
            ("No Excuses", "Robert Solomon (Existential Freedom & Bad Faith)")
        ]

        for term, label in scenarios:
            row = session.execute(sql_text("""
                SELECT id, file_name, track_title, duration_seconds
                FROM audio_files
                WHERE file_name LIKE :term OR track_title LIKE :term
                ORDER BY id
                LIMIT 1
            """), {"term": f"%{term}%"}).fetchone()

            if row:
                af_id, fname, track, dur = row
                # Pick a mid-point timestamp (e.g. 5 minutes in, or 20% into duration)
                mid_ts = min(dur * 0.25, 300.0) if dur else 180.0
                analyze_bookmark_context(af_id, mid_ts, label)


if __name__ == "__main__":
    run_all_deep_bookmark_tests()
