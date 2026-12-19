"""Refined Smart Bookmarking Test:
Handling both Multi-File Audiobooks (LibriVox MP3s) and Single-File Audiobooks (M4B 12hr lectures).

Rules:
1. Intra-Work Callback: Same work or same file, but separated by at least 120 seconds in audio time.
2. Cross-Work Bridge: Different work_id.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from sqlalchemy import text as sql_text

from audiobench.core.db_session import get_session
from audiobench.daemon.autocomplete import get_autocomplete_index


def test_refined_bookmarking():
    auto_idx = get_autocomplete_index()
    if not auto_idx.ready:
        auto_idx.build()
    index = auto_idx._shared_index

    # Test cases:
    # 1. Robert Solomon: No Excuses (Single 12-hr M4B)
    # 2. Viktor Frankl: Man's Search for Meaning (Multi-file MP3s)
    # 3. Dostoyevsky: Crime and Punishment (Multi-file MP3s)
    # 4. Alan Watts: The Way of Zen / Tao (Multi-file MP3s)

    test_passages = [
        # (expr_id, expected_topic)
        (41831, "Robert Solomon on Socrates & Existential Responsibility (No Excuses.m4b)"),
        (36741, "Viktor Frankl on Transport to Camp & Despair (Concentration Camp_5.mp3)"),
        (34960, "Dostoyevsky on Raskolnikov's Interrogation (Crime & Punishment Part 3 Ch 5)"),
        (54538, "Alan Watts on the Brain as a Computer & the Tao (Philosophy of the Tao)")
    ]

    for expr_id, label in test_passages:
        print("\n" + "="*85)
        print(f"BOOKMARK TEST: {label} [Expr #{expr_id}]")
        print("="*85)

        with get_session() as session:
            source_info = session.execute(sql_text("""
                SELECT e.id, e.content, af.id as af_id, af.file_name, af.track_title,
                       w.id as work_id, w.title as work_title, w.author, s.start_time
                FROM expressions e
                JOIN transcriptions tx ON e.source_id = tx.id
                JOIN audio_files af ON tx.audio_file_id = af.id
                LEFT JOIN works w ON af.work_id = w.id
                LEFT JOIN expression_segment_map esm ON e.id = esm.expression_id
                LEFT JOIN segments s ON esm.segment_id = s.id
                WHERE e.id = :id
                LIMIT 1
            """), {"id": expr_id}).fetchone()

        if not source_info:
            print(f"Source expr #{expr_id} not found.")
            continue

        s_id, s_content, s_afid, s_fname, s_track, s_wid, s_wtitle, s_author, s_time = source_info
        s_time = s_time or 0.0
        ts_m, ts_s = int(s_time // 60), int(s_time % 60)

        print(f"Source Work: [{s_track or s_wtitle or s_fname}] by {s_author or 'Unknown'}")
        print(f"Timestamp: {ts_m}:{ts_s:02d} ({s_time:.1f}s)")
        print(f"Excerpt: \"{s_content[:180].strip()}...\"\n")

        # Query top 15 nearest neighbors via in-memory HNSW
        t0 = time.perf_counter()
        v = np.array(index._index.get_items([expr_id])[0], dtype=np.float32)
        hits = index.query(v, k=20)
        t_query = (time.perf_counter() - t0) * 1000

        # Filter out self
        hit_eids = [eid for eid, dist in hits if eid != expr_id]
        dist_map = dict(hits)
        ids_str = ",".join(str(int(i)) for i in hit_eids)

        with get_session() as session:
            target_rows = session.execute(sql_text(f"""
                SELECT e.id, e.content, af.id as af_id, af.file_name, af.track_title,
                       w.id as work_id, w.title as work_title, w.author, s.start_time
                FROM expressions e
                JOIN transcriptions tx ON e.source_id = tx.id
                JOIN audio_files af ON tx.audio_file_id = af.id
                LEFT JOIN works w ON af.work_id = w.id
                LEFT JOIN expression_segment_map esm ON e.id = esm.expression_id
                LEFT JOIN segments s ON esm.segment_id = s.id
                WHERE e.id IN ({ids_str})
            """)).fetchall()

        intra_callbacks = []
        cross_bridges = []
        seen_targets = set()

        for tid, t_content, t_afid, t_fname, t_track, t_wid, t_wtitle, t_author, t_time in target_rows:
            if tid in seen_targets:
                continue
            seen_targets.add(tid)

            sim = 1.0 - dist_map.get(tid, 0.0)
            t_time = t_time or 0.0

            is_same_work = (s_wid is not None and t_wid == s_wid) or (s_afid == t_afid)
            time_delta = abs(s_time - t_time)

            target_item = {
                "id": tid,
                "sim": sim,
                "content": t_content,
                "title": t_track or t_wtitle or t_fname,
                "author": t_author or "Unknown",
                "time": t_time,
                "time_delta": time_delta
            }

            if is_same_work:
                # If same file, must be separated by at least 90 seconds to avoid adjacent chunk duplication
                if s_afid == t_afid and time_delta < 90.0:
                    continue
                intra_callbacks.append(target_item)
            else:
                cross_bridges.append(target_item)

        intra_callbacks.sort(key=lambda x: x["sim"], reverse=True)
        cross_bridges.sort(key=lambda x: x["sim"], reverse=True)

        print(f"HNSW Query Time: {t_query:.2f} ms")
        print(f"\n--- [RESULT A] Intra-Work Thematic Callbacks ({len(intra_callbacks)} found) ---")
        if intra_callbacks:
            for c in intra_callbacks[:3]:
                c_m, c_s = int(c['time'] // 60), int(c['time'] % 60)
                delta_str = f"{int(c['time_delta'] // 60)} min apart" if c['time_delta'] >= 60 else f"{c['time_delta']:.0f}s apart"
                print(f"  -> [Sim {c['sim']:.3f}] [{c['title']}] @ {c_m}:{c_s:02d} ({delta_str})")
                print(f"     \"{c['content'][:150].strip()}...\"")
        else:
            print("  (None found exceeding threshold)")

        print(f"\n--- [RESULT B] Cross-Author Conceptual Bridges ({len(cross_bridges)} found) ---")
        if cross_bridges:
            for b in cross_bridges[:3]:
                b_m, b_s = int(b['time'] // 60), int(b['time'] % 60)
                print(f"  -> [Sim {b['sim']:.3f}] [{b['title']}] by {b['author']} @ {b_m}:{b_s:02d}")
                print(f"     \"{b['content'][:150].strip()}...\"")
        else:
            print("  (None found exceeding threshold)")


if __name__ == "__main__":
    test_refined_bookmarking()
