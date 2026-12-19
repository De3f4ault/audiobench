"""Sample audit of unlinked audio transcript expressions.

Draws a randomized sample of 50 unlinked audio transcript expressions across
the corpus and evaluates their actual nearest cross-work neighbors in the HNSW index.

Answers empirically:
  1. What fraction of unlinked expressions actually has a cross-work match >= 0.78?
  2. What fraction is legitimately unlinked (topical isolates or below threshold)?
  3. What fraction is rejected by length / boilerplate filters?
  4. What does the cross-work similarity distribution look like?
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from sqlalchemy import text as sql_text

from audiobench.core.db_session import get_session
from audiobench.memory.graph_linker import ensure_hnsw_ready, is_linkable_chunk


def run_sample_audit(sample_size: int = 50, threshold: float = 0.78) -> None:
    print("=" * 80)
    print(f"RANDOMIZED SAMPLE AUDIT: {sample_size} UNLINKED AUDIO TRANSCRIPT EXPRESSIONS")
    print("=" * 80)

    # 1. Warm HNSW index
    t0_idx = time.perf_counter()
    hnsw = ensure_hnsw_ready()
    t_idx = (time.perf_counter() - t0_idx) * 1000.0
    print(f"HNSW Index Ready: {hnsw.item_count()} items in RAM ({t_idx:.1f}ms load)")

    # 2. Draw a truly randomized sample across works
    t0_samp = time.perf_counter()
    with get_session() as session:
        # Use index hint on ix_expression_relations_from_expression_id for sub-100ms unlinked lookup
        rows = session.execute(
            sql_text("""
                SELECT e.id, e.work_id, w.title, w.author, e.content
                FROM expressions e
                JOIN works w ON e.work_id = w.id
                WHERE e.source_type = 'audio_transcript'
                  AND e.work_id IS NOT NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM expression_relations r INDEXED BY ix_expression_relations_from_expression_id
                      WHERE r.from_expression_id = e.id
                        AND r.relation_type = 'semantic'
                  )
                ORDER BY RANDOM()
                LIMIT :limit
            """),
            {"limit": sample_size},
        ).fetchall()
    t_samp = (time.perf_counter() - t0_samp) * 1000.0
    print(f"Randomized sample of {len(rows)} expressions drawn in {t_samp:.1f}ms")

    if not rows:
        print("No unlinked expressions found.")
        return

    # Check work diversity
    from collections import Counter
    work_counts = Counter(r[2] for r in rows)
    author_counts = Counter(r[3] for r in rows)
    print(f"Sample spans {len(work_counts)} unique works across {len(author_counts)} unique authors.")
    print("Top represented works in sample:")
    for title, cnt in work_counts.most_common(5):
        print(f"  - {cnt} chunks: {title[:50]}")

    print("\nEvaluating cross-work candidates via HNSW...")
    linkable_count = 0
    boilerplate_rejected = 0
    missing_from_hnsw = 0
    has_candidate_above_threshold = 0
    no_candidate_above_threshold = 0

    max_similarities: list[float] = []
    chunk_evaluations = []

    for r in rows:
        eid, wid, title, author, content = r[0], r[1], r[2], r[3], r[4]

        # Check boilerplate / linkability
        if not is_linkable_chunk(content):
            boilerplate_rejected += 1
            chunk_evaluations.append({
                "eid": eid, "title": title, "status": "REJECTED_FILTER",
                "max_sim": 0.0, "reason": "Boilerplate / non-substantive"
            })
            continue

        linkable_count += 1

        if not hnsw.has_item(eid):
            missing_from_hnsw += 1
            chunk_evaluations.append({
                "eid": eid, "title": title, "status": "MISSING_HNSW",
                "max_sim": 0.0, "reason": "Not indexed in HNSW"
            })
            continue

        try:
            vecs = hnsw.get_items([eid])
            labels, distances = hnsw.query_batch(vecs, k=30)
        except Exception as e:
            chunk_evaluations.append({
                "eid": eid, "title": title, "status": "QUERY_ERROR",
                "max_sim": 0.0, "reason": str(e)
            })
            continue

        cand_eids = [int(lbl) for lbl in labels[0] if int(lbl) != eid and int(lbl) > 0]
        if not cand_eids:
            no_candidate_above_threshold += 1
            max_similarities.append(0.0)
            chunk_evaluations.append({
                "eid": eid, "title": title, "status": "NO_NEIGHBORS",
                "max_sim": 0.0, "reason": "No neighbors returned"
            })
            continue

        # Fetch candidate works in single query
        with get_session() as session:
            placeholders = ",".join(str(c) for c in cand_eids)
            c_rows = session.execute(
                sql_text(f"""
                    SELECT id, work_id, content
                    FROM expressions
                    WHERE id IN ({placeholders})
                """)
            ).fetchall()
        cand_map = {cr[0]: {"work_id": cr[1], "content": cr[2]} for cr in c_rows}

        best_sim = 0.0
        best_cand_eid = None
        best_cand_work = None

        for cand_eid, dist in zip(labels[0], distances[0]):
            cid = int(cand_eid)
            if cid == eid or cid not in cand_map:
                continue
            cand_info = cand_map[cid]
            if cand_info["work_id"] == wid:
                continue  # Skip same work
            if not is_linkable_chunk(cand_info["content"]):
                continue  # Skip candidate boilerplate

            sim = 1.0 - float(dist)
            if sim > best_sim:
                best_sim = sim
                best_cand_eid = cid
                best_cand_work = cand_info["work_id"]

        max_similarities.append(best_sim)
        if best_sim >= threshold:
            has_candidate_above_threshold += 1
            chunk_evaluations.append({
                "eid": eid, "title": title, "status": "BRIDGE_FOUND",
                "max_sim": best_sim, "best_cand_eid": best_cand_eid, "best_cand_work": best_cand_work
            })
        else:
            no_candidate_above_threshold += 1
            chunk_evaluations.append({
                "eid": eid, "title": title, "status": "NO_BRIDGE",
                "max_sim": best_sim
            })

    print("-" * 80)
    print("SAMPLE AUDIT RESULTS:")
    print("-" * 80)
    print(f"Total Sample Size:               {len(rows)}")
    print(f"Passed Linkability Filter:       {linkable_count} ({linkable_count/len(rows)*100:.1f}%)")
    print(f"Rejected by Content Filter:      {boilerplate_rejected} ({boilerplate_rejected/len(rows)*100:.1f}%)")
    print(f"Missing from HNSW RAM Index:     {missing_from_hnsw} ({missing_from_hnsw/len(rows)*100:.1f}%)")
    print("")
    print(f"Valid Candidates >= {threshold} (Could Bridge): {has_candidate_above_threshold} ({has_candidate_above_threshold/len(rows)*100:.1f}%)")
    print(f"Max Candidate < {threshold} (True Isolates):   {no_candidate_above_threshold} ({no_candidate_above_threshold/len(rows)*100:.1f}%)")
    print("")
    if max_similarities:
        sim_arr = np.array(max_similarities)
        print(f"Cross-Work Maximum Cosine Similarity Distribution (N={len(max_similarities)}):")
        print(f"  Min:    {np.min(sim_arr):.4f}")
        print(f"  Median: {np.median(sim_arr):.4f}")
        print(f"  Mean:   {np.mean(sim_arr):.4f}")
        print(f"  P75:    {np.percentile(sim_arr, 75):.4f}")
        print(f"  P90:    {np.percentile(sim_arr, 90):.4f}")
        print(f"  Max:    {np.max(sim_arr):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_sample_audit(sample_size=50, threshold=0.78)
