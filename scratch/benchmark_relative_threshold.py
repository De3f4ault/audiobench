"""Benchmark relative score thresholds for \\related Book Mode across real library data.

Evaluates how different relative drop-off thresholds (R in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95])
affect candidate yield, score distribution, and noise rejection across:
1. KG-rich transcripts (many verified semantic edges)
2. KG-moderate transcripts
3. Island transcripts (relying on In-Core HNSW fallback)
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np
from sqlalchemy import text as _sql

from audiobench.core.db_session import get_session
from audiobench.memory.graph_linker import ensure_hnsw_ready, is_linkable_chunk


def get_benchmark_transcripts() -> list[dict[str, Any]]:
    """Select a diverse cross-section of transcripts from the real database."""
    with get_session() as sdb:
        # 1. Transcripts with rich KG semantic edges
        rich_rows = sdb.execute(_sql("""
            SELECT t.id, t.file_name, af.work_id, w.title, w.author, count(DISTINCT er.id) as kg_edge_count
            FROM transcriptions t
            JOIN audio_files af ON t.audio_file_id = af.id
            LEFT JOIN works w ON af.work_id = w.id
            JOIN expressions e ON e.source_id = t.id AND e.graph_role = 'sweep_chunk'
            JOIN expression_relations er ON (er.from_expression_id = e.id OR er.to_expression_id = e.id)
                 AND er.relation_type = 'semantic'
            GROUP BY t.id
            HAVING kg_edge_count >= 15
            ORDER BY kg_edge_count DESC
            LIMIT 6
        """)).fetchall()

        # 2. Transcripts with moderate KG edges (3 to 10)
        mod_rows = sdb.execute(_sql("""
            SELECT t.id, t.file_name, af.work_id, w.title, w.author, count(DISTINCT er.id) as kg_edge_count
            FROM transcriptions t
            JOIN audio_files af ON t.audio_file_id = af.id
            LEFT JOIN works w ON af.work_id = w.id
            JOIN expressions e ON e.source_id = t.id AND e.graph_role = 'sweep_chunk'
            JOIN expression_relations er ON (er.from_expression_id = e.id OR er.to_expression_id = e.id)
                 AND er.relation_type = 'semantic'
            GROUP BY t.id
            HAVING kg_edge_count BETWEEN 3 AND 10
            ORDER BY kg_edge_count DESC
            LIMIT 4
        """)).fetchall()

        # 3. Island transcripts (0 KG edges, relying on HNSW)
        island_rows = sdb.execute(_sql("""
            SELECT t.id, t.file_name, af.work_id, w.title, w.author, count(er.id) as kg_edge_count
            FROM transcriptions t
            JOIN audio_files af ON t.audio_file_id = af.id
            LEFT JOIN works w ON af.work_id = w.id
            JOIN expressions e ON e.source_id = t.id AND e.graph_role = 'sweep_chunk'
            LEFT JOIN expression_relations er ON (er.from_expression_id = e.id OR er.to_expression_id = e.id)
                 AND er.relation_type = 'semantic'
            GROUP BY t.id
            HAVING count(er.id) = 0
            ORDER BY t.id DESC
            LIMIT 5
        """)).fetchall()

        all_tx = []
        for r in rich_rows:
            all_tx.append({"id": r[0], "file": r[1], "work_id": r[2], "title": r[3], "author": r[4], "kg_count": r[5], "category": "KG-Rich"})
        for r in mod_rows:
            all_tx.append({"id": r[0], "file": r[1], "work_id": r[2], "title": r[3], "author": r[4], "kg_count": r[5], "category": "KG-Moderate"})
        for r in island_rows:
            all_tx.append({"id": r[0], "file": r[1], "work_id": r[2], "title": r[3], "author": r[4], "kg_count": 0, "category": "Island"})

        return all_tx


def retrieve_candidates(tx_id: int, curr_wid: int | None, max_candidates: int = 40) -> list[tuple[int, int | None, int | None, str | None, str | None, float, str, str]]:
    """Retrieve raw candidates using the 2-priority pipeline without truncation to 5."""
    with get_session() as sdb:
        chunk_rows = sdb.execute(
            _sql("SELECT id FROM expressions WHERE source_id = :txid AND graph_role = 'sweep_chunk'"),
            {"txid": tx_id},
        ).fetchall()
        chunk_ids = [r[0] for r in chunk_rows]
        if not chunk_ids:
            chunk_rows = sdb.execute(
                _sql("SELECT id FROM expressions WHERE source_id = :txid"),
                {"txid": tx_id},
            ).fetchall()
            chunk_ids = [r[0] for r in chunk_rows]

        if not chunk_ids:
            return []

        candidates = []
        seen_works = set()

        # Priority 1: Bidirectional KG
        placeholders = ",".join(f":c{i}" for i in range(len(chunk_ids)))
        params = {f"c{i}": cid for i, cid in enumerate(chunk_ids)}
        params["curr_wid"] = curr_wid
        params["txid"] = tx_id

        sem_edges = sdb.execute(
            _sql(f"""
                SELECT 
                    e2.id as target_eid,
                    e2.source_id as target_txid,
                    e2.work_id as target_wid,
                    w2.title as target_title,
                    w2.author as target_author,
                    r.weight as weight,
                    e2.content as content
                FROM expression_relations r
                JOIN expressions e2 ON e2.id = (
                    CASE WHEN r.from_expression_id IN ({placeholders}) THEN r.to_expression_id
                         ELSE r.from_expression_id END
                )
                LEFT JOIN works w2 ON e2.work_id = w2.id
                WHERE (r.from_expression_id IN ({placeholders}) OR r.to_expression_id IN ({placeholders}))
                  AND r.relation_type = 'semantic'
                  AND (:curr_wid IS NULL OR e2.work_id IS NULL OR e2.work_id != :curr_wid)
                  AND (e2.source_id IS NULL OR e2.source_id != :txid)
                ORDER BY r.weight DESC
                LIMIT 50
            """),
            params,
        ).fetchall()

        for r in sem_edges:
            if is_linkable_chunk(r[6]):
                wid_key = r[2] if r[2] is not None else f"tx_{r[1]}"
                if wid_key not in seen_works:
                    seen_works.add(wid_key)
                    candidates.append((r[0], r[1], r[2], r[3], r[4], float(r[5]), r[6], "KG"))

        # Priority 2: In-Core HNSW Island Fallback if needed to reach max_candidates
        if len(candidates) < max_candidates:
            try:
                hnsw = ensure_hnsw_ready()
                step = max(1, len(chunk_ids) // 6)
                sampled_cids = chunk_ids[::step][:8]
                cand_hits: dict[int, float] = {}

                for scid in sampled_cids:
                    if hnsw.has_item(scid):
                        vec = hnsw.get_items([scid])[0]
                        hits = hnsw.query(vec, k=30)
                        for hid, dist in hits:
                            if hid not in chunk_ids:
                                sim = 1.0 - float(dist)
                                if sim >= 0.70:
                                    if hid not in cand_hits or sim > cand_hits[hid]:
                                        cand_hits[hid] = sim

                if cand_hits:
                    c_ids = list(cand_hits.keys())
                    c_placeholders = ",".join(f":hc{i}" for i in range(len(c_ids)))
                    c_params = {f"hc{i}": hid for i, hid in enumerate(c_ids)}
                    c_params["curr_wid"] = curr_wid
                    c_params["txid"] = tx_id
                    h_rows = sdb.execute(
                        _sql(f"""
                            SELECT e.id, e.source_id, e.work_id, w.title, w.author, e.content
                            FROM expressions e
                            LEFT JOIN works w ON e.work_id = w.id
                            WHERE e.id IN ({c_placeholders})
                              AND (:curr_wid IS NULL OR e.work_id IS NULL OR e.work_id != :curr_wid)
                              AND (e.source_id IS NULL OR e.source_id != :txid)
                        """),
                        c_params,
                    ).fetchall()

                    sorted_h = sorted(h_rows, key=lambda row: cand_hits.get(row[0], 0.0), reverse=True)
                    for r in sorted_h:
                        if is_linkable_chunk(r[5]):
                            wid_key = r[2] if r[2] is not None else f"tx_{r[1]}"
                            if wid_key not in seen_works:
                                seen_works.add(wid_key)
                                candidates.append((r[0], r[1], r[2], r[3], r[4], cand_hits[r[0]], r[5], "ANN"))
            except Exception as e:
                pass

        return candidates


def run_benchmark():
    transcripts = get_benchmark_transcripts()
    print("=" * 80)
    print(f"BENCHMARKING RELATIVE SCORE THRESHOLDS ACROSS {len(transcripts)} DIVERSE TRANSCRIPTS")
    print("=" * 80)

    # Threshold ratios to test: R in [0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]
    ratios = [0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]
    cap = 9

    summary_yield: dict[float, list[int]] = {r: [] for r in ratios}
    summary_yield[1.0] = []  # No threshold (take up to 9 directly)

    detail_results = []

    for tx in transcripts:
        t0 = time.perf_counter()
        candidates = retrieve_candidates(tx["id"], tx["work_id"], max_candidates=cap * 3)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if not candidates:
            continue

        scores = [c[5] for c in candidates]
        max_score = max(scores)
        min_score = min(scores)

        # Baseline: cap at 9
        baseline_hits = candidates[:cap]
        summary_yield[1.0].append(len(baseline_hits))

        tx_res = {
            "id": tx["id"],
            "title": tx["title"] or tx["file"],
            "category": tx["category"],
            "max_score": max_score,
            "min_score": min_score,
            "total_candidates": len(candidates),
            "elapsed_ms": elapsed_ms,
            "yields": {},
            "score_ranges": {},
        }

        for r in ratios:
            cutoff = max_score * r
            filtered = [c for c in candidates if c[5] >= cutoff][:cap]
            tx_res["yields"][r] = len(filtered)
            if filtered:
                tx_res["score_ranges"][r] = (filtered[0][5], filtered[-1][5])
            summary_yield[r].append(len(filtered))

        detail_results.append(tx_res)

    # Print Detailed Per-Transcript Results
    header_ratios = " | ".join(f"{f'{int(r*100)}%':<4}" for r in ratios)
    print(f"{'ID':<6} | {'Category':<11} | {'Title':<28} | {'MaxS':<6} | {'Total':<5} | {header_ratios}")
    print("-" * 95)

    for res in detail_results:
        yield_strs = " | ".join(f"{res['yields'][r]:<4}" for r in ratios)
        print(f"{res['id']:<6} | {res['category']:<11} | {res['title'][:28]:<28} | {res['max_score']:<6.3f} | {res['total_candidates']:<5} | {yield_strs}")

    # Summary Statistics
    print("\n" + "=" * 80)
    print("AGGREGATE THRESHOLD ANALYSIS (Target Cap = 9 items)")
    print("=" * 80)

    print(f"{'Threshold Ratio':<18} | {'Avg Yield (<=9)':<16} | {'Full Yields (=9)':<18} | {'Starved (<3)':<14} | {'Tail Cutoff Avg'}")
    print("-" * 80)

    # Baseline
    b_yields = summary_yield[1.0]
    print(f"{'None (Top 9)':<18} | {np.mean(b_yields):<16.2f} | {sum(1 for y in b_yields if y == 9):<18} | {sum(1 for y in b_yields if y < 3):<14} | N/A")

    for r in ratios:
        y_list = summary_yield[r]
        avg_y = np.mean(y_list)
        full_y = sum(1 for y in y_list if y == 9)
        starved_y = sum(1 for y in y_list if y < 3)
        # Average cutoff score across all transcripts
        avg_cutoff = np.mean([res["max_score"] * r for res in detail_results])
        print(f"{f'{int(r*100)}% (R={r:.2f})':<18} | {avg_y:<16.2f} | {f'{full_y}/{len(y_list)}':<18} | {f'{starved_y}/{len(y_list)}':<14} | {avg_cutoff:.3f}")

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    run_benchmark()
