"""Deep-Dive Experiment: Segment 2 Parameter Sensitivity & Dialectic Optimization.

Evaluates how changing the mathematical knobs affects:
  1. Author & Work Diversity (breaking echo chambers)
  2. Bridge Quality & Serendipity (finding non-obvious cross-disciplinary insights)
  3. Noise / Tangent Rejection (relevance floor protection)
  4. Execution Latency

Knobs tested:
  - Lambda (λ): 0.20, 0.40, 0.60, 0.80
  - Blend Ratio (alpha): 0.70*Q+0.30*E vs 0.50*Q+0.50*E vs 0.85*Q+0.15*E
  - Edge Weight Cutoff: 0.74, 0.78, 0.82
  - Diversity Penalty/Bonus: with vs without work_id penalty
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from sqlalchemy import text as sql_text

from audiobench.core.db_session import get_session
from audiobench.daemon.autocomplete import get_autocomplete_index
from audiobench.memory.singletons import get_primary_embedder, get_primary_inference_lock


def ensure_index():
    auto_idx = get_autocomplete_index()
    if not auto_idx.ready:
        auto_idx.build()
    return auto_idx._shared_index


def embed_query(query: str) -> np.ndarray:
    model = get_primary_embedder()
    with get_primary_inference_lock():
        v = model.encode(f"search_query: {query}")
    v = np.array(v, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def run_mmr_flexible(
    pool: list[dict],
    top_k: int = 4,
    lam: float = 0.5,
    rel_key: str = "effective_rel",
    work_bonus: float = 0.30,
    work_penalty: float = 0.15
) -> list[dict]:
    selected = []
    selected_vecs = []
    selected_works = set()
    remaining = list(pool)

    while len(selected) < top_k and remaining:
        best_idx = None
        best_score = float("-inf")

        for idx, item in enumerate(remaining):
            rel = item[rel_key]
            vec = item["vec"]
            red = max([float(np.dot(vec, sv)) for sv in selected_vecs]) if selected_vecs else 0.0

            wid = item.get("work_id") or item.get("af_id")
            div_term = work_bonus if wid not in selected_works else -work_penalty

            score = lam * rel - (1.0 - lam) * red + div_term
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            break

        chosen = remaining.pop(best_idx)
        chosen_copy = dict(chosen)
        chosen_copy["final_score"] = best_score
        selected.append(chosen_copy)
        selected_vecs.append(chosen["vec"])
        wid = chosen.get("work_id") or chosen.get("af_id")
        selected_works.add(wid)

    return selected


def evaluate_retrieval(query: str, index, q_vec: np.ndarray):
    # 1. Fetch ANN seeds (k=15)
    t0 = time.perf_counter()
    raw_hits = index.query(q_vec, k=15)
    t_ann = (time.perf_counter() - t0) * 1000

    hit_eids = [eid for eid, _ in raw_hits]
    ids_str = ",".join(str(int(i)) for i in hit_eids)

    with get_session() as session:
        meta_rows = session.execute(sql_text(f"""
            SELECT e.id, af.id as af_id, af.file_name, af.track_title,
                   w.id as work_id, w.title as work_title, w.author, e.content
            FROM expressions e
            JOIN transcriptions tx ON e.source_id = tx.id
            JOIN audio_files af ON tx.audio_file_id = af.id
            LEFT JOIN works w ON af.work_id = w.id
            WHERE e.id IN ({ids_str})
        """)).fetchall()

    items_by_id = {}
    for r in meta_rows:
        eid, af_id, fname, track, wid, wtitle, author, content = r
        v = np.array(index._index.get_items([eid])[0], dtype=np.float32)
        q_sim = float(np.dot(q_vec, v))
        items_by_id[eid] = {
            "eid": eid,
            "af_id": af_id,
            "work_id": wid or af_id,
            "title": track or wtitle or fname,
            "author": author or "Unknown",
            "content": content,
            "vec": v,
            "q_sim": q_sim,
            "source": "ANN"
        }

    ann_candidates = [items_by_id[eid] for eid in hit_eids if eid in items_by_id]
    top3_seed_ids = [item["eid"] for item in ann_candidates[:3]]
    seeds_str = ",".join(str(int(i)) for i in top3_seed_ids)

    # Fetch 1-hop cross-work edges at a broad cutoff 0.74
    t_g0 = time.perf_counter()
    with get_session() as session:
        graph_edge_rows = session.execute(sql_text(f"""
            SELECT r.from_expression_id, r.to_expression_id, r.weight,
                   af2.id as af_id, af2.file_name, af2.track_title,
                   w2.id as work_id, w2.title as work_title, w2.author,
                   e2.content
            FROM expression_relations r
            JOIN expressions e2 ON r.to_expression_id = e2.id
            JOIN transcriptions tx2 ON e2.source_id = tx2.id
            JOIN audio_files af2 ON tx2.audio_file_id = af2.id
            LEFT JOIN works w2 ON af2.work_id = w2.id
            WHERE r.from_expression_id IN ({seeds_str})
              AND r.relation_type IN ('semantic', 'thematic')
              AND r.weight >= 0.74
            ORDER BY r.weight DESC
        """)).fetchall()
    t_graph = (time.perf_counter() - t_g0) * 1000

    raw_graph_items = []
    seen = set(items_by_id.keys())
    for from_eid, to_eid, weight, af_id, fname, track, wid, wtitle, author, content in graph_edge_rows:
        if to_eid in seen:
            continue
        try:
            v = np.array(index._index.get_items([to_eid])[0], dtype=np.float32)
        except Exception:
            continue
        q_sim = float(np.dot(q_vec, v))
        raw_graph_items.append({
            "eid": to_eid,
            "af_id": af_id,
            "work_id": wid or af_id,
            "title": track or wtitle or fname,
            "author": author or "Unknown",
            "content": content,
            "vec": v,
            "q_sim": q_sim,
            "edge_weight": float(weight),
            "bridged_from": from_eid,
            "source": "GRAPH"
        })
        seen.add(to_eid)

    print(f"\nQUERY: \"{query}\"")
    print(f"ANN candidates: {len(ann_candidates)} ({t_ann:.2f}ms) | Graph bridge candidates: {len(raw_graph_items)} ({t_graph:.2f}ms)")

    # Test 1: Varying Lambda (λ) with Blend 0.60*Q + 0.40*Edge, edge cutoff 0.78, floor 0.48
    print("\n--- TEST 1: Impact of Lambda (λ) [Trade-off: Relevance vs Dialectic Diversity] ---")
    edge_cutoff = 0.78
    filtered_graph = [g for g in raw_graph_items if g["edge_weight"] >= edge_cutoff and g["q_sim"] >= 0.48]

    for item in ann_candidates:
        item["effective_rel"] = item["q_sim"]
    for g in filtered_graph:
        g["effective_rel"] = 0.60 * g["q_sim"] + 0.40 * g["edge_weight"]

    pool = list(ann_candidates) + list(filtered_graph)

    for lam in [0.20, 0.40, 0.60, 0.85]:
        res = run_mmr_flexible(pool, top_k=4, lam=lam, rel_key="effective_rel")
        authors = [r["author"] for r in res]
        sources = [r["source"] for r in res]
        titles = [r["title"][:25] for r in res]
        sims = [f"{r['q_sim']:.2f}" for r in res]
        print(f"  λ={lam:.2f} -> Distinct Authors: {len(set(authors))}/4 | Sources: {sources.count('GRAPH')} Graph, {sources.count('ANN')} ANN")
        for i, r in enumerate(res, 1):
            print(f"     [{i}] {r['source']} (Q={r['q_sim']:.2f}, Edge={r.get('edge_weight', 1.0):.2f}) - {r['author']}: {r['title'][:35]}")

    # Test 2: Blend Ratio alpha * Q + (1 - alpha) * Edge (with λ=0.50)
    print("\n--- TEST 2: Impact of Dual-Signal Blend Ratio (alpha*Q + (1-alpha)*Edge) ---")
    for alpha in [0.85, 0.65, 0.45]:
        for g in filtered_graph:
            g["effective_rel"] = alpha * g["q_sim"] + (1.0 - alpha) * g["edge_weight"]
        pool = list(ann_candidates) + list(filtered_graph)
        res = run_mmr_flexible(pool, top_k=4, lam=0.50, rel_key="effective_rel")
        authors = [r["author"] for r in res]
        print(f"  Blend {alpha:.2f}*Q + {1.0-alpha:.2f}*Edge -> Distinct Authors: {len(set(authors))}/4 | Graph Bridges: {[r['author'] for r in res if r['source'] == 'GRAPH']}")

    # Test 3: Edge Weight Cutoffs (0.74, 0.78, 0.82)
    print("\n--- TEST 3: Edge Weight Cutoff vs Noise Rejection ---")
    for cutoff in [0.74, 0.78, 0.82]:
        sub_graph = [g for g in raw_graph_items if g["edge_weight"] >= cutoff and g["q_sim"] >= 0.48]
        for g in sub_graph:
            g["effective_rel"] = 0.60 * g["q_sim"] + 0.40 * g["edge_weight"]
        p = list(ann_candidates) + list(sub_graph)
        res = run_mmr_flexible(p, top_k=4, lam=0.50, rel_key="effective_rel")
        print(f"  Cutoff {cutoff:.2f} (Available graph bridges: {len(sub_graph)}) -> Selected Bridges: {[r['author'] + ': ' + r['title'][:20] for r in res if r['source'] == 'GRAPH']}")


def main():
    index = ensure_index()
    queries = [
        "How can an individual find meaning, dignity, and inner freedom when subjected to intense suffering and despair?",
        "The psychological breakdown caused by guilt, secrecy, and the desire for confession or redemption"
    ]
    for q in queries:
        q_vec = embed_query(q)
        evaluate_retrieval(q, index, q_vec)


if __name__ == "__main__":
    main()
