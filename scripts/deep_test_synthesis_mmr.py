"""Deep-Dive Experiment: Segment 2 — Graph-Augmented Synthesis Mode (MMR).

Systematic evaluation of 4 modalities across real library materials:
  Modality 1: Pure Vector ANN (Baseline)
  Modality 2: Standard Vector MMR (ANN Pool + Source Diversity)
  Modality 3: Graph-Injected MMR (ANN Seeds + 1-Hop Cross-Work Edges)
  Modality 4: Blended-Relevance Graph MMR (Dual-Signal: Query Sim + Edge Weight)
  Modality 5: Live End-to-End LLM Synthesis Comparison (Real gpt-oss / Gemini synthesis)

Explores parameter sensitivity:
  - Edge Weight Thresholds: 0.78, 0.81, 0.84
  - Lambda (Relevance vs Diversity): 0.35, 0.50, 0.65
  - Relevance Floor: 0.45 vs 0.55
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from sqlalchemy import text as sql_text

from audiobench.core.db_session import get_session
from audiobench.core.settings import get_settings
from audiobench.daemon.autocomplete import get_autocomplete_index
from audiobench.memory.singletons import get_primary_embedder, get_primary_inference_lock
from audiobench.chat.providers.ollama_provider import OllamaClient
from audiobench.memory.query_engine import _call_llm, Ok, Err


def ensure_index():
    auto_idx = get_autocomplete_index()
    if not auto_idx.ready:
        print("Warming shared HNSW index...")
        auto_idx.build()
    return auto_idx._shared_index


def embed_query(query: str) -> np.ndarray:
    model = get_primary_embedder()
    with get_primary_inference_lock():
        v = model.encode(f"search_query: {query}")
    v = np.array(v, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def run_mmr_algorithm(
    pool: list[dict],
    q_vec: np.ndarray,
    top_k: int = 5,
    lam: float = 0.5,
    relevance_key: str = "q_sim"
) -> list[dict]:
    """Generic MMR implementation with work-diversity bonus."""
    selected = []
    selected_vecs = []
    selected_works = set()
    remaining = list(pool)

    while len(selected) < top_k and remaining:
        best_idx = None
        best_score = float("-inf")

        for idx, item in enumerate(remaining):
            rel = item[relevance_key]
            vec = item["vec"]
            red = max([float(np.dot(vec, sv)) for sv in selected_vecs]) if selected_vecs else 0.0

            # Diversity bonus based on work_id (different books)
            wid = item.get("work_id") or item.get("af_id")
            div_bonus = 0.30 if wid not in selected_works else -0.15

            score = lam * rel - (1.0 - lam) * red + div_bonus
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            break

        chosen = remaining.pop(best_idx)
        chosen["mmr_score"] = best_score
        selected.append(chosen)
        selected_vecs.append(chosen["vec"])
        wid = chosen.get("work_id") or chosen.get("af_id")
        selected_works.add(wid)

    return selected


def execute_synthesis_experiment(query: str, query_idx: int):
    print("\n" + "="*85)
    print(f"QUERY {query_idx}: \"{query}\"")
    print("="*85)

    index = ensure_index()
    q_vec = embed_query(query)

    # 1. Fetch ANN seeds (k=15)
    t0 = time.perf_counter()
    raw_hits = index.query(q_vec, k=15)
    t_ann = (time.perf_counter() - t0) * 1000

    hit_eids = [eid for eid, _ in raw_hits]
    dist_map = dict(raw_hits)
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

    # -----------------------------------------------------------------
    # MODALITY 1: Pure Vector ANN Top 4
    # -----------------------------------------------------------------
    mod1_results = ann_candidates[:4]
    print(f"\n--- [MODALITY 1: Pure Vector ANN (Top 4)] (Query: {t_ann:.2f} ms) ---")
    for rank, item in enumerate(mod1_results, 1):
        print(f"  {rank}. [Cosine: {item['q_sim']:.3f}] [{item['title']}] by {item['author']}")
        print(f"     \"{item['content'][:140].strip()}...\"")

    # -----------------------------------------------------------------
    # MODALITY 2: Standard Vector MMR (λ=0.5, ANN pool)
    # -----------------------------------------------------------------
    t_mmr0 = time.perf_counter()
    mod2_results = run_mmr_algorithm(ann_candidates, q_vec, top_k=4, lam=0.5, relevance_key="q_sim")
    t_mmr2 = (time.perf_counter() - t_mmr0) * 1000

    print(f"\n--- [MODALITY 2: Standard Vector MMR (λ=0.5)] (Computed in {t_mmr2:.3f} ms) ---")
    for rank, item in enumerate(mod2_results, 1):
        print(f"  {rank}. [MMR: {item['mmr_score']:.3f} | Cosine: {item['q_sim']:.3f}] [{item['title']}] by {item['author']}")
        print(f"     \"{item['content'][:140].strip()}...\"")

    # -----------------------------------------------------------------
    # MODALITY 3: Graph-Injected MMR (ANN Seeds + 1-Hop Cross-Work Edges)
    # -----------------------------------------------------------------
    # For top 3 ANN seeds, query outbound semantic edges from SQLite
    top3_seed_ids = [item["eid"] for item in ann_candidates[:3]]
    seeds_str = ",".join(str(int(i)) for i in top3_seed_ids)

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
              AND r.weight >= 0.78
            ORDER BY r.weight DESC
        """)).fetchall()

    graph_candidates = []
    seen_eids = set(items_by_id.keys())

    for from_eid, to_eid, weight, af_id, fname, track, wid, wtitle, author, content in graph_edge_rows:
        if to_eid in seen_eids:
            continue
        try:
            v = np.array(index._index.get_items([to_eid])[0], dtype=np.float32)
        except Exception:
            continue

        q_sim = float(np.dot(q_vec, v))
        # Relevance floor: discard pure tangents
        if q_sim < 0.48:
            continue

        # Dual signal calculation for Modality 4
        # effective_rel = 0.6 * query_sim + 0.4 * bridge_edge_weight
        effective_rel = 0.60 * q_sim + 0.40 * float(weight)

        item = {
            "eid": to_eid,
            "af_id": af_id,
            "work_id": wid or af_id,
            "title": track or wtitle or fname,
            "author": author or "Unknown",
            "content": content,
            "vec": v,
            "q_sim": q_sim,
            "edge_weight": float(weight),
            "effective_rel": effective_rel,
            "bridged_from_seed": from_eid,
            "source": "GRAPH"
        }
        seen_eids.add(to_eid)
        graph_candidates.append(item)

    combined_pool_mod3 = list(ann_candidates) + list(graph_candidates)
    mod3_results = run_mmr_algorithm(combined_pool_mod3, q_vec, top_k=4, lam=0.5, relevance_key="q_sim")

    print(f"\n--- [MODALITY 3: Graph-Injected MMR (Pool={len(combined_pool_mod3)} items, +{len(graph_candidates)} graph bridges)] ---")
    for rank, item in enumerate(mod3_results, 1):
        badge = f"[GRAPH BRIDGE from #{item.get('bridged_from_seed')}]" if item["source"] == "GRAPH" else "[DIRECT ANN]"
        print(f"  {rank}. {badge} [MMR: {item['mmr_score']:.3f} | Cosine: {item['q_sim']:.3f}] [{item['title']}] by {item['author']}")
        print(f"     \"{item['content'][:140].strip()}...\"")

    # -----------------------------------------------------------------
    # MODALITY 4: Blended-Relevance Graph MMR (Dual-Signal: Query + Bridge)
    # -----------------------------------------------------------------
    # For ANN seeds, effective_rel = q_sim. For graph neighbors, effective_rel = 0.6*q_sim + 0.4*edge_weight
    for item in ann_candidates:
        item["effective_rel"] = item["q_sim"]

    combined_pool_mod4 = list(ann_candidates) + list(graph_candidates)
    mod4_results = run_mmr_algorithm(combined_pool_mod4, q_vec, top_k=4, lam=0.5, relevance_key="effective_rel")

    print(f"\n--- [MODALITY 4: Blended-Relevance Graph MMR (Dual-Signal 0.6*Q + 0.4*Edge)] ---")
    for rank, item in enumerate(mod4_results, 1):
        badge = f"[GRAPH BRIDGE from #{item.get('bridged_from_seed')}]" if item["source"] == "GRAPH" else "[DIRECT ANN]"
        print(f"  {rank}. {badge} [MMR: {item['mmr_score']:.3f} | EffRel: {item['effective_rel']:.3f} | Cosine(Q): {item['q_sim']:.3f}]")
        print(f"     [{item['title']}] by {item['author']}")
        print(f"     \"{item['content'][:140].strip()}...\"")

    # -----------------------------------------------------------------
    # MODALITY 5: LIVE END-TO-END LLM SYNTHESIS
    # -----------------------------------------------------------------
    if query_idx == 1:
        print("\n" + "="*85)
        print("MODALITY 5: LIVE END-TO-END LLM SYNTHESIS COMPARISON")
        print("="*85)
        settings = get_settings()
        llm = OllamaClient(base_url=settings.ollama_base_url, model=settings.ollama_model)

        def generate_synthesis(fragments: list[dict], label: str):
            blocks = []
            for i, fr in enumerate(fragments, 1):
                blocks.append(f"[{i}] ({fr['title']} by {fr['author']}):\n{fr['content']}")
            context_text = "\n\n".join(blocks)

            prompt = (
                "You are a research synthesis assistant working with audio transcript fragments.\n"
                "Answer the query grounded in the fragments below. Reason WITH them — don't just extract.\n\n"
                "CITATION RULES:\n"
                "  • Cite inline with bracketed numbers immediately after the claim: [1] or [2][3].\n"
                "  • One citation per distinct claim.\n"
                "  • Never write the word 'Fragment'. Use only the bracket number.\n\n"
                f"QUERY: {query}\n\n"
                f"FRAGMENTS:\n{context_text}\n\n"
                "Provide a clear, structured 2-paragraph synthesis answering the question."
            )

            t_llm0 = time.perf_counter()
            res = _call_llm(prompt, 0.3, llm, settings.gemini_api_key)
            t_llm = (time.perf_counter() - t_llm0)

            print(f"\n>>> LLM SYNTHESIS USING {label} (Generated in {t_llm:.2f}s) <<<")
            match res:
                case Ok(text):
                    print(text.strip())
                case Err(err):
                    print(f"Synthesis failed: {err}")

        # Compare Modality 1 (Pure Vector) vs Modality 4 (Blended Graph MMR)
        generate_synthesis(mod1_results, "MODALITY 1 (Pure Vector ANN Context)")
        generate_synthesis(mod4_results, "MODALITY 4 (Blended Graph MMR Context)")


def main():
    queries = [
        "How can an individual find meaning, dignity, and inner freedom when subjected to intense suffering and despair?",
        "Why does the thinking mind create an illusion of self, and how does living in the present dissolve fear and anxiety?",
        "The psychological breakdown caused by guilt, secrecy, and the desire for confession or redemption"
    ]

    for idx, q in enumerate(queries, 1):
        execute_synthesis_experiment(q, idx)


if __name__ == "__main__":
    main()
