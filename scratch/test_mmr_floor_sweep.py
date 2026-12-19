import os
import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from audiobench.memory.synthesis_retriever import (
    retrieve_synthesis_context,
    ensure_hnsw_ready,
)

QUERIES = [
    ("Antifragile Core", "what is Taleb's central argument in Antifragile"),
    ("Munger Mental Models", "Charlie Munger mental models and decision making"),
    ("Cross-Domain Architecture", "software architecture and systems thinking"),
    ("Guilt & Self-Deception", "How does guilt lead to self-deception and psychological breakdown?"),
    ("Prior Synthesis Inquiry", "what did we conclude earlier about decision making"),
]

FLOORS = [0.00, 0.65, 0.68, 0.70, 0.72]

def run_deep_sweep():
    ensure_hnsw_ready()
    results = {}

    for q_label, q_text in QUERIES:
        print(f"\n=======================================================")
        print(f"QUERY: {q_label} (\"{q_text}\")")
        print(f"=======================================================")
        results[q_label] = {}

        for fl in FLOORS:
            frags, meta = retrieve_synthesis_context(q_text, top_k=6, relevance_floor=fl)
            authors = [f.author for f in frags]
            works = [f.work_title for f in frags]
            eff_rels = [round(f.effective_rel, 3) for f in frags]
            
            print(f"\n--- Floor = {fl:.2f} | Retrieved: {len(frags)} fragments | Distinct Authors: {len(set(authors))} | Distinct Works: {len(set(works))} ---")
            for i, f in enumerate(frags, 1):
                print(f"  [{i}] {f.author} — {f.work_title} (eff_rel={f.effective_rel:.3f}, q_sim={f.q_sim:.3f}, mode={f.source_mode})")

            results[q_label][str(fl)] = {
                "count": len(frags),
                "distinct_authors": len(set(authors)),
                "distinct_works": len(set(works)),
                "eff_rels": eff_rels,
                "fragments": [
                    {
                        "author": f.author,
                        "work": f.work_title,
                        "eff_rel": round(f.effective_rel, 3),
                        "q_sim": round(f.q_sim, 3),
                        "mode": f.source_mode,
                    }
                    for f in frags
                ],
            }

    out_file = Path(__file__).resolve().parent / "mmr_floor_sweep_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull sweep results written to: {out_file}")

if __name__ == "__main__":
    run_deep_sweep()
