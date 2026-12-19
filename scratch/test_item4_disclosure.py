"""Test Item 4 disclosure behavior by temporarily lowering SYNTHESIS_RRF_FLOOR to 0.000."""

import sys
from pathlib import Path
from audiobench.memory.query_engine import ResearchEngine

def main():
    query = (
        "In what ways might the dialectical interplay between Heraclitean flux, "
        "Whiteheadian process metaphysics, and the algorithmic stochasticity of large "
        "language models compel us to reconceptualize the nature of 'truth' not as a static "
        "correspondence between proposition and fact, but as an emergent, temporal event "
        "co-generated through human inquiry and machine outputs, and how would this challenge "
        "the epistemological foundations of the Enlightenment subject in judicial sentencing "
        "or clinical diagnostics?"
    )
    
    engine = ResearchEngine()
    # Temporarily drop floor to 0.000 to let FTS5 noise (Dry Creek Dewayne, Joyce, etc.) into synthesis prompt
    engine._SYNTHESIS_RRF_FLOOR = 0.000
    
    print("Running Search 4 with SYNTHESIS_RRF_FLOOR = 0.000...")
    result = engine.search(query, model="gemini")
    
    print(f"\n--- Retrieved Fragments ({len(result.sources)}) ---")
    for idx, fr in enumerate(result.sources):
        stem = Path(fr.source_file).stem if fr.source_file else "unknown"
        print(f"  {idx+1}. [{stem}] (rrf: {fr.rrf_score:.4f}): {fr.text[:80]}...")
        
    print("\n--- LLM Synthesis Answer ---")
    print(result.answer)
    print("----------------------------")

if __name__ == "__main__":
    main()
