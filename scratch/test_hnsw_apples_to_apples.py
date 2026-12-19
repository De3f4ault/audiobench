#!/usr/bin/env python3
"""scratch/test_hnsw_apples_to_apples.py

Run an apples-to-apples comparison between:
1. Full rebuild from scratch at target size N.
2. Fast-forward from a 10,000-item base snapshot by adding delta items to reach size N.

Parameters matched to audiobench InCoreHNSWIndex defaults:
dim = 768, space = 'cosine', M = 32, ef_construction = 200, ef_search = 100.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import hnswlib
import lancedb
import numpy as np

from audiobench.memory.memory_store import EMBEDDABLE_SOURCE_TYPES

def load_vectors(limit: int = 16000) -> list[tuple[int, np.ndarray]]:
    db = lancedb.connect("data/lancedb")
    tbl = db.open_table("expressions")
    filter_clause = " OR ".join(f"source_type = '{st}'" for st in EMBEDDABLE_SOURCE_TYPES)
    arrow_tbl = tbl.search().where(filter_clause, prefilter=True).select(["expression_id", "vector"]).to_arrow()
    pydict = arrow_tbl.to_pydict()
    raw_ids = pydict["expression_id"]
    raw_vecs = pydict["vector"]
    dedup = {int(raw_ids[i]): np.array(raw_vecs[i], dtype=np.float32) for i in range(len(raw_ids))}
    all_ids = list(dedup.keys())[:limit]
    return [(eid, dedup[eid]) for eid in all_ids]

def benchmark_full_rebuild(rows: list[tuple[int, np.ndarray]], max_elements: int) -> float:
    ids = [r[0] for r in rows]
    vecs = np.array([r[1] for r in rows], dtype=np.float32)
    gc.collect()
    t0 = time.perf_counter()
    idx = hnswlib.Index(space="cosine", dim=768)
    idx.init_index(max_elements=max_elements, ef_construction=200, M=32)
    idx.set_ef(100)
    idx.add_items(vecs, ids)
    return time.perf_counter() - t0

def benchmark_fast_forward(
    base_snapshot_path: str,
    delta_rows: list[tuple[int, np.ndarray]],
    max_elements: int,
) -> float:
    ids = [r[0] for r in delta_rows]
    vecs = np.array([r[1] for r in delta_rows], dtype=np.float32)
    gc.collect()
    t0 = time.perf_counter()
    idx = hnswlib.Index(space="cosine", dim=768)
    idx.load_index(base_snapshot_path, max_elements=max_elements, allow_replace_deleted=True)
    idx.set_ef(100)
    idx.add_items(vecs, ids, replace_deleted=True)
    return time.perf_counter() - t0

def main():
    print("Loading vectors from data/lancedb...")
    rows = load_vectors(16000)
    print(f"Loaded {len(rows)} real vectors.")

    base_count = 10000
    base_rows = rows[:base_count]
    base_ids = [r[0] for r in base_rows]
    base_vecs = np.array([r[1] for r in base_rows], dtype=np.float32)

    temp_dir = tempfile.mkdtemp()
    base_snapshot_path = os.path.join(temp_dir, "base_10k.bin")

    print(f"Building base 10,000-item snapshot...")
    idx_base = hnswlib.Index(space="cosine", dim=768)
    idx_base.init_index(max_elements=35000, ef_construction=200, M=32)
    idx_base.set_ef(100)
    idx_base.add_items(base_vecs, base_ids)
    idx_base.save_index(base_snapshot_path)
    print(f"Saved base snapshot to {base_snapshot_path}")

    tiers = [
        (11000, 1000, "+10%"),
        (12000, 2000, "+20%"),
        (13000, 3000, "+30%"),
        (13500, 3500, "+35%"),
        (15000, 5000, "+50%"),
    ]

    results = []

    print("\nRunning consistent, single-session benchmark across all 5 tiers:")
    print("=================================================================================================")
    print(f"{'Target N':<10} | {'Delta':<8} | {'Full Rebuild (s)':<18} | {'Fast-Forward (s)':<18} | {'Speedup':<8}")
    print("-------------------------------------------------------------------------------------------------")

    for target_n, delta_n, label in tiers:
        target_rows = rows[:target_n]
        delta_rows = rows[base_count:target_n]

        # 1. Full rebuild
        t_rebuild = benchmark_full_rebuild(target_rows, max_elements=35000)

        # 2. Fast forward
        t_ff = benchmark_fast_forward(base_snapshot_path, delta_rows, max_elements=35000)

        speedup = t_rebuild / t_ff if t_ff > 0 else 0.0

        print(f"{target_n:<10} | {label:<8} | {t_rebuild:<18.3f} | {t_ff:<18.3f} | {speedup:<8.2f}x")
        results.append({
            "target_n": target_n,
            "delta_n": delta_n,
            "label": label,
            "t_rebuild": t_rebuild,
            "t_ff": t_ff,
            "speedup": speedup,
        })

    print("=================================================================================================")

    shutil.rmtree(temp_dir)

if __name__ == "__main__":
    main()
