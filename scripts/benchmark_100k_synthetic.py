"""scripts/benchmark_100k_synthetic.py

Measures REAL (non-extrapolated) performance and memory at 100,000 vectors (768-dim, M=32, ef=200):
- Build time
- Memory overhead (RSS)
- Disk snapshot size (.bin)
- Snapshot save & load latency
- Autocomplete single-query latency (P50/P90/P99) and QPS
- ConnectionSurfer 2,000-vector batch latency at 100k scale
"""

from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path

import numpy as np
import psutil

from audiobench.daemon.index import InCoreHNSWIndex


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def main() -> None:
    bench_dir = Path("/tmp/audiobench_100k_bench")
    if bench_dir.exists():
        shutil.rmtree(bench_dir)
    bench_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print(" REAL 100,000-Vector HNSW Scale Benchmark (768-dim, M=32, ef=200)")
    print("=================================================================")

    gc.collect()
    rss_start = get_rss_mb()
    print(f"\n1. Baseline Process RSS: {rss_start:.1f} MB")

    # 1. Initialize index
    index = InCoreHNSWIndex(
        data_dir=bench_dir,
        dim=768,
        m=32,
        ef_construction=200,
        ef_search=100,
    )

    # 2. Build index with 100k synthetic vectors in batches
    print("\n2. Building 100,000 vectors into HNSW graph...")
    TOTAL_ITEMS = 100_000
    BATCH_SIZE = 10_000

    np.random.seed(42)
    t0_build = time.perf_counter()

    # Pre-allocate graph capacity to 100,000
    with index._lock:
        import hnswlib
        index._max_elements = TOTAL_ITEMS + 10_000
        index._index = hnswlib.Index(space=index._space, dim=index._dim)
        index._index.init_index(
            max_elements=index._max_elements,
            ef_construction=index._ef_construction,
            M=index._m,
            allow_replace_deleted=True,
        )
        index._index.set_ef(index._ef_search)
        index._ready = True

    for b in range(0, TOTAL_ITEMS, BATCH_SIZE):
        t_b_start = time.perf_counter()
        batch_vecs = np.random.randn(BATCH_SIZE, 768).astype(np.float32)
        # Unit normalize
        norms = np.linalg.norm(batch_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        batch_vecs /= norms

        batch_rows = [
            (b + j + 1, batch_vecs[j])
            for j in range(BATCH_SIZE)
        ]
        index.add_batch(batch_rows)
        t_b = time.perf_counter() - t_b_start
        print(f"  → Added batch {b + BATCH_SIZE:,} / {TOTAL_ITEMS:,} ({t_b:.2f}s, RSS: {get_rss_mb():.1f} MB)")

    t_build_total = time.perf_counter() - t0_build

    gc.collect()
    rss_post_build = get_rss_mb()
    index_rss_overhead = rss_post_build - rss_start

    print(f"\n  ✓ 100,000 vector build complete in {t_build_total:.2f}s ({t_build_total / 60:.1f} min)")
    print(f"  ✓ Settled index memory overhead: {index_rss_overhead:.1f} MB (Total RSS: {rss_post_build:.1f} MB)")
    print(f"  ✓ Per-item memory footprint: {index_rss_overhead * 1024 / TOTAL_ITEMS:.2f} KB / vector")

    # 3. Snapshot persistence
    print("\n3. Testing Snapshot Persistence at 100k scale...")
    t0_save = time.perf_counter()
    assert index.save(), "Save failed!"
    t_save = time.perf_counter() - t0_save

    bin_path = bench_dir / "expression_index.bin"
    bin_size_mb = bin_path.stat().st_size / (1024 * 1024)
    print(f"  ✓ Snapshot saved in {t_save:.2f}s")
    print(f"  ✓ Binary index size on disk: {bin_size_mb:.1f} MB")

    # Test cold load
    print("  Testing cold load from 100k snapshot...")
    cold_index = InCoreHNSWIndex(data_dir=bench_dir, dim=768, m=32, ef_construction=200, ef_search=100)
    # Mock clean_rows metadata for load verification
    dummy_rows = [(i, np.empty(0)) for i in range(1, TOTAL_ITEMS + 1)]
    t0_load = time.perf_counter()
    with cold_index._lock:
        snapshot = cold_index._load_snapshot_if_valid(dummy_rows)
        cold_index._index = snapshot
        cold_index._ready = True
        cold_index._count = TOTAL_ITEMS
    t_load = time.perf_counter() - t0_load

    print(f"  ✓ Snapshot loaded and ready in {t_load * 1000:.1f} ms ({t_load:.3f}s)!")
    print(f"  ✓ Load speedup: {t_build_total / max(t_load, 0.001):.0f}x faster than cold build")

    # 4. Point Query Latency (Autocomplete)
    print("\n4. Measuring Point Query Latency at 100k scale (k=5)...")
    q_vecs = np.random.randn(500, 768).astype(np.float32)
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)

    # Warm up
    for q in q_vecs[:20]:
        index.query(q, k=5)

    latencies_us = []
    for q in q_vecs:
        t0_q = time.perf_counter_ns()
        index.query(q, k=5)
        latencies_us.append((time.perf_counter_ns() - t0_q) / 1000.0)

    p50 = np.percentile(latencies_us, 50)
    p90 = np.percentile(latencies_us, 90)
    p99 = np.percentile(latencies_us, 99)
    qps = 1_000_000.0 / np.mean(latencies_us)

    print(f"  ✓ P50 Latency: {p50:.1f} µs ({p50 / 1000.0:.3f} ms)")
    print(f"  ✓ P90 Latency: {p90:.1f} µs ({p90 / 1000.0:.3f} ms)")
    print(f"  ✓ P99 Latency: {p99:.1f} µs ({p99 / 1000.0:.3f} ms)")
    print(f"  ✓ Throughput:  {qps:,.0f} queries/second")

    # 5. Batch Query Latency (ConnectionSurfer 2,000 vectors)
    print("\n5. Measuring Batch Query Latency at 100k scale (2,000 vectors, k=11, chunk_size=25)...")
    batch_2k = np.random.randn(2000, 768).astype(np.float32)
    batch_2k /= np.linalg.norm(batch_2k, axis=1, keepdims=True)

    t0_batch = time.perf_counter()
    labels, dists = index.query_batch(batch_2k, k=11, chunk_size=25)
    t_batch = time.perf_counter() - t0_batch

    print(f"  ✓ 2,000-vector batch query complete in {t_batch:.3f}s ({t_batch * 1000 / 2000:.2f} ms / query)")
    assert labels.shape == (2000, 11)
    assert dists.shape == (2000, 11)

    # Clean up
    shutil.rmtree(bench_dir)
    print("\n=================================================================")
    print(" 100,000 SCALE BENCHMARK COMPLETE")
    print("=================================================================")


if __name__ == "__main__":
    main()
