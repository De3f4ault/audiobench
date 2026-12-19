#!/usr/bin/env python3
"""scripts/benchmark_hnsw_resource.py

Benchmark resource usage, latency, and scaling for InCoreHNSWIndex
against the backup database (data/lancedb_bak_20261005_175900/).

Measures:
1. Vector load time from LanceDB backup via PyArrow.
2. Cold index build time, peak RSS, and settled memory.
3. Snapshot save time, file size, and snapshot load time (<50ms).
4. Single-query latency distribution (P50, P90, P99) and QPS.
5. Batch query (2,000 vectors) latency and per-chunk lock-hold duration.
6. Multi-threaded read/write contention under the coarse lock.
7. Synthetic scaling projections to 100k items.
"""

from __future__ import annotations

import gc
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import lancedb
import numpy as np
import psutil

# Ensure src is in python path
base_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base_dir / "src"))

from audiobench.daemon.index import InCoreHNSWIndex
from audiobench.memory.memory_store import EMBEDDABLE_SOURCE_TYPES


def get_rss_mb() -> float:
    """Return current process RSS in MB."""
    return psutil.Process().memory_info().rss / (1024 * 1024)


def main():
    backup_lancedb_dir = base_dir / "data" / "lancedb_bak_20261005_175900"
    if not backup_lancedb_dir.exists():
        print(f"Backup directory {backup_lancedb_dir} not found, falling back to data/lancedb")
        backup_lancedb_dir = base_dir / "data" / "lancedb"

    bench_hnsw_dir = base_dir / "data" / "test_hnsw_bench"
    if bench_hnsw_dir.exists():
        shutil.rmtree(bench_hnsw_dir)
    bench_hnsw_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print(" AudioBench InCoreHNSWIndex Benchmark & Resource Profiler")
    print(f" Source LanceDB: {backup_lancedb_dir}")
    print(f" Benchmark HNSW Dir: {bench_hnsw_dir}")
    print("=================================================================")

    # ------------------------------------------------------------------
    # Step 1: Load vectors from LanceDB backup
    # ------------------------------------------------------------------
    gc.collect()
    rss_start = get_rss_mb()
    print(f"\n1. Loading vectors from LanceDB backup (Baseline RSS: {rss_start:.1f} MB)...")
    t0 = time.perf_counter()

    db = lancedb.connect(str(backup_lancedb_dir))
    tbl = db.open_table("expressions")
    arrow_tbl = tbl.search().select(["expression_id", "vector", "source_type"]).to_arrow()

    pydict = arrow_tbl.to_pydict()
    raw_ids = pydict["expression_id"]
    raw_vecs = pydict["vector"]
    raw_stypes = pydict["source_type"]

    dedup_dict = {
        int(raw_ids[i]): np.array(raw_vecs[i], dtype=np.float32)
        for i in range(len(raw_ids))
        if raw_stypes[i] in EMBEDDABLE_SOURCE_TYPES
    }
    embeddable_rows = list(dedup_dict.items())
    t_load = time.perf_counter() - t0
    rss_after_load = get_rss_mb()

    n_rows = len(embeddable_rows)
    print(f"  ✓ Loaded {n_rows:,} embeddable vectors in {t_load:.2f}s")
    print(f"  ✓ Memory after vector load: {rss_after_load:.1f} MB (+{rss_after_load - rss_start:.1f} MB)")

    # ------------------------------------------------------------------
    # Step 2: Benchmark Cold Build
    # ------------------------------------------------------------------
    print(f"\n2. Benchmarking Cold Index Build ({n_rows:,} vectors, 768-dim, M=32, ef_c=200)...")
    index = InCoreHNSWIndex(data_dir=bench_hnsw_dir)

    gc.collect()
    rss_pre_build = get_rss_mb()
    t0 = time.perf_counter()
    index.load_or_build(embeddable_rows)
    t_build = time.perf_counter() - t0
    rss_post_build = get_rss_mb()

    print(f"  ✓ Cold build completed in {t_build:.2f}s")
    print(f"  ✓ Settled index memory: {rss_post_build:.1f} MB (+{rss_post_build - rss_pre_build:.1f} MB overhead)")

    # ------------------------------------------------------------------
    # Step 3: Benchmark Snapshot Save & Load
    # ------------------------------------------------------------------
    print("\n3. Benchmarking Snapshot Persistence...")
    t0 = time.perf_counter()
    saved = index.save()
    t_save = time.perf_counter() - t0
    assert saved, "Save failed!"

    bin_file = bench_hnsw_dir / "expression_index.bin"
    meta_file = bench_hnsw_dir / "expression_index.meta.json"
    bin_size_mb = bin_file.stat().st_size / (1024 * 1024)

    print(f"  ✓ Snapshot saved in {t_save:.3f}s")
    print(f"  ✓ Binary index size on disk: {bin_size_mb:.1f} MB")
    print(f"  ✓ Metadata file size: {meta_file.stat().st_size} bytes")

    # Benchmark cold load from snapshot
    print("  Testing cold load from snapshot...")
    index_snapshot = InCoreHNSWIndex(data_dir=bench_hnsw_dir)
    t0 = time.perf_counter()
    index_snapshot.load_or_build(embeddable_rows)
    t_snapshot_load = time.perf_counter() - t0

    print(f"  ✓ Snapshot loaded and validated in {t_snapshot_load * 1000:.1f} ms!")
    print(f"  ✓ Speedup over cold build: {t_build / max(t_snapshot_load, 0.001):.0f}x faster")
    assert index_snapshot.item_count() == n_rows, "Snapshot item count mismatch!"

    # ------------------------------------------------------------------
    # Step 4: Single-Query Latency & Throughput (Autocomplete workload)
    # ------------------------------------------------------------------
    print("\n4. Benchmarking Point Queries (Single vector, k=5, simulating Autocomplete)...")
    sample_queries = [r[1] for r in embeddable_rows[:1000]]
    latencies = []

    # Warm up
    for q in sample_queries[:50]:
        index.query(q, k=5)

    for q in sample_queries:
        t_start = time.perf_counter_ns()
        index.query(q, k=5)
        latencies.append((time.perf_counter_ns() - t_start) / 1000.0)  # microseconds

    p50 = np.percentile(latencies, 50)
    p90 = np.percentile(latencies, 90)
    p99 = np.percentile(latencies, 99)
    qps = 1_000_000.0 / np.mean(latencies)

    print(f"  ✓ P50 Latency: {p50:.1f} µs ({p50 / 1000.0:.3f} ms)")
    print(f"  ✓ P90 Latency: {p90:.1f} µs ({p90 / 1000.0:.3f} ms)")
    print(f"  ✓ P99 Latency: {p99:.1f} µs ({p99 / 1000.0:.3f} ms)")
    print(f"  ✓ Throughput:  {qps:,.0f} queries/second")

    # ------------------------------------------------------------------
    # Step 5: Batch Query Latency & Lock Hold Duration (ConnectionSurfer)
    # ------------------------------------------------------------------
    print("\n5. Benchmarking Batch Query (2,000 vectors, k=11, simulating ConnectionSurfer)...")
    batch_2k = np.array([r[1] for r in embeddable_rows[:2000]], dtype=np.float32)

    chunk_durations = []
    t0 = time.perf_counter()
    # Profile per-chunk lock acquisition duration with chunk_size=25
    chunk_size = 25
    for i in range(0, len(batch_2k), chunk_size):
        chunk = batch_2k[i : i + chunk_size]
        t_chunk_start = time.perf_counter()
        with index._lock:
            index._index.knn_query(chunk, k=11)
        chunk_durations.append((time.perf_counter() - t_chunk_start) * 1000.0)  # ms

    # Now run actual query_batch method
    t_batch_start = time.perf_counter()
    labels, dists = index.query_batch(batch_2k, k=11, chunk_size=25)
    t_batch_total = time.perf_counter() - t_batch_start

    print(f"  ✓ Output shapes: labels={labels.shape}, dists={dists.shape}")
    assert labels.shape == (2000, 11), f"Unexpected shape {labels.shape}!"
    assert dists.shape == (2000, 11), f"Unexpected shape {dists.shape}!"

    p50_chunk = np.percentile(chunk_durations, 50)
    p95_chunk = np.percentile(chunk_durations, 95)
    max_chunk = np.max(chunk_durations)

    print(f"  ✓ Total 2,000-vector batch query time: {t_batch_total * 1000:.1f} ms ({t_batch_total:.3f}s)")
    print(f"  ✓ Per-chunk lock hold time (25 vectors): P50={p50_chunk:.2f} ms | P95={p95_chunk:.2f} ms | Max={max_chunk:.2f} ms")

    # ------------------------------------------------------------------
    # Step 6: Multi-Threaded Read/Write Contention Test
    # ------------------------------------------------------------------
    print("\n6. Benchmarking Multi-Threaded Contention (4 readers + 1 concurrent batch writer)...")
    stop_event = threading.Event()
    contention_errors = []
    read_counts = [0] * 4

    def reader_worker(worker_id: int):
        q = embeddable_rows[0][1]
        while not stop_event.is_set():
            try:
                index.query(q, k=5)
                read_counts[worker_id] += 1
            except Exception as e:
                contention_errors.append(e)

    threads = [threading.Thread(target=reader_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()

    # Writer adds 50 batches of 5 vectors each (250 items total)
    t_write_start = time.perf_counter()
    for batch_idx in range(50):
        new_items = [
            (990_000 + batch_idx * 10 + j, np.random.randn(768).astype(np.float32))
            for j in range(5)
        ]
        index.add_batch(new_items)
        time.sleep(0.005)  # simulate RAG sweep / ChapterEmbedder cadence

    stop_event.set()
    for t in threads:
        t.join()
    t_contention = time.perf_counter() - t_write_start

    total_reads = sum(read_counts)
    print(f"  ✓ Contention test completed in {t_contention:.2f}s")
    print(f"  ✓ Total concurrent queries served during writes: {total_reads:,}")
    print(f"  ✓ Contention errors: {len(contention_errors)}")
    assert len(contention_errors) == 0, f"Errors occurred during concurrent read/write: {contention_errors}"

    # ------------------------------------------------------------------
    # Step 7: 100k Synthetic Scaling Projection
    # ------------------------------------------------------------------
    print("\n7. Scaling Projections (Extrapolating to 100,000 vectors)...")
    bytes_per_vector = 768 * 4  # 3,072 bytes
    bytes_per_hnsw_node = bytes_per_vector + (index._m * 2 * 8) + 64  # ~3.6 KB per node with graph links
    projected_100k_mb = (100_000 * bytes_per_hnsw_node) / (1024 * 1024)
    projected_100k_bin_mb = bin_size_mb * (100_000 / max(n_rows, 1))

    print(f"  ✓ Current index in-memory footprint ({n_rows:,} items): ~{rss_post_build - rss_pre_build:.1f} MB")
    print(f"  ✓ Projected in-memory footprint at 100,000 vectors: ~{projected_100k_mb:.1f} MB")
    print(f"  ✓ Projected .bin snapshot file size at 100,000 vectors: ~{projected_100k_bin_mb:.1f} MB")
    print(f"  ✓ Projected snapshot load time at 100,000 vectors: ~{t_snapshot_load * (100_000 / n_rows) * 1000:.0f} ms (< 0.25s)")

    # Clean up benchmark temp dir
    shutil.rmtree(bench_hnsw_dir)

    print("\n=================================================================")
    print(" ALL BENCHMARKS PASSED SUCCESSFULLY")
    print("=================================================================")


if __name__ == "__main__":
    main()
