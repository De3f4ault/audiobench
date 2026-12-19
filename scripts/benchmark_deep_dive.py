"""Deep-dive empirical benchmark for PageRank, Clique Mining, CrossEncoder CPU latency,
and Ingest Lock Contention on the real Audiobench database and index.
"""
import os
import sys
import time
import json
import statistics
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import networkx as nx
from sqlalchemy import text as sql_text

from audiobench.core.db_session import get_session
from audiobench.storage.models import ExpressionRelation, ExpressionRecord


def benchmark_graph_algorithms():
    print("\n" + "="*70)
    print("1. EMPIRICAL GRAPH BENCHMARK: PageRank & Clique Mining on Real DB")
    print("="*70)

    t0 = time.perf_counter()
    with get_session() as session:
        # Load all semantic, thematic, elaborates edges
        edges = session.execute(sql_text("""
            SELECT from_expression_id, to_expression_id, relation_type, weight
            FROM expression_relations
        """)).fetchall()

        # Also get audio_file_id for all participating expressions to check cross-file cliques
        expr_files = dict(session.execute(sql_text("""
            SELECT e.id, tx.audio_file_id
            FROM expressions e
            JOIN transcriptions tx ON e.source_id = tx.id
        """)).fetchall())

    db_load_time = (time.perf_counter() - t0) * 1000
    print(f"Loaded {len(edges)} total edges from SQLite in {db_load_time:.2f} ms")

    # Build NetworkX graphs
    t_build = time.perf_counter()
    G_directed = nx.DiGraph()
    G_undirected = nx.Graph()

    edge_types = {}
    for u, v, r_type, w in edges:
        G_directed.add_edge(u, v, weight=float(w), relation=r_type)
        # For undirected community/clique analysis, take max weight
        if G_undirected.has_edge(u, v):
            curr_w = G_undirected[u][v].get("weight", 0.0)
            if float(w) > curr_w:
                G_undirected[u][v]["weight"] = float(w)
        else:
            G_undirected.add_edge(u, v, weight=float(w))
        edge_types[r_type] = edge_types.get(r_type, 0) + 1

    graph_build_time = (time.perf_counter() - t_build) * 1000
    print(f"NetworkX graph build: {graph_build_time:.2f} ms")
    print(f"Directed Graph: {G_directed.number_of_nodes()} nodes, {G_directed.number_of_edges()} edges")
    print(f"Undirected Graph: {G_undirected.number_of_nodes()} nodes, {G_undirected.number_of_edges()} edges")
    print(f"Edge type breakdown: {edge_types}")

    # Benchmark PageRank (50 iterations)
    pagerank_times = []
    for _ in range(20):
        t_pr = time.perf_counter()
        pr = nx.pagerank(G_directed, weight="weight", max_iter=100, tol=1e-6)
        pagerank_times.append((time.perf_counter() - t_pr) * 1000)

    pr_p50 = statistics.median(pagerank_times)
    pr_p95 = statistics.quantiles(pagerank_times, n=20)[18] if len(pagerank_times) >= 20 else max(pagerank_times)
    print(f"\n--- PageRank Latency (20 runs) ---")
    print(f"P50: {pr_p50:.2f} ms | P95: {pr_p95:.2f} ms | Min: {min(pagerank_times):.2f} ms | Max: {max(pagerank_times):.2f} ms")

    top_hubs = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"Top 5 PageRank Hubs: {top_hubs}")

    # Connected components & isolated nodes
    num_components = nx.number_connected_components(G_undirected)
    largest_cc = max(nx.connected_components(G_undirected), key=len)
    print(f"Connected components: {num_components} | Largest component: {len(largest_cc)} nodes ({len(largest_cc)/G_undirected.number_of_nodes()*100:.1f}%)")

    # Benchmark Triangle / Clique Mining
    t_tri = time.perf_counter()
    triangles_map = nx.triangles(G_undirected)
    tri_time = (time.perf_counter() - t_tri) * 1000
    total_triangles = sum(triangles_map.values()) // 3
    print(f"\n--- Triangle / Clique Mining ---")
    print(f"nx.triangles execution time: {tri_time:.2f} ms")
    print(f"Total 3-cliques (triangles) found: {total_triangles}")

    # Enumerate actual 3-cliques and check how many span 3 distinct audio files
    t_enum = time.perf_counter()
    triangles_list = []
    cross_file_triangles = []
    for clique in nx.enumerate_all_cliques(G_undirected):
        if len(clique) == 3:
            triangles_list.append(clique)
            u, v, w = clique
            file_u = expr_files.get(u)
            file_v = expr_files.get(v)
            file_w = expr_files.get(w)
            if file_u and file_v and file_w and (file_u != file_v and file_v != file_w and file_u != file_w):
                cross_file_triangles.append(clique)
        elif len(clique) > 3:
            # Stop after 3-cliques for now
            pass
    enum_time = (time.perf_counter() - t_enum) * 1000
    print(f"Full clique enumeration (up to 3-cliques): {enum_time:.2f} ms")
    print(f"Cross-file 3-cliques (distinct audio files for all 3 nodes): {len(cross_file_triangles)} out of {len(triangles_list)} ({len(cross_file_triangles)/max(1, len(triangles_list))*100:.1f}%)")


def benchmark_cross_encoder_cpu():
    print("\n" + "="*70)
    print("2. EMPIRICAL CROSS-ENCODER LATENCY ON CPU")
    print("="*70)

    from audiobench.memory.singletons import get_reranker
    reranker = get_reranker()

    # Load 30 real expression texts from database
    with get_session() as session:
        samples = session.execute(sql_text("""
            SELECT content FROM expressions
            WHERE graph_role = 'sweep_chunk'
            ORDER BY RANDOM() LIMIT 30
        """)).fetchall()
    sample_texts = [r[0][:500] for r in samples]

    query = "How does the illusion of time affect human anxiety and consciousness?"

    # Benchmark different batch sizes: 5, 10, 15, 25
    batch_sizes = [5, 10, 15, 25]

    for b in batch_sizes:
        docs = sample_texts[:b]
        pairs = [(query, d) for d in docs]

        # Warmup
        _ = reranker.predict(pairs)

        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = reranker.predict(pairs)
            times.append((time.perf_counter() - t0) * 1000)

        p50 = statistics.median(times)
        p95 = statistics.quantiles(times, n=10)[8] if len(times) >= 10 else max(times)
        per_doc = p50 / b
        print(f"Batch {b:2d} pairs: P50 = {p50:6.2f} ms | P95 = {p95:6.2f} ms | Min = {min(times):6.2f} ms | Per-doc = {per_doc:5.2f} ms/doc")


def benchmark_ingest_lock_contention():
    print("\n" + "="*70)
    print("3. EMPIRICAL INGEST LOCK CONTENTION & LATENCY ON REAL HNSW INDEX")
    print("="*70)

    import threading
    from audiobench.daemon.index import get_shared_hnsw_index
    from audiobench.daemon.autocomplete import get_autocomplete_index

    index = get_shared_hnsw_index()
    auto_idx = get_autocomplete_index()
    if not index.is_ready():
        print("Loading shared HNSW index via AutocompleteIndex...")
        auto_idx.build()

    total_count = index.item_count()
    print(f"Index ready with {total_count} vectors.")

    # Generate synthetic 768-dim query batches mimicking chapter ingest chunks
    dim = 768
    rng = np.random.default_rng(42)

    for batch_size in [1, 10, 25, 50]:
        vectors = rng.standard_normal((batch_size, dim)).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors /= norms

        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = index.query_batch(vectors, k=11)
            times.append((time.perf_counter() - t0) * 1000)

        p50 = statistics.median(times)
        p95 = statistics.quantiles(times, n=15)[13] if len(times) >= 15 else max(times)
        print(f"query_batch({batch_size:2d} chunks, k=11): P50 = {p50:6.2f} ms | P95 = {p95:6.2f} ms | Min = {min(times):6.2f} ms")

    # Measure Autocomplete contention while an ingest batch is running
    print("\n--- Measuring Autocomplete Stalls During Ingest batch (50 chunks) ---")
    query_vec = rng.standard_normal(dim).astype(np.float32)
    query_vec /= np.linalg.norm(query_vec)

    # Baseline autocomplete latency (uncontended)
    base_times = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = auto_idx.lookup(query_vec.tolist(), k=5)
        base_times.append((time.perf_counter() - t0) * 1000)
    print(f"Baseline Uncontended Autocomplete (50 runs): P50 = {statistics.median(base_times):.3f} ms | Max = {max(base_times):.3f} ms")

    # Contended autocomplete test: one thread fires 50-chunk queries continuously while 50 autocomplete calls run
    ingest_running = threading.Event()
    stop_event = threading.Event()

    def heavy_ingest_worker():
        batch_50 = rng.standard_normal((50, dim)).astype(np.float32)
        batch_50 /= np.linalg.norm(batch_50, axis=1, keepdims=True)
        ingest_running.set()
        while not stop_event.is_set():
            index.query_batch(batch_50, k=11)

    t_worker = threading.Thread(target=heavy_ingest_worker, daemon=True)
    t_worker.start()
    ingest_running.wait()

    contended_times = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = auto_idx.lookup(query_vec.tolist(), k=5)
        contended_times.append((time.perf_counter() - t0) * 1000)

    stop_event.set()
    t_worker.join()

    print(f"Contended Autocomplete (during 50-chunk query_batch): P50 = {statistics.median(contended_times):.3f} ms | P95 = {statistics.quantiles(contended_times, n=50)[47]:.3f} ms | Max = {max(contended_times):.3f} ms")


if __name__ == "__main__":
    benchmark_graph_algorithms()
    benchmark_cross_encoder_cpu()
    benchmark_ingest_lock_contention()
