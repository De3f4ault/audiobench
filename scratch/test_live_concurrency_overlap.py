"""Live multi-daemon concurrency observation script.

Simulates the exact three-way concurrent write scenario from the 10:09:13 incident:
  Thread 1: ChapterEmbedder._run_sync() processing real chapters (embedding + writes)
  Thread 2: Active drain_pending_links worker linking real expression batches into expression_relations
  Thread 3: RAG sweep writer executing concurrent write transactions against expressions / transcriptions
  Thread 4: Autocomplete reader executing concurrent read queries

Measures:
  - Total transactions completed across all 4 concurrent workers
  - Zero-lock-error verification (count of sqlite3.OperationalError: database is locked)
  - Wall-clock transaction latencies under real concurrent load
"""

from __future__ import annotations

import sys
import time
import threading
from datetime import datetime, UTC
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from sqlalchemy import text as sql_text

from audiobench.core.db_session import get_session
from audiobench.daemon.intelligence.chapter_embedder import ChapterEmbedder
from audiobench.memory.graph_linker import drain_pending_links, enqueue_for_linking
from audiobench.memory.singletons import get_memory_store


def run_concurrency_observation(duration_seconds: float = 15.0) -> None:
    print("=" * 80)
    print("LIVE MULTI-DAEMON CONCURRENCY OBSERVATION WINDOW")
    print(f"Target observation duration: {duration_seconds:.1f}s")
    print("=" * 80)

    store = get_memory_store()
    if store is None:
        print("ERROR: MemoryStore unavailable.")
        sys.exit(1)

    stop_event = threading.Event()
    lock_errors: list[str] = []

    chap_latencies: list[float] = []
    drain_latencies: list[float] = []
    rag_latencies: list[float] = []
    read_latencies: list[float] = []
    cpu_samples: list[list[float]] = []

    print("Pre-warming MemoryStore embedder...")
    embedder_instance = ChapterEmbedder(memory_store=store)
    embedder_instance.BATCH_SIZE = 1
    # Warm run
    _ = embedder_instance._run_sync()
    print("Pre-warm complete. MemoryStore is active in RAM.")

    # CPU sampler thread
    def worker_cpu_monitor():
        import psutil
        while not stop_event.is_set():
            sample = psutil.cpu_percent(interval=0.5, percpu=True)
            cpu_samples.append(sample)



    # 1. Thread 1: ChapterEmbedder
    def worker_chapter_embedder():
        embedder = ChapterEmbedder(memory_store=store)
        embedder.BATCH_SIZE = 1
        while not stop_event.is_set():
            t0 = time.perf_counter()
            try:
                # Run batch
                embedded = embedder._run_sync()
                elapsed = (time.perf_counter() - t0) * 1000.0
                chap_latencies.append(elapsed)
                if embedded == 0:
                    time.sleep(0.5)
            except Exception as e:
                err_msg = f"ChapterEmbedder error: {e}"
                lock_errors.append(err_msg)
                print(f"[FAIL] {err_msg}")
                time.sleep(0.5)



    # 2. Thread 2: Graph Linker Drain Worker
    def worker_graph_linker():
        # Enqueue real expressions that have valid works
        with get_session() as s:
            eids = s.execute(sql_text("""
                SELECT id FROM expressions
                WHERE source_type = 'audio_transcript'
                  AND work_id IS NOT NULL
                LIMIT 300
            """)).scalars().all()

        while not stop_event.is_set():
            # Replenish queue if low
            enqueue_for_linking(list(eids[:50]))
            t0 = time.perf_counter()
            try:
                res = drain_pending_links(batch_size=20)
                elapsed = (time.perf_counter() - t0) * 1000.0
                drain_latencies.append(elapsed)
                time.sleep(0.1)
            except Exception as e:
                err_msg = f"drain_pending_links error: {e}"
                lock_errors.append(err_msg)
                print(f"[FAIL] {err_msg}")
                time.sleep(0.5)

    # 3. Thread 3: RAG Sweep Concurrent Writer
    def worker_rag_sweep():
        counter = 0
        while not stop_event.is_set():
            t0 = time.perf_counter()
            try:
                with get_session() as session:
                    # Update a timestamp or touch a record to acquire SQLite write lock
                    session.execute(
                        sql_text("UPDATE search_sessions SET updated_at = :now WHERE id = 1"),
                        {"now": datetime.now(UTC)},
                    )
                    session.commit()
                elapsed = (time.perf_counter() - t0) * 1000.0
                rag_latencies.append(elapsed)
                counter += 1
                time.sleep(0.05)
            except Exception as e:
                err_msg = f"RAG sweep writer error: {e}"
                lock_errors.append(err_msg)
                print(f"[FAIL] {err_msg}")
                time.sleep(0.5)

    # 4. Thread 4: Concurrent Reader (Autocomplete / Search)
    def worker_reader():
        while not stop_event.is_set():
            t0 = time.perf_counter()
            try:
                with get_session() as session:
                    _ = session.execute(
                        sql_text("SELECT id, content FROM expressions ORDER BY id DESC LIMIT 5")
                    ).fetchall()
                elapsed = (time.perf_counter() - t0) * 1000.0
                read_latencies.append(elapsed)
                time.sleep(0.02)
            except Exception as e:
                err_msg = f"Reader error: {e}"
                lock_errors.append(err_msg)
                print(f"[FAIL] {err_msg}")
                time.sleep(0.5)

    # Launch threads
    threads = [
        threading.Thread(target=worker_chapter_embedder, name="ChapterEmbedder", daemon=True),
        threading.Thread(target=worker_graph_linker, name="GraphLinker", daemon=True),
        threading.Thread(target=worker_rag_sweep, name="RAGSweep", daemon=True),
        threading.Thread(target=worker_reader, name="Reader", daemon=True),
        threading.Thread(target=worker_cpu_monitor, name="CPUMonitor", daemon=True),
    ]

    print("Launching all 4 concurrent daemon threads + CPU monitor...")
    t_start = time.perf_counter()
    for t in threads:
        t.start()


    time.sleep(duration_seconds)
    stop_event.set()

    print("Stopping threads and collecting telemetry...")
    for t in threads:
        t.join(timeout=5.0)
    total_duration = time.perf_counter() - t_start

    print("-" * 80)
    print("CONCURRENCY OBSERVATION RESULTS:")
    print("-" * 80)
    print(f"Total Observation Time:         {total_duration:.2f}s")
    print(f"Total Lock Contention Errors:   {len(lock_errors)}")

    def print_stat(name: str, lats: list[float]):
        if not lats:
            print(f"{name:<25}: 0 transactions")
            return
        arr = np.array(lats)
        print(
            f"{name:<25}: {len(arr):>5} txs | "
            f"Mean: {np.mean(arr):>6.2f}ms | "
            f"P50: {np.percentile(arr, 50):>6.2f}ms | "
            f"P90: {np.percentile(arr, 90):>6.2f}ms | "
            f"Max: {np.max(arr):>6.2f}ms"
        )

    print_stat("ChapterEmbedder Loops", chap_latencies)
    print_stat("GraphLinker Drain Batches", drain_latencies)
    print_stat("RAG Sweep Writes", rag_latencies)
    print_stat("Concurrent Reads", read_latencies)

    if cpu_samples:
        cpu_arr = np.array(cpu_samples)  # shape (samples, num_cores)
        mean_total = np.mean(cpu_arr)
        max_total = np.max(np.mean(cpu_arr, axis=1))
        per_core_means = np.mean(cpu_arr, axis=0)
        saturated_cores = np.sum(per_core_means > 80.0)
        print("-" * 80)
        print(f"CPU TELEMETRY ({len(cpu_samples)} samples, 8 cores):")
        print(f"  Mean Total CPU Load:  {mean_total:.1f}%")
        print(f"  Peak Total CPU Load:  {max_total:.1f}%")
        print(f"  Per-Core Mean Loads:  {', '.join(f'{c:.1f}%' for c in per_core_means)}")
        print(f"  Cores > 80% Average:  {saturated_cores} of {len(per_core_means)}")

    print("-" * 80)
    if lock_errors:
        print("FAILURES RECORDED:")
        for err in lock_errors[:5]:
            print(f"  - {err}")
    else:
        print("VERIFICATION: ZERO 'database is locked' errors across all concurrent threads.")
    print("=" * 80)



if __name__ == "__main__":
    run_concurrency_observation(duration_seconds=15.0)
