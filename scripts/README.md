# Audiobench Empirical Benchmark & Research Scripts

This directory contains the reproduction and verification scripts used during the empirical research and stress-testing of Audiobench's knowledge graph, in-core vector search, and dialectic synthesis algorithms.

All scripts operate on real database materials (`transcriptions.db`), live in-memory HNSW index vectors (21,651 items in RAM), and real LLM synthesis outputs (`gpt-oss:120b-cloud` / Gemini).

---

## Segment-by-Segment Benchmark Directory

### Segment 1: Smart Contextual Bookmarking
- **[`test_bookmark_refined.py`](test_bookmark_refined.py)**
  - **Purpose**: Evaluates the **Two-Tiered Bookmark Card** architecture across real audiobook passages (Viktor Frankl, Robert Solomon).
  - **Key Mechanics Tested**:
    - Multi-file vs. single-file audiobook handling (`work_id` matching vs. `audio_file_id`).
    - Narrative local arc extraction using a $|t_1 - t_2| \ge 90\text{s}$ time window.
    - Deep HNSW cross-work search ($k=60$) breaking through the intra-book gravity barrier to surface external authors.
  - **Run Command**:
    ```bash
    ./venv/bin/python3 scripts/test_bookmark_refined.py
    ```

---

### Segment 2: Graph-Augmented Synthesis Mode (Vector MMR)
- **[`deep_test_synthesis_mmr.py`](deep_test_synthesis_mmr.py)**
  - **Purpose**: Compares 5 retrieval modalities (Pure Vector ANN, Vector MMR, Graph-Injected MMR, Blended-Relevance MMR, and End-to-End Live LLM Synthesis) across real conceptual queries.
  - **Key Findings**: Demonstrates how Blended-Relevance MMR breaks the vector echo chamber and surfaces unexpected cross-disciplinary bridges (e.g., Charles Munger on evolutionary guilt, Fyodor Dostoyevsky on unmerited suffering) in **~10ms** total retrieval latency.
  - **Run Command**:
    ```bash
    ./venv/bin/python3 scripts/deep_test_synthesis_mmr.py
    ```

- **[`deep_test_synthesis_params.py`](deep_test_synthesis_params.py)**
  - **Purpose**: Parameter sensitivity sweeps across:
    - Diversity parameter $\lambda \in [0.20, 0.85]$ (optimal: `0.50 – 0.60`).
    - Dual-signal blend ratio $\alpha Q + (1-\alpha) \text{Edge}$ (optimal: `0.60 – 0.65`).
    - Semantic edge cutoff threshold (optimal: `0.78`).
  - **Run Command**:
    ```bash
    ./venv/bin/python3 scripts/deep_test_synthesis_params.py
    ```

---

### Segment 3: Zero-Degree Island Eradication & Ingest Queue
- **[`deep_test_island_eradication.py`](deep_test_island_eradication.py)**
  - **Purpose**: Audits the 21,968 isolated chunks across the library and tests whether they can establish genuine cross-work connections when queried against HNSW with strict work isolation.
  - **Key Metrics Measured**:
    - In-core HNSW batch throughput: **1,323.5 chunks/second** (0.756 ms/chunk).
    - Bridge discovery rate: **49.2%** of unlinked chunks instantly bridged at $\text{sim} \ge 0.78$.
    - Simulated 50-chunk chapter ingestion overhead: **~52 ms** on HNSW, **~63 ms** total pipeline.
  - **Run Command**:
    ```bash
    ./venv/bin/python3 scripts/deep_test_island_eradication.py
    ```

- **[`test_live_ingest_hook_timing.py`](test_live_ingest_hook_timing.py)**
  - **Purpose**: Directly audits the live chapter write-path wall-clock latency, call-stack isolation, and concurrent autocomplete point-query responsiveness.
  - **Key Metrics Measured**:
    - `enqueue_for_linking(50)` wall-clock latency: **P50 = 45.7 µs (0.0457 ms)**, **Max = 133.1 µs**.
    - Calls to `link_expressions_batch` or `HNSW.query_batch` from write path: **0** (100% decoupled).
    - Concurrent autocomplete point query latency during active ingest: **P50 = 0.298 ms** (vs 23.00 ms sync baseline = **77.1× faster**).
  - **Run Command**:
    ```bash
    ./venv/bin/python3 scripts/test_live_ingest_hook_timing.py
    ```

---

### Segment 4: Multi-Hop Traversal & Triadic Clique Mining
- **[`deep_test_multihop_cliques.py`](deep_test_multihop_cliques.py)**
  - **Purpose**: Mines genuine cross-work 3-cliques ($W_A \neq W_B \neq W_C$) and tracks semantic drift across hops $H \in \{1, 2, 3, 4\}$.
  - **Key Findings**:
    - Discovered closed consensus triangles (e.g., Dostoyevsky $\longleftrightarrow$ Joyce $\longleftrightarrow$ Mary Shelley on mortal guilt and retribution in 76 ms).
    - Proved mathematically (spherical Lipschitz bounds) and empirically that **$H = 1 \text{ to } 2$ is optimal**, while $H \ge 3$ suffers severe semantic drift ($\prod w_i < 0.50$).
  - **Run Command**:
    ```bash
    ./venv/bin/python3 scripts/deep_test_multihop_cliques.py
    ```

- **[`sweep_clique_boost.py`](sweep_clique_boost.py)**
  - **Purpose**: Initial coarse parameter sweep across triadic clique confidence boosts $[0.00, 0.05, 0.10, 0.15, 0.20, 0.25]$ on 5 held-out conceptual queries.
  - **Run Command**:
    ```bash
    ./venv/bin/python3 scripts/sweep_clique_boost.py
    ```

- **[`sweep_clique_boost_extended.py`](sweep_clique_boost_extended.py)**
  - **Purpose**: Extended 20-query (80-slot) fine-grained parameter sweep across $[0.00, 0.04, 0.08, 0.10, 0.12, 0.16, 0.20]$ to resolve ties and map the safe operating plateau $[0.08, 0.12]$.
  - **Run Command**:
    ```bash
    ./venv/bin/python3 scripts/sweep_clique_boost_extended.py
    ```

---

## Utility & Migration Scripts
- **[`test_real_retrieval_evidence.py`](test_real_retrieval_evidence.py)**: Broad initial benchmark comparing PageRank, CrossEncoder, and MMR latencies.
- **[`benchmark_hnsw_resource.py`](benchmark_hnsw_resource.py)**: Measures lock hold durations, RSS memory consumption, and batch shapes for `InCoreHNSWIndex`.
