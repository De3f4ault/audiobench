#!/usr/bin/env python3
"""
Scratch script to decode and test LLM naming on the exact historical proposals from data/transcriptions.db.
Correlates the 14-day search query window for each proposal cluster and queries Ollama (gpt-oss:120b-cloud)
and Gemini (gemini-2.5-flash).
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

from audiobench.daemon.intelligence.gap_naming import (
    name_knowledge_gap_with_gemini,
    name_knowledge_gap_with_ollama,
)


def get_queries_for_proposal(conn, proposal_ts: str, window_days: int = 14) -> list[str]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT content FROM expressions
        WHERE source_type = 'search_query'
          AND created_at BETWEEN datetime(?, '-' || ? || ' days') AND datetime(?)
        ORDER BY created_at DESC
        """,
        (proposal_ts, window_days, proposal_ts),
    )
    rows = cur.fetchall()
    return [r[0].strip() for r in rows if r[0] and not r[0].strip().startswith("\\")]


def test_enrichment():
    db_path = Path("data/transcriptions.db")
    if not db_path.exists():
        print(f"DB not found at {db_path}")
        return

    conn = sqlite3.connect(db_path)

    # The 3 distinct historical clusters
    clusters = [
        {
            "name": "Cluster 1: Late August 2026 (Rows #33196 - #33216, including confirmed #33216)",
            "sample_id": 33216,
            "ts": "2026-08-26 04:33:42",
        },
        {
            "name": "Cluster 2: Mid September 2026 (Rows #35636 - #37441)",
            "sample_id": 37441,
            "ts": "2026-09-19 10:36:14",
        },
        {
            "name": "Cluster 3: October 2026 (Row #86710)",
            "sample_id": 86710,
            "ts": "2026-10-10 17:09:50",
        },
    ]

    for cluster in clusters:
        print("=" * 80)
        print(f"ANALYZING {cluster['name']}")
        print(f"Sample Proposal ID: #{cluster['sample_id']}, Timestamp: {cluster['ts']}")
        print("=" * 80)

        # 1. Fetch historical proposal content
        row = conn.execute(
            "SELECT content, inference_status FROM expressions WHERE id = ?",
            (cluster["sample_id"],),
        ).fetchone()
        data = json.loads(row[0])
        status = row[1]
        print(f"Status in DB: {status}")
        print(f"Original summary: {data.get('summary')}")
        print(f"Original diagnostic: {data.get('payload', {}).get('diagnostic')}")

        # 2. Correlate actual historical search queries
        queries = get_queries_for_proposal(conn, cluster["ts"])
        print(f"\nDiscovered {len(queries)} historical search queries in 14-day window.")
        print("Sample queries (first 5):")
        for q in queries[:5]:
            print(f"  * {q[:90]}...")

        if not queries:
            print("No queries found, skipping LLM test.")
            continue

        # Choose medoid query (longest/most central query)
        medoid_query = sorted(queries, key=len, reverse=True)[0]
        print(f"\nRepresentative Query (Medoid): \"{medoid_query[:100]}...\"")

        # 3. Test Ollama (gpt-oss:120b-cloud)
        print("\n--- Testing Ollama (gpt-oss:120b-cloud) ---")
        t0 = time.time()
        ollama_res = name_knowledge_gap_with_ollama(queries[:15], medoid_query)
        dt_ollama = time.time() - t0
        if ollama_res:
            title, diag, rec = ollama_res
            print(f"Ollama Time: {dt_ollama:.2f}s")
            print(f"Title:                 {title}")
            print(f"Diagnostic:            {diag}")
            print(f"Recommended Ingestion: {rec}")
        else:
            print(f"Ollama naming failed or returned None ({dt_ollama:.2f}s)")

        # 4. Test Gemini (gemini-2.5-flash)
        print("\n--- Testing Gemini (gemini-2.5-flash) ---")
        t0 = time.time()
        gemini_res = name_knowledge_gap_with_gemini(queries[:15], medoid_query)
        dt_gemini = time.time() - t0
        if gemini_res:
            title, diag, rec = gemini_res
            print(f"Gemini Time: {dt_gemini:.2f}s")
            print(f"Title:                 {title}")
            print(f"Diagnostic:            {diag}")
            print(f"Recommended Ingestion: {rec}")
        else:
            print(f"Gemini naming failed or returned None ({dt_gemini:.2f}s)")

        print("\n")


if __name__ == "__main__":
    test_enrichment()
