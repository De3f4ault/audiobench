"""Head-to-head test: Current repo.search() (ILIKE + created_at DESC) vs True SQLite FTS5 (BM25 rank).

Tests 6 real queries to measure:
1. Ranking quality
2. Speed
3. Relevance and whether classical works are being suppressed by recency.
"""

import sqlite3
import sys
import time

sys.path.insert(0, "src")
from audiobench.storage.repository import TranscriptionRepository

DB_PATH = "data/transcriptions.db"

QUERIES = [
    "monkey",
    "paycheck to paycheck",
    "survivorship bias",
    "compounding",
    "black swan",
    "luck",
]

def run_fts_vs_repo_comparison():
    print("=" * 100)
    print("HEAD-TO-HEAD: repo.search() (ILIKE + created_at DESC) vs TRUE SQLite FTS5 (BM25 rank)")
    print("=" * 100)

    repo = TranscriptionRepository()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    for q in QUERIES:
        print(f"\n" + "-" * 100)
        print(f"QUERY: \"{q}\"")
        print("-" * 100)

        # 1. Current repo.search()
        t0 = time.perf_counter()
        repo_results = repo.search(q, limit=5)
        t_repo = (time.perf_counter() - t0) * 1000

        print(f"A. Current repo.search() [{t_repo:.1f}ms] (ILIKE '%{q}%' ORDER BY created_at DESC):")
        if not repo_results:
            print("   [NO RESULTS]")
        for idx, r in enumerate(repo_results, 1):
            created = r.get("created_at", "")[:10]
            fname = r.get("file_name", "")
            preview = (r.get("text_preview") or "").strip().replace("\n", " ")
            print(f"   #{idx} ({created}) [{fname}]: \"{preview[:90]}...\"")

        # 2. True FTS5 on segments_fts
        # Escape or format query for FTS5
        t0 = time.perf_counter()
        fts_q = f'"{q}"' if " " in q else q
        try:
            cur.execute("""
                SELECT s.id, w.author, w.title, s.text, rank, af.file_name, t.created_at
                FROM segments_fts fts
                JOIN segments s ON fts.rowid = s.id
                JOIN transcriptions t ON s.transcription_id = t.id
                LEFT JOIN audio_files af ON t.audio_file_id = af.id
                LEFT JOIN works w ON af.work_id = w.id
                WHERE segments_fts MATCH ?
                ORDER BY rank
                LIMIT 5;
            """, (fts_q,))
            fts_rows = cur.fetchall()
            t_fts = (time.perf_counter() - t0) * 1000

            print(f"\nB. True SQLite FTS5 [{t_fts:.1f}ms] (segments_fts MATCH '{fts_q}' ORDER BY rank):")
            if not fts_rows:
                print("   [NO RESULTS]")
            for idx, (sid, author, title, text, rnk, fname, created) in enumerate(fts_rows, 1):
                created_str = (created or "")[:10]
                author_str = author or "Unknown"
                title_str = title or fname
                text_clean = text.strip().replace("\n", " ")
                print(f"   #{idx} (BM25: {rnk:6.2f} | {created_str}) [{author_str} — {title_str[:30]}]: \"{text_clean[:90]}...\"")
        except Exception as e:
            print(f"   FTS Error: {e}")

    conn.close()

if __name__ == "__main__":
    run_fts_vs_repo_comparison()
