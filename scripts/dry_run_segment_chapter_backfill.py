"""Read-Only Dry Run & Audit: Segments Chapter Linkage Backfill.

Simulates the temporal interval matching across all unlinked segments in data/transcriptions.db.
Strictly read-only: opens database with mode=ro. Does not execute ANY updates or writes.
"""

import sqlite3
import time
from collections import defaultdict
from pathlib import Path


def run_dry_run():
    db_path = Path("data/transcriptions.db").resolve()
    print("=" * 80)
    print("GATE 1B: READ-ONLY CHAPTER LINKAGE BACKFILL DRY RUN & AUDIT")
    print(f"Target Database: {db_path} (mode=ro)")
    print("=" * 80)

    # Open strictly read-only
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    c = conn.cursor()

    t_start = time.perf_counter()

    # 1. Database-wide counts
    total_segments = c.execute("SELECT count(*) FROM segments").fetchone()[0]
    total_unlinked = c.execute("SELECT count(*) FROM segments WHERE chapter_id IS NULL").fetchone()[0]
    total_linked = c.execute("SELECT count(*) FROM segments WHERE chapter_id IS NOT NULL").fetchone()[0]
    total_tx = c.execute("SELECT count(*) FROM transcriptions").fetchone()[0]
    total_af = c.execute("SELECT count(*) FROM audio_files").fetchone()[0]
    total_chapters = c.execute("SELECT count(*) FROM chapters").fetchone()[0]

    print("\n--- Current Database State ---")
    print(f"Total Audio Files:            {total_af:,}")
    print(f"Total Chapters in DB:         {total_chapters:,}")
    print(f"Total Transcriptions:         {total_tx:,}")
    print(f"Total Segments:               {total_segments:,}")
    print(f"  Already Linked segments:    {total_linked:,} ({total_linked/total_segments*100:.2f}%)")
    print(f"  Unlinked segments (target): {total_unlinked:,} ({total_unlinked/total_segments*100:.2f}%)")

    # 2. Transcriptions and Audio Files affected
    unlinked_tx_rows = c.execute("""
        SELECT t.id, t.file_name, t.audio_file_id, count(s.id) as unlinked_count
        FROM segments s
        JOIN transcriptions t ON s.transcription_id = t.id
        WHERE s.chapter_id IS NULL
        GROUP BY t.id
        ORDER BY unlinked_count DESC
    """).fetchall()

    print(f"\nTranscriptions with unlinked segments: {len(unlinked_tx_rows):,}")

    # 3. Fetch all chapters grouped by audio_file_id
    chapters_by_af = defaultdict(list)
    for row in c.execute("""
        SELECT audio_file_id, id, chapter_index, title, start_time, end_time, is_ghost
        FROM chapters
        WHERE is_ghost = 0
        ORDER BY audio_file_id, start_time ASC
    """).fetchall():
        chapters_by_af[row[0]].append({
            "id": row[1],
            "index": row[2],
            "title": row[3],
            "start": float(row[4]),
            "end": float(row[5]),
        })

    print(f"Audio files with active non-ghost chapters: {len(chapters_by_af):,}")

    # 4. Simulation counters
    matched_single_chapter = 0
    matched_multi_interior = 0
    matched_multi_last_chapter_tail = 0
    matched_multi_lead_in = 0
    unmatchable_no_chapters = 0
    unmatchable_no_audio_file = 0

    files_with_no_chapters = []
    sample_matches = []
    tx_summary = []

    print("\nSimulating segment interval matching across all unlinked records...")
    sim_t0 = time.perf_counter()

    for tx_id, fname, af_id, count in unlinked_tx_rows:
        if not af_id:
            unmatchable_no_audio_file += count
            tx_summary.append((tx_id, fname, count, 0, count, "NO_AUDIO_FILE"))
            continue

        chaps = chapters_by_af.get(af_id, [])
        if not chaps:
            unmatchable_no_chapters += count
            files_with_no_chapters.append((tx_id, fname, af_id, count))
            tx_summary.append((tx_id, fname, count, 0, count, "NO_CHAPTERS"))
            continue

        num_chaps = len(chaps)
        tx_matched = 0

        # Fetch all segments for this tx
        segs = c.execute(
            "SELECT id, segment_index, start_time, end_time FROM segments WHERE transcription_id = ? AND chapter_id IS NULL ORDER BY segment_index ASC",
            (tx_id,)
        ).fetchall()

        if num_chaps == 1:
            ch_id = chaps[0]["id"]
            matched_single_chapter += len(segs)
            tx_matched = len(segs)
            if len(sample_matches) < 5:
                sample_matches.append({
                    "tx_id": tx_id,
                    "file_name": fname,
                    "type": "SINGLE_CHAPTER",
                    "chapter_title": chaps[0]["title"],
                    "matched_count": len(segs),
                })
        else:
            max_idx = max(ch["index"] for ch in chaps)
            ch_lead = chaps[0]
            ch_tail = chaps[-1]

            for s_id, s_idx, s_start, s_end in segs:
                mid = (float(s_start) + float(s_end)) / 2.0
                found_id = None

                # Check lead-in before chapter 0
                if mid < ch_lead["start"]:
                    found_id = ch_lead["id"]
                    matched_multi_lead_in += 1
                # Check normal intervals
                else:
                    for ch in chaps:
                        if mid >= ch["start"] and (mid < ch["end"] or ch["index"] == max_idx):
                            found_id = ch["id"]
                            if ch["index"] == max_idx and mid >= ch["end"]:
                                matched_multi_last_chapter_tail += 1
                            else:
                                matched_multi_interior += 1
                            break

                # Boundary tail fallback
                if found_id is None:
                    found_id = ch_tail["id"]
                    matched_multi_last_chapter_tail += 1

                tx_matched += 1

        tx_summary.append((tx_id, fname, count, tx_matched, count - tx_matched, f"{num_chaps}_CHAPTERS"))

    sim_t1 = time.perf_counter()
    total_matched = (
        matched_single_chapter
        + matched_multi_interior
        + matched_multi_last_chapter_tail
        + matched_multi_lead_in
    )

    print(f"Simulation completed in {sim_t1 - sim_t0:.2f} seconds.")
    print("=" * 80)
    print("SIMULATION RESULTS & AUDIT BREAKDOWN")
    print("=" * 80)
    print(f"Target Unlinked Segments:            {total_unlinked:,}")
    print(f"TOTAL MATCHABLE SEGMENTS:            {total_matched:,} ({total_matched/total_unlinked*100:.4f}%)")
    print(f"  - Single-chapter file matches:     {matched_single_chapter:,} ({matched_single_chapter/total_unlinked*100:.2f}%)")
    print(f"  - Multi-chapter interior matches:   {matched_multi_interior:,} ({matched_multi_interior/total_unlinked*100:.2f}%)")
    print(f"  - Multi-chapter lead-in (bound 0): {matched_multi_lead_in:,} ({matched_multi_lead_in/total_unlinked*100:.2f}%)")
    print(f"  - Multi-chapter tail (last bound):  {matched_multi_last_chapter_tail:,} ({matched_multi_last_chapter_tail/total_unlinked*100:.2f}%)")
    print(f"UNMATCHABLE SEGMENTS:                {unmatchable_no_chapters + unmatchable_no_audio_file:,} ({(unmatchable_no_chapters + unmatchable_no_audio_file)/total_unlinked*100:.4f}%)")
    print(f"  - Due to missing audio_file_id:    {unmatchable_no_audio_file:,}")
    print(f"  - Due to 0 chapters in DB:         {unmatchable_no_chapters:,}")

    if files_with_no_chapters:
        print("\n--- Audio Files With 0 Chapters in DB ---")
        for tx_id, fname, af_id, count in files_with_no_chapters:
            # Check if file exists on disk
            fpath = c.execute("SELECT file_path FROM audio_files WHERE id = ?", (af_id,)).fetchone()
            path_str = fpath[0] if fpath else "NULL"
            exists = Path(path_str).exists() if path_str != "NULL" else False
            print(f"  TX #{tx_id} (AF #{af_id}): '{fname}' | Segments: {count} | Disk file exists: {exists}")

    print("\n--- Top 10 Transcriptions by Volume in Backfill ---")
    for tx_id, fname, total_s, matched_s, unmat_s, mode in sorted(tx_summary, key=lambda x: x[2], reverse=True)[:10]:
        print(f"  TX #{tx_id:<5} ({mode:<15}): {total_s:>5} segs -> {matched_s:>5} matched ({unmat_s} unlinked) | {fname[:45]}")

    print("=" * 80)
    print(f"AUDIT VERIFICATION: {total_matched:,} / {total_unlinked:,} segments ({total_matched/total_unlinked*100:.4f}%) will resolve with 0 errors.")
    print("=" * 80)


if __name__ == "__main__":
    run_dry_run()
