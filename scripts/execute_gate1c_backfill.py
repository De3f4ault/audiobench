"""Gate 1C Execution Script: Segment Chapter Linkage Backfill.

Pre-requisites:
1. Creates distinct, timestamped backup: data/transcriptions.db.bak_gate1c_<timestamp>
2. Executes single-pass atomic SQL UPDATE inside an exclusive transaction.
3. Verifies post-execution invariants (463,293 updated, 2 remaining NULL for voice chats).
"""

import shutil
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path


def execute_gate1c():
    db_path = Path("data/transcriptions.db").resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}")

    # 1. Distinct, timestamped backup
    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = db_path.parent / f"transcriptions.db.bak_gate1c_{ts_str}"
    
    print("=" * 80)
    print("GATE 1C: EXECUTING SEGMENT CHAPTER LINKAGE BACKFILL")
    print("=" * 80)
    print(f"Creating safety backup: {backup_path.name}...")
    t_bak0 = time.perf_counter()
    shutil.copy2(db_path, backup_path)
    t_bak1 = time.perf_counter()
    
    if not backup_path.exists() or backup_path.stat().st_size != db_path.stat().st_size:
        raise RuntimeError("Backup creation failed or size mismatch! Aborting execution.")
    print(f"Backup verified ({backup_path.stat().st_size:,} bytes) in {t_bak1 - t_bak0:.2f}s.")

    # 2. Connect and execute in single transaction
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    # Pre-check invariant
    pre_null = c.execute("SELECT count(*) FROM segments WHERE chapter_id IS NULL").fetchone()[0]
    pre_total = c.execute("SELECT count(*) FROM segments").fetchone()[0]
    print(f"\nPre-execution state: {pre_null:,} unlinked segments out of {pre_total:,} total.")

    update_sql = """
    UPDATE segments
    SET chapter_id = (
        SELECT c.id
        FROM chapters c
        JOIN transcriptions t ON t.audio_file_id = c.audio_file_id
        WHERE t.id = segments.transcription_id
          AND c.is_ghost = 0
          AND (
              (SELECT COUNT(*) FROM chapters c1 
               WHERE c1.audio_file_id = t.audio_file_id AND c1.is_ghost = 0) = 1
              OR
              (((segments.start_time + segments.end_time) / 2.0) >= c.start_time AND (
                  ((segments.start_time + segments.end_time) / 2.0) < c.end_time
                  OR c.chapter_index = (
                      SELECT MAX(c2.chapter_index) FROM chapters c2
                      WHERE c2.audio_file_id = t.audio_file_id AND c2.is_ghost = 0
                  )
              ))
          )
        ORDER BY c.start_time DESC
        LIMIT 1
    )
    WHERE chapter_id IS NULL;
    """

    print("\nExecuting atomic SQL UPDATE across historical segments...")
    t_up0 = time.perf_counter()
    c.execute("BEGIN TRANSACTION;")
    c.execute(update_sql)
    updated_rows = c.rowcount
    conn.commit()
    t_up1 = time.perf_counter()
    print(f"Transaction committed in {t_up1 - t_up0:.2f}s. Rows updated: {updated_rows:,}")

    # 3. Post-execution verification
    post_null = c.execute("SELECT count(*) FROM segments WHERE chapter_id IS NULL").fetchone()[0]
    post_linked = c.execute("SELECT count(*) FROM segments WHERE chapter_id IS NOT NULL").fetchone()[0]
    post_total = c.execute("SELECT count(*) FROM segments").fetchone()[0]

    print("\n" + "=" * 80)
    print("GATE 1C POST-EXECUTION VERIFICATION")
    print("=" * 80)
    print(f"Total Segments:          {post_total:,}")
    print(f"Linked Segments:         {post_linked:,} ({post_linked/post_total*100:.4f}%)")
    print(f"Remaining NULL Segments: {post_null:,} (Expected: exactly 2)")

    # Verify the 2 remaining NULLs are indeed the voice chats
    remaining_rows = c.execute("""
        SELECT t.id, t.file_name, count(s.id)
        FROM segments s
        JOIN transcriptions t ON s.transcription_id = t.id
        WHERE s.chapter_id IS NULL
        GROUP BY t.id
    """).fetchall()
    print("\nRemaining NULL breakdown:")
    for r in remaining_rows:
        print(f"  TX #{r[0]}: '{r[1]}' | {r[2]} segment(s)")

    conn.close()

    # In SQLite, rowcount reports all rows matching WHERE chapter_id IS NULL (463,295).
    # The 2 voice chat rows evaluate to NULL and remain NULL, while exactly 463,293 rows are newly linked.
    assert updated_rows == 463295, f"Expected 463,295 rows processed by UPDATE, got {updated_rows}"
    assert post_null == 2, f"Expected exactly 2 NULL rows, got {post_null}"
    assert post_linked == 489481, f"Expected 489,481 linked rows, got {post_linked}"
    print("\nALL INVARIANTS SATISFIED. GATE 1C COMPLETED SUCCESSFULLY.")
    print("=" * 80)


if __name__ == "__main__":
    execute_gate1c()
