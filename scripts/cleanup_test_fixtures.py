#!/usr/bin/env python3
"""One-shot cleanup: remove test-fixture rows that leaked into the production database.

Background
----------
Tests in tests/test_chat/test_chat_repl.py previously used a `db_session` fixture
that called init_db() without going through the test_settings isolation shim. This
caused the fixture to resolve the real data/transcriptions.db path and write rows
into the production database.

The leaked rows are:
  - 18 transcriptions with audio_file_id=NULL (IDs 421, 431-444, 446-448)
  - 17 segments linked to those transcriptions (IDs 11718-11734), all stuck at
    vector_indexed=0 because the segment sweep's INNER JOIN to audio_files produces
    zero rows when audio_file_id is NULL — they requeue forever without this cleanup.
  - 1 expression linked to transcription 421 (ID 9650)
  - 1 LanceDB sentinel row (expression_id=9999999, content="test") with no SQLite
    counterpart — also test pollution, cleaned up here.

This script is idempotent: it checks preconditions before deleting and is safe to
re-run if something fails partway through.

Usage
-----
    python scripts/cleanup_test_fixtures.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants — the exact IDs confirmed by forensic analysis
# ---------------------------------------------------------------------------

TX_IDS = [421, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 446, 447, 448]
SEG_IDS = [11718, 11719, 11720, 11721, 11722, 11723, 11724, 11725, 11726, 11727, 11728, 11729, 11730, 11731, 11732, 11733, 11734]
EXPR_IDS = [9650]
LANCE_SENTINEL_ID = 9999999


def find_db(data_dir: Path) -> Path:
    db = data_dir / "transcriptions.db"
    if not db.exists():
        raise FileNotFoundError(f"Database not found: {db}")
    return db


def find_lancedb(data_dir: Path) -> Path:
    ldb = data_dir / "lancedb"
    if not ldb.exists():
        raise FileNotFoundError(f"LanceDB directory not found: {ldb}")
    return ldb


def check_preconditions(conn: sqlite3.Connection) -> dict:
    """Verify expected rows exist before touching anything. Returns counts dict."""
    placeholders = ",".join("?" * len(TX_IDS))
    tx_count = conn.execute(
        f"SELECT COUNT(*) FROM transcriptions WHERE id IN ({placeholders}) AND audio_file_id IS NULL",
        TX_IDS,
    ).fetchone()[0]

    seg_placeholders = ",".join("?" * len(SEG_IDS))
    seg_count = conn.execute(
        f"SELECT COUNT(*) FROM segments WHERE id IN ({seg_placeholders})",
        SEG_IDS,
    ).fetchone()[0]

    expr_placeholders = ",".join("?" * len(EXPR_IDS))
    expr_count = conn.execute(
        f"SELECT COUNT(*) FROM expressions WHERE id IN ({expr_placeholders})",
        EXPR_IDS,
    ).fetchone()[0]

    # Sanity: confirm none of these transcriptions have a real audio_file_id
    # (i.e. we're not accidentally targeting real data)
    real_tx = conn.execute(
        f"SELECT COUNT(*) FROM transcriptions WHERE id IN ({placeholders}) AND audio_file_id IS NOT NULL",
        TX_IDS,
    ).fetchone()[0]
    if real_tx > 0:
        raise RuntimeError(
            f"SAFETY ABORT: {real_tx} of the target transcription IDs have a non-NULL "
            f"audio_file_id. These look like real transcriptions, not test fixtures. "
            f"Refusing to delete."
        )

    return {"transcriptions": tx_count, "segments": seg_count, "expressions": expr_count}


def cleanup_sqlite(conn: sqlite3.Connection, dry_run: bool) -> dict:
    """Delete test fixture rows from SQLite in FK-safe order."""
    placeholders_tx = ",".join("?" * len(TX_IDS))
    placeholders_seg = ",".join("?" * len(SEG_IDS))
    placeholders_expr = ",".join("?" * len(EXPR_IDS))

    # Must delete expressions and segments before transcriptions (FK constraints)
    counts = {}

    if dry_run:
        counts["expressions_would_delete"] = conn.execute(
            f"SELECT COUNT(*) FROM expressions WHERE id IN ({placeholders_expr})", EXPR_IDS
        ).fetchone()[0]
        counts["segments_would_delete"] = conn.execute(
            f"SELECT COUNT(*) FROM segments WHERE id IN ({placeholders_seg})", SEG_IDS
        ).fetchone()[0]
        counts["transcriptions_would_delete"] = conn.execute(
            f"SELECT COUNT(*) FROM transcriptions WHERE id IN ({placeholders_tx})", TX_IDS
        ).fetchone()[0]
    else:
        conn.execute(
            f"DELETE FROM expressions WHERE id IN ({placeholders_expr})", EXPR_IDS
        )
        counts["expressions_deleted"] = conn.execute("SELECT changes()").fetchone()[0]

        conn.execute(
            f"DELETE FROM segments WHERE id IN ({placeholders_seg})", SEG_IDS
        )
        counts["segments_deleted"] = conn.execute("SELECT changes()").fetchone()[0]

        conn.execute(
            f"DELETE FROM transcriptions WHERE id IN ({placeholders_tx})", TX_IDS
        )
        counts["transcriptions_deleted"] = conn.execute("SELECT changes()").fetchone()[0]

        conn.commit()

    return counts


def cleanup_lancedb(lancedb_path: Path, dry_run: bool) -> dict:
    """Delete the sentinel row from LanceDB expressions table."""
    try:
        import lancedb
    except ImportError:
        print("  WARNING: lancedb not importable — skipping LanceDB sentinel cleanup.")
        return {"lancedb_skipped": True}

    db = lancedb.connect(str(lancedb_path))
    if "expressions" not in db.table_names():
        return {"sentinel_found": False}

    table = db.open_table("expressions")
    rows = table.search().where(f"expression_id = {LANCE_SENTINEL_ID}").to_list()

    if not rows:
        return {"sentinel_found": False}

    if dry_run:
        return {"sentinel_would_delete": True, "sentinel_content": rows[0].get("content")}

    table.delete(f"expression_id = {LANCE_SENTINEL_ID}")
    return {"sentinel_deleted": True, "sentinel_content": rows[0].get("content")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Show what would be deleted without making changes.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data",
        help="Path to the data directory (default: ../data relative to this script).",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    print(f"Data directory: {data_dir}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE'}")
    print()

    try:
        db_path = find_db(data_dir)
        lancedb_path = find_lancedb(data_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")

    # --- Precondition check ---
    print("Checking preconditions...")
    try:
        found = check_preconditions(conn)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        conn.close()
        sys.exit(1)

    print(f"  Found {found['transcriptions']}/{len(TX_IDS)} target transcriptions (audio_file_id=NULL)")
    print(f"  Found {found['segments']}/{len(SEG_IDS)} target segments")
    print(f"  Found {found['expressions']}/{len(EXPR_IDS)} target expressions")

    if found["transcriptions"] == 0 and found["segments"] == 0 and found["expressions"] == 0:
        print()
        print("Nothing to clean up — all target rows are already gone. Exiting.")
        conn.close()
        sys.exit(0)

    print()

    # --- SQLite cleanup ---
    print("SQLite cleanup (FK-safe order: expressions → segments → transcriptions):")
    sqlite_result = cleanup_sqlite(conn, args.dry_run)
    for k, v in sqlite_result.items():
        print(f"  {k}: {v}")

    # --- LanceDB sentinel cleanup ---
    print()
    print("LanceDB sentinel cleanup (expression_id=9999999):")
    lance_result = cleanup_lancedb(lancedb_path, args.dry_run)
    for k, v in lance_result.items():
        print(f"  {k}: {v}")

    conn.close()

    print()
    if args.dry_run:
        print("DRY RUN complete — no changes made. Re-run without --dry-run to apply.")
    else:
        print("Cleanup complete.")
        print()
        print("Next steps:")
        print("  1. Restart the daemon — the 17 stuck segments are now gone.")
        print("  2. Run: python scripts/cleanup_test_fixtures.py --dry-run")
        print("     to confirm idempotency (should report 'Nothing to clean up').")


if __name__ == "__main__":
    main()
