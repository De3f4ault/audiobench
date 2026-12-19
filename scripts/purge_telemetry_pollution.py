#!/usr/bin/env python3
"""scripts/purge_telemetry_pollution.py

Safely purges telemetry vector pollution from SQLite and LanceDB:
1. Verifies that no foreign keys or relations depend on 'graph_edge_event' or 'potential_relation'.
2. Gracefully stops the background daemon (if running) to prevent database lock contention.
3. Creates full timestamped backups of:
   - data/transcriptions.db
   - data/lancedb/
4. Deletes from SQLite expressions:
   - source_type = 'graph_edge_event' (7,512 rows)
   - source_type = 'potential_relation' (90 rows)
   (daemon_calibration is preserved in SQLite for pattern_detector/timing_model stats)
5. Deletes from LanceDB expressions:
   - source_type = 'graph_edge_event'
   - source_type = 'potential_relation'
   - source_type = 'daemon_calibration'
6. Compacts and cleans up LanceDB tables to reclaim disk space.
7. Displays before-and-after verification tallies.
"""

from __future__ import annotations

import argparse
import datetime
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


def is_daemon_running() -> list[int]:
    """Return PIDs of any running audiobench daemon processes."""
    pids = []
    try:
        out = subprocess.check_output(["pgrep", "-f", "audiobench.*daemon"], text=True)
        for line in out.strip().splitlines():
            try:
                pid = int(line.strip())
                if pid != os.getpid():
                    pids.append(pid)
            except ValueError:
                pass
    except subprocess.CalledProcessError:
        pass
    return pids


def stop_daemon(pids: list[int]) -> None:
    """Attempt graceful shutdown of daemon."""
    print(f"Stopping running daemon process(es): {pids}...")
    try:
        subprocess.run(["audiobench", "daemon", "stop"], check=False, timeout=10)
    except Exception as e:
        print(f"  Note: 'audiobench daemon stop' invocation failed: {e}")

    # Wait up to 10 seconds for processes to exit
    deadline = time.time() + 10
    while time.time() < deadline:
        running = is_daemon_running()
        if not running:
            print("Daemon stopped successfully.")
            return
        time.sleep(1)

    # Force kill if still lingering
    running = is_daemon_running()
    if running:
        print(f"Daemon still running (PIDs {running}), sending SIGTERM/SIGKILL...")
        for p in running:
            try:
                os.kill(p, 15)  # SIGTERM
            except OSError:
                pass
        time.sleep(2)
        for p in is_daemon_running():
            try:
                os.kill(p, 9)  # SIGKILL
            except OSError:
                pass
        time.sleep(1)


def create_backups(base_dir: Path, timestamp: str) -> tuple[Path, Path]:
    sqlite_path = base_dir / "data" / "transcriptions.db"
    lancedb_dir = base_dir / "data" / "lancedb"

    sqlite_backup = base_dir / "data" / f"transcriptions.db.bak_{timestamp}"
    lancedb_backup = base_dir / "data" / f"lancedb_bak_{timestamp}"

    print("\n--- Step: Creating Backups ---")
    print(f"Backing up SQLite database: {sqlite_path} -> {sqlite_backup}")
    shutil.copy2(sqlite_path, sqlite_backup)
    print(f"  Backup created ({sqlite_backup.stat().st_size / (1024*1024):.1f} MB)")

    print(f"Backing up LanceDB directory: {lancedb_dir} -> {lancedb_backup}")
    shutil.copytree(lancedb_dir, lancedb_backup)
    print("  LanceDB backup completed.")

    return sqlite_backup, lancedb_backup


def get_sqlite_stats(sqlite_path: Path) -> dict[str, int]:
    con = sqlite3.connect(sqlite_path)
    cur = con.cursor()
    counts = dict(
        cur.execute(
            "SELECT source_type, COUNT(*) FROM expressions GROUP BY source_type ORDER BY COUNT(*) DESC"
        ).fetchall()
    )
    con.close()
    return counts


def get_lancedb_stats(lancedb_dir: Path) -> dict[str, int]:
    import lancedb
    db = lancedb.connect(str(lancedb_dir))
    tbl = db.open_table("expressions")
    arr = tbl.search().select(["source_type"]).to_arrow()
    types = arr["source_type"].to_pylist()
    return dict(Counter(types).most_common())


def verify_integrity(sqlite_path: Path) -> None:
    """Verify that no relations, segments, or foreign keys reference the target rows."""
    print("\n--- Step: Integrity Verification ---")
    con = sqlite3.connect(sqlite_path)
    cur = con.cursor()

    target_types = ("graph_edge_event", "potential_relation")
    q = f"SELECT id FROM expressions WHERE source_type IN ({','.join('?' for _ in target_types)})"
    target_ids = [r[0] for r in cur.execute(q, target_types).fetchall()]
    print(f"Found {len(target_ids)} target expressions to purge from SQLite.")

    # Check expression_relations
    cur.execute(
        f"""
        SELECT COUNT(*) FROM expression_relations
        WHERE from_expression_id IN ({q}) OR to_expression_id IN ({q})
        """,
        target_types + target_types
    )
    rel_refs = cur.fetchone()[0]
    print(f"References in expression_relations: {rel_refs}")
    if rel_refs > 0:
        con.close()
        raise RuntimeError(f"Integrity check failed: {rel_refs} relations point to target expressions!")

    # Check expression_segment_map
    cur.execute(
        f"SELECT COUNT(*) FROM expression_segment_map WHERE expression_id IN ({q})",
        target_types
    )
    seg_refs = cur.fetchone()[0]
    print(f"References in expression_segment_map: {seg_refs}")
    if seg_refs > 0:
        con.close()
        raise RuntimeError(f"Integrity check failed: {seg_refs} segment map rows point to target expressions!")

    con.close()
    print("Integrity verification passed: 0 dependent records found.")


def purge_sqlite(sqlite_path: Path) -> int:
    print("\n--- Step: Purging SQLite Records ---")
    con = sqlite3.connect(sqlite_path)
    cur = con.cursor()

    cur.execute("SELECT COUNT(*) FROM expressions WHERE source_type IN ('graph_edge_event', 'potential_relation')")
    count_before = cur.fetchone()[0]

    cur.execute("DELETE FROM expressions WHERE source_type IN ('graph_edge_event', 'potential_relation')")
    deleted = cur.rowcount
    con.commit()

    print(f"Deleted {deleted} rows from SQLite expressions.")
    print("Running SQLite VACUUM to reclaim space...")
    con.execute("VACUUM")
    con.close()
    print("SQLite vacuum complete.")
    return deleted


def purge_lancedb(lancedb_dir: Path) -> int:
    print("\n--- Step: Purging LanceDB Vectors ---")
    import lancedb
    db = lancedb.connect(str(lancedb_dir))
    tbl = db.open_table("expressions")

    target_filter = "source_type IN ('graph_edge_event', 'potential_relation', 'daemon_calibration')"
    target_count = tbl.count_rows(target_filter)
    total_before = tbl.count_rows()
    print(f"LanceDB total rows before purge: {total_before}")
    print(f"Rows matching target filter ({target_filter}): {target_count}")

    print("Deleting target vectors...")
    tbl.delete(target_filter)

    total_after_delete = tbl.count_rows()
    print(f"LanceDB total rows immediately after delete: {total_after_delete}")

    print("Running table compaction (compact_files)...")
    compaction_res = tbl.compact_files()
    print(f"Compaction completed: {compaction_res}")

    print("Running cleanup_old_versions to reclaim deleted fragments...")
    cleanup_res = tbl.cleanup_old_versions(
        older_than=datetime.timedelta(seconds=0),
        delete_unverified=True,
    )
    print(f"Cleanup completed: {cleanup_res}")

    total_after_cleanup = tbl.count_rows()
    print(f"LanceDB final row count: {total_after_cleanup}")
    return target_count


def main():
    parser = argparse.ArgumentParser(description="Purge telemetry vector pollution from AudioBench databases.")
    parser.add_argument("--execute", action="store_true", help="Execute the purge (default is dry-run).")
    parser.add_argument("--skip-backup", action="store_true", help="Skip creating safety backups (not recommended).")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    sqlite_path = base_dir / "data" / "transcriptions.db"
    lancedb_dir = base_dir / "data" / "lancedb"

    print("=================================================================")
    print(" AudioBench Telemetry Pollution Purge")
    print(f" Base Directory: {base_dir}")
    print(f" Mode: {'EXECUTE' if args.execute else 'DRY RUN'}")
    print("=================================================================")

    # Initial Stats
    sqlite_stats_before = get_sqlite_stats(sqlite_path)
    print("\n[SQLite Expressions Breakdown - Current]")
    for stype, cnt in sqlite_stats_before.items():
        print(f"  {stype:25s}: {cnt:6d}")

    lancedb_stats_before = get_lancedb_stats(lancedb_dir)
    print("\n[LanceDB Expressions Breakdown - Current]")
    for stype, cnt in lancedb_stats_before.items():
        print(f"  {stype:25s}: {cnt:6d}")

    verify_integrity(sqlite_path)

    if not args.execute:
        print("\n[DRY RUN COMPLETE] No modifications were made.")
        print("To apply changes, run:")
        print("  python3 scripts/purge_telemetry_pollution.py --execute")
        return

    # Check daemon
    running_pids = is_daemon_running()
    if running_pids:
        stop_daemon(running_pids)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.skip_backup:
        create_backups(base_dir, timestamp)

    # Perform purges
    sqlite_deleted = purge_sqlite(sqlite_path)
    lancedb_deleted = purge_lancedb(lancedb_dir)

    # Final Stats
    sqlite_stats_after = get_sqlite_stats(sqlite_path)
    lancedb_stats_after = get_lancedb_stats(lancedb_dir)

    print("\n=================================================================")
    print(" PURGE COMPLETED SUCCESSFULLY")
    print("=================================================================")
    print(f"SQLite rows deleted: {sqlite_deleted}")
    print(f"LanceDB vectors deleted: {lancedb_deleted}")

    print("\n[SQLite Expressions Breakdown - After]")
    for stype, cnt in sqlite_stats_after.items():
        print(f"  {stype:25s}: {cnt:6d}")

    print("\n[LanceDB Expressions Breakdown - After]")
    for stype, cnt in lancedb_stats_after.items():
        print(f"  {stype:25s}: {cnt:6d}")

    print("\nVerification Checks:")
    assert "graph_edge_event" not in sqlite_stats_after, "graph_edge_event still present in SQLite!"
    assert "potential_relation" not in sqlite_stats_after, "potential_relation still present in SQLite!"
    assert "graph_edge_event" not in lancedb_stats_after, "graph_edge_event still present in LanceDB!"
    assert "potential_relation" not in lancedb_stats_after, "potential_relation still present in LanceDB!"
    assert "daemon_calibration" not in lancedb_stats_after, "daemon_calibration still present in LanceDB!"
    print("✓ All telemetry vector assertions passed! Vector store is clean.")


if __name__ == "__main__":
    main()
