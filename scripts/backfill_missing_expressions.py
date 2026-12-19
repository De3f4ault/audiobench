#!/usr/bin/env python3
"""One-shot backfill: re-embed the ~1,944 expressions that exist in SQLite but not LanceDB.

Background
----------
A race condition between batch_write_nodes()'s non-atomic delete()+add() and a
concurrent optimize() background thread permanently removed expression rows from
LanceDB across multiple optimize() cycles. Forensic analysis confirmed:

  - SQLite audio_transcript expressions: ~12,115
  - LanceDB unique IDs: ~10,217
  - Gap: ~1,944 IDs permanently missing from LanceDB

The race condition is fixed (batch_write_nodes now uses merge_insert, a single
atomic LanceDB transaction). This script repairs the *existing* damage.

Resume behaviour
----------------
Fully resumable by construction: gap detection re-snapshots LanceDB on every run,
so IDs successfully written in a previous run are no longer in the gap and are
silently skipped. Re-run after any crash — no state file needed.

Verification design
-------------------
Per-batch:  MergeResult check — confirms all rows in the batch were accepted.
            This is sufficient here because each batch is a disjoint, known-ID
            slice of missing_ids with no concurrent writer. A count match
            (num_inserted + num_updated == len(batch)) literally means "every
            record in this batch was accepted by LanceDB", since the records
            themselves carry the specific IDs we asked for. This is NOT the same
            as a count-only check against a shared table where other writers could
            compensate for lost IDs — the no-concurrent-writer constraint makes
            count == ID correctness here.

Final:      Full ID-set diff (before-ids vs after-ids) — the authoritative
            "did this fully succeed" check. This is the one that matters for
            data integrity. One table scan at the end, not one per batch.

Batch size
----------
Default 128. Safe because we explicitly pass batch_size=32 to the engine.
sentence-transformers internally chunks the 128 items into 4 safe sub-batches
of 32 for the PyTorch forward pass. This prevents CPU OOMs from padding 128
items to the longest sequence at once, while still allowing us to write to
LanceDB in fewer, larger transactions of 128 rows.

Usage
-----
    python scripts/backfill_missing_expressions.py [--dry-run] [--batch-size N]
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

import pyarrow as pa

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def snapshot_lance_ids(table) -> set[int]:
    """Full table scan — expensive. Only call this at start and end."""
    return set(int(x) for x in table.to_arrow()["expression_id"].to_pylist())


def get_missing_expression_ids(conn, lance_ids: set[int]) -> list[int]:
    """Return expression IDs in SQLite (audio_transcript) that are absent from LanceDB."""
    rows = conn.execute(
        "SELECT id FROM expressions WHERE source_type='audio_transcript'"
    ).fetchall()
    return sorted({r[0] for r in rows} - lance_ids)


def load_all_expression_data(conn, ids: list[int]) -> dict[int, dict]:
    """Fetch all missing expression records from SQLite in one query.

    Returns a dict keyed by expression_id so batches can be sliced from it
    without repeated SQLite round-trips.
    """
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"""
        SELECT e.id, e.content, e.source_type, e.source_id,
               t.audio_file_id, t.language, t.language_probability,
               af.file_path, e.work_id
        FROM expressions e
        LEFT JOIN transcriptions t ON e.source_id = t.id
            AND e.source_type = 'audio_transcript'
        LEFT JOIN audio_files af ON t.audio_file_id = af.id
        WHERE e.id IN ({placeholders})
        """,
        ids,
    ).fetchall()
    result = {}
    for r in rows:
        if not r[1]:  # skip NULL content (shouldn't occur, but be safe)
            continue
        result[r[0]] = {
            "expression_id": r[0],
            "content": r[1],
            "source_type": r[2],
            "source_id": r[3],
            "audio_file_id": r[4],
            "original_language": r[5],
            "confidence": r[6],
            "work_id": r[8],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true", help="Report gap without writing.")
    parser.add_argument(
        "--batch-size", type=int, default=128,
        help=(
            "Expressions per LanceDB write batch (default: 128). "
            "embed_batch_for_storage internally sub-batches at 64 for the model, "
            "so this controls write granularity, not encode batch size."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to the data directory (default: ./data).",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    db_path = data_dir / "transcriptions.db"
    lancedb_path = data_dir / "lancedb"

    if not db_path.exists():
        print(f"ERROR: SQLite database not found: {db_path}", file=sys.stderr)
        sys.exit(1)
    if not lancedb_path.exists():
        print(f"ERROR: LanceDB directory not found: {lancedb_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Data directory: {data_dir}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE'}")
    print(f"Batch size: {args.batch_size}")
    print()

    import sqlite3
    import lancedb as ldb

    conn = sqlite3.connect(str(db_path))
    db = ldb.connect(str(lancedb_path))

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        tables = db.table_names()

    if "expressions" not in tables:
        print("ERROR: 'expressions' table not found in LanceDB.", file=sys.stderr)
        conn.close()
        sys.exit(1)

    table = db.open_table("expressions")
    table_schema = table.schema  # fetch once; reused for every pa.Table.from_pylist call

    # --- Measure the gap (table scan #1 of 2) ---
    print("Loading LanceDB expression IDs  [table scan 1/2]...")
    t0 = time.perf_counter()
    lance_ids_before = snapshot_lance_ids(table)
    print(f"  {len(lance_ids_before)} IDs in LanceDB ({time.perf_counter()-t0:.1f}s)")

    print("Finding missing IDs from SQLite...")
    missing_ids = get_missing_expression_ids(conn, lance_ids_before)
    print(f"  {len(missing_ids)} expression(s) in SQLite but NOT in LanceDB")

    if not missing_ids:
        print()
        print("No gap found — LanceDB is already complete. Nothing to backfill.")
        conn.close()
        sys.exit(0)

    print(f"  Sample: {missing_ids[:10]}{'...' if len(missing_ids) > 10 else ''}")

    if args.dry_run:
        print()
        print(f"DRY RUN: would backfill {len(missing_ids)} expressions. Re-run without --dry-run to apply.")
        conn.close()
        sys.exit(0)

    # --- Load all SQLite data in one query (avoids N per-batch round-trips) ---
    print()
    print(f"Fetching {len(missing_ids)} records from SQLite in one query...")
    t_fetch = time.perf_counter()
    all_data = load_all_expression_data(conn, missing_ids)
    conn.close()
    skipped_null = len(missing_ids) - len(all_data)
    print(f"  {len(all_data)} records loaded ({time.perf_counter()-t_fetch:.1f}s)"
          + (f", {skipped_null} skipped (NULL content)" if skipped_null else ""))

    ordered_nodes = [all_data[eid] for eid in missing_ids if eid in all_data]

    # --- Load embedding engine ---
    print()
    print("Initializing embedding engine...")
    from audiobench.memory.embedding_engine import EmbeddingEngine
    engine = EmbeddingEngine()

    # --- Process in batches ---
    BATCH = args.batch_size
    batches = [ordered_nodes[i:i+BATCH] for i in range(0, len(ordered_nodes), BATCH)]
    total_written = 0
    merge_warnings = 0

    print(f"Writing {len(ordered_nodes)} expressions in {len(batches)} batches of {BATCH}...")
    print()

    for batch_num, nodes in enumerate(batches, 1):
        t_batch = time.perf_counter()

        texts = [n["content"] for n in nodes]
        # Memory safety: pass batch_size=32 to the engine. sentence-transformers will
        # internally chunk the 128 texts into 4 sub-batches of 32 for PyTorch forward
        # passes. This prevents CPU OOMs from padding 128 items to the longest sequence
        # at once, while still allowing us to write to LanceDB in chunks of 128.
        vectors = engine.embed_batch_for_storage(texts, batch_size=32)

        now_str = datetime.datetime.now(datetime.UTC).isoformat()
        records = [
            {
                "expression_id": n["expression_id"],
                "vector": v,
                "content": n["content"],
                "embedding_model_version": "nomic-embed-text-v1.5",
                "embedded_at": now_str,
                "source_type": n["source_type"],
                "speaker": None,
                "audio_file_id": n.get("audio_file_id"),
                "confidence": n.get("confidence"),
                "original_language": n.get("original_language"),
                "work_id": n.get("work_id"),
            }
            for n, v in zip(nodes, vectors)
        ]

        # IMPORTANT: schema=table_schema required — pa.Table.from_pylist produces
        # nullable=True by default; the LanceModel table has nullable=False for
        # expression_id, content, source_type. LanceDB rejects mismatched nullability.
        data = pa.Table.from_pylist(records, schema=table_schema)
        result = (
            table.merge_insert("expression_id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(data)
        )

        # Per-batch verification: MergeResult count check.
        # This confirms all rows in this batch were accepted by LanceDB.
        # A count match (num_inserted + num_updated == len(batch)) is sufficient
        # here — NOT because counts are always reliable (they aren't when there's
        # a concurrent writer that could compensate for lost IDs), but because:
        #   1. The daemon is down — there is no concurrent writer.
        #   2. Each batch is a disjoint slice of known IDs that we constructed.
        #      LanceDB cannot write the "wrong" IDs for records we submitted;
        #      it either accepted our records or it didn't.
        # The authoritative ID-set check is the final scan at the end.
        accepted = result.num_inserted_rows + result.num_updated_rows
        if accepted != len(records):
            print(
                f"  WARNING batch {batch_num}/{len(batches)}: "
                f"submitted {len(records)}, but MergeResult accepted only {accepted} "
                f"(inserted={result.num_inserted_rows}, updated={result.num_updated_rows}). "
                f"IDs: {[n['expression_id'] for n in nodes[:5]]}..."
            )
            merge_warnings += 1
        else:
            total_written += len(records)

        elapsed = time.perf_counter() - t_batch
        batch_ids_sample = [n["expression_id"] for n in nodes[:3]]
        print(
            f"  Batch {batch_num:>2}/{len(batches)}: "
            f"{len(records)} records, "
            f"inserted={result.num_inserted_rows} updated={result.num_updated_rows}, "
            f"elapsed {elapsed:.1f}s  "
            f"(IDs {batch_ids_sample[0]}–{nodes[-1]['expression_id']})"
        )

        # ── Critical Memory Release ──
        # PyTorch CPU embeddings cause heavy glibc arena fragmentation/hoarding.
        # Without this, the loop will consume all 16GB of RAM and be SIGKILL'd.
        del vectors
        del records
        del data
        import gc, ctypes
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6", use_errno=True).malloc_trim(0)
        except OSError:
            pass

    # --- Final authoritative verification (table scan #2 of 2) ---
    print()
    print("Final verification  [table scan 2/2]...")
    t_final = time.perf_counter()
    lance_ids_after = snapshot_lance_ids(table)
    remaining_missing = set(missing_ids) - lance_ids_after
    gained = lance_ids_after - lance_ids_before - set(missing_ids)
    scan_elapsed = time.perf_counter() - t_final

    print(f"  Scan complete ({scan_elapsed:.1f}s)")
    print(f"  LanceDB before: {len(lance_ids_before)} IDs")
    print(f"  LanceDB after:  {len(lance_ids_after)} IDs")
    print(f"  Target gap:     {len(missing_ids)} IDs")
    print(f"  Still missing:  {len(remaining_missing)} IDs")

    if gained:
        print(f"  NOTE: {len(gained)} unexpected IDs appeared (concurrent write from another process?)")

    print()
    if merge_warnings:
        print(f"  [!] {merge_warnings} batch(es) had MergeResult count mismatches — inspect warnings above.")

    if remaining_missing:
        print(f"  ✗ {len(remaining_missing)} IDs still missing after backfill: {sorted(remaining_missing)[:10]}")
        print("    Re-run the script — gap detection will target only the remaining IDs.")
        sys.exit(1)
    else:
        print(f"  ✓ All {len(missing_ids)} missing IDs are now present in LanceDB.")
        print()
        print("Next steps:")
        print("  1. Restart the daemon.")
        print("  2. Watch startup log: UnindexedExpressionRecovery should report 0 missing.")
        print("  3. Confirm no dedup log spam (DEBUG Deduplicated expression #N).")


if __name__ == "__main__":
    main()
