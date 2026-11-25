"""Backfill text_fingerprint for all existing expressions.

Processes all 64k+ expressions in batches of 500 without locking the daemon.
Safe to run while the daemon is running — uses short transactions per batch.

Usage:
    python scripts/backfill_text_fingerprints.py [--batch-size 500] [--dry-run]

After completion, run the verification query below to confirm Psalm 103 duplicates
are caught before wiring fingerprint filtering into clique detection:

    SELECT e1.id, w1.title, e2.id, w2.title,
           e1.text_fingerprint = e2.text_fingerprint AS same_fingerprint
    FROM expression_relations er
    JOIN expressions e1 ON er.from_expression_id = e1.id
    JOIN expressions e2 ON er.to_expression_id = e2.id
    JOIN works w1 ON e1.work_id = w1.id
    JOIN works w2 ON e2.work_id = w2.id
    WHERE er.weight >= 0.90
      AND (w1.author LIKE '%Bible%' OR w1.author LIKE '%Repentant%' OR w1.author LIKE '%Breathe%')
    LIMIT 20;

Expected: same_fingerprint = 1 for all Psalm 103 pairs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from audiobench.core.settings import get_settings
from audiobench.memory.fingerprint import compute_minhash, MIN_FINGERPRINT_LENGTH


def run_backfill(batch_size: int = 500, dry_run: bool = False) -> None:
    import sqlite3

    db_url = get_settings().database_url
    if not db_url.startswith("sqlite:///"):
        print(f"ERROR: Expected sqlite:/// URL, got: {db_url}")
        sys.exit(1)

    db_path = db_url.replace("sqlite:///", "")
    con = sqlite3.connect(db_path)
    cur = con.cursor()

    cur.execute("SELECT COUNT(*) FROM expressions WHERE text_fingerprint IS NULL")
    total_null = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM expressions")
    total = cur.fetchone()[0]
    print(f"Expressions total: {total:,}  |  Needs fingerprint: {total_null:,}")

    if total_null == 0:
        print("All expressions already fingerprinted. Done.")
        con.close()
        return

    # Fetch IDs and content in batches, skip already-fingerprinted rows.
    offset = 0
    processed = 0
    fingerprinted = 0
    null_short = 0
    t0 = time.perf_counter()

    while True:
        cur.execute(
            "SELECT id, content FROM expressions WHERE text_fingerprint IS NULL LIMIT ?",
            (batch_size,),
        )
        rows = cur.fetchall()
        if not rows:
            break

        updates: list[tuple[str, int]] = []
        null_ids: list[int] = []

        for eid, content in rows:
            if not content or len(content.strip()) < MIN_FINGERPRINT_LENGTH:
                null_ids.append(eid)  # too short — stays NULL
                null_short += 1
                continue
            fp = compute_minhash(content)
            if fp:
                updates.append((fp, eid))
                fingerprinted += 1
            else:
                null_ids.append(eid)
                null_short += 1

        processed += len(rows)

        if not dry_run:
            if updates:
                cur.executemany(
                    "UPDATE expressions SET text_fingerprint = ? WHERE id = ?",
                    updates,
                )
            # Mark short/uncomputable rows with a sentinel so we don't re-visit them.
            # We use the string 'SHORT' rather than leaving NULL so this batch
            # doesn't get re-processed on every run. The clique filter treats
            # any non-matching value (including 'SHORT') as non-duplicate.
            if null_ids:
                placeholders = ",".join("?" * len(null_ids))
                cur.execute(
                    f"UPDATE expressions SET text_fingerprint = 'SHORT' WHERE id IN ({placeholders})",
                    null_ids,
                )
            con.commit()

        elapsed = time.perf_counter() - t0
        rate = processed / elapsed if elapsed > 0 else 0
        eta = (total_null - processed) / rate if rate > 0 else 0
        print(
            f"  [{processed:>6,}/{total_null:,}]  fingerprinted={fingerprinted:,}  "
            f"short/null={null_short:,}  {rate:.0f}/s  ETA {eta:.0f}s"
            + (" [DRY RUN]" if dry_run else ""),
            end="\r",
        )

    print()  # newline after \r progress
    elapsed = time.perf_counter() - t0
    print(
        f"\nDone in {elapsed:.1f}s — "
        f"{fingerprinted:,} expressions fingerprinted, "
        f"{null_short:,} too short (marked SHORT)."
    )

    if dry_run:
        print("[DRY RUN] No changes written.")
        con.rollback()

    con.close()

    if not dry_run:
        print("\n=== Verification query ===")
        print("Run this in sqlite3 to confirm Psalm 103 duplicates are caught:")
        print("""
    SELECT e1.id, w1.title, e2.id, w2.title,
           CASE WHEN e1.text_fingerprint = e2.text_fingerprint THEN 1 ELSE 0 END AS same_fingerprint
    FROM expression_relations er
    JOIN expressions e1 ON er.from_expression_id = e1.id
    JOIN expressions e2 ON er.to_expression_id = e2.id
    JOIN works w1 ON e1.work_id = w1.id
    JOIN works w2 ON e2.work_id = w2.id
    WHERE er.weight >= 0.90
      AND (w1.author LIKE '%Bible%' OR w1.author LIKE '%Repentant%' OR w1.author LIKE '%Breathe%')
    LIMIT 20;
        """)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill text_fingerprint for all expressions.")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--dry-run", action="store_true", help="Compute but do not write.")
    args = parser.parse_args()
    run_backfill(batch_size=args.batch_size, dry_run=args.dry_run)
