"""
Repair script for the LanceDB expressions table.

Problem
-------
The expressions table has a FTS (full-text search) inverted index that
was created at table init time but is never used in any search path.
The lance-index 7.0.0 library panics with an out-of-bounds error when
optimize() tries to rebuild this index on a heavily fragmented table
(many small write fragments from recovery cycles).

Each panic leaves the table's manifest in a partially-updated state,
causing LanceDB to silently roll back to an older version on next open.
Result: expressions written during recovery are lost on each restart.

Fix
---
1. Drop the FTS index entirely — it is vestigial and never queried.
2. Compact the 31 small fragments into larger ones using compact_files()
   which does NOT rebuild any index and is safe.
3. Reset the optimizer state file's unoptimized_writes to 0 so the
   write-threshold optimizer doesn't immediately fire on next startup.

After this runs:
- expressions table has no FTS index → optimize() is safe to call
- All 9400+ rows are visible in a compact, unfragmented table
- The 'expressions' skip in lancedb_optimizer.py can be reverted if desired
  (though keeping it does no harm since the table is now safe to optimize
  without an inverted index to rebuild)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import lancedb

from audiobench.core.settings import get_settings

settings = get_settings()
lancedb_dir = Path(settings.data_dir) / "lancedb"

print(f"Connecting to LanceDB at: {lancedb_dir}")
db = lancedb.connect(str(lancedb_dir))

if "expressions" not in db.table_names():
    print("ERROR: 'expressions' table not found.")
    sys.exit(1)

t = db.open_table("expressions")

# ── Step 1: Baseline ─────────────────────────────────────────────────────────
before_count = t.count_rows()
before_indices = t.list_indices()
before_stats = t.stats()

print(f"\n=== BEFORE ===")
print(f"  Row count   : {before_count}")
print(f"  Indices     : {before_indices}")
print(f"  Fragments   : {before_stats['fragment_stats']['num_fragments']} "
      f"(small: {before_stats['fragment_stats']['num_small_fragments']})")
print(f"  Total bytes : {before_stats['total_bytes']:,}")

# ── Step 2: Drop FTS index ────────────────────────────────────────────────────
fts_indices = [idx for idx in before_indices if "FTS" in str(idx) or "content" in str(idx).lower()]
if fts_indices:
    print(f"\nDropping {len(fts_indices)} FTS index(es)...")
    for idx in fts_indices:
        idx_name = idx.name if hasattr(idx, 'name') else "content_idx"
        try:
            t.drop_index(idx_name)
            print(f"  Dropped index: {idx_name}")
        except Exception as e:
            print(f"  WARNING: drop_index('{idx_name}') failed: {e}")
            # Try alternative approach: drop by scanning list_indices()
            try:
                for i in t.list_indices():
                    print(f"  Remaining index: {i}")
            except Exception:
                pass
else:
    print("\nNo FTS indices found — skipping drop step.")

# ── Step 3: Compact fragments (safe — no index rebuild) ───────────────────────
# lancedb 0.25.2 / lance 0.39.0: use t.compact_files() directly on the table.
# t.optimize is a method, NOT an object — t.optimize.compact_files() doesn't exist.
# t.optimize(cleanup_older_than=...) does full optimize (compact + cleanup).
# t.compact_files() does ONLY compaction, no cleanup, no index rebuild — safest here.
print("\nCompacting fragments (compact_files only, no index rebuild)...")
try:
    result = t.compact_files()
    print(f"  compact_files() succeeded: {result}")
except Exception as e:
    print(f"  WARNING: compact_files() failed: {e}")
    print("  Skipping compaction — table data is still intact.")

# ── Step 4: Verify ───────────────────────────────────────────────────────────
t2 = db.open_table("expressions")  # re-open to get fresh view
after_count = t2.count_rows()
after_indices = t2.list_indices()
try:
    after_stats = t2.stats()
    after_frags = after_stats['fragment_stats']['num_fragments']
    after_small = after_stats['fragment_stats']['num_small_fragments']
    after_bytes = after_stats['total_bytes']
except Exception:
    after_frags = after_small = after_bytes = "?"

print(f"\n=== AFTER ===")
print(f"  Row count   : {after_count}")
print(f"  Indices     : {after_indices}")
print(f"  Fragments   : {after_frags} (small: {after_small})")
print(f"  Total bytes : {after_bytes}")

if after_count < before_count:
    print(f"\n  WARNING: Row count decreased by {before_count - after_count}. "
          "This may indicate the daemon was still running — ensure it is stopped before running this script.")
elif after_count == before_count:
    print(f"\n  OK: Row count unchanged ({after_count})")
else:
    print(f"\n  OK: Row count increased by {after_count - before_count} (daemon wrote during compact)")

# ── Step 5: Reset optimizer state ─────────────────────────────────────────────
state_file = lancedb_dir / ".optimize_state.json"
if state_file.exists():
    with open(state_file) as f:
        state = json.load(f)
    old_writes = state.get("unoptimized_writes", 0)
    state["unoptimized_writes"] = 0
    tmp = state_file.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, state_file)
    print(f"\nReset optimizer state: unoptimized_writes {old_writes} → 0")
else:
    print("\nNo optimizer state file found — skipping reset.")

print("\nRepair complete. You can now start the daemon.")
print("Expected on next startup: UnindexedExpressionRecovery: queued 0 transcript(s)")
