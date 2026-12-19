"""Purge test search sessions and test chat conversations from production SQLite and LanceDB."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

from audiobench.core.settings import get_settings
from audiobench.memory.memory_store import MemoryStore


def main() -> None:
    settings = get_settings()
    db_path = Path(settings.database_url.replace("sqlite:///", ""))
    backup_path = db_path.with_suffix(".db.bak_sessions")

    print(f"Database path: {db_path}")
    if not db_path.exists():
        print("Database not found!")
        return

    # 1. Create a safe backup copy
    shutil.copy2(db_path, backup_path)
    print(f"Created backup at {backup_path}")

    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.execute("PRAGMA foreign_keys=OFF")  # manage manual ordered deletion
    cursor = conn.cursor()

    # 2. Find test search sessions (IDs >= 27 or title = 'test')
    cursor.execute("SELECT id FROM search_sessions WHERE id >= 27 OR title = 'test'")
    test_session_ids = [row[0] for row in cursor.fetchall()]
    print(f"Found {len(test_session_ids)} test search sessions to remove: {test_session_ids[:10]}...")

    if test_session_ids:
        placeholders = ",".join("?" for _ in test_session_ids)
        # Find query IDs
        cursor.execute(
            f"SELECT id FROM search_queries WHERE session_id IN ({placeholders})",
            test_session_ids,
        )
        test_query_ids = [row[0] for row in cursor.fetchall()]
        print(f"Found {len(test_query_ids)} test search queries to remove.")

        if test_query_ids:
            q_placeholders = ",".join("?" for _ in test_query_ids)
            cursor.execute(
                f"DELETE FROM search_query_fragments WHERE query_id IN ({q_placeholders})",
                test_query_ids,
            )
            deleted_fragments = cursor.rowcount
            print(f"Deleted {deleted_fragments} test query fragments.")

            cursor.execute(
                f"DELETE FROM search_queries WHERE id IN ({q_placeholders})",
                test_query_ids,
            )
            deleted_queries = cursor.rowcount
            print(f"Deleted {deleted_queries} test search queries.")

        cursor.execute(
            f"DELETE FROM search_sessions WHERE id IN ({placeholders})",
            test_session_ids,
        )
        deleted_sessions = cursor.rowcount
        print(f"Deleted {deleted_sessions} test search sessions.")

    # 3. Find test expressions in SQLite
    cursor.execute(
        "SELECT id FROM expressions WHERE session_type = 'memory_search' AND session_id >= 27"
    )
    test_expr_ids = [row[0] for row in cursor.fetchall()]
    print(f"Found {len(test_expr_ids)} test expressions in SQLite: {test_expr_ids[:10]}...")

    if test_expr_ids:
        expr_placeholders = ",".join("?" for _ in test_expr_ids)
        cursor.execute(
            f"DELETE FROM expression_relations WHERE from_expression_id IN ({expr_placeholders}) OR to_expression_id IN ({expr_placeholders})",
            test_expr_ids + test_expr_ids,
        )
        deleted_edges = cursor.rowcount
        print(f"Deleted {deleted_edges} test expression relations.")

        cursor.execute(
            f"DELETE FROM expression_segment_map WHERE expression_id IN ({expr_placeholders})",
            test_expr_ids,
        )
        deleted_seg_maps = cursor.rowcount
        print(f"Deleted {deleted_seg_maps} test expression segment mappings.")

        cursor.execute(
            f"DELETE FROM expressions WHERE id IN ({expr_placeholders})",
            test_expr_ids,
        )
        deleted_exprs = cursor.rowcount
        print(f"Deleted {deleted_exprs} test expressions from SQLite.")

        # 4. Remove from LanceDB
        try:
            store = MemoryStore()
            store.delete_batch(test_expr_ids)
            print(f"Successfully deleted {len(test_expr_ids)} expressions from LanceDB.")
        except Exception as e:
            print(f"Warning deleting from LanceDB: {e}")

    # 5. Clean test chat conversations (where title in ('Search: test', 'Search: bike incident') and message_count = 0)
    cursor.execute(
        "SELECT id FROM chat_conversations WHERE title IN ('Search: test', 'Search: bike incident', '\U0001f50d Search: test', '\U0001f50d Search: bike incident') AND message_count = 0"
    )
    test_chat_ids = [row[0] for row in cursor.fetchall()]
    print(f"Found {len(test_chat_ids)} test chat conversations to remove: {test_chat_ids[:10]}...")

    if test_chat_ids:
        chat_placeholders = ",".join("?" for _ in test_chat_ids)
        cursor.execute(
            f"DELETE FROM chat_messages WHERE conversation_id IN ({chat_placeholders})",
            test_chat_ids,
        )
        deleted_msgs = cursor.rowcount
        print(f"Deleted {deleted_msgs} orphaned chat messages.")

        cursor.execute(
            f"DELETE FROM chat_conversations WHERE id IN ({chat_placeholders})",
            test_chat_ids,
        )
        deleted_chats = cursor.rowcount
        print(f"Deleted {deleted_chats} test chat conversations.")

    conn.commit()
    conn.execute("PRAGMA foreign_keys=ON")

    # Verify counts
    cursor.execute("SELECT COUNT(*) FROM search_sessions")
    remaining_sessions = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM chat_conversations")
    remaining_chats = cursor.fetchone()[0]
    conn.close()

    print("\n--- Cleanup Summary ---")
    print(f"Remaining legitimate search sessions: {remaining_sessions} (IDs 1-26 expected)")
    print(f"Remaining legitimate chat conversations: {remaining_chats}")


if __name__ == "__main__":
    main()
