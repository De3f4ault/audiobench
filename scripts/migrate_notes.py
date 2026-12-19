import sqlite3
import os

DB_PATH = "data/transcriptions.db"

def migrate():
    print(f"Connecting to {DB_PATH}...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    print("Dropping old notes table...")
    cursor.execute("DROP TABLE IF EXISTS notes;")

    print("Creating note_collections table...")
    cursor.execute("""
    CREATE TABLE note_collections (
        id            INTEGER PRIMARY KEY,
        title         TEXT NOT NULL,
        audio_file_id INTEGER REFERENCES audio_files(id) ON DELETE SET NULL,
        expression_id INTEGER REFERENCES expressions(id) ON DELETE SET NULL,
        created_at    DATETIME DEFAULT CURRENT_TIMESTAMP,
        updated_at    DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    """)

    print("Creating note_captures table...")
    cursor.execute("""
    CREATE TABLE note_captures (
        id            INTEGER PRIMARY KEY,
        collection_id INTEGER NOT NULL REFERENCES note_collections(id) ON DELETE CASCADE,
        expression_id INTEGER REFERENCES expressions(id) ON DELETE SET NULL,
        segment_id    INTEGER REFERENCES segments(id) ON DELETE SET NULL,
        body          TEXT NOT NULL,
        created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    """)

    print("Creating indices...")
    cursor.execute("CREATE INDEX idx_note_captures_segment ON note_captures(segment_id);")
    cursor.execute("CREATE INDEX idx_note_captures_collection ON note_captures(collection_id);")
    cursor.execute("CREATE INDEX idx_note_captures_expression ON note_captures(expression_id);")

    conn.commit()
    conn.close()
    print("Migration complete.")

if __name__ == "__main__":
    # Ensure run from project root
    if not os.path.exists(DB_PATH):
        print(f"Error: {DB_PATH} not found. Are you running from the project root?")
        exit(1)
    migrate()
