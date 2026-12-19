import sqlite3
import os

db_path = "data/transcriptions.db"
conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

# 1. Check for missing files on disk
cursor.execute("SELECT id, file_name, file_path FROM audio_files")
audio_files = cursor.fetchall()

missing_files_on_disk = []
for row in audio_files:
    if not os.path.exists(row["file_path"]):
        missing_files_on_disk.append(dict(row))

# 2. Check for audio files without transcripts, or empty transcripts
cursor.execute("""
    SELECT a.id, a.file_name, t.id as transcript_id, t.text
    FROM audio_files a
    LEFT JOIN transcriptions t ON a.id = t.audio_file_id
""")
rows = cursor.fetchall()

missing_transcripts = []
empty_transcripts = []

for row in rows:
    if row["transcript_id"] is None:
        missing_transcripts.append(row["file_name"])
    elif not row["text"] or len(row["text"].strip()) == 0:
        empty_transcripts.append(row["file_name"])

print(f"--- Missing Audio Files on Disk ({len(missing_files_on_disk)}) ---")
for f in missing_files_on_disk[:20]:
    print(f"- {f['file_name']} (Expected at: {f['file_path']})")
if len(missing_files_on_disk) > 20:
    print(f"... and {len(missing_files_on_disk)-20} more.")

print(f"\n--- Files with NO Transcription Record ({len(missing_transcripts)}) ---")
for f in missing_transcripts[:20]:
    print(f"- {f}")
if len(missing_transcripts) > 20:
    print(f"... and {len(missing_transcripts)-20} more.")

print(f"\n--- Files with EMPTY Transcription Text ({len(empty_transcripts)}) ---")
for f in empty_transcripts[:20]:
    print(f"- {f}")
if len(empty_transcripts) > 20:
    print(f"... and {len(empty_transcripts)-20} more.")

conn.close()
