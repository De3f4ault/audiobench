import json
import ast

with open('notebooks/transcriptions.ipynb') as f:
    nb = json.load(f)

# Update Cell 9 (markdown)
nb['cells'][9]['source'] = (
    "### Step 5: Batch Transcribe with Auto-Rescan and Automatic Download\n\n"
    "This script continuously processes all audio and video media files in `/content`:\n"
    "- **Continuous Queue**: Scans for files needing transcription. When the initial batch finishes, it rescans `/content` in case new files were uploaded while previous files were being transcribed.\n"
    "- **Automatic Packaging & Download**: Once all queued files are finished and no new uploads are detected, it automatically packages all JSON transcripts into a ZIP file and triggers a browser download."
)

# New Cell 10 code
new_cell_10_source = '''import os
import gc
import torch
import subprocess
import glob
import zipfile
from google.colab import files

MEDIA_EXTS = {
    '.mp3', '.m4b', '.m4a', '.wav', '.flac', '.aac', '.ogg',
    '.wma', '.opus', '.mp4', '.mkv', '.mov', '.webm', '.avi'
}

def is_playable_by_ffmpeg(file_path):
    """Checks if a file contains playable audio or video streams using ffprobe."""
    if not os.path.isfile(file_path):
        return False
    if os.path.basename(file_path).startswith('.'):
        return False
    ext = os.path.splitext(file_path)[1].lower()
    if ext and ext not in MEDIA_EXTS:
        return False
    cmd = [
        'ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type',
        '-of', 'default=noprint_wrappers=1:nokey=1', file_path
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
        streams = result.stdout.strip().split('\\n')
        return any(s in ('audio', 'video') for s in streams if s)
    except Exception:
        return False

def scan_pending_files(search_dir='/content'):
    """Scan search_dir for media files that need transcription."""
    candidate_files = [
        os.path.join(search_dir, f)
        for f in os.listdir(search_dir)
        if os.path.isfile(os.path.join(search_dir, f))
        and not f.startswith('.')
        and not f.endswith('.zip')
        and not f.endswith('.txt')
        and not f.endswith('.json')
    ]

    playable_files = [f for f in candidate_files if is_playable_by_ffmpeg(f)]
    registry = load_registry()
    pending_list = []

    for file_path in sorted(playable_files):
        file_name = os.path.basename(file_path)
        base_name = os.path.splitext(file_name)[0]
        json_path = os.path.join(transcript_dir, f"{base_name}.json")

        if not os.path.exists(json_path):
            file_hash = calculate_sha256(file_path)
            if file_hash in registry:
                del registry[file_hash]
            pending_list.append(file_path)

    save_registry(registry)
    return pending_list

total_transcribed_this_session = 0
round_num = 1

while True:
    pending = scan_pending_files('/content')

    if not pending:
        if round_num == 1:
            print("No pending files found in /content. All files already have completed JSON transcripts.")
        else:
            print("\\nRescan complete: no newly uploaded files detected in /content.")
        break

    print(f"\\n{'='*70}")
    print(f"[Queue Round {round_num}] Found {len(pending)} file(s) requiring transcription")
    print(f"{'='*70}")

    for idx, file_path in enumerate(pending, 1):
        file_name = os.path.basename(file_path)
        print(f"\\n[Round {round_num} | Item {idx}/{len(pending)}] Starting: {file_name}")
        try:
            transcribe_chapter_pipeline(file_path)
            total_transcribed_this_session += 1
        except Exception as e:
            print(f"Failed to transcribe {file_name}: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            print("[Memory Status] Cleaned up system and CUDA memory cache for next file.\\n")
        print("-" * 50)

    round_num += 1
    print("\\nBatch pass completed. Rescanning /content for any files uploaded during transcription...")

# ─────────────────────────────────────────────────────────────────────────────
# Package and Automatic Download
# ─────────────────────────────────────────────────────────────────────────────
json_files = sorted(glob.glob(os.path.join(transcript_dir, '*.json')))
zip_path = '/content/whisper_json_transcripts.zip'

if not json_files:
    print(f"\\nNo completed JSON transcripts found in {transcript_dir} to package.")
else:
    print(f"\\n{'='*70}")
    print(f"All transcriptions complete! Packaging {len(json_files)} completed transcript(s)...")
    print(f"{'='*70}")

    if os.path.exists(zip_path):
        try:
            os.remove(zip_path)
        except OSError:
            pass

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
        for f in json_files:
            zipf.write(f, os.path.basename(f))

    zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"✓ Created {zip_path} ({zip_size_mb:.1f} MB, {len(json_files)} JSON transcripts).")
    print("Initializing browser download automatically...")
    try:
        files.download(zip_path)
    except Exception as e:
        print(f"Notice: Browser download trigger returned: {e}. You can run Step 7 to re-download manually if needed.")
'''

# Verify AST
ast.parse(new_cell_10_source)
print("New Cell 10 source is valid Python AST!")

nb['cells'][10]['source'] = new_cell_10_source

with open('notebooks/transcriptions.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("notebooks/transcriptions.ipynb successfully updated with auto-rescan and auto-download!")
