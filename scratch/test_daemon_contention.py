"""Stress test daemon responsiveness during heavy background embedding batch."""

import time
import threading
import subprocess
from audiobench.memory.singletons import get_primary_embedder

def heavy_embedding_workload():
    """Simulate a heavy background embedding sweep using all threads."""
    embedder = get_primary_embedder()
    # SentenceTransformer uses encode()
    # Generate 300 long synthetic segments to keep CPU busy for ~10-15 seconds
    texts = [f"This is a long synthetic segment for contention stress testing sentence number {i} " * 30 for i in range(300)]
    print("[Background Sweep] Starting heavy embedding batch (300 items)...")
    t0 = time.perf_counter()
    embedder.encode(texts, batch_size=32, show_progress_bar=False)
    elapsed = time.perf_counter() - t0
    print(f"[Background Sweep] Finished embedding batch in {elapsed:.2f}s")

def main():
    # Start heavy embedding in a separate thread
    bg_thread = threading.Thread(target=heavy_embedding_workload)
    bg_thread.start()
    
    # Wait 200ms for thread to get active and saturate CPU
    time.sleep(0.2)
    
    # Fire an interactive search query while sweep is mid-batch
    print("[Interactive CLI] Triggering search query mid-sweep...")
    t0 = time.perf_counter()
    res = subprocess.run(
        ["venv/bin/python", "scratch/test_item4_disclosure.py"],
        capture_output=True,
        text=True,
        timeout=60
    )
    elapsed = time.perf_counter() - t0
    print(f"[Interactive CLI] Completed in {elapsed:.2f}s with exit code {res.returncode}")
    
    bg_thread.join()
    
    if res.returncode == 0:
        print("\n[OK] SANITY CHECK PASSED: Interactive search completed cleanly without timeout during heavy sweep.")
    else:
        print(f"\n[FAIL] SANITY CHECK FAILED: Interactive search failed with error:\n{res.stderr}")

if __name__ == "__main__":
    main()
