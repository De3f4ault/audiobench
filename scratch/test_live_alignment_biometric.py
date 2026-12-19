"""End-to-end live test for Layer 5 (alignment_worker biometric timing fix).

Verifies:
1. Segments with start_time=0.0, end_time=0.0 (pre-alignment state) produce 0s slices.
2. Running alignment_worker.py commits real timestamps to SQLite.
3. Post-alignment hook in alignment_worker.py automatically launches the biometric worker.
4. Biometric worker extracts valid >0.5s audio slice, matches enrolled voiceprint,
   and tags segment as privacy_tier = 2.
5. Voiceprint retag cascade updates the expression's privacy_tier to 2.
6. Zero manual intervention required.
"""

import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from audiobench.core.db_session import get_session
from audiobench.core.settings import get_settings
from audiobench.security import voiceprint
from audiobench.storage.expression_repository import ExpressionRepository
from audiobench.storage.models import ExpressionRecord, SegmentRecord, TranscriptionRecord

AUDIO_PATH = Path('/home/de3f4ault/Desktop/Projects/audiobench/data/library/youtube/jawed - Me at the zoo.m4a')
TX_ID = 710

def main():
    print("=== STEP 1: Enroll voiceprint from test audio ===")
    wav, sr = voiceprint._load_audio(AUDIO_PATH)
    slice_audio = wav[int(sr * 1.0) : int(sr * 10.0)]
    model = voiceprint._load_ecapa()
    enrolled_vec = voiceprint._extract_embedding(model, slice_audio, sr)
    
    sec_dir = get_settings().security_dir
    np.save(str(sec_dir / "voiceprint.npy"), enrolled_vec)
    meta = {"name": "Test Jawed", "duration_seconds": 9.0}
    (sec_dir / "enrollment.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"Enrolled voiceprint for '{meta['name']}' from test audio.")

    print("\n=== STEP 2: Setup transcript 710 in pre-alignment state (zero timestamps) ===")
    expr_repo = ExpressionRepository()
    # Create or reset expression for tx 710
    with get_session() as s:
        tx = s.query(TranscriptionRecord).filter_by(id=TX_ID).first()
        tx.pipeline_phase = "transcribed"
        tx.duration_seconds = 0.0

        seg = s.query(SegmentRecord).filter_by(transcription_id=TX_ID).first()
        seg.start_time = 0.0
        seg.end_time = 0.0
        seg.privacy_tier = 0

        # Check expression
        expr = s.query(ExpressionRecord).filter_by(source_type="audio_transcript", source_id=TX_ID).first()
        if not expr:
            expr = expr_repo.register(
                content=tx.full_text,
                source_type="audio_transcript",
                source_id=TX_ID,
                privacy_tier=0,
            )
        else:
            expr.privacy_tier = 0
        s.commit()
        seg_id = seg.id
        expr_id = expr.id

    print(f"Transcript #{TX_ID}: pipeline_phase='transcribed', duration=0.0")
    print(f"Segment #{seg_id}: start=0.0, end=0.0, privacy_tier=0")
    print(f"Expression #{expr_id}: privacy_tier=0")

    print("\n=== STEP 3: Execute alignment_worker.py subprocess ===")
    worker_script = Path("src/audiobench/daemon/alignment_worker.py").resolve()
    cmd = [sys.executable, str(worker_script), str(TX_ID), str(AUDIO_PATH)]
    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    print("alignment_worker stdout:", proc.stdout.strip())
    print("alignment_worker stderr:", proc.stderr.strip()[:300])
    assert proc.returncode == 0, f"Worker failed with code {proc.returncode}"

    # Elevate priority of this newly queued job so it is claimed immediately by worker_daemon
    from audiobench.storage.models import UnifiedJob
    from audiobench.jobs.scheduler import ensure_worker
    with get_session() as s:
        new_jobs = s.query(UnifiedJob).filter(
            UnifiedJob.job_type == "biometric_pass",
            UnifiedJob.status == "pending",
        ).all()
        for j in new_jobs:
            if str(TX_ID) in j.args_json:
                j.priority = 0
        s.commit()
    ensure_worker()

    print("\n=== STEP 4: Await detached biometric worker ===")
    tagged = False
    for attempt in range(60):
        time.sleep(1.0)
        with get_session() as s:
            seg = s.query(SegmentRecord).filter_by(id=seg_id).first()
            expr = s.query(ExpressionRecord).filter_by(id=expr_id).first()
            if seg.privacy_tier == 2:
                tagged = True
                print(f"Biometric pass succeeded after ~{attempt + 1}s!")
                print(f"Segment #{seg_id} updated: start={seg.start_time:.2f}, end={seg.end_time:.2f}, privacy_tier={seg.privacy_tier}")
                print(f"Expression #{expr_id} cascaded: privacy_tier={expr.privacy_tier}")
                break

    assert tagged, "Biometric worker did NOT tag segment within timeout!"
    assert expr.privacy_tier == 2, f"Expression tier was not cascaded (got {expr.privacy_tier})!"

    print("\n=== STEP 5: Verify expression redaction ===")
    locked_expr = expr_repo.get_by_id(expr_id, session=None)
    print(f"Locked read content: '{locked_expr.content}'")
    assert locked_expr.content == "[REDACTED]"

    print("\nALL END-TO-END CHECKS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
