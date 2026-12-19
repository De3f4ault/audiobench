"""Backfill script for expression_segment_map.

Matches existing audio_transcript expressions to their source segments by text containment.
"""

import sqlite3
import time
from pathlib import Path


def assign_chapters_two_pointer(segs, chaps):
    """
    O(S+C) matching of segments to chapters by timestamp bounds.
    segs: list of (seg_id, start_time)
    chaps: list of (chap_id, start_time, end_time)
    Returns: list of (seg_id, chap_id)
    """
    result = []
    seg_idx = 0
    chap_idx = 0
    
    while seg_idx < len(segs) and chap_idx < len(chaps):
        seg_id, s_time = segs[seg_idx]
        c_id, c_start, c_end = chaps[chap_idx]
        
        if s_time >= c_end:
            chap_idx += 1
        elif s_time < c_start:
            seg_idx += 1
        else:
            result.append((seg_id, c_id))
            seg_idx += 1
            
    return result


def assign_segments_to_expressions(segs, exprs):
    """
    segs: list of (seg_id, text)
    exprs: list of (expr_id, content)
    Returns: list of (expr_id, seg_id)
    """
    result = []
    expr_idx = 0
    
    for seg_id, text in segs:
        t = text.strip()
        if not t:
            continue
            
        # Try to find the segment in the current or next few expressions
        for offset in range(3):
            idx = expr_idx + offset
            if idx < len(exprs):
                if t in exprs[idx][1]:
                    expr_idx = idx
                    result.append((exprs[idx][0], seg_id))
                    break
                    
    return result


def main():
    db_path = Path("data/transcriptions.db")
    if not db_path.exists():
        print(f"Database not found at {db_path.absolute()}")
        return

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        "SELECT DISTINCT source_id FROM expressions WHERE source_type = 'audio_transcript' AND source_id IS NOT NULL"
    )
    transcription_ids = [r[0] for r in cur.fetchall()]

    total_exprs = 0
    mapped_exprs = 0
    total_mapped_segs = 0

    for t_id in transcription_ids:
        cur.execute(
            "SELECT id, content FROM expressions WHERE source_type = 'audio_transcript' AND source_id = ? ORDER BY id",
            (t_id,),
        )
        exprs = cur.fetchall()

        cur.execute(
            "SELECT id, text FROM segments WHERE transcription_id = ? ORDER BY start_time",
            (t_id,),
        )
        segs = cur.fetchall()

        total_exprs += len(exprs)

        mapped = assign_segments_to_expressions(segs, exprs)

        if mapped:
            cur.executemany(
                "INSERT OR IGNORE INTO expression_segment_map (expression_id, segment_id) VALUES (?, ?)",
                mapped,
            )
            distinct_exprs = set(e_id for e_id, s_id in mapped)
            mapped_exprs += len(distinct_exprs)
            total_mapped_segs += len(mapped)

    conn.commit()
    conn.close()

    print(f"Backfill complete: {mapped_exprs}/{total_exprs} expressions mapped ({total_mapped_segs} segments linked)")


if __name__ == "__main__":
    main()
