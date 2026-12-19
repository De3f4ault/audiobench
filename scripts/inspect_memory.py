#!/usr/bin/env python3
"""AudioBench Memory & Segment Inspector.

Usage:
    # 1. View a specific semantic link from daemon logs:
    python3 scripts/inspect_memory.py --link 80241 106185

    # 2. View the latest semantic connections discovered by ConnectionSurfer:
    python3 scripts/inspect_memory.py --recent 10

    # 3. View transcribed segments of any audiobook with timestamps and chapters:
    python3 scripts/inspect_memory.py --book "Stillness Speaks" --limit 5
    python3 scripts/inspect_memory.py --book "Tribe" --start 10 --limit 5
"""

import argparse
from audiobench.core.db_session import get_session
from audiobench.storage.models import (
    ExpressionRecord,
    ExpressionRelation,
    WorkRecord,
    AudioFileRecord,
    ChapterRecord,
    TranscriptionRecord,
    SegmentRecord,
)

def format_ts(seconds: float) -> str:
    if seconds is None:
        return "00:00"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

def get_expression_details(session, expr_id: int):
    expr = session.query(ExpressionRecord).filter_by(id=expr_id).first()
    if not expr:
        return None

    work_str = "Unknown Work"
    if expr.work_id:
        w = session.query(WorkRecord).filter_by(id=expr.work_id).first()
        if w:
            work_str = f"{w.author or ''} — {w.title or ''}".strip(" —")

    ch_str = "No Chapter"
    file_str = "Unknown File"
    if expr.chapter_id:
        ch = session.query(ChapterRecord).filter_by(id=expr.chapter_id).first()
        if ch:
            ch_str = ch.title
            if ch.audio_file_id:
                af = session.query(AudioFileRecord).filter_by(id=ch.audio_file_id).first()
                if af:
                    file_str = af.file_name

    return {
        "id": expr.id,
        "work": work_str,
        "chapter": ch_str,
        "file": file_str,
        "text": expr.content or "",
        "created_at": str(expr.created_at),
    }

def print_link(session, src_id: int, tgt_id: int, weight: float = None):
    src = get_expression_details(session, src_id)
    tgt = get_expression_details(session, tgt_id)

    w_str = f" [Similarity: {weight:.3f}]" if weight is not None else ""
    print(f"\n{'='*75}")
    print(f"🔗 Semantic Connection: #{src_id} ➔ #{tgt_id}{w_str}")
    print(f"{'='*75}")

    if src:
        print(f"SOURCE WORK:    {src['work']}")
        print(f"SOURCE FILE:    {src['file']} ({src['chapter']})")
        print(f"TEXT EXCERPT:   \"{src['text']}\"\n")
    else:
        print(f"SOURCE #{src_id}: Not found in expressions table.\n")

    if tgt:
        print(f"TARGET WORK:    {tgt['work']}")
        print(f"TARGET FILE:    {tgt['file']} ({tgt['chapter']})")
        print(f"TEXT EXCERPT:   \"{tgt['text']}\"")
    else:
        print(f"TARGET #{tgt_id}: Not found in expressions table.")
    print(f"{'-'*75}")

def main():
    parser = argparse.ArgumentParser(description="Inspect AudioBench semantic links, expressions, and segments.")
    parser.add_argument("--link", nargs=2, type=int, metavar=("SRC_ID", "TGT_ID"), help="Inspect a specific semantic link pair")
    parser.add_argument("--recent", type=int, nargs="?", const=10, metavar="N", help="Show N most recent semantic links")
    parser.add_argument("--book", type=str, metavar="NAME", help="Search audiobook by title/filename and view segments")
    parser.add_argument("--start", type=int, default=0, help="Starting segment index (for --book)")
    parser.add_argument("--limit", type=int, default=5, help="Number of segments to display (for --book)")

    args = parser.parse_args()

    with get_session() as session:
        if args.link:
            print_link(session, args.link[0], args.link[1])

        elif args.recent is not None:
            relations = (
                session.query(ExpressionRelation)
                .order_by(ExpressionRelation.id.desc())
                .limit(args.recent)
                .all()
            )
            print(f"\nShowing {len(relations)} most recent semantic connections in library:")
            for r in relations:
                print_link(session, r.from_expression_id, r.to_expression_id, weight=r.weight)

        elif args.book:
            af = session.query(AudioFileRecord).filter(AudioFileRecord.file_name.ilike(f"%{args.book}%")).first()
            if not af:
                print(f"No audio file found matching: '{args.book}'")
                return

            tx = session.query(TranscriptionRecord).filter_by(audio_file_id=af.id).first()
            if not tx:
                print(f"Audio file '{af.file_name}' has no transcription recorded.")
                return

            work_name = ""
            if af.work_id:
                w = session.query(WorkRecord).filter_by(id=af.work_id).first()
                if w:
                    work_name = f"{w.author or ''} — {w.title or ''}".strip(" —")

            print(f"\n{'='*75}")
            print(f"🎧 Audiobook: {af.file_name} (ID: {af.id})")
            if work_name:
                print(f"📚 Work:      {work_name}")
            print(f"📄 Transcript #{tx.id} | Segments: {tx.segment_count} | Words: {tx.word_count} | Duration: {format_ts(tx.duration_seconds)}")
            print(f"{'='*75}")

            segs = (
                session.query(SegmentRecord)
                .filter_by(transcription_id=tx.id)
                .order_by(SegmentRecord.segment_index.asc())
                .offset(args.start)
                .limit(args.limit)
                .all()
            )

            for s in segs:
                ch_title = "General"
                if s.chapter_id:
                    ch = session.query(ChapterRecord).filter_by(id=s.chapter_id).first()
                    if ch:
                        ch_title = ch.title
                print(f"[{format_ts(s.start_time)} ➔ {format_ts(s.end_time)}] Seg #{s.segment_index} ({ch_title})")
                print(f"  \"{s.text}\"\n")
        else:
            parser.print_help()

if __name__ == "__main__":
    main()
