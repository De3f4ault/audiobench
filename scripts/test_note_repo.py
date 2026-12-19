import os
import sqlite3
from audiobench.storage.note_repository import NoteRepository
from audiobench.core.db_session import get_session
from audiobench.storage.models import NoteCollection, NoteCapture, ExpressionRelation, ExpressionRecord, AudioFileRecord

DB_PATH = "data/transcriptions.db"

def main():
    print("Testing NoteRepository...")
    repo = NoteRepository()

    # 1. We need a dummy audio file
    with get_session() as session:
        af = session.query(AudioFileRecord).first()
        if not af:
            af = AudioFileRecord(file_path="/tmp/dummy.mp3", file_name="dummy.mp3")
            session.add(af)
            session.commit()
            session.refresh(af)
        af_id = af.id

    # 2. Test find_or_create_collection
    print("Creating collection...")
    col = repo.find_or_create_collection(af_id, "Test Notes")
    print(f"Collection created: {col}")

    # 3. Create a dummy transcript expression for testing relation
    with get_session() as session:
        t_expr = ExpressionRecord(
            content="Dummy transcript segment",
            source_type="transcript_segment",
            inference_status="active"
        )
        session.add(t_expr)
        session.commit()
        session.refresh(t_expr)
        t_expr_id = t_expr.id

    # 4. Test create_capture
    print("Creating capture...")
    cap = repo.create_capture(
        collection_id=col.id,
        body="This is a test note.",
        segment_id=None,
        transcript_expression_id=t_expr_id,
        collection_expression_id=col.expression_id
    )
    print(f"Capture created: {cap}")

    # 5. Assertions
    with get_session() as session:
        caps = session.query(NoteCapture).all()
        assert len(caps) >= 1, "Should have at least 1 capture"
        
        # Get relations for the capture's expression
        rels = session.query(ExpressionRelation).filter_by(from_expression_id=cap.expression_id).all()
        rel_types = [r.relation_type for r in rels]
        print(f"Found relations: {rel_types}")
        assert "inspired_by" in rel_types, "Missing inspired_by relation"
        assert "belongs_to" in rel_types, "Missing belongs_to relation"

        expr = session.query(ExpressionRecord).filter_by(id=cap.expression_id).first()
        assert expr is not None, "Missing expression"
        assert expr.source_id == cap.id, "Expression source_id not set to capture id"

    print("SUCCESS: NoteRepository tested successfully!")

if __name__ == "__main__":
    if not os.path.exists(DB_PATH):
        print(f"Error: {DB_PATH} not found.")
        exit(1)
    main()
