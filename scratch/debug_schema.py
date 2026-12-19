import sqlite3
from sqlalchemy import create_engine
from audiobench.storage.models import Base
from audiobench.storage import migrate
import os

db_path = "test_debug.db"
if os.path.exists(db_path):
    os.remove(db_path)

engine = create_engine(f"sqlite:///{db_path}")
Base.metadata.create_all(bind=engine)

with sqlite3.connect(db_path) as conn:
    cursor = conn.execute("PRAGMA table_info(expressions)")
    columns = {row[1] for row in cursor.fetchall()}
    print("Columns after create_all:", columns)

migrate.run_migrations(Path(db_path) if 'Path' in globals() else type('P', (), {'parent': type('P2', (), {'mkdir': lambda *a,**kw: None})})())
# Wait, I'll just use pathlib
from pathlib import Path
migrate.run_migrations(Path(db_path))

with sqlite3.connect(db_path) as conn:
    cursor = conn.execute("PRAGMA table_info(expressions)")
    columns = {row[1] for row in cursor.fetchall()}
    print("Columns after migrate:", columns)
