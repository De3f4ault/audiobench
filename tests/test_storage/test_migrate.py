"""Tests for the database migration runner."""

import sqlite3
from pathlib import Path

import pytest

from audiobench.exceptions import MigrationError
from audiobench.storage import migrate


def test_migration_runner_idempotency(tmp_path: Path, monkeypatch):
    """Test that migrations can be run multiple times safely."""
    # 1. Setup a dummy migrations directory
    dummy_migrations_dir = tmp_path / "dummy_migrations"
    dummy_migrations_dir.mkdir()

    # Create two dummy migration files
    m1 = dummy_migrations_dir / "001_initial.sql"
    m1.write_text("CREATE TABLE test_table (id INTEGER PRIMARY KEY);")

    m2 = dummy_migrations_dir / "002_add_column.sql"
    m2.write_text("ALTER TABLE test_table ADD COLUMN name TEXT;")

    # Patch the MIGRATIONS_DIR in migrate module
    monkeypatch.setattr(migrate, "MIGRATIONS_DIR", dummy_migrations_dir)

    db_path = tmp_path / "test_migrations.db"

    # 2. Run migrations first time
    migrate.run_migrations(db_path, allow_path_mismatch=True)

    # Verify WAL mode and schema_version table
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute("PRAGMA journal_mode")
        assert cursor.fetchone()[0].lower() == "wal"

        cursor = conn.execute("SELECT version FROM schema_version ORDER BY version")
        versions = [row[0] for row in cursor.fetchall()]
        assert versions == [1, 2]

        # Verify dummy migrations actually applied
        cursor = conn.execute("PRAGMA table_info(test_table)")
        columns = [row[1] for row in cursor.fetchall()]
        assert "id" in columns
        assert "name" in columns

    # 3. Run migrations second time (idempotency check)
    migrate.run_migrations(db_path, allow_path_mismatch=True)

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute("SELECT version FROM schema_version ORDER BY version")
        versions = [row[0] for row in cursor.fetchall()]
        assert versions == [1, 2]  # Still just 1 and 2, no duplicates or errors


def test_real_migrations(tmp_path: Path):
    """Test that the actual SQL migrations in the project apply cleanly to an empty database."""
    db_path = tmp_path / "real_migrations.db"

    # Create the original schema via SQLAlchemy first, as the app does
    from sqlalchemy import create_engine

    from audiobench.storage.models import Base

    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)

    # Run migrations using the real MIGRATIONS_DIR
    migrate.run_migrations(db_path, allow_path_mismatch=True)

    with sqlite3.connect(db_path) as conn:
        # Check that schema_version has records (at least 6 since we have 6 migrations)
        cursor = conn.execute("SELECT COUNT(*) FROM schema_version")
        count = cursor.fetchone()[0]
        assert count >= 6

        # Check some of the new tables exist
        cursor = conn.execute("PRAGMA table_info(expressions)")
        assert len(cursor.fetchall()) > 0

        # Migration 055 must succeed and ensure text_fingerprint index exists on clean DB
        versions = [r[0] for r in conn.execute("SELECT version FROM schema_version ORDER BY version").fetchall()]
        assert 54 in versions
        assert 55 in versions

        expr_indexes = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='expressions'").fetchall()
        }
        assert "ix_expressions_text_fingerprint" in expr_indexes

    # We shouldn't fail if we run it again (idempotent)
    migrate.run_migrations(db_path, allow_path_mismatch=True)


def test_upgrade_from_v54_with_existing_text_fingerprint(tmp_path: Path):
    """Simulate prod DB at v54 where text_fingerprint column was already applied out-of-band."""
    from sqlalchemy import create_engine
    from audiobench.storage.models import Base

    for precreate_index in (False, True):
        db_path = tmp_path / f"v54_upgrade_{precreate_index}.db"
        engine = create_engine(f"sqlite:///{db_path}")
        Base.metadata.create_all(bind=engine)
        engine.dispose()

        # Simulate DB already migrated through v54, with text_fingerprint column already present
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            for v in range(1, 55):
                if v in (9, 10):
                    continue
                conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (?)", (v,))
            if precreate_index:
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS ix_expressions_text_fingerprint ON expressions (text_fingerprint) WHERE text_fingerprint IS NOT NULL"
                )
            conn.commit()

        # Upgrading from v54 must not fail on duplicate column AND must ensure the index exists
        migrate.run_migrations(db_path, allow_path_mismatch=True)

        with sqlite3.connect(db_path) as conn:
            versions = [r[0] for r in conn.execute("SELECT version FROM schema_version ORDER BY version").fetchall()]
            assert 55 in versions
            expr_indexes = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='expressions'").fetchall()
            }
            assert "ix_expressions_text_fingerprint" in expr_indexes

        # Idempotent on re-run
        migrate.run_migrations(db_path, allow_path_mismatch=True)


def test_upgrade_from_v54_without_text_fingerprint_column(tmp_path: Path):
    """Simulate a v54 DB that predates text_fingerprint; 055 must add both column and index."""
    db_path = tmp_path / "v54_no_col.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute("CREATE TABLE expressions (id INTEGER PRIMARY KEY, content TEXT NOT NULL)")
        for v in range(1, 55):
            if v in (9, 10):
                continue
            conn.execute("INSERT INTO schema_version (version) VALUES (?)", (v,))
        conn.commit()

    migrate.run_migrations(db_path, allow_path_mismatch=True)

    with sqlite3.connect(db_path) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(expressions)").fetchall()}
        assert "text_fingerprint" in cols
        indexes = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='expressions'").fetchall()
        }
        assert "ix_expressions_text_fingerprint" in indexes
        versions = [r[0] for r in conn.execute("SELECT version FROM schema_version ORDER BY version").fetchall()]
        assert 55 in versions

    migrate.run_migrations(db_path, allow_path_mismatch=True)


def test_migration_runner_does_not_swallow_non_idempotent_errors(tmp_path: Path, monkeypatch):
    """Syntax errors, missing tables, lock errors, and mismatched names must raise MigrationError."""
    # Unit checks on exact DDL conflict matching
    assert migrate._is_expected_idempotent_ddl_error(
        "CREATE TABLE t2 (id INT);",
        sqlite3.OperationalError("table t1 already exists"),
    ) is False
    assert migrate._is_expected_idempotent_ddl_error(
        "CREATE INDEX ix_b ON t(c);",
        sqlite3.OperationalError("index ix_a already exists"),
    ) is False
    assert migrate._is_expected_idempotent_ddl_error(
        "SELECT 1;",
        sqlite3.OperationalError("database is locked"),
    ) is False
    assert migrate._is_expected_idempotent_ddl_error(
        "ALTER TABLE expressions ADD COLUMN foo TEXT;",
        sqlite3.OperationalError("duplicate column name: bar"),
    ) is False
    assert migrate._is_expected_idempotent_ddl_error(
        "ALTER TABLE expressions ADD COLUMN foo TEXT;",
        sqlite3.OperationalError("duplicate column name: foo"),
    ) is True

    for idx, (fname, sql_text) in enumerate([
        ("001_syntax.sql", "CREAT TABLE broken (id INT);"),
        ("001_missing_table.sql", "ALTER TABLE nonexistent ADD COLUMN foo TEXT;"),
        ("001_missing_select.sql", "SELECT * FROM t_missing;"),
    ]):
        mig_dir = tmp_path / f"mig_{idx}"
        mig_dir.mkdir()
        (mig_dir / fname).write_text(sql_text, encoding="utf-8")
        monkeypatch.setattr(migrate, "MIGRATIONS_DIR", mig_dir)
        db_path = tmp_path / f"bad_{idx}.db"
        with pytest.raises(MigrationError):
            migrate.run_migrations(db_path, allow_path_mismatch=True)
