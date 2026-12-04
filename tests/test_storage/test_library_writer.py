"""Wave 1 regression tests for atomic LibraryFileWriter and Path B (_import_to_library).

Covers defects:
- D4: Partial/corrupted target files skipped by `exists()` are atomically replaced.
- D5: Write/copy exceptions propagate rather than being swallowed to return `None`.
- D6: Missing/non-file sources raise instead of returning a bogus path string.
- D7/clean staging: Temp files created via `mkstemp` in destination dir and cleaned on error.
- D8: `fsync(tmp_fd)` -> `os.replace` -> `fsync(dir_fd)` durability ordering.
- D9: Post-copy size and hash verification catches truncation and hash mismatches.
- D12 (primitive): `stream_copy` fallback occurs ONLY on EOPNOTSUPP/EXDEV/EINVAL; fatal errors raise.
- D14: Stalled copies abort on timeout and clean up staging files.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from audiobench.core.error_types import StorageError
from audiobench.core.settings import get_settings, invalidate_settings_cache
from audiobench.storage.repository import TranscriptionRepository


def _load_library_writer():
    from audiobench.storage import library_writer

    return library_writer


@pytest.fixture
def isolated_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TranscriptionRepository:
    """Provide a TranscriptionRepository with AUDIOBENCH_DATA_DIR isolated to tmp_path."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AUDIOBENCH_DATA_DIR", str(data_dir))
    invalidate_settings_cache()
    try:
        yield TranscriptionRepository()
    finally:
        invalidate_settings_cache()


class TestLibraryFileWriter:
    """Unit tests for the shared atomic LibraryFileWriter primitive."""

    def test_write_atomic_creates_destination_and_computes_sha256(self, tmp_path: Path):
        lw = _load_library_writer()
        payload = b"audiobench-wave1-payload-" * 70_000  # ~1.75 MiB (>1 MiB chunk)
        src = tmp_path / "source.mp3"
        src.write_bytes(payload)
        dest_dir = tmp_path / "library"

        writer = lw.LibraryFileWriter()
        result = writer.write_atomic(src, dest_dir, "imported.mp3")

        assert isinstance(result, lw.CopyResult)
        assert result.destination == dest_dir / "imported.mp3"
        assert result.bytes_written == len(payload)
        assert result.sha256 == hashlib.sha256(payload).hexdigest()
        assert result.method in {"reflink", "stream_copy"}
        assert result.destination.read_bytes() == payload
        assert [p.name for p in dest_dir.iterdir()] == ["imported.mp3"]

    def test_write_atomic_empty_file_succeeds(self, tmp_path: Path):
        lw = _load_library_writer()
        src = tmp_path / "empty.wav"
        src.write_bytes(b"")
        dest_dir = tmp_path / "library"

        result = lw.LibraryFileWriter().write_atomic(src, dest_dir, "empty.wav")

        assert result.bytes_written == 0
        assert result.sha256 == hashlib.sha256(b"").hexdigest()
        assert result.destination.read_bytes() == b""

    def test_write_atomic_callable_dest_name_receives_sha256_before_replace(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        lw = _load_library_writer()
        payload = b"content-addressed-audio-bytes" * 1000
        src = tmp_path / "book.m4b"
        src.write_bytes(payload)
        dest_dir = tmp_path / "library"
        expected_sha = hashlib.sha256(payload).hexdigest()

        events: list[tuple[str, str]] = []
        real_replace = os.replace

        def spy_replace(src_arg, dst_arg):
            events.append(("replace", str(dst_arg)))
            return real_replace(src_arg, dst_arg)

        monkeypatch.setattr(os, "replace", spy_replace)

        def resolve_name(digest: str) -> str:
            events.append(("resolve_name", digest))
            return f"{digest[:8]}_{src.name}"

        result = lw.LibraryFileWriter().write_atomic(src, dest_dir, resolve_name)

        assert events == [
            ("resolve_name", expected_sha),
            ("replace", str(dest_dir / f"{expected_sha[:8]}_book.m4b")),
        ]
        assert result.destination == dest_dir / f"{expected_sha[:8]}_book.m4b"
        assert result.destination.read_bytes() == payload

    def test_write_atomic_stages_via_mkstemp_in_dest_dir_and_cleans_up_on_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        lw = _load_library_writer()
        src = tmp_path / "clip.mp3"
        src.write_bytes(b"some audio bytes")
        dest_dir = tmp_path / "library"
        staged_paths: list[Path] = []

        def failing_replace(src_arg, dst_arg):
            staged_paths.append(Path(src_arg))
            raise OSError(errno.EIO, "simulated replace failure")

        monkeypatch.setattr(os, "replace", failing_replace)

        with pytest.raises(lw.LibraryWriteError) as exc_info:
            lw.LibraryFileWriter().write_atomic(src, dest_dir, "clip.mp3")

        assert isinstance(exc_info.value, StorageError)
        assert len(staged_paths) == 1
        assert staged_paths[0].parent == dest_dir
        assert staged_paths[0].name.startswith(".import_")
        assert staged_paths[0].name.endswith(".tmp")
        assert list(dest_dir.iterdir()) == []

    def test_write_atomic_fsync_replace_fsync_dir_ordering(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        lw = _load_library_writer()
        src = tmp_path / "durable.wav"
        src.write_bytes(b"durability-check-bytes" * 512)
        dest_dir = tmp_path / "library"

        events: list[str] = []
        real_fsync = os.fsync
        real_fstat = os.fstat
        real_replace = os.replace

        def fake_ioctl(*_args, **_kwargs):
            raise OSError(errno.EOPNOTSUPP, "forced stream copy for ordering check")

        def spy_fsync(fd: int):
            is_dir = stat.S_ISDIR(real_fstat(fd).st_mode)
            events.append("fsync_dir" if is_dir else "fsync_file")
            return real_fsync(fd)

        def spy_replace(src_arg, dst_arg):
            events.append("replace")
            return real_replace(src_arg, dst_arg)

        monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)
        monkeypatch.setattr(os, "fsync", spy_fsync)
        monkeypatch.setattr(os, "replace", spy_replace)

        lw.LibraryFileWriter().write_atomic(src, dest_dir, "durable.wav")

        assert events == ["fsync_file", "replace", "fsync_dir"]

    @pytest.mark.parametrize("err_code", [errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL])
    def test_write_atomic_fallback_only_on_unsupported_reflink_errnos(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err_code: int
    ):
        lw = _load_library_writer()
        payload = b"fallback-payload-" * 2048
        src = tmp_path / "sample.flac"
        src.write_bytes(payload)
        dest_dir = tmp_path / "library"

        def fake_ioctl(*_args, **_kwargs):
            raise OSError(err_code, f"reflink unsupported errno={err_code}")

        monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)

        result = lw.LibraryFileWriter().write_atomic(src, dest_dir, "sample.flac")

        assert result.method == "stream_copy"
        assert result.reflink_succeeded is False
        assert result.bytes_written == len(payload)
        assert result.destination.read_bytes() == payload

    @pytest.mark.parametrize("err_code", [errno.EACCES, errno.ENOSPC, errno.EIO])
    def test_write_atomic_propagates_fatal_reflink_errors_without_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err_code: int
    ):
        lw = _load_library_writer()
        src = tmp_path / "fatal.mp3"
        src.write_bytes(b"fatal-error-payload")
        dest_dir = tmp_path / "library"

        def fake_ioctl(*_args, **_kwargs):
            raise OSError(err_code, f"fatal ioctl errno={err_code}")

        monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)

        with pytest.raises(lw.LibraryWriteError):
            lw.LibraryFileWriter().write_atomic(src, dest_dir, "fatal.mp3")

        assert not (dest_dir / "fatal.mp3").exists()
        assert list(dest_dir.iterdir()) == []

    def test_write_atomic_verification_failure_on_silent_empty_reflink(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        lw = _load_library_writer()
        src = tmp_path / "verified.m4b"
        src.write_bytes(b"non-empty-content" * 100)
        dest_dir = tmp_path / "library"

        def silent_broken_ioctl(*_args, **_kwargs):
            # Returns 0 without cloning any bytes into tmp_fd -> size check must catch it.
            return 0

        monkeypatch.setattr(fcntl, "ioctl", silent_broken_ioctl)

        with pytest.raises(lw.LibraryWriteVerificationError):
            lw.LibraryFileWriter().write_atomic(src, dest_dir, "verified.m4b")

        assert list(dest_dir.iterdir()) == []

    def test_write_atomic_verification_failure_on_truncated_stream_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        lw = _load_library_writer()
        src = tmp_path / "truncated_src.mp3"
        src.write_bytes(b"A" * 4096)
        src_ino = src.stat().st_ino
        dest_dir = tmp_path / "library"

        monkeypatch.setattr(
            fcntl,
            "ioctl",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no reflink")),
        )

        real_read = os.read
        real_fstat = os.fstat
        reads_seen = 0

        def truncated_read(fd: int, length: int) -> bytes:
            nonlocal reads_seen
            if real_fstat(fd).st_ino == src_ino:
                reads_seen += 1
                if reads_seen == 1:
                    return real_read(fd, 512)
                return b""
            return real_read(fd, length)

        monkeypatch.setattr(os, "read", truncated_read)

        with pytest.raises(lw.LibraryWriteVerificationError):
            lw.LibraryFileWriter().write_atomic(src, dest_dir, "truncated_src.mp3", chunk_size=1024)

        assert list(dest_dir.iterdir()) == []

    def test_write_atomic_verification_failure_on_expected_sha256_mismatch(self, tmp_path: Path):
        lw = _load_library_writer()
        src = tmp_path / "hashcheck.mp3"
        src.write_bytes(b"actual-audio-bytes")
        dest_dir = tmp_path / "library"

        with pytest.raises(lw.LibraryWriteVerificationError):
            lw.LibraryFileWriter().write_atomic(
                src,
                dest_dir,
                "hashcheck.mp3",
                expected_sha256="0" * 64,
            )

        assert list(dest_dir.iterdir()) == []

    def test_write_atomic_timeout_aborts_stalled_copy_and_cleans_temp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        lw = _load_library_writer()
        src = tmp_path / "stalled.mp3"
        src.write_bytes(b"X" * 4096)
        dest_dir = tmp_path / "library"

        monkeypatch.setattr(
            fcntl,
            "ioctl",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no reflink")),
        )

        clock_ticks = iter([0.0, 0.01, 0.03, 0.06, 0.10, 0.20])
        monkeypatch.setattr(lw.time, "monotonic", lambda: next(clock_ticks, 999.0))

        with pytest.raises(lw.LibraryWriteTimeoutError):
            lw.LibraryFileWriter().write_atomic(
                src,
                dest_dir,
                "stalled.mp3",
                timeout_seconds=0.05,
                chunk_size=512,
            )

        assert list(dest_dir.iterdir()) == []

    def test_write_atomic_missing_or_directory_source_raises(self, tmp_path: Path):
        lw = _load_library_writer()
        dest_dir = tmp_path / "library"
        subdir = tmp_path / "a_directory"
        subdir.mkdir()

        writer = lw.LibraryFileWriter()
        with pytest.raises(lw.LibraryWriteError):
            writer.write_atomic(tmp_path / "nonexistent.mp3", dest_dir, "x.mp3")
        with pytest.raises(lw.LibraryWriteError):
            writer.write_atomic(subdir, dest_dir, "subdir.mp3")


class TestRepositoryImportToLibrary:
    """Path B integration tests for TranscriptionRepository._import_to_library."""

    def test_import_replaces_preexisting_truncated_target_atomically(
        self, tmp_path: Path, isolated_repo: TranscriptionRepository
    ):
        payload = b"complete-valid-audio-content-" * 500
        src = tmp_path / "lecture.mp3"
        src.write_bytes(payload)

        library_dir = get_settings().data_dir / "library"
        library_dir.mkdir(parents=True, exist_ok=True)
        prefix = hashlib.sha256(payload).hexdigest()[:8]
        target_path = library_dir / f"{prefix}_{src.name}"
        target_path.write_bytes(b"TRUNC")  # Prior failed/partial import (D4)

        imported = isolated_repo._import_to_library(str(src))

        assert Path(imported) == target_path
        assert target_path.read_bytes() == payload
        assert [p.name for p in library_dir.iterdir()] == [target_path.name]

    def test_import_propagates_write_failure_instead_of_returning_none(
        self, tmp_path: Path, isolated_repo: TranscriptionRepository, monkeypatch: pytest.MonkeyPatch
    ):
        src = tmp_path / "fail_copy.mp3"
        src.write_bytes(b"audio-data")
        library_dir = get_settings().data_dir / "library"

        real_replace = os.replace

        def deny_library_replace(src_arg, dst_arg):
            if library_dir in Path(dst_arg).parents:
                raise OSError(errno.EACCES, "simulated permission denied on replace")
            return real_replace(src_arg, dst_arg)

        monkeypatch.setattr(os, "replace", deny_library_replace)
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EACCES, "denied")),
        )
        monkeypatch.setattr(
            shutil,
            "copy2",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EACCES, "denied")),
        )

        with pytest.raises(StorageError):
            isolated_repo._import_to_library(str(src))

    def test_import_missing_source_raises_instead_of_returning_path(
        self, tmp_path: Path, isolated_repo: TranscriptionRepository
    ):
        missing = tmp_path / "does_not_exist.mp3"

        with pytest.raises(StorageError):
            isolated_repo._import_to_library(str(missing))

    def test_import_missing_file_inside_library_dir_raises(
        self, isolated_repo: TranscriptionRepository
    ):
        library_dir = get_settings().data_dir / "library"
        library_dir.mkdir(parents=True, exist_ok=True)
        missing_in_lib = library_dir / "deadbeef_missing.mp3"

        with pytest.raises(StorageError):
            isolated_repo._import_to_library(str(missing_in_lib))

    def test_import_already_in_library_returns_existing_path_without_recopy(
        self, isolated_repo: TranscriptionRepository
    ):
        library_dir = get_settings().data_dir / "library"
        library_dir.mkdir(parents=True, exist_ok=True)
        in_lib = library_dir / "deadbeef_existing.mp3"
        in_lib.write_bytes(b"already-in-library")

        result = isolated_repo._import_to_library(str(in_lib))

        assert Path(result).resolve() == in_lib.resolve()
        assert in_lib.read_bytes() == b"already-in-library"
        assert [p.name for p in library_dir.iterdir()] == ["deadbeef_existing.mp3"]

    def test_import_uses_fsync_replace_fsync_dir_ordering(
        self, tmp_path: Path, isolated_repo: TranscriptionRepository, monkeypatch: pytest.MonkeyPatch
    ):
        src = tmp_path / "ordered.mp3"
        src.write_bytes(b"ordering-payload" * 100)

        events: list[str] = []
        real_fsync = os.fsync
        real_fstat = os.fstat
        real_replace = os.replace

        def spy_fsync(fd: int):
            is_dir = stat.S_ISDIR(real_fstat(fd).st_mode)
            events.append("fsync_dir" if is_dir else "fsync_file")
            return real_fsync(fd)

        def spy_replace(src_arg, dst_arg):
            events.append("replace")
            return real_replace(src_arg, dst_arg)

        monkeypatch.setattr(os, "fsync", spy_fsync)
        monkeypatch.setattr(os, "replace", spy_replace)

        isolated_repo._import_to_library(str(src))

        assert events == ["fsync_file", "replace", "fsync_dir"]

    def test_import_aborts_on_verification_failure_and_preserves_existing_target(
        self, tmp_path: Path, isolated_repo: TranscriptionRepository, monkeypatch: pytest.MonkeyPatch
    ):
        src = tmp_path / "verify_fail.mp3"
        src.write_bytes(b"Z" * 4096)
        src_ino = src.stat().st_ino

        library_dir = get_settings().data_dir / "library"
        library_dir.mkdir(parents=True, exist_ok=True)
        prefix = hashlib.sha256(b"Z" * 4096).hexdigest()[:8]
        target_path = library_dir / f"{prefix}_{src.name}"
        target_path.write_bytes(b"GOOD_EXISTING_BYTES")

        monkeypatch.setattr(
            fcntl,
            "ioctl",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no reflink")),
        )
        real_read = os.read
        real_fstat = os.fstat
        reads = 0

        def truncated_read(fd: int, length: int) -> bytes:
            nonlocal reads
            if real_fstat(fd).st_ino == src_ino:
                reads += 1
                if reads == 1:
                    return real_read(fd, 512)
                return b""
            return real_read(fd, length)

        monkeypatch.setattr(os, "read", truncated_read)

        with pytest.raises(StorageError):
            isolated_repo._import_to_library(str(src))

        assert target_path.read_bytes() == b"GOOD_EXISTING_BYTES"
        assert [p.name for p in library_dir.iterdir()] == [target_path.name]

    def test_import_aborts_on_copy_timeout(
        self, tmp_path: Path, isolated_repo: TranscriptionRepository, monkeypatch: pytest.MonkeyPatch
    ):
        lw = _load_library_writer()
        src = tmp_path / "slow.mp3"
        src.write_bytes(b"S" * 4096)
        library_dir = get_settings().data_dir / "library"

        monkeypatch.setattr(
            fcntl,
            "ioctl",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no reflink")),
        )
        monkeypatch.setattr(lw.LibraryFileWriter, "DEFAULT_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(lw.LibraryFileWriter, "DEFAULT_CHUNK_SIZE", 512)
        clock_ticks = iter([0.0, 0.01, 0.03, 0.06, 0.10, 0.20])
        monkeypatch.setattr(lw.time, "monotonic", lambda: next(clock_ticks, 999.0))

        with pytest.raises(lw.LibraryWriteTimeoutError):
            isolated_repo._import_to_library(str(src))

        assert not library_dir.exists() or list(library_dir.iterdir()) == []

    def test_import_move_preserves_source_if_sidecar_fails(
        self, tmp_path: Path, isolated_repo: TranscriptionRepository, monkeypatch: pytest.MonkeyPatch
    ):
        src = tmp_path / "talk.mp3"
        src.write_bytes(b"audio-payload")
        sidecar = tmp_path / "talk.srt"
        sidecar.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")

        real_move = shutil.move

        def fail_sidecar_move(src_arg, dst_arg, *args, **kwargs):
            if str(src_arg).endswith(".srt"):
                raise OSError(errno.EIO, "simulated sidecar failure")
            return real_move(src_arg, dst_arg, *args, **kwargs)

        lw = _load_library_writer()
        monkeypatch.setattr(shutil, "move", fail_sidecar_move)
        monkeypatch.setattr(
            lw,
            "copy_sidecar_atomic",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                lw.LibraryWriteError("simulated sidecar atomic copy failure")
            ),
        )

        with pytest.raises(StorageError):
            isolated_repo._import_to_library(str(src), move=True)

        assert src.exists()
        assert src.read_bytes() == b"audio-payload"
        assert sidecar.exists()

    def test_repository_no_longer_exposes_unsafe_copy_with_reflink(self):
        assert not hasattr(TranscriptionRepository, "_copy_with_reflink")


class TestBackgroundImporterPathA:
    """Wave 2 Path A tests for BackgroundImporter wired through LibraryFileWriter."""

    @pytest.fixture
    def isolated_importer(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        from audiobench.storage.importer import BackgroundImporter

        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("AUDIOBENCH_DATA_DIR", str(data_dir))
        invalidate_settings_cache()
        try:
            yield BackgroundImporter(max_workers=4)
        finally:
            invalidate_settings_cache()

    def test_d7_concurrent_same_filename_imports_land_distinct_via_mkstemp(
        self,
        tmp_path: Path,
        isolated_importer,
        monkeypatch: pytest.MonkeyPatch,
    ):
        import tempfile

        src_files: list[Path] = []
        for idx in range(4):
            sub = tmp_path / f"book_{idx}"
            sub.mkdir()
            f = sub / "Chapter 01.mp3"
            f.write_bytes(f"unique-chapter-{idx}-".encode() * 4000)
            src_files.append(f)

        # Force stream_copy so all 4 threads execute full copy + staging concurrently.
        monkeypatch.setattr(
            fcntl,
            "ioctl",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "force stream")),
        )

        mkstemp_paths: list[Path] = []
        real_mkstemp = tempfile.mkstemp

        def spy_mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            mkstemp_paths.append(Path(path))
            return fd, path

        monkeypatch.setattr(tempfile, "mkstemp", spy_mkstemp)

        allocations = [{"file": f, "engine": "whisper"} for f in src_files]
        results = isolated_importer.run_import_jobs(allocations)

        assert len(results) == 4
        destinations = [r["destination"] for r in results]
        assert len(set(destinations)) == 4
        assert all(p.parent == isolated_importer.library_dir for p in destinations)
        assert {p.read_bytes() for p in destinations} == {f.read_bytes() for f in src_files}
        assert len(mkstemp_paths) == 4
        assert all(
            p.parent == isolated_importer.library_dir
            and p.name.startswith(".import_")
            and p.name.endswith(".tmp")
            for p in mkstemp_paths
        )
        assert not list(isolated_importer.library_dir.glob("*.tmp"))

    def test_d14_stalled_read_raises_timeout_and_cleans_temp(
        self,
        tmp_path: Path,
        isolated_importer,
        monkeypatch: pytest.MonkeyPatch,
    ):
        import time

        lw = _load_library_writer()
        src = tmp_path / "stalled_mount.m4b"
        src.write_bytes(b"M" * 4096)
        src_ino = src.stat().st_ino

        monkeypatch.setattr(
            fcntl,
            "ioctl",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "force stream")),
        )
        monkeypatch.setattr(lw.LibraryFileWriter, "DEFAULT_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(lw.LibraryFileWriter, "DEFAULT_CHUNK_SIZE", 512)

        real_read = os.read
        real_fstat = os.fstat

        def stalled_read(fd: int, length: int) -> bytes:
            if real_fstat(fd).st_ino == src_ino:
                time.sleep(0.03)
            return real_read(fd, length)

        monkeypatch.setattr(os, "read", stalled_read)

        with pytest.raises(lw.LibraryWriteTimeoutError):
            isolated_importer._process_single_import({"file": src, "engine": "whisper"})

        assert list(isolated_importer.library_dir.iterdir()) == []

    def test_importer_fires_progress_and_file_done_callbacks(
        self,
        tmp_path: Path,
        isolated_importer,
    ):
        payload = b"callback-audio-" * 1000
        src = tmp_path / "cb_test.mp3"
        src.write_bytes(payload)

        progress_calls: list[tuple[int, int, str]] = []
        done_calls: list[tuple[Path, Path, str]] = []
        isolated_importer.set_callbacks(
            progress=lambda total, copied, name: progress_calls.append((total, copied, name)),
            file_done=lambda s, d, eng: done_calls.append((s, d, eng)),
        )

        results = isolated_importer.run_import_jobs([{"file": src, "engine": "gemini"}])

        assert len(results) == 1
        assert len(progress_calls) >= 1
        assert progress_calls[-1][0] == len(payload)
        assert progress_calls[-1][1] == len(payload)
        assert len(done_calls) == 1
        assert done_calls[0][0] == src
        assert done_calls[0][1] == results[0]["destination"]
        assert done_calls[0][2] == "gemini"

    def test_importer_no_longer_exposes_copy_file_streaming(self):
        from audiobench.storage.importer import BackgroundImporter

        assert not hasattr(BackgroundImporter, "_copy_file_streaming")


class TestWave3DedupeAndNaming:
    """Wave 3 tests for D1+D3 full SHA-256 dedupe, D2 non-NULL hashes, and D13 naming."""

    @pytest.fixture
    def isolated_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        from audiobench.core.db_engine import init_db
        from audiobench.storage.importer import BackgroundImporter

        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("AUDIOBENCH_DATA_DIR", str(data_dir))
        invalidate_settings_cache()
        init_db()
        try:
            yield data_dir, BackgroundImporter(max_workers=2), TranscriptionRepository()
        finally:
            invalidate_settings_cache()

    def test_cross_path_dedupe_path_a_then_path_b(self, tmp_path: Path, isolated_env):
        from audiobench.core.db_session import get_session
        from audiobench.storage.models import AudioFileRecord

        data_dir, importer, repo = isolated_env
        library_dir = data_dir / "library"

        payload = b"identical-audiobook-bytes-" * 200
        src_a = tmp_path / "dir_a" / "book.mp3"
        src_a.parent.mkdir()
        src_a.write_bytes(payload)

        src_b = tmp_path / "dir_b" / "book_copy.mp3"
        src_b.parent.mkdir()
        src_b.write_bytes(payload)
        expected_sha = hashlib.sha256(payload).hexdigest()

        # 1. Import via Path A and register AudioFileRecord as import_cmd.py does
        results = importer.run_import_jobs([{"file": src_a, "engine": "whisper"}])
        assert len(results) == 1
        res_a = results[0]
        assert len(res_a["file_hash"]) == 64
        assert res_a["file_hash"] == expected_sha

        with get_session() as session:
            rec = AudioFileRecord(
                file_path=str(res_a["destination"]),
                file_name=res_a["destination"].name,
                file_size_bytes=res_a["destination"].stat().st_size,
                format="mp3",
                file_hash=res_a["file_hash"],
            )
            session.add(rec)
            session.commit()
            rec_id = rec.id

        # 2. Import identical content via Path B (get_or_create_file)
        returned_id = repo.get_or_create_file(str(src_b))
        assert returned_id == rec_id

        with get_session() as session:
            rows = session.query(AudioFileRecord).filter_by(file_hash=expected_sha).all()
            assert len(rows) == 1
            assert rows[0].file_hash == expected_sha
        assert len(list(library_dir.iterdir())) == 1

    def test_d3_identical_first_1mib_different_tail_not_deduplicated(
        self, tmp_path: Path, isolated_env
    ):
        from audiobench.core.db_session import get_session
        from audiobench.storage.models import AudioFileRecord

        data_dir, importer, _repo = isolated_env
        library_dir = data_dir / "library"
        prefix = b"X" * (1024 * 1024)

        file_a = tmp_path / "tail_a.mp3"
        file_a.write_bytes(prefix + b"A" * 64)
        file_b = tmp_path / "tail_b.mp3"
        file_b.write_bytes(prefix + b"B" * 64)

        res_a = importer._process_single_import({"file": file_a, "engine": "whisper"})
        assert res_a is not None and res_a["is_duplicate"] is False
        with get_session() as session:
            session.add(
                AudioFileRecord(
                    file_path=str(res_a["destination"]),
                    file_name=res_a["destination"].name,
                    file_size_bytes=res_a["destination"].stat().st_size,
                    format="mp3",
                    file_hash=res_a["file_hash"],
                )
            )
            session.commit()

        res_b = importer._process_single_import({"file": file_b, "engine": "whisper"})
        assert res_b is not None
        assert res_b["is_duplicate"] is False
        assert res_b["file_hash"] != res_a["file_hash"]
        assert len(res_b["file_hash"]) == 64
        assert len(list(library_dir.iterdir())) == 2

    def test_d13_naming_scheme_path_a_and_path_b(self, tmp_path: Path, isolated_env):
        data_dir, importer, repo = isolated_env
        library_dir = data_dir / "library"

        payload_a = b"path-a-naming-content-" * 50
        src_a = tmp_path / "track_a.mp3"
        src_a.write_bytes(payload_a)
        sha_a = hashlib.sha256(payload_a).hexdigest()

        payload_b = b"path-b-naming-content-" * 50
        src_b = tmp_path / "track_b.mp3"
        src_b.write_bytes(payload_b)
        sha_b = hashlib.sha256(payload_b).hexdigest()

        res_a = importer._process_single_import({"file": src_a, "engine": "whisper"})
        assert res_a is not None
        assert res_a["destination"] == library_dir / f"{sha_a[:8]}_track_a.mp3"
        assert res_a["destination"].exists()

        dst_b = Path(repo._import_to_library(str(src_b)))
        assert dst_b == library_dir / f"{sha_b[:8]}_track_b.mp3"
        assert dst_b.exists()

    def test_d2_get_or_create_file_populates_sha256_not_null(self, tmp_path: Path, isolated_env):
        from audiobench.core.db_session import get_session
        from audiobench.storage.models import AudioFileRecord

        _data_dir, _importer, repo = isolated_env
        payload = b"non-null-hash-payload-" * 50
        src = tmp_path / "voice_note.wav"
        src.write_bytes(payload)
        expected_sha = hashlib.sha256(payload).hexdigest()

        file_id = repo.get_or_create_file(str(src))
        with get_session() as session:
            rec = session.get(AudioFileRecord, file_id)
            assert rec is not None
            assert rec.file_hash == expected_sha
            assert len(rec.file_hash) == 64

    def test_d2_youtube_fetcher_populates_sha256_not_null(
        self, tmp_path: Path, isolated_env, monkeypatch: pytest.MonkeyPatch
    ):
        from unittest.mock import MagicMock, patch
        from audiobench.core.db_session import get_session
        from audiobench.storage.models import UnifiedJob
        from audiobench.youtube import fetcher

        data_dir, _importer, _repo = isolated_env
        yt_dir = data_dir / "library" / "youtube"
        yt_dir.mkdir(parents=True, exist_ok=True)
        yt_file = yt_dir / "dQw4w9WgXcQ.m4a"
        payload = b"youtube-audio-bytes-" * 100
        yt_file.write_bytes(payload)
        expected_sha = hashlib.sha256(payload).hexdigest()

        mock_meta = MagicMock(duration=123.0)
        with get_session() as session:
            monkeypatch.setattr(fetcher, "get_video_metadata", lambda _vid: mock_meta)
            monkeypatch.setattr(fetcher, "download_audio", lambda _vid, _out: yt_file)
            with patch("audiobench.jobs.scheduler.enqueue", return_value=1), \
                 patch("audiobench.jobs.scheduler.ensure_worker"):
                session.get = MagicMock(return_value=MagicMock(spec=UnifiedJob))
                audio_rec, _job = fetcher.fetch_and_register("dQw4w9WgXcQ", session)
                assert audio_rec is not None
                assert audio_rec.file_hash == expected_sha
                assert len(audio_rec.file_hash) == 64

    def test_d13_collision_loop_triggers_only_on_prefix_collision(
        self, tmp_path: Path, isolated_env
    ):
        data_dir, importer, _repo = isolated_env
        library_dir = data_dir / "library"

        payload = b"distinct-content-with-prefix-clash-" * 20
        src = tmp_path / "clash.mp3"
        src.write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()

        # Pre-seed an unrelated file with a different content at the same <sha[:8]>_clash.mp3
        library_dir.mkdir(parents=True, exist_ok=True)
        pre_existing = library_dir / f"{sha[:8]}_clash.mp3"
        pre_existing.write_bytes(b"unrelated-different-bytes")

        res = importer._process_single_import({"file": src, "engine": "whisper"})
        assert res is not None
        assert res["destination"] == library_dir / f"{sha[:8]}_clash_1.mp3"
        assert pre_existing.read_bytes() == b"unrelated-different-bytes"
        assert res["destination"].read_bytes() == payload

    def test_d2_save_voice_chat_session_populates_sha256_not_null(
        self, tmp_path: Path, isolated_env
    ):
        from audiobench.core.db_session import get_session
        from audiobench.storage.models import AudioFileRecord

        _data_dir, _importer, repo = isolated_env
        wav = tmp_path / "voice_chat_42_20261203.wav"
        payload = b"RIFF-voice-chat-audio-" * 50
        wav.write_bytes(payload)
        expected_sha = hashlib.sha256(payload).hexdigest()

        audio_fid, _tx_id, _seg_ids = repo.save_voice_chat_session(
            conversation_id=42,
            audio_file_path=str(wav),
            turns=[{"text": "Hello world"}],
            duration_seconds=1.5,
        )
        assert audio_fid is not None
        with get_session() as session:
            rec = session.get(AudioFileRecord, audio_fid)
            assert rec is not None
            assert rec.file_hash == expected_sha
            assert len(rec.file_hash) == 64


class TestWaves5And6:
    """Wave 5 (D11, D12, D15) and Wave 6 (D10, D18) regression tests."""

    def test_d18_write_atomic_normalizes_mode_to_0644(self, tmp_path: Path):
        lw = _load_library_writer()
        src = tmp_path / "mode_src.mp3"
        src.write_bytes(b"mode-test-bytes")
        os.chmod(src, 0o600)
        dest_dir = tmp_path / "library"

        result = lw.LibraryFileWriter().write_atomic(src, dest_dir, "mode_dst.mp3")

        assert stat.S_IMODE(result.destination.stat().st_mode) == 0o644

    def test_d11_cli_reporting_shows_stream_copy_without_zero_space_claim(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from unittest.mock import MagicMock, patch
        from audiobench.cli.commands import import_cmd as import_mod
        from audiobench.core.db_engine import init_db

        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("AUDIOBENCH_DATA_DIR", str(data_dir))
        invalidate_settings_cache()
        init_db()

        try:
            src = tmp_path / "streamed.mp3"
            payload = b"streamed-audio-" * 100
            src.write_bytes(payload)
            expected_sha = hashlib.sha256(payload).hexdigest()
            dst = data_dir / "library" / f"{expected_sha[:8]}_streamed.mp3"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(payload)

            mock_importer = MagicMock()
            mock_importer.run_import_jobs.return_value = [
                {
                    "source": src,
                    "destination": dst,
                    "engine": "whisper",
                    "is_duplicate": False,
                    "file_hash": expected_sha,
                    "copy_method": "stream_copy",
                }
            ]

            printed: list[str] = []
            monkeypatch.setattr(
                import_mod.console,
                "print",
                lambda *args, **_kw: printed.append(" ".join(str(a) for a in args)),
            )

            with patch("audiobench.storage.importer.BackgroundImporter", return_value=mock_importer), \
                 patch.object(import_mod, "run_post_import_launchpad"), \
                 patch.object(import_mod, "extract_metadata", return_value=("Streamed Book", "Author")):
                import_mod.run_import_flow(
                    initial_mode="MODE_AUDIO",
                    target_files=[src],
                    default_engine="whisper",
                    interactive=False,
                )

            joined = "\n".join(printed)
            assert "stream_copy" in joined
            assert "0 duplicated disk space" not in joined
        finally:
            invalidate_settings_cache()

    def test_d12_d15_sidecar_atomic_and_skip_if_exists_policy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        lw = _load_library_writer()
        src_srt = tmp_path / "lecture.srt"
        src_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nnew text\n", encoding="utf-8")
        dest_dir = tmp_path / "library"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_srt = dest_dir / "abc12345_lecture.srt"

        # 1. Fresh copy succeeds atomically with 0644 and zero .tmp leftovers
        copied = lw.copy_sidecar_atomic(src_srt, dest_srt)
        assert copied is True
        assert dest_srt.read_text(encoding="utf-8") == src_srt.read_text(encoding="utf-8")
        assert stat.S_IMODE(dest_srt.stat().st_mode) == 0o644
        assert not list(dest_dir.glob("*.tmp"))

        # 2. D15 skip-if-exists: existing edited sidecar is NOT overwritten on re-import
        dest_srt.write_text("edited-user-transcript", encoding="utf-8")
        skipped = lw.copy_sidecar_atomic(src_srt, dest_srt)
        assert skipped is False
        assert dest_srt.read_text(encoding="utf-8") == "edited-user-transcript"

        # 3. D12 atomicity: failed replace cleans up .tmp and preserves existing sidecar
        monkeypatch.setattr(
            os,
            "replace",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EIO, "replace fail")),
        )
        with pytest.raises(lw.LibraryWriteError):
            lw.copy_sidecar_atomic(src_srt, dest_srt, overwrite=True)
        assert dest_srt.read_text(encoding="utf-8") == "edited-user-transcript"
        assert not list(dest_dir.glob("*.tmp"))

    def test_d10_startup_janitor_sweeps_old_tmp_ignores_fresh_tmp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import time
        from audiobench.daemon.startup_recovery import OrphanedTempFileCleanup

        lib_dir = tmp_path / "data" / "library"
        sub_dir = lib_dir / "nested"
        sub_dir.mkdir(parents=True, exist_ok=True)

        old_tmp = sub_dir / ".import_stale.tmp"
        old_tmp.write_bytes(b"orphaned-sigkill-bytes")
        stale_ts = time.time() - (25 * 3600)  # 25h old (> 24h)
        os.utime(old_tmp, (stale_ts, stale_ts))

        fresh_tmp = lib_dir / ".import_active.tmp"
        fresh_tmp.write_bytes(b"active-import-bytes")

        real_audio = lib_dir / "deadbeef_real.mp3"
        real_audio.write_bytes(b"real-audio")

        removed = OrphanedTempFileCleanup(library_dir=lib_dir)

        assert removed == 1
        assert not old_tmp.exists()
        assert fresh_tmp.exists()
        assert real_audio.exists()
