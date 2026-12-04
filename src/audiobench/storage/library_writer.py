"""Atomic, durable, hash-verified file writer for AudioBench library storage."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import stat
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from audiobench.core.error_types import StorageError

_FICLONE = 0x40049409  # Linux ioctl constant: _IOW(0x94, 9, int)
_REFLINK_FALLBACK_ERRNOS = frozenset(
    {
        errno.EOPNOTSUPP,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
        errno.EXDEV,
        errno.EINVAL,
    }
)


class LibraryWriteError(StorageError):
    """Raised when writing a file atomically into the library fails."""


class LibraryWriteTimeoutError(LibraryWriteError):
    """Raised when copying or hashing a staged library file exceeds its deadline."""


class LibraryWriteVerificationError(LibraryWriteError):
    """Raised when post-copy size or SHA-256 verification fails."""


@dataclass(frozen=True)
class CopyResult:
    """Metadata describing a completed atomic library write."""

    method: str
    reflink_succeeded: bool
    bytes_written: int
    sha256: str
    destination: Path


_UNSET: object = object()


class LibraryFileWriter:
    """Stage, verify, fsync, and atomically rename files into a library directory."""

    DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB
    DEFAULT_TIMEOUT_SECONDS = 300.0

    def __init__(
        self,
        *,
        chunk_size: int | None = None,
        timeout_seconds: float | None | object = _UNSET,
    ) -> None:
        resolved_chunk = self.DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
        if resolved_chunk <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = resolved_chunk
        self.timeout_seconds: float | None = (
            self.DEFAULT_TIMEOUT_SECONDS
            if timeout_seconds is _UNSET
            else timeout_seconds  # type: ignore[assignment]
        )

    def write_atomic(
        self,
        src: Path | str,
        dest_dir: Path | str,
        dest_name: str | Path | Callable[[str], str | Path],
        *,
        timeout_seconds: float | None = None,
        chunk_size: int | None = None,
        expected_sha256: str | None = None,
    ) -> CopyResult:
        """Atomically copy *src* into *dest_dir* via staging file, verification, and fsync.

        Lifecycle:
        1. Validate *src* exists and is a regular file.
        2. Stage in *dest_dir* using ``mkstemp`` (same filesystem for atomic replace).
        3. Clone via Linux ``FICLONE`` ioctl; fall back to chunked stream copy ONLY on
           ``EOPNOTSUPP`` / ``ENOTSUP`` / ``EXDEV`` / ``EINVAL``.
        4. Compute SHA-256 and enforce size/hash verification before renaming.
        5. ``fsync(tmp_fd)`` -> close -> resolve destination -> ``os.replace`` -> ``fsync(dir_fd)``.
        """
        src_path = Path(src)
        dest_dir_path = Path(dest_dir)
        if not src_path.exists() or not src_path.is_file():
            raise LibraryWriteError(f"Source file does not exist or is not a regular file: {src_path}")

        effective_chunk = self.chunk_size if chunk_size is None else chunk_size
        if effective_chunk <= 0:
            raise ValueError("chunk_size must be positive")

        effective_timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = None if effective_timeout is None else time.monotonic() + effective_timeout

        dest_dir_path.mkdir(parents=True, exist_ok=True)

        src_fd: int | None = None
        tmp_fd: int | None = None
        tmp_path: Path | None = None
        replaced = False

        try:
            src_fd = os.open(str(src_path), os.O_RDONLY)
            src_stat = os.fstat(src_fd)
            if not stat.S_ISREG(src_stat.st_mode):
                raise LibraryWriteError(f"Source path is not a regular file: {src_path}")
            src_size = src_stat.st_size

            tmp_fd, tmp_name = tempfile.mkstemp(
                dir=str(dest_dir_path),
                prefix=".import_",
                suffix=".tmp",
            )
            tmp_path = Path(tmp_name)

            self._check_deadline(deadline, "staging initialization")

            if self._try_reflink(src_fd, tmp_fd):
                method = "reflink"
                reflink_succeeded = True
                sha256 = self._hash_and_verify_fd(tmp_fd, src_size, effective_chunk, deadline)
                bytes_written = src_size
            else:
                method = "stream_copy"
                reflink_succeeded = False
                bytes_written, sha256 = self._stream_copy_and_hash(
                    src_fd, tmp_fd, src_size, effective_chunk, deadline
                )

            if expected_sha256 is not None and sha256 != expected_sha256:
                raise LibraryWriteVerificationError(
                    f"SHA-256 verification failed for {src_path}: "
                    f"expected {expected_sha256}, got {sha256}"
                )

            os.fchmod(tmp_fd, 0o644)
            os.fsync(tmp_fd)
            os.close(tmp_fd)
            tmp_fd = None

            final_dst = self._resolve_destination(dest_dir_path, dest_name, sha256)
            os.replace(str(tmp_path), str(final_dst))
            replaced = True
            self._fsync_dir(dest_dir_path)

            return CopyResult(
                method=method,
                reflink_succeeded=reflink_succeeded,
                bytes_written=bytes_written,
                sha256=sha256,
                destination=final_dst,
            )
        except LibraryWriteError:
            raise
        except OSError as err:
            raise LibraryWriteError(
                f"Atomic library write failed for {src_path} into {dest_dir_path}: {err}"
            ) from err
        finally:
            if src_fd is not None:
                os.close(src_fd)
            if tmp_fd is not None:
                os.close(tmp_fd)
            if not replaced and tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def _check_deadline(deadline: float | None, phase: str) -> None:
        if deadline is not None and time.monotonic() > deadline:
            raise LibraryWriteTimeoutError(f"Library file write timed out during {phase}")

    @staticmethod
    def _try_reflink(src_fd: int, tmp_fd: int) -> bool:
        try:
            fcntl.ioctl(tmp_fd, _FICLONE, src_fd)
            return True
        except OSError as err:
            if err.errno in _REFLINK_FALLBACK_ERRNOS:
                return False
            raise LibraryWriteError(f"Reflink clone failed with non-fallback error: {err}") from err

    def _hash_and_verify_fd(
        self,
        fd: int,
        expected_size: int,
        chunk_size: int,
        deadline: float | None,
    ) -> str:
        actual_size = os.fstat(fd).st_size
        if actual_size != expected_size:
            raise LibraryWriteVerificationError(
                f"Reflinked staging size mismatch: expected {expected_size} bytes, got {actual_size}"
            )

        os.lseek(fd, 0, os.SEEK_SET)
        hasher = hashlib.sha256()
        bytes_read = 0
        while True:
            self._check_deadline(deadline, "reflink SHA-256 verification")
            chunk = os.read(fd, chunk_size)
            if not chunk:
                break
            self._check_deadline(deadline, "reflink SHA-256 verification")
            hasher.update(chunk)
            bytes_read += len(chunk)

        if bytes_read != expected_size:
            raise LibraryWriteVerificationError(
                f"Reflinked read length mismatch: expected {expected_size} bytes, read {bytes_read}"
            )
        return hasher.hexdigest()

    def _stream_copy_and_hash(
        self,
        src_fd: int,
        tmp_fd: int,
        expected_size: int,
        chunk_size: int,
        deadline: float | None,
    ) -> tuple[int, str]:
        os.lseek(src_fd, 0, os.SEEK_SET)
        os.ftruncate(tmp_fd, 0)
        os.lseek(tmp_fd, 0, os.SEEK_SET)

        hasher = hashlib.sha256()
        bytes_written = 0
        while True:
            self._check_deadline(deadline, "stream copy")
            chunk = os.read(src_fd, chunk_size)
            if not chunk:
                break
            self._check_deadline(deadline, "stream copy")
            hasher.update(chunk)

            view = memoryview(chunk)
            offset = 0
            while offset < len(view):
                written = os.write(tmp_fd, view[offset:])
                if written <= 0:
                    raise LibraryWriteVerificationError("Zero-byte write while staging library file")
                offset += written
                bytes_written += written

        if bytes_written != expected_size:
            raise LibraryWriteVerificationError(
                f"Stream copy size mismatch: expected {expected_size} bytes, wrote {bytes_written}"
            )

        actual_size = os.fstat(tmp_fd).st_size
        if actual_size != expected_size:
            raise LibraryWriteVerificationError(
                f"Staged file size mismatch: expected {expected_size} bytes, got {actual_size}"
            )

        return bytes_written, hasher.hexdigest()

    @staticmethod
    def _resolve_destination(
        dest_dir: Path,
        dest_name: str | Path | Callable[[str], str | Path],
        sha256: str,
    ) -> Path:
        resolved = dest_name(sha256) if callable(dest_name) else dest_name
        candidate = Path(resolved)
        final_dst = candidate if candidate.is_absolute() else dest_dir / candidate
        if final_dst.parent.resolve() != dest_dir.resolve():
            raise LibraryWriteError(
                f"Resolved destination {final_dst} must remain directly inside {dest_dir}"
            )
        return final_dst

    @staticmethod
    def _fsync_dir(dest_dir: Path) -> None:
        dir_fd = os.open(str(dest_dir), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def write_atomic(
    src: Path | str,
    dest_dir: Path | str,
    dest_name: str | Path | Callable[[str], str | Path],
    *,
    timeout_seconds: float | None = LibraryFileWriter.DEFAULT_TIMEOUT_SECONDS,
    chunk_size: int = LibraryFileWriter.DEFAULT_CHUNK_SIZE,
    expected_sha256: str | None = None,
) -> CopyResult:
    """Convenience wrapper executing an atomic copy via :class:`LibraryFileWriter`."""
    return LibraryFileWriter(
        chunk_size=chunk_size,
        timeout_seconds=timeout_seconds,
    ).write_atomic(src, dest_dir, dest_name, expected_sha256=expected_sha256)


def copy_sidecar_atomic(
    src: Path | str,
    dst: Path | str,
    *,
    overwrite: bool = False,
) -> bool:
    """Atomically copy a sidecar file (.cue/.srt/.vtt/.json) with explicit skip-if-exists policy.

    Returns ``True`` if copied, ``False`` if *dst* already exists and *overwrite* is ``False``.
    """
    src_path = Path(src)
    dst_path = Path(dst)
    if dst_path.exists() and not overwrite:
        return False
    LibraryFileWriter().write_atomic(src_path, dst_path.parent, dst_path.name)
    return True
