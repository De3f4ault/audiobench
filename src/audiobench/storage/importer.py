import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from audiobench.core.settings import get_settings
from audiobench.storage.library_writer import LibraryFileWriter


class BackgroundImporter:
    def __init__(self, max_workers: int = 4):
        self.settings = get_settings()
        self.library_dir = self.settings.data_dir / "library"
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers = max_workers
        self._lock = threading.Lock()
        self._reserved_names: set[str] = set()

        self.progress_callback: Callable[[int, int, str], None] | None = None
        self.file_done_callback: Callable[[Path, Path, str], None] | None = None

    def set_callbacks(
        self,
        progress: Callable[[int, int, str], None] | None = None,
        file_done: Callable[[Path, Path, str], None] | None = None,
    ) -> None:
        """Set callbacks for progress tracking.

        progress(total_bytes, copied_bytes, filename)
        file_done(original_path, new_path, engine)
        """
        self.progress_callback = progress
        self.file_done_callback = file_done

    def _process_single_import(self, allocation: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single file import (runs in thread pool)."""
        source_path: Path = allocation["file"]
        engine: str = allocation["engine"]
        # Generate True Fast Content Hash
        import hashlib

        from audiobench.core.db_session import get_session
        from audiobench.storage.models import AudioFileRecord

        def compute_fast_hash(fp: Path) -> str:
            hasher = hashlib.md5()
            hasher.update(str(fp.stat().st_size).encode())
            with open(fp, "rb") as f:
                hasher.update(f.read(1024 * 1024))
            return hasher.hexdigest()

        file_hash = compute_fast_hash(source_path)

        # Deduplication Check
        with get_session() as session:
            existing = session.query(AudioFileRecord).filter_by(file_hash=file_hash).first()
            if existing:
                # If duplicate, immediately skip the heavy copy process
                if self.progress_callback:
                    self.progress_callback(
                        source_path.stat().st_size, source_path.stat().st_size, source_path.name
                    )
                res = {
                    "source": source_path,
                    "destination": Path(existing.file_path),
                    "engine": engine,
                    "is_duplicate": True,
                    "file_hash": file_hash,
                    "existing_id": existing.id,
                }
                for k in ("companion_file", "tqs_score"):
                    if k in allocation:
                        res[k] = allocation[k]
                return res

        reserved_name: str | None = None

        def _reserve_unique_name(_sha256: str) -> str:
            nonlocal reserved_name
            with self._lock:
                candidate = source_path.name
                counter = 1
                while (self.library_dir / candidate).exists() or candidate in self._reserved_names:
                    candidate = f"{source_path.stem}_{counter}{source_path.suffix}"
                    counter += 1
                self._reserved_names.add(candidate)
                reserved_name = candidate
                return candidate

        writer = LibraryFileWriter()
        try:
            copy_result = writer.write_atomic(
                source_path,
                self.library_dir,
                _reserve_unique_name,
            )
        finally:
            if reserved_name is not None:
                with self._lock:
                    self._reserved_names.discard(reserved_name)

        destination = copy_result.destination
        if self.progress_callback:
            self.progress_callback(
                copy_result.bytes_written,
                copy_result.bytes_written,
                destination.name,
            )
        if self.file_done_callback:
            self.file_done_callback(source_path, destination, engine)
        res = {
            "source": source_path,
            "destination": destination,
            "engine": engine,
            "is_duplicate": False,
            "file_hash": file_hash,
            "copy_method": copy_result.method,
        }
        for k in ("companion_file", "tqs_score"):
            if k in allocation:
                res[k] = allocation[k]
        return res

    def run_import_jobs(self, allocations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run all imports in parallel using ThreadPoolExecutor."""
        results = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_allocation = {
                executor.submit(self._process_single_import, alloc): alloc for alloc in allocations
            }

            for future in as_completed(future_to_allocation):
                try:
                    result = future.result()
                    if result:
                        with self._lock:
                            results.append(result)
                except Exception:
                    pass

        return results
