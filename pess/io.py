"""
I/O utilities for PESS: locking, JSONL append, CSV write.
"""

import csv
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


@contextmanager
def file_lock(path: Path):
    """
    Context manager for file locking.

    Uses flock for advisory locking. Creates a .lock file.

    Args:
        path: Path to the file to lock
    """
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    lock_file = open(lock_path, "w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


def append_jsonl(path: Path, record: Dict[str, Any], lock: bool = True):
    """
    Append a record to a JSONL file.

    Args:
        path: Path to JSONL file
        record: Dictionary to append
        lock: Whether to use file locking
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def _write():
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")

    if lock:
        with file_lock(path):
            _write()
    else:
        _write()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """
    Read all records from a JSONL file.

    Args:
        path: Path to JSONL file

    Returns:
        List of dictionaries
    """
    if not path.exists():
        return []

    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    """
    Iterate over records in a JSONL file.

    Args:
        path: Path to JSONL file

    Yields:
        Dictionaries from the file
    """
    if not path.exists():
        return

    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_csv(
    path: Path,
    records: List[Dict[str, Any]],
    fieldnames: Optional[List[str]] = None,
    lock: bool = True,
):
    """
    Write records to a CSV file.

    Args:
        path: Path to CSV file
        records: List of dictionaries
        fieldnames: Column names (auto-detected if None)
        lock: Whether to use file locking
    """
    if not records:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    if fieldnames is None:
        # Collect all keys from all records
        fieldnames = []
        seen = set()
        for r in records:
            for k in r.keys():
                if k not in seen:
                    fieldnames.append(k)
                    seen.add(k)

    def _write():
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)

    if lock:
        with file_lock(path):
            _write()
    else:
        _write()


def append_csv(
    path: Path,
    record: Dict[str, Any],
    fieldnames: List[str],
    lock: bool = True,
):
    """
    Append a record to a CSV file.

    Creates file with header if it doesn't exist.

    Args:
        path: Path to CSV file
        record: Dictionary to append
        fieldnames: Column names
        lock: Whether to use file locking
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def _write():
        file_exists = path.exists() and path.stat().st_size > 0
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)

    if lock:
        with file_lock(path):
            _write()
    else:
        _write()


def save_json(path: Path, data: Any, indent: int = 2):
    """
    Save data to a JSON file.

    Args:
        path: Path to JSON file
        data: Data to save
        indent: Indentation level
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=indent)


def load_json(path: Path) -> Any:
    """
    Load data from a JSON file.

    Args:
        path: Path to JSON file

    Returns:
        Loaded data
    """
    with open(path) as f:
        return json.load(f)


def ensure_dir(path: Path) -> Path:
    """
    Ensure a directory exists.

    Args:
        path: Path to directory

    Returns:
        The same path
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_write(path: Path, content: str):
    """
    Write content to a file atomically.

    Uses a temp file + rename for atomic operation.

    Args:
        path: Path to file
        content: Content to write
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w") as f:
        f.write(content)
    os.rename(temp_path, path)


def copy_adapter_config(src_dir: Path, dst_dir: Path):
    """
    Copy adapter_config.json from source to destination.

    Args:
        src_dir: Source adapter directory
        dst_dir: Destination adapter directory
    """
    src_config = src_dir / "adapter_config.json"
    if src_config.exists():
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_config = dst_dir / "adapter_config.json"
        with open(src_config) as f:
            data = json.load(f)
        with open(dst_config, "w") as f:
            json.dump(data, f, indent=2)


def get_result_fieldnames() -> List[str]:
    """Get standard fieldnames for results CSV."""
    return [
        "run_id",
        "run_path",
        "base_model",
        "task",
        "peft_method",
        "rank",
        "seed",
        "policy",
        "eval_type",
        "metric_name",
        "metric_value",
        "status",
        "edited_adapter_path",
        "eval_output_path",
        "gpu_id",
        "duration_seconds",
        "error",
        "timestamp",
    ]


def append_error_log(
    path: Path,
    error_record: Dict[str, Any],
    lock: bool = True,
):
    """
    Append an error record to the errors JSONL log.

    This provides detailed error information separate from the main results,
    including full tracebacks and runtime information for debugging.

    Args:
        path: Path to errors.jsonl file
        error_record: Dictionary with error details
        lock: Whether to use file locking
    """
    append_jsonl(path, error_record, lock=lock)


def get_error_csv_fieldnames() -> List[str]:
    """Get fieldnames for errors CSV."""
    return [
        "timestamp",
        "run_id",
        "policy",
        "task",
        "eval_type",
        "error_type",
        "error",
        "edited_adapter_path",
        "gpu_id",
        "duration_seconds",
        "retry_count",
    ]
