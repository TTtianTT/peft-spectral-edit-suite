"""
Utility functions for PESS.
"""

import hashlib
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
import random


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    worker_id: Optional[int] = None,
) -> logging.Logger:
    """
    Set up logging with optional file output.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional path to log file
        worker_id: Optional worker ID for multi-worker logging

    Returns:
        Configured logger
    """
    logger = logging.getLogger("pess")
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    logger.handlers = []

    # Format
    if worker_id is not None:
        fmt = f"[%(asctime)s][W{worker_id}][%(levelname)s] %(message)s"
    else:
        fmt = "[%(asctime)s][%(levelname)s] %(message)s"

    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, mode="a")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger() -> logging.Logger:
    """Get the PESS logger."""
    return logging.getLogger("pess")


def compute_run_hash(
    base_model: str,
    task: str,
    peft_method: str,
    rank: str,
    seed: int,
) -> str:
    """
    Compute a short hash for a run configuration.

    Args:
        base_model: Base model name
        task: Task name
        peft_method: PEFT method
        rank: Rank string
        seed: Seed value

    Returns:
        12-character hash string
    """
    content = f"{base_model}|{task}|{peft_method}|{rank}|{seed}"
    return hashlib.md5(content.encode()).hexdigest()[:12]


def compute_edit_hash(
    run_hash: str,
    policy: str,
    edit_config: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Compute a hash for an edited adapter.

    Args:
        run_hash: Hash of the original run
        policy: Edit policy
        edit_config: Optional edit configuration

    Returns:
        12-character hash string
    """
    content = f"{run_hash}|{policy}"
    if edit_config:
        # Include key edit parameters
        for key in ["amp_factor", "sup_factor", "core_frac", "noise_frac", "eta"]:
            if key in edit_config:
                content += f"|{key}={edit_config[key]}"
    return hashlib.md5(content.encode()).hexdigest()[:12]


class GPUAssigner:
    """
    Assigns GPUs to workers in a round-robin fashion.
    """

    def __init__(self, cuda_devices: List[int]):
        """
        Initialize GPU assigner.

        Args:
            cuda_devices: List of allowed CUDA device IDs
        """
        if not cuda_devices:
            raise ValueError("At least one CUDA device is required")

        # Validate devices are in allowed range
        for dev in cuda_devices:
            if dev not in [0, 1, 2, 3]:
                raise ValueError(f"CUDA device {dev} not in allowed range [0,1,2,3]")

        self.cuda_devices = cuda_devices
        self._counter = 0

    def get_next(self) -> int:
        """Get the next GPU ID in round-robin order."""
        gpu = self.cuda_devices[self._counter % len(self.cuda_devices)]
        self._counter += 1
        return gpu

    def get_env_for_gpu(self, gpu_id: int) -> Dict[str, str]:
        """Get environment variables for a specific GPU."""
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        return env


def get_git_hash(repo_path: Path) -> Optional[str]:
    """
    Get the current git commit hash for a repository.

    Args:
        repo_path: Path to git repository

    Returns:
        Short commit hash or None if not a git repo
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def get_git_status(repo_path: Path) -> Optional[str]:
    """
    Check if repository has uncommitted changes.

    Args:
        repo_path: Path to git repository

    Returns:
        "clean" or "dirty" or None if not a git repo
    """
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return "clean" if not result.stdout.strip() else "dirty"
    except Exception:
        pass
    return None


def capture_reproducibility_info(config) -> Dict[str, Any]:
    """
    Capture information for reproducibility.

    Args:
        config: PESSConfig object

    Returns:
        Dictionary with reproducibility info
    """
    info = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "pess_version": "0.1.0",
    }

    # Capture git hashes
    if config.capture_git_hash:
        pess_root = Path(__file__).parent.parent
        info["git_hashes"] = {
            "pess": get_git_hash(pess_root),
            "peft_sft_lab": get_git_hash(Path(config.peft_sft_lab_root)),
            "lora_spectral_edit": get_git_hash(Path(config.lora_spectral_edit_root)),
        }

        info["git_status"] = {
            "pess": get_git_status(pess_root),
            "peft_sft_lab": get_git_status(Path(config.peft_sft_lab_root)),
            "lora_spectral_edit": get_git_status(Path(config.lora_spectral_edit_root)),
        }

    # Seed
    info["global_seed"] = config.global_seed

    return info


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def format_duration(seconds: float) -> str:
    """Format duration in human-readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def sanitize_path_component(s: str) -> str:
    """
    Sanitize a string for use in file paths.

    Args:
        s: Input string

    Returns:
        Sanitized string safe for paths
    """
    # Replace problematic characters
    s = s.replace("/", "-").replace("\\", "-")
    s = s.replace(":", "-").replace(" ", "_")
    return s


def get_timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now().isoformat()


def is_adapter_valid(adapter_path: Path) -> bool:
    """
    Check if an adapter directory contains valid files.

    Args:
        adapter_path: Path to adapter directory

    Returns:
        True if adapter is valid
    """
    config_path = adapter_path / "adapter_config.json"
    weights_safetensors = adapter_path / "adapter_model.safetensors"
    weights_bin = adapter_path / "adapter_model.bin"

    if not config_path.exists():
        return False

    if not (weights_safetensors.exists() or weights_bin.exists()):
        return False

    return True
