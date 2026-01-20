"""
PEFT Spectral Edit Suite (PESS)

A unified toolkit integrating PEFT training/eval from peft-sft-lab
and spectral LoRA editing from lora-spectral-edit.
"""

__version__ = "0.1.0"

from .config import (
    EditPolicy,
    TaskConfig,
    RunManifestEntry,
    PESSConfig,
    SUPPORTED_POLICIES,
    TASK_EVAL_MAP,
)
from .discover import discover_runs, build_manifest
from .edit import edit_adapter, edit_adapters
from .eval import evaluate_adapter, evaluate_adapters
from .sweep import run_sweep
from .summarize import summarize_results

__all__ = [
    "__version__",
    "EditPolicy",
    "TaskConfig",
    "RunManifestEntry",
    "PESSConfig",
    "SUPPORTED_POLICIES",
    "TASK_EVAL_MAP",
    "discover_runs",
    "build_manifest",
    "edit_adapter",
    "edit_adapters",
    "evaluate_adapter",
    "evaluate_adapters",
    "run_sweep",
    "summarize_results",
]
