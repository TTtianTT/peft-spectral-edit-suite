"""
Configuration dataclasses and constants for PESS.
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
import hashlib


class EditPolicy(str, Enum):
    """Supported spectral editing policies."""
    BASELINE = "baseline"
    RANDOM_INDEX = "random_index"
    SMOOTH_ABS = "smooth_abs"
    ABS_SELECT = "abs_select"
    GRAD_DIRECTION = "grad_direction"


SUPPORTED_POLICIES = [p.value for p in EditPolicy]


# Task to evaluation type mapping
TASK_EVAL_MAP = {
    "metamath": "gsm8k",      # GSM8K 5-shot
    "magicoder": "humaneval", # HumanEval pass@1
    "alpaca": "ifeval",       # IFEval compliance
    "csqa": "csqa",           # CommonsenseQA accuracy
}


@dataclass
class EditConfig:
    """Configuration for spectral editing."""
    policy: str = "abs_select"

    # Core edit parameters
    core_frac: float = 0.2
    noise_frac: float = 0.2
    amp_factor: float = 1.25
    sup_factor: float = 0.80
    mid_factor: float = 1.0
    min_core_k: int = 1

    # Smooth abs parameters
    smooth_temperature: float = 0.35
    smooth_center_q: float = 0.5
    smooth_align_mid: bool = True

    # Gradient direction parameters
    eta: float = 0.2
    update_mode: str = "multiplicative"
    asymmetric_update: bool = True
    eta_suppress: float = 2.0
    eta_enhance: float = 0.2

    # Common parameters
    grad_norm: str = "mean_abs"
    preserve_energy: str = "l1"
    sigma_clip_min: float = 0.0

    # Calibration parameters
    calib_samples: int = 32
    calib_batch_size: int = 2

    # Target modules
    target_modules: List[str] = field(default_factory=lambda: ["down_proj", "o_proj"])
    layer_min: int = 0
    layer_max: int = 10**9

    # Seed for reproducibility
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def for_policy(cls, policy: str, **kwargs) -> "EditConfig":
        """Create config with defaults for a specific policy."""
        defaults = {
            "baseline": {},
            "random_index": {
                "core_frac": 0.2,
                "noise_frac": 0.2,
                "amp_factor": 1.25,
                "sup_factor": 0.80,
            },
            "smooth_abs": {
                "smooth_temperature": 0.35,
                "smooth_center_q": 0.5,
                "smooth_align_mid": True,
            },
            "abs_select": {
                "core_frac": 0.2,
                "noise_frac": 0.2,
                "amp_factor": 1.25,
                "sup_factor": 0.80,
            },
            "grad_direction": {
                "eta": 0.2,
                "update_mode": "multiplicative",
                "asymmetric_update": True,
                "eta_suppress": 2.0,
                "eta_enhance": 0.2,
            },
        }
        cfg = defaults.get(policy, {})
        cfg.update(kwargs)
        cfg["policy"] = policy
        return cls(**cfg)


@dataclass
class RunManifestEntry:
    """Manifest entry for a single training run."""
    run_id: str
    run_path: str
    base_model: str
    task: str
    peft_method: str
    profile: str
    rank: str
    seed: int
    has_adapter: bool
    adapter_config: Optional[Dict[str, Any]] = None
    run_args: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunManifestEntry":
        """Create from dictionary."""
        return cls(**d)

    def compute_hash(self) -> str:
        """Compute a short hash for this run."""
        content = f"{self.base_model}_{self.task}_{self.peft_method}_{self.rank}_{self.seed}"
        return hashlib.md5(content.encode()).hexdigest()[:12]


@dataclass
class TaskConfig:
    """Configuration for a specific task evaluation."""
    task: str
    eval_type: str
    use_vllm: bool = True
    max_samples: int = -1
    seed: int = 0

    # GSM8K specific
    num_fewshot: int = 5

    # HumanEval specific
    n_generations: int = 50

    # Common generation params
    temperature: float = 0.0
    max_tokens: int = 512

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class EvalStatus:
    """Status values for evaluation results."""
    OK = "ok"
    FAILED = "failed"


@dataclass
class EvalResult:
    """Result of an evaluation run."""
    run_id: str
    run_path: str
    policy: str
    task: str
    eval_type: str
    metric_name: str
    metric_value: float
    status: str = EvalStatus.OK  # "ok" or "failed"
    edited_adapter_path: Optional[str] = None
    eval_output_path: Optional[str] = None
    gpu_id: Optional[int] = None
    duration_seconds: Optional[float] = None
    error: Optional[str] = None
    error_type: Optional[str] = None  # e.g., "vllm_init", "timeout", "adapter_invalid"
    full_traceback: Optional[str] = None  # Full traceback for debugging
    runtime_info: Optional[Dict[str, Any]] = None  # CUDA memory, vLLM version, etc.
    retry_count: int = 0  # Number of retries attempted
    timestamp: Optional[str] = None
    config: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvalResult":
        """Create from dictionary."""
        # Handle backwards compatibility for results without new fields
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        # Set defaults for missing new fields
        if "status" not in filtered:
            filtered["status"] = EvalStatus.FAILED if filtered.get("error") else EvalStatus.OK
        return cls(**filtered)

    @property
    def is_success(self) -> bool:
        """Check if this result represents a successful evaluation."""
        return self.status == EvalStatus.OK and self.error is None


@dataclass
class PESSConfig:
    """Global configuration for PESS."""
    # Paths
    runs_root: str = ""
    out_root: str = "./artifacts"
    peft_sft_lab_root: str = "/home/zailongtian/workspace/peft-sft-lab"
    lora_spectral_edit_root: str = "/home/zailongtian/workspace/lora-spectral-edit"

    # Tasks
    tasks: List[str] = field(default_factory=lambda: ["metamath", "magicoder", "alpaca", "csqa"])

    # Policies
    policies: List[str] = field(default_factory=lambda: SUPPORTED_POLICIES)

    # GPU settings
    cuda_devices: List[int] = field(default_factory=lambda: [0, 1, 2, 3])

    # Execution settings
    use_vllm: bool = True
    parallel_workers: int = 4

    # Filters
    peft_methods: Optional[List[str]] = None
    ranks: Optional[List[str]] = None
    seeds: Optional[List[int]] = None

    # Reproducibility
    global_seed: int = 42
    capture_git_hash: bool = True

    # Logging
    log_level: str = "INFO"

    @property
    def manifests_dir(self) -> Path:
        return Path(self.out_root) / "manifests"

    @property
    def edited_adapters_dir(self) -> Path:
        return Path(self.out_root) / "edited_adapters"

    @property
    def results_dir(self) -> Path:
        return Path(self.out_root) / "results"

    @property
    def reports_dir(self) -> Path:
        return Path(self.out_root) / "reports"

    def ensure_dirs(self):
        """Ensure all output directories exist."""
        for d in [self.manifests_dir, self.edited_adapters_dir,
                  self.results_dir, self.reports_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def save(self, path: Path):
        """Save config to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "PESSConfig":
        """Load config from JSON file."""
        with open(path) as f:
            return cls(**json.load(f))
