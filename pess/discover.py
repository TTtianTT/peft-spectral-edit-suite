"""
Discover training runs and build manifests.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any

from .config import RunManifestEntry, PESSConfig, TASK_EVAL_MAP
from .io import save_json, load_json
from .utils import get_logger, compute_run_hash, get_timestamp


def parse_run_path(run_path: Path, runs_root: Path) -> Optional[Dict[str, Any]]:
    """
    Parse a run directory path to extract metadata.

    Expected structures:
        1. {runs_root}/{base_model_slug}/{task}/{peft_method}/{profile}/{rank}/seed{N}/
        2. {runs_root}/{task}/{peft_method}/{profile}/{rank}/seed{N}/
           (when runs_root already contains base_model_slug)

    Args:
        run_path: Path to the run directory
        runs_root: Root directory containing runs

    Returns:
        Dictionary with parsed metadata or None if invalid
    """
    try:
        rel_path = run_path.relative_to(runs_root)
        parts = rel_path.parts

        # Try to extract base_model_slug from runs_root name
        # e.g., /path/to/runs/meta-llama-Llama-3.1-8B -> base_model_slug = meta-llama-Llama-3.1-8B
        runs_root_name = runs_root.name

        # Check if runs_root name looks like a model slug (contains known patterns)
        is_model_slug_root = any(
            pattern in runs_root_name.lower()
            for pattern in ["llama", "mistral", "qwen", "gemma", "phi", "gpt"]
        )

        if is_model_slug_root:
            # Structure: task/peft_method/profile/rank/seed (5 parts)
            if len(parts) < 5:
                return None

            base_model_slug = runs_root_name
            task = parts[0]
            peft_method = parts[1]
            profile = parts[2]
            rank_str = parts[3]
            seed_str = parts[4]
        else:
            # Structure: base_model_slug/task/peft_method/profile/rank/seed (6 parts)
            if len(parts) < 6:
                return None

            base_model_slug = parts[0]
            task = parts[1]
            peft_method = parts[2]
            profile = parts[3]
            rank_str = parts[4]
            seed_str = parts[5]

        # Validate task
        if task not in TASK_EVAL_MAP:
            return None

        # Parse seed
        seed_match = re.match(r"seed(\d+)", seed_str)
        if not seed_match:
            return None
        seed = int(seed_match.group(1))

        # Convert base_model_slug to HF format
        # e.g., "meta-llama-Llama-3.1-8B" -> "meta-llama/Llama-3.1-8B"
        # Known org prefixes that have hyphens
        known_orgs = ["meta-llama", "mistralai", "microsoft", "google", "openai", "huggingface"]
        base_model = None
        for org in known_orgs:
            if base_model_slug.startswith(org + "-"):
                base_model = org + "/" + base_model_slug[len(org) + 1:]
                break
        if base_model is None:
            # Fallback: replace first hyphen
            base_model = base_model_slug.replace("-", "/", 1)

        return {
            "base_model_slug": base_model_slug,
            "base_model": base_model,
            "task": task,
            "peft_method": peft_method,
            "profile": profile,
            "rank": rank_str,
            "seed": seed,
        }
    except Exception:
        return None


def is_checkpoint_dir(path: Path) -> bool:
    """
    Check if a directory is a checkpoint directory (to be excluded).

    Args:
        path: Directory path

    Returns:
        True if this is a checkpoint directory
    """
    name = path.name
    return name.startswith("checkpoint-") or name.startswith("checkpoint_")


def discover_runs(
    runs_root: Path,
    tasks: Optional[List[str]] = None,
    peft_methods: Optional[List[str]] = None,
    ranks: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    require_adapter: bool = True,
) -> List[RunManifestEntry]:
    """
    Discover training runs under runs_root.

    Args:
        runs_root: Root directory containing runs
        tasks: Filter by task names (None = all)
        peft_methods: Filter by PEFT methods (None = all)
        ranks: Filter by rank strings (None = all)
        seeds: Filter by seed values (None = all)
        require_adapter: Only include runs with adapter files

    Returns:
        List of RunManifestEntry objects
    """
    logger = get_logger()
    runs_root = Path(runs_root)

    if not runs_root.exists():
        logger.error(f"Runs root does not exist: {runs_root}")
        return []

    entries = []

    # Walk the directory tree looking for seed* directories
    for seed_dir in runs_root.rglob("seed*"):
        if not seed_dir.is_dir():
            continue

        # Skip checkpoint directories
        if any(is_checkpoint_dir(p) for p in seed_dir.parents):
            continue

        # Parse the path
        parsed = parse_run_path(seed_dir, runs_root)
        if parsed is None:
            continue

        # Apply filters
        if tasks and parsed["task"] not in tasks:
            continue
        if peft_methods and parsed["peft_method"] not in peft_methods:
            continue
        if ranks and parsed["rank"] not in ranks:
            continue
        if seeds and parsed["seed"] not in seeds:
            continue

        # Check for adapter files
        adapter_config_path = seed_dir / "adapter_config.json"
        adapter_weights_safetensors = seed_dir / "adapter_model.safetensors"
        adapter_weights_bin = seed_dir / "adapter_model.bin"

        has_adapter = adapter_config_path.exists() and (
            adapter_weights_safetensors.exists() or adapter_weights_bin.exists()
        )

        if require_adapter and not has_adapter:
            continue

        # Load adapter config if available
        adapter_config = None
        if adapter_config_path.exists():
            try:
                with open(adapter_config_path) as f:
                    adapter_config = json.load(f)
            except Exception:
                pass

        # Load run args if available
        run_args = None
        run_args_path = seed_dir / "run_args.json"
        if run_args_path.exists():
            try:
                with open(run_args_path) as f:
                    run_args = json.load(f)
            except Exception:
                pass

        # Create run ID
        run_id = compute_run_hash(
            parsed["base_model"],
            parsed["task"],
            parsed["peft_method"],
            parsed["rank"],
            parsed["seed"],
        )

        entry = RunManifestEntry(
            run_id=run_id,
            run_path=str(seed_dir),
            base_model=parsed["base_model"],
            task=parsed["task"],
            peft_method=parsed["peft_method"],
            profile=parsed["profile"],
            rank=parsed["rank"],
            seed=parsed["seed"],
            has_adapter=has_adapter,
            adapter_config=adapter_config,
            run_args=run_args,
        )

        entries.append(entry)

    # Sort by task, peft_method, rank, seed
    entries.sort(key=lambda e: (e.task, e.peft_method, e.rank, e.seed))

    logger.info(f"Discovered {len(entries)} runs in {runs_root}")
    return entries


def build_manifest(
    runs_root: Path,
    output_path: Path,
    config: Optional[PESSConfig] = None,
    **filters,
) -> Dict[str, Any]:
    """
    Build a manifest JSON file from discovered runs.

    Args:
        runs_root: Root directory containing runs
        output_path: Path to save manifest JSON
        config: Optional PESSConfig for additional settings
        **filters: Filters passed to discover_runs

    Returns:
        Manifest dictionary
    """
    logger = get_logger()

    # Discover runs
    entries = discover_runs(runs_root, **filters)

    # Build manifest
    manifest = {
        "version": "1.0",
        "created_at": get_timestamp(),
        "runs_root": str(runs_root),
        "filters": filters,
        "total_runs": len(entries),
        "runs_by_task": {},
        "runs": [e.to_dict() for e in entries],
    }

    # Group by task
    for entry in entries:
        task = entry.task
        if task not in manifest["runs_by_task"]:
            manifest["runs_by_task"][task] = 0
        manifest["runs_by_task"][task] += 1

    # Save manifest
    save_json(output_path, manifest)
    logger.info(f"Saved manifest to {output_path}")

    return manifest


def load_manifest(manifest_path: Path) -> List[RunManifestEntry]:
    """
    Load runs from a manifest file.

    Args:
        manifest_path: Path to manifest JSON

    Returns:
        List of RunManifestEntry objects
    """
    data = load_json(manifest_path)
    return [RunManifestEntry.from_dict(r) for r in data.get("runs", [])]


def filter_manifest(
    entries: List[RunManifestEntry],
    tasks: Optional[List[str]] = None,
    peft_methods: Optional[List[str]] = None,
    ranks: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
) -> List[RunManifestEntry]:
    """
    Filter manifest entries.

    Args:
        entries: List of RunManifestEntry objects
        tasks: Filter by task names
        peft_methods: Filter by PEFT methods
        ranks: Filter by rank strings
        seeds: Filter by seeds

    Returns:
        Filtered list
    """
    result = entries

    if tasks:
        result = [e for e in result if e.task in tasks]
    if peft_methods:
        result = [e for e in result if e.peft_method in peft_methods]
    if ranks:
        result = [e for e in result if e.rank in ranks]
    if seeds:
        result = [e for e in result if e.seed in seeds]

    return result


def print_manifest_summary(entries: List[RunManifestEntry]):
    """Print a summary of manifest entries."""
    logger = get_logger()

    # Count by task
    by_task = {}
    for e in entries:
        by_task[e.task] = by_task.get(e.task, 0) + 1

    # Count by peft_method
    by_method = {}
    for e in entries:
        by_method[e.peft_method] = by_method.get(e.peft_method, 0) + 1

    logger.info(f"Total runs: {len(entries)}")
    logger.info(f"By task: {by_task}")
    logger.info(f"By method: {by_method}")
