"""
Spectral editing of LoRA adapters.

This module provides an interface to lora-spectral-edit for editing adapters.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

from .config import (
    EditConfig,
    EditPolicy,
    RunManifestEntry,
    PESSConfig,
    SUPPORTED_POLICIES,
)
from .io import save_json, copy_adapter_config
from .utils import (
    get_logger,
    compute_edit_hash,
    get_timestamp,
    GPUAssigner,
    is_adapter_valid,
)


# Mapping from our policy names to lora-spectral-edit mode names
POLICY_TO_MODE = {
    "baseline": None,  # No editing
    "random_index": "random_index",
    "smooth_abs": "smooth_abs",
    "abs_select": "abs_select",
    "grad_direction": "gd",
}


def get_base_model_for_run(entry: RunManifestEntry) -> str:
    """
    Get the base model identifier for a run.

    Args:
        entry: RunManifestEntry

    Returns:
        Base model string (HuggingFace format)
    """
    # Try to get from adapter_config first (most reliable)
    if entry.adapter_config and "base_model_name_or_path" in entry.adapter_config:
        return entry.adapter_config["base_model_name_or_path"]

    # Try to get from run_args
    if entry.run_args and "base_model" in entry.run_args:
        return entry.run_args["base_model"]

    # Fall back to parsed base_model
    return entry.base_model


def edit_adapter(
    entry: RunManifestEntry,
    policy: str,
    output_dir: Path,
    config: PESSConfig,
    edit_config: Optional[EditConfig] = None,
    gpu_id: Optional[int] = None,
) -> Tuple[bool, Optional[Path], Optional[str]]:
    """
    Edit a single adapter using spectral editing.

    Args:
        entry: RunManifestEntry for the adapter
        policy: Edit policy name
        output_dir: Directory to save edited adapter
        config: PESSConfig
        edit_config: Optional EditConfig (uses defaults for policy if None)
        gpu_id: GPU to use (None = use CUDA_VISIBLE_DEVICES)

    Returns:
        Tuple of (success, output_path, error_message)
    """
    logger = get_logger()

    if policy not in SUPPORTED_POLICIES:
        return False, None, f"Unsupported policy: {policy}"

    run_path = Path(entry.run_path)

    # Validate source adapter
    if not is_adapter_valid(run_path):
        return False, None, f"Invalid adapter at {run_path}"

    # For baseline, just copy the adapter
    if policy == "baseline":
        return _copy_adapter_for_baseline(entry, output_dir, config)

    # For editing policies, call lora-spectral-edit
    if edit_config is None:
        edit_config = EditConfig.for_policy(policy)

    mode = POLICY_TO_MODE.get(policy)
    if mode is None:
        return False, None, f"No mode mapping for policy: {policy}"

    base_model = get_base_model_for_run(entry)

    # Build command
    lse_root = Path(config.lora_spectral_edit_root)
    cmd = [
        sys.executable, "-m", "lora_spectral_edit", "edit",
        "--base_model", base_model,
        "--lora_path", str(run_path),
        "--out_dir", str(output_dir),
        "--mode", mode,
        "--core_frac", str(edit_config.core_frac),
        "--noise_frac", str(edit_config.noise_frac),
        "--amp_factor", str(edit_config.amp_factor),
        "--sup_factor", str(edit_config.sup_factor),
        "--mid_factor", str(edit_config.mid_factor),
        "--calib_samples", str(edit_config.calib_samples),
        "--calib_batch_size", str(edit_config.calib_batch_size),
        "--seed", str(edit_config.seed),
        "--grad_norm", edit_config.grad_norm,
        "--preserve_energy", edit_config.preserve_energy,
    ]

    # Add target modules
    for mod in edit_config.target_modules:
        cmd.extend(["--target_modules", mod])

    # Add policy-specific parameters
    if policy == "smooth_abs":
        cmd.extend([
            "--smooth_temperature", str(edit_config.smooth_temperature),
            "--smooth_center_q", str(edit_config.smooth_center_q),
        ])
        if not edit_config.smooth_align_mid:
            cmd.append("--no_smooth_align_mid")

    elif policy == "grad_direction":
        cmd.extend([
            "--eta", str(edit_config.eta),
            "--update_mode", edit_config.update_mode,
            "--eta_suppress", str(edit_config.eta_suppress),
            "--eta_enhance", str(edit_config.eta_enhance),
        ])
        if edit_config.asymmetric_update:
            cmd.append("--asymmetric_update")

    # Set up environment
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Add lora-spectral-edit to Python path
    env["PYTHONPATH"] = str(lse_root / "src") + ":" + env.get("PYTHONPATH", "")

    logger.info(f"Editing {entry.run_id} with policy {policy}")
    logger.debug(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,  # 30 minutes timeout
            cwd=str(lse_root),
        )

        if result.returncode != 0:
            error_msg = result.stderr[:1000] if result.stderr else "Unknown error"
            logger.error(f"Edit failed for {entry.run_id}: {error_msg}")
            return False, None, error_msg

        # Verify output
        output_path = output_dir
        if not is_adapter_valid(output_path):
            return False, None, "Edit succeeded but output is invalid"

        # Save edit metadata
        edit_meta = {
            "run_id": entry.run_id,
            "source_path": str(run_path),
            "policy": policy,
            "mode": mode,
            "edit_config": edit_config.to_dict(),
            "timestamp": get_timestamp(),
            "base_model": base_model,
        }
        save_json(output_path / "pess_edit_meta.json", edit_meta)

        logger.info(f"Successfully edited {entry.run_id} -> {output_path}")
        return True, output_path, None

    except subprocess.TimeoutExpired:
        return False, None, "Edit timed out after 30 minutes"
    except Exception as e:
        return False, None, str(e)


def _copy_adapter_for_baseline(
    entry: RunManifestEntry,
    output_dir: Path,
    config: PESSConfig,
) -> Tuple[bool, Optional[Path], Optional[str]]:
    """
    Copy adapter for baseline (no editing).

    Args:
        entry: RunManifestEntry
        output_dir: Output directory
        config: PESSConfig

    Returns:
        Tuple of (success, output_path, error_message)
    """
    logger = get_logger()

    try:
        run_path = Path(entry.run_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Copy adapter files
        copy_adapter_config(run_path, output_dir)

        # Copy weights
        for weights_file in ["adapter_model.safetensors", "adapter_model.bin"]:
            src = run_path / weights_file
            if src.exists():
                shutil.copy2(src, output_dir / weights_file)
                break
        else:
            return False, None, "No adapter weights found"

        # Save baseline metadata
        meta = {
            "run_id": entry.run_id,
            "source_path": str(run_path),
            "policy": "baseline",
            "timestamp": get_timestamp(),
        }
        save_json(output_dir / "pess_edit_meta.json", meta)

        logger.info(f"Copied baseline adapter {entry.run_id} -> {output_dir}")
        return True, output_dir, None

    except Exception as e:
        return False, None, str(e)


def get_edited_adapter_path(
    entry: RunManifestEntry,
    policy: str,
    config: PESSConfig,
) -> Path:
    """
    Get the output path for an edited adapter.

    Args:
        entry: RunManifestEntry
        policy: Edit policy
        config: PESSConfig

    Returns:
        Path to edited adapter directory
    """
    # Use run_id and policy for directory naming
    return config.edited_adapters_dir / entry.run_id / policy


def check_edited_adapter_exists(
    entry: RunManifestEntry,
    policy: str,
    config: PESSConfig,
) -> bool:
    """
    Check if an edited adapter already exists.

    Args:
        entry: RunManifestEntry
        policy: Edit policy
        config: PESSConfig

    Returns:
        True if valid edited adapter exists
    """
    path = get_edited_adapter_path(entry, policy, config)
    return is_adapter_valid(path)


def edit_adapters(
    entries: List[RunManifestEntry],
    policies: List[str],
    config: PESSConfig,
    edit_config: Optional[EditConfig] = None,
    gpu_assigner: Optional[GPUAssigner] = None,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """
    Edit multiple adapters with multiple policies.

    Args:
        entries: List of RunManifestEntry objects
        policies: List of policy names
        config: PESSConfig
        edit_config: Optional EditConfig (uses defaults for each policy if None)
        gpu_assigner: Optional GPUAssigner for GPU selection
        skip_existing: Skip if edited adapter already exists

    Returns:
        Summary dictionary with results
    """
    logger = get_logger()

    results = {
        "total": len(entries) * len(policies),
        "success": 0,
        "skipped": 0,
        "failed": 0,
        "details": [],
    }

    for entry in entries:
        for policy in policies:
            output_path = get_edited_adapter_path(entry, policy, config)

            # Skip if exists
            if skip_existing and check_edited_adapter_exists(entry, policy, config):
                logger.info(f"Skipping existing: {entry.run_id}/{policy}")
                results["skipped"] += 1
                results["details"].append({
                    "run_id": entry.run_id,
                    "policy": policy,
                    "status": "skipped",
                })
                continue

            # Get GPU
            gpu_id = gpu_assigner.get_next() if gpu_assigner else None

            # Get edit config for this policy
            policy_edit_config = edit_config
            if policy_edit_config is None:
                policy_edit_config = EditConfig.for_policy(policy)

            # Edit
            success, path, error = edit_adapter(
                entry=entry,
                policy=policy,
                output_dir=output_path,
                config=config,
                edit_config=policy_edit_config,
                gpu_id=gpu_id,
            )

            if success:
                results["success"] += 1
                results["details"].append({
                    "run_id": entry.run_id,
                    "policy": policy,
                    "status": "success",
                    "output_path": str(path),
                })
            else:
                results["failed"] += 1
                results["details"].append({
                    "run_id": entry.run_id,
                    "policy": policy,
                    "status": "failed",
                    "error": error,
                })

    logger.info(
        f"Editing complete: {results['success']} success, "
        f"{results['skipped']} skipped, {results['failed']} failed"
    )

    return results
