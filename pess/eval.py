"""
Evaluation of adapters on various tasks.

Supports:
- GSM8K (for metamath)
- HumanEval (for magicoder)
- IFEval (for alpaca)
- CommonsenseQA (for csqa)
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

from .config import (
    TaskConfig,
    EvalResult,
    RunManifestEntry,
    PESSConfig,
    TASK_EVAL_MAP,
)
from .io import save_json, load_json, append_jsonl, append_csv, get_result_fieldnames
from .utils import (
    get_logger,
    get_timestamp,
    GPUAssigner,
    format_duration,
    is_adapter_valid,
)
from .edit import get_edited_adapter_path, get_base_model_for_run


# Eval type to metric name mapping
EVAL_TYPE_METRICS = {
    "gsm8k": "accuracy",
    "humaneval": "pass@1",
    "ifeval": "compliance_rate",
    "csqa": "accuracy",
}


def build_eval_command(
    eval_type: str,
    base_model: str,
    adapter_dir: Path,
    output_dir: Path,
    task_config: TaskConfig,
    config: PESSConfig,
) -> Tuple[List[str], Path, str]:
    """
    Build evaluation command.

    Args:
        eval_type: Type of evaluation (gsm8k, humaneval, ifeval, csqa)
        base_model: Base model identifier
        adapter_dir: Path to adapter
        output_dir: Directory for eval outputs
        task_config: Task configuration
        config: PESSConfig

    Returns:
        Tuple of (command_list, pythonpath_root, expected_output_file)
    """
    peft_sft_lab_root = Path(config.peft_sft_lab_root)
    lora_spectral_edit_root = Path(config.lora_spectral_edit_root)

    output_dir.mkdir(parents=True, exist_ok=True)

    if eval_type == "gsm8k":
        # Use lora-spectral-edit's eval
        cmd = [
            sys.executable, "-m", "lora_spectral_edit", "eval",
            "--base_model", base_model,
            "--lora_dir", str(adapter_dir),
            "--eval_profile", "paper_math",
            "--seed", str(task_config.seed),
            "--out_json", str(output_dir / "metrics_gsm8k.json"),
        ]
        if task_config.max_samples > 0:
            cmd.extend(["--max_samples", str(task_config.max_samples)])
        return cmd, lora_spectral_edit_root / "src", "metrics_gsm8k.json"

    elif eval_type == "humaneval":
        # Use lora-spectral-edit's humaneval eval
        cmd = [
            sys.executable, "-m", "lora_spectral_edit", "eval-humaneval",
            "--base_model", base_model,
            "--lora_dir", str(adapter_dir),
            "--eval_profile", "paper_code_main",
            "--seed", str(task_config.seed),
            "--out_json", str(output_dir / "metrics_humaneval.json"),
            "--n_generations", str(task_config.n_generations),
        ]
        return cmd, lora_spectral_edit_root / "src", "metrics_humaneval.json"

    elif eval_type == "ifeval":
        # Use peft-sft-lab's ifeval
        cmd = [
            sys.executable, "-m", "finetune.eval.eval_ifeval",
            "--base_model", base_model,
            "--adapter_dir", str(adapter_dir),
            "--output_dir", str(output_dir),
            "--seed", str(task_config.seed),
        ]
        if task_config.use_vllm:
            cmd.append("--use_vllm")
        if task_config.max_samples > 0:
            cmd.extend(["--max_samples", str(task_config.max_samples)])
        return cmd, peft_sft_lab_root / "src", "metrics.json"

    elif eval_type == "csqa":
        # Use peft-sft-lab's csqa
        cmd = [
            sys.executable, "-m", "finetune.eval.eval_csqa",
            "--base_model", base_model,
            "--adapter_dir", str(adapter_dir),
            "--output_dir", str(output_dir),
            "--seed", str(task_config.seed),
        ]
        if task_config.use_vllm:
            cmd.append("--use_vllm")
        if task_config.max_samples > 0:
            cmd.extend(["--max_samples", str(task_config.max_samples)])
        return cmd, peft_sft_lab_root / "src", "metrics.json"

    else:
        raise ValueError(f"Unknown eval type: {eval_type}")


def parse_eval_output(
    eval_type: str,
    output_dir: Path,
    output_file: str,
) -> Tuple[str, float]:
    """
    Parse evaluation output to extract metrics.

    Args:
        eval_type: Type of evaluation
        output_dir: Directory containing output
        output_file: Output file name

    Returns:
        Tuple of (metric_name, metric_value)
    """
    output_path = output_dir / output_file

    if not output_path.exists():
        raise FileNotFoundError(f"Output file not found: {output_path}")

    with open(output_path) as f:
        data = json.load(f)

    metric_name = EVAL_TYPE_METRICS.get(eval_type, "score")

    if eval_type == "gsm8k":
        # lora-spectral-edit format
        metric_value = data.get("accuracy", data.get("score", 0.0))

    elif eval_type == "humaneval":
        # lora-spectral-edit format
        metric_value = data.get("pass@1", data.get("pass_at_1", 0.0))

    elif eval_type == "ifeval":
        # peft-sft-lab format
        metric_value = data.get("compliance_rate", data.get("accuracy", 0.0))
        metric_name = "compliance_rate"

    elif eval_type == "csqa":
        # peft-sft-lab format
        metric_value = data.get("accuracy", 0.0)

    else:
        metric_value = data.get("accuracy", data.get("score", 0.0))

    return metric_name, float(metric_value)


def evaluate_adapter(
    entry: RunManifestEntry,
    policy: str,
    task: str,
    config: PESSConfig,
    task_config: Optional[TaskConfig] = None,
    gpu_id: Optional[int] = None,
) -> EvalResult:
    """
    Evaluate a single adapter on a task.

    Args:
        entry: RunManifestEntry
        policy: Policy name (determines which adapter to eval)
        task: Task name
        config: PESSConfig
        task_config: Optional TaskConfig
        gpu_id: GPU to use

    Returns:
        EvalResult
    """
    logger = get_logger()
    start_time = time.time()

    # Determine adapter path
    if policy == "baseline":
        # For baseline, use the original adapter if edit wasn't done
        edited_path = get_edited_adapter_path(entry, policy, config)
        if is_adapter_valid(edited_path):
            adapter_dir = edited_path
        else:
            adapter_dir = Path(entry.run_path)
    else:
        adapter_dir = get_edited_adapter_path(entry, policy, config)

    # Validate adapter
    if not is_adapter_valid(adapter_dir):
        return EvalResult(
            run_id=entry.run_id,
            run_path=entry.run_path,
            policy=policy,
            task=task,
            eval_type=TASK_EVAL_MAP.get(task, task),
            metric_name="error",
            metric_value=0.0,
            error=f"Invalid adapter at {adapter_dir}",
            timestamp=get_timestamp(),
            gpu_id=gpu_id,
        )

    # Get eval type
    eval_type = TASK_EVAL_MAP.get(task, task)

    # Task config defaults
    if task_config is None:
        task_config = TaskConfig(
            task=task,
            eval_type=eval_type,
            use_vllm=config.use_vllm,
        )

    # Get base model
    base_model = get_base_model_for_run(entry)

    # Build output directory
    eval_output_dir = config.results_dir / "eval_outputs" / entry.run_id / policy / task

    try:
        # Build command
        cmd, pythonpath_root, output_file = build_eval_command(
            eval_type=eval_type,
            base_model=base_model,
            adapter_dir=adapter_dir,
            output_dir=eval_output_dir,
            task_config=task_config,
            config=config,
        )

        # Set up environment
        env = os.environ.copy()
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["PYTHONPATH"] = str(pythonpath_root) + ":" + env.get("PYTHONPATH", "")

        logger.info(f"Evaluating {entry.run_id}/{policy} on {task} (GPU {gpu_id})")
        logger.debug(f"Command: {' '.join(cmd)}")

        # Run evaluation
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout
        )

        duration = time.time() - start_time

        if result.returncode != 0:
            error_msg = result.stderr[:1000] if result.stderr else "Unknown error"
            logger.error(f"Eval failed for {entry.run_id}/{policy}/{task}: {error_msg}")
            return EvalResult(
                run_id=entry.run_id,
                run_path=entry.run_path,
                policy=policy,
                task=task,
                eval_type=eval_type,
                metric_name="error",
                metric_value=0.0,
                edited_adapter_path=str(adapter_dir),
                eval_output_path=str(eval_output_dir),
                gpu_id=gpu_id,
                duration_seconds=duration,
                error=error_msg,
                timestamp=get_timestamp(),
            )

        # Parse output
        metric_name, metric_value = parse_eval_output(
            eval_type, eval_output_dir, output_file
        )

        logger.info(
            f"Eval complete: {entry.run_id}/{policy}/{task} = "
            f"{metric_name}: {metric_value:.4f} ({format_duration(duration)})"
        )

        return EvalResult(
            run_id=entry.run_id,
            run_path=entry.run_path,
            policy=policy,
            task=task,
            eval_type=eval_type,
            metric_name=metric_name,
            metric_value=metric_value,
            edited_adapter_path=str(adapter_dir),
            eval_output_path=str(eval_output_dir),
            gpu_id=gpu_id,
            duration_seconds=duration,
            timestamp=get_timestamp(),
            config=task_config.to_dict(),
        )

    except subprocess.TimeoutExpired:
        duration = time.time() - start_time
        return EvalResult(
            run_id=entry.run_id,
            run_path=entry.run_path,
            policy=policy,
            task=task,
            eval_type=eval_type,
            metric_name="error",
            metric_value=0.0,
            error="Evaluation timed out after 2 hours",
            gpu_id=gpu_id,
            duration_seconds=duration,
            timestamp=get_timestamp(),
        )
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"Eval exception for {entry.run_id}/{policy}/{task}: {e}")
        return EvalResult(
            run_id=entry.run_id,
            run_path=entry.run_path,
            policy=policy,
            task=task,
            eval_type=eval_type,
            metric_name="error",
            metric_value=0.0,
            error=str(e),
            gpu_id=gpu_id,
            duration_seconds=duration,
            timestamp=get_timestamp(),
        )


def _eval_worker(args):
    """Worker function for parallel evaluation."""
    entry_dict, policy, task, config_dict, task_config_dict, gpu_id = args

    # Reconstruct objects
    from .config import PESSConfig, TaskConfig, RunManifestEntry

    entry = RunManifestEntry.from_dict(entry_dict)
    config = PESSConfig(**config_dict)
    task_config = TaskConfig(**task_config_dict) if task_config_dict else None

    # Set up logging for worker
    from .utils import setup_logging
    setup_logging(config.log_level, worker_id=gpu_id)

    result = evaluate_adapter(
        entry=entry,
        policy=policy,
        task=task,
        config=config,
        task_config=task_config,
        gpu_id=gpu_id,
    )

    return result.to_dict()


def evaluate_adapters(
    entries: List[RunManifestEntry],
    policies: List[str],
    tasks: List[str],
    config: PESSConfig,
    task_config: Optional[TaskConfig] = None,
    parallel: bool = True,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate multiple adapters on multiple tasks with multiple policies.

    Args:
        entries: List of RunManifestEntry objects
        policies: List of policy names
        tasks: List of task names
        config: PESSConfig
        task_config: Optional TaskConfig
        parallel: Use parallel workers
        skip_existing: Skip evaluations that already have results

    Returns:
        Summary dictionary
    """
    logger = get_logger()

    # Build work items
    work_items = []
    existing_results = set()

    # Load existing results if skip_existing
    results_jsonl = config.results_dir / "results.jsonl"
    if skip_existing and results_jsonl.exists():
        from .io import read_jsonl
        for r in read_jsonl(results_jsonl):
            key = (r.get("run_id"), r.get("policy"), r.get("task"))
            if r.get("error") is None:  # Only skip successful evals
                existing_results.add(key)
        logger.info(f"Found {len(existing_results)} existing results to skip")

    # Create GPU assigner
    gpu_assigner = GPUAssigner(config.cuda_devices)

    for entry in entries:
        # Only evaluate on the task the adapter was trained for
        if entry.task not in tasks:
            continue

        for policy in policies:
            task = entry.task
            key = (entry.run_id, policy, task)

            if skip_existing and key in existing_results:
                logger.debug(f"Skipping existing: {entry.run_id}/{policy}/{task}")
                continue

            gpu_id = gpu_assigner.get_next()

            work_items.append((
                entry.to_dict(),
                policy,
                task,
                config.to_dict(),
                task_config.to_dict() if task_config else None,
                gpu_id,
            ))

    if not work_items:
        logger.info("No work items to process")
        return {"total": 0, "success": 0, "failed": 0}

    logger.info(f"Processing {len(work_items)} evaluation jobs")

    results_summary = {
        "total": len(work_items),
        "success": 0,
        "failed": 0,
        "results": [],
    }

    # Process work items
    if parallel and len(work_items) > 1:
        num_workers = min(config.parallel_workers, len(work_items))
        logger.info(f"Using {num_workers} parallel workers")

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_eval_worker, item): item for item in work_items}

            for future in as_completed(futures):
                try:
                    result_dict = future.result()
                    result = EvalResult.from_dict(result_dict)

                    # Save result incrementally
                    _save_result(result, config)

                    if result.error is None:
                        results_summary["success"] += 1
                    else:
                        results_summary["failed"] += 1

                    results_summary["results"].append(result_dict)

                except Exception as e:
                    logger.error(f"Worker failed: {e}")
                    results_summary["failed"] += 1
    else:
        # Sequential processing
        for item in work_items:
            try:
                result_dict = _eval_worker(item)
                result = EvalResult.from_dict(result_dict)

                # Save result
                _save_result(result, config)

                if result.error is None:
                    results_summary["success"] += 1
                else:
                    results_summary["failed"] += 1

                results_summary["results"].append(result_dict)

            except Exception as e:
                logger.error(f"Evaluation failed: {e}")
                results_summary["failed"] += 1

    logger.info(
        f"Evaluation complete: {results_summary['success']} success, "
        f"{results_summary['failed']} failed"
    )

    return results_summary


def _save_result(result: EvalResult, config: PESSConfig):
    """Save a single result to JSONL and CSV."""
    # Append to JSONL
    append_jsonl(
        config.results_dir / "results.jsonl",
        result.to_dict(),
        lock=True,
    )

    # Append to CSV with subset of fields
    csv_record = {
        "run_id": result.run_id,
        "policy": result.policy,
        "task": result.task,
        "eval_type": result.eval_type,
        "metric_name": result.metric_name,
        "metric_value": result.metric_value,
        "duration_seconds": result.duration_seconds,
        "error": result.error,
        "timestamp": result.timestamp,
    }

    append_csv(
        config.results_dir / "results.csv",
        csv_record,
        fieldnames=[
            "run_id", "policy", "task", "eval_type",
            "metric_name", "metric_value", "duration_seconds",
            "error", "timestamp",
        ],
        lock=True,
    )
