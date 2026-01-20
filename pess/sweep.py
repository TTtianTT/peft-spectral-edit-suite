"""
End-to-end sweep: discover -> edit -> eval.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any

from .config import PESSConfig, EditConfig, TaskConfig, SUPPORTED_POLICIES
from .discover import discover_runs, build_manifest, filter_manifest, print_manifest_summary
from .edit import edit_adapters, get_edited_adapter_path, check_edited_adapter_exists
from .eval import evaluate_adapters
from .summarize import summarize_results
from .io import save_json
from .utils import (
    get_logger,
    setup_logging,
    capture_reproducibility_info,
    get_timestamp,
    set_seed,
    GPUAssigner,
)


def run_sweep(
    runs_root: str,
    tasks: Optional[List[str]] = None,
    policies: Optional[List[str]] = None,
    config: Optional[PESSConfig] = None,
    out_root: Optional[str] = None,
    cuda_devices: Optional[List[int]] = None,
    use_vllm: bool = True,
    peft_methods: Optional[List[str]] = None,
    ranks: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    skip_existing: bool = True,
    parallel: bool = True,
    max_runs: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run an end-to-end sweep: discover -> edit -> eval -> summarize.

    Args:
        runs_root: Root directory containing training runs
        tasks: Tasks to include (default: all 4)
        policies: Policies to evaluate (default: all 5)
        config: Optional PESSConfig (created from args if None)
        out_root: Output root directory
        cuda_devices: CUDA devices to use
        use_vllm: Whether to use vLLM for evaluation
        peft_methods: Filter by PEFT methods
        ranks: Filter by ranks
        seeds: Filter by seeds
        skip_existing: Skip existing edited adapters and results
        parallel: Use parallel evaluation
        max_runs: Maximum runs per task (for testing)

    Returns:
        Summary dictionary with all results
    """
    # Build config if not provided
    if config is None:
        config = PESSConfig(
            runs_root=runs_root,
            out_root=out_root or "./artifacts",
            tasks=tasks or ["metamath", "magicoder", "alpaca", "csqa"],
            policies=policies or SUPPORTED_POLICIES,
            cuda_devices=cuda_devices or [0, 1, 2, 3],
            use_vllm=use_vllm,
            peft_methods=peft_methods,
            ranks=ranks,
            seeds=seeds,
        )
    else:
        # Override config with provided args
        if runs_root:
            config.runs_root = runs_root
        if out_root:
            config.out_root = out_root
        if tasks:
            config.tasks = tasks
        if policies:
            config.policies = policies
        if cuda_devices:
            config.cuda_devices = cuda_devices
        config.use_vllm = use_vllm

    # Setup
    setup_logging(config.log_level)
    logger = get_logger()
    set_seed(config.global_seed)
    config.ensure_dirs()

    logger.info("=" * 60)
    logger.info("PESS Sweep Starting")
    logger.info("=" * 60)
    logger.info(f"Runs root: {config.runs_root}")
    logger.info(f"Output root: {config.out_root}")
    logger.info(f"Tasks: {config.tasks}")
    logger.info(f"Policies: {config.policies}")
    logger.info(f"CUDA devices: {config.cuda_devices}")
    logger.info(f"Use vLLM: {config.use_vllm}")

    # Capture reproducibility info
    repro_info = capture_reproducibility_info(config)
    save_json(config.reports_dir / "sweep_info.json", {
        "config": config.to_dict(),
        "reproducibility": repro_info,
        "started_at": get_timestamp(),
    })

    sweep_summary = {
        "config": config.to_dict(),
        "reproducibility": repro_info,
        "started_at": get_timestamp(),
        "stages": {},
    }

    # Stage 1: Discover
    logger.info("-" * 40)
    logger.info("Stage 1: Discover")
    logger.info("-" * 40)

    manifest_path = config.manifests_dir / f"manifest_{get_timestamp().replace(':', '-')}.json"
    manifest = build_manifest(
        runs_root=Path(config.runs_root),
        output_path=manifest_path,
        config=config,
        tasks=config.tasks,
        peft_methods=config.peft_methods,
        ranks=config.ranks,
        seeds=config.seeds,
    )

    entries = [
        __import__("pess.config", fromlist=["RunManifestEntry"]).RunManifestEntry.from_dict(r)
        for r in manifest.get("runs", [])
    ]

    # Apply max_runs limit per task
    if max_runs:
        from collections import defaultdict
        by_task = defaultdict(list)
        for e in entries:
            by_task[e.task].append(e)
        entries = []
        for task, task_entries in by_task.items():
            entries.extend(task_entries[:max_runs])

    print_manifest_summary(entries)
    sweep_summary["stages"]["discover"] = {
        "manifest_path": str(manifest_path),
        "total_runs": len(entries),
        "runs_by_task": manifest.get("runs_by_task", {}),
    }

    if not entries:
        logger.warning("No runs found. Exiting.")
        return sweep_summary

    # Stage 2: Edit
    logger.info("-" * 40)
    logger.info("Stage 2: Edit")
    logger.info("-" * 40)

    gpu_assigner = GPUAssigner(config.cuda_devices)
    edit_results = edit_adapters(
        entries=entries,
        policies=config.policies,
        config=config,
        gpu_assigner=gpu_assigner,
        skip_existing=skip_existing,
    )

    sweep_summary["stages"]["edit"] = edit_results

    # Stage 3: Evaluate
    logger.info("-" * 40)
    logger.info("Stage 3: Evaluate")
    logger.info("-" * 40)

    task_config = TaskConfig(
        task="",  # Will be set per-eval
        eval_type="",
        use_vllm=config.use_vllm,
    )

    eval_results = evaluate_adapters(
        entries=entries,
        policies=config.policies,
        tasks=config.tasks,
        config=config,
        task_config=task_config,
        parallel=parallel,
        skip_existing=skip_existing,
    )

    sweep_summary["stages"]["eval"] = {
        "total": eval_results["total"],
        "success": eval_results["success"],
        "failed": eval_results["failed"],
    }

    # Stage 4: Summarize
    logger.info("-" * 40)
    logger.info("Stage 4: Summarize")
    logger.info("-" * 40)

    summary = summarize_results(
        config=config,
        output_md=config.reports_dir / "summary.md",
        output_csv=config.results_dir / "summary.csv",
    )

    sweep_summary["stages"]["summarize"] = {
        "output_md": str(config.reports_dir / "summary.md"),
        "output_csv": str(config.results_dir / "summary.csv"),
    }

    # Final summary
    sweep_summary["completed_at"] = get_timestamp()
    save_json(config.reports_dir / "sweep_summary.json", sweep_summary)

    logger.info("=" * 60)
    logger.info("PESS Sweep Complete")
    logger.info("=" * 60)
    logger.info(f"Results: {config.results_dir}")
    logger.info(f"Reports: {config.reports_dir}")

    return sweep_summary


def run_quick_test(
    runs_root: str,
    config: Optional[PESSConfig] = None,
    cuda_device: int = 0,
) -> Dict[str, Any]:
    """
    Run a quick smoke test on a single adapter.

    Args:
        runs_root: Root directory containing training runs
        config: Optional PESSConfig
        cuda_device: CUDA device to use

    Returns:
        Summary dictionary
    """
    logger = setup_logging("INFO")
    logger.info("Running quick smoke test...")

    # Build minimal config
    if config is None:
        config = PESSConfig(
            runs_root=runs_root,
            out_root="./artifacts_test",
            tasks=["csqa"],  # Fastest to eval
            policies=["baseline", "abs_select"],  # Just 2 policies
            cuda_devices=[cuda_device],
            use_vllm=True,
            parallel_workers=1,
        )

    # Run sweep with max_runs=1
    return run_sweep(
        runs_root=runs_root,
        config=config,
        max_runs=1,
        skip_existing=False,
        parallel=False,
    )
