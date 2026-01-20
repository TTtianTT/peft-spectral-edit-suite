"""
CLI entrypoint for PESS (PEFT Spectral Edit Suite).

Usage:
    pess discover --runs_root <path> [options]
    pess edit --runs_root <path> [options]
    pess eval --runs_root <path> [options]
    pess sweep --runs_root <path> [options]
    pess summarize [options]
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .config import PESSConfig, SUPPORTED_POLICIES, TASK_EVAL_MAP


def parse_csv_list(value: str) -> List[str]:
    """Parse comma-separated list."""
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def parse_int_list(value: str) -> List[int]:
    """Parse comma-separated int list."""
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def add_common_args(parser: argparse.ArgumentParser):
    """Add common arguments to a parser."""
    parser.add_argument(
        "--out_root",
        type=str,
        default="./artifacts",
        help="Output root directory (default: ./artifacts)",
    )
    parser.add_argument(
        "--peft_sft_lab_root",
        type=str,
        default="/home/zailongtian/workspace/peft-sft-lab",
        help="Path to peft-sft-lab repository",
    )
    parser.add_argument(
        "--lora_spectral_edit_root",
        type=str,
        default="/home/zailongtian/workspace/lora-spectral-edit",
        help="Path to lora-spectral-edit repository",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed (default: 42)",
    )


def add_filter_args(parser: argparse.ArgumentParser):
    """Add filter arguments to a parser."""
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated list of tasks to include (default: all)",
    )
    parser.add_argument(
        "--peft_methods",
        type=str,
        default=None,
        help="Comma-separated list of PEFT methods to include (default: all)",
    )
    parser.add_argument(
        "--ranks",
        type=str,
        default=None,
        help="Comma-separated list of ranks to include (default: all)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated list of seeds to include (default: all)",
    )


def add_gpu_args(parser: argparse.ArgumentParser):
    """Add GPU arguments to a parser."""
    parser.add_argument(
        "--cuda_devices",
        type=str,
        default="0,1,2,3",
        help="Comma-separated list of CUDA device IDs (0-3 only, default: 0,1,2,3)",
    )
    parser.add_argument(
        "--parallel_workers",
        type=int,
        default=4,
        help="Number of parallel workers (default: 4)",
    )


def cmd_discover(args: argparse.Namespace):
    """Run the discover command."""
    from .discover import build_manifest
    from .utils import setup_logging, get_timestamp

    setup_logging(args.log_level)

    # Parse filters
    tasks = parse_csv_list(args.tasks) if args.tasks else None
    peft_methods = parse_csv_list(args.peft_methods) if args.peft_methods else None
    ranks = parse_csv_list(args.ranks) if args.ranks else None
    seeds = parse_int_list(args.seeds) if args.seeds else None

    # Build output path
    out_root = Path(args.out_root)
    manifests_dir = out_root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    output_path = manifests_dir / f"manifest_{get_timestamp().replace(':', '-')}.json"

    manifest = build_manifest(
        runs_root=Path(args.runs_root),
        output_path=output_path,
        tasks=tasks,
        peft_methods=peft_methods,
        ranks=ranks,
        seeds=seeds,
    )

    print(f"\nManifest saved to: {output_path}")
    print(f"Total runs discovered: {manifest['total_runs']}")
    print(f"Runs by task: {manifest['runs_by_task']}")


def cmd_edit(args: argparse.Namespace):
    """Run the edit command."""
    from .config import RunManifestEntry
    from .discover import load_manifest, discover_runs
    from .edit import edit_adapters
    from .utils import setup_logging, GPUAssigner

    setup_logging(args.log_level)

    # Build config
    config = PESSConfig(
        runs_root=args.runs_root,
        out_root=args.out_root,
        peft_sft_lab_root=args.peft_sft_lab_root,
        lora_spectral_edit_root=args.lora_spectral_edit_root,
        cuda_devices=parse_int_list(args.cuda_devices),
        global_seed=args.seed,
        log_level=args.log_level,
    )
    config.ensure_dirs()

    # Get entries
    if args.manifest:
        entries = load_manifest(Path(args.manifest))
    else:
        tasks = parse_csv_list(args.tasks) if args.tasks else None
        peft_methods = parse_csv_list(args.peft_methods) if args.peft_methods else None
        ranks = parse_csv_list(args.ranks) if args.ranks else None
        seeds = parse_int_list(args.seeds) if args.seeds else None

        entries = discover_runs(
            runs_root=Path(args.runs_root),
            tasks=tasks,
            peft_methods=peft_methods,
            ranks=ranks,
            seeds=seeds,
        )

    if not entries:
        print("No runs found to edit.")
        return

    # Get policies
    policies = parse_csv_list(args.policies) if args.policies else SUPPORTED_POLICIES

    # Edit
    gpu_assigner = GPUAssigner(config.cuda_devices)
    results = edit_adapters(
        entries=entries,
        policies=policies,
        config=config,
        gpu_assigner=gpu_assigner,
        skip_existing=not args.force,
    )

    print(f"\nEdit complete:")
    print(f"  Success: {results['success']}")
    print(f"  Skipped: {results['skipped']}")
    print(f"  Failed: {results['failed']}")


def cmd_eval(args: argparse.Namespace):
    """Run the eval command."""
    from .config import RunManifestEntry, TaskConfig
    from .discover import load_manifest, discover_runs
    from .eval import evaluate_adapters
    from .utils import setup_logging

    setup_logging(args.log_level)

    # Build config
    config = PESSConfig(
        runs_root=args.runs_root,
        out_root=args.out_root,
        peft_sft_lab_root=args.peft_sft_lab_root,
        lora_spectral_edit_root=args.lora_spectral_edit_root,
        cuda_devices=parse_int_list(args.cuda_devices),
        use_vllm=args.use_vllm,
        parallel_workers=args.parallel_workers,
        global_seed=args.seed,
        log_level=args.log_level,
    )
    config.ensure_dirs()

    # Get entries
    if args.manifest:
        entries = load_manifest(Path(args.manifest))
    else:
        tasks = parse_csv_list(args.tasks) if args.tasks else list(TASK_EVAL_MAP.keys())
        peft_methods = parse_csv_list(args.peft_methods) if args.peft_methods else None
        ranks = parse_csv_list(args.ranks) if args.ranks else None
        seeds = parse_int_list(args.seeds) if args.seeds else None

        entries = discover_runs(
            runs_root=Path(args.runs_root),
            tasks=tasks,
            peft_methods=peft_methods,
            ranks=ranks,
            seeds=seeds,
        )

    if not entries:
        print("No runs found to evaluate.")
        return

    # Get policies and tasks
    policies = parse_csv_list(args.policies) if args.policies else SUPPORTED_POLICIES
    tasks = parse_csv_list(args.tasks) if args.tasks else list(TASK_EVAL_MAP.keys())

    # Evaluate
    results = evaluate_adapters(
        entries=entries,
        policies=policies,
        tasks=tasks,
        config=config,
        parallel=not args.sequential,
        skip_existing=not args.force,
    )

    print(f"\nEvaluation complete:")
    print(f"  Success: {results['success']}")
    print(f"  Failed: {results['failed']}")
    print(f"\nResults saved to: {config.results_dir}")


def cmd_sweep(args: argparse.Namespace):
    """Run the sweep command (discover -> edit -> eval -> summarize)."""
    from .sweep import run_sweep
    from .utils import setup_logging

    setup_logging(args.log_level)

    # Parse arguments
    tasks = parse_csv_list(args.tasks) if args.tasks else None
    policies = parse_csv_list(args.policies) if args.policies else None
    peft_methods = parse_csv_list(args.peft_methods) if args.peft_methods else None
    ranks = parse_csv_list(args.ranks) if args.ranks else None
    seeds = parse_int_list(args.seeds) if args.seeds else None
    cuda_devices = parse_int_list(args.cuda_devices)

    # Build config
    config = PESSConfig(
        runs_root=args.runs_root,
        out_root=args.out_root,
        peft_sft_lab_root=args.peft_sft_lab_root,
        lora_spectral_edit_root=args.lora_spectral_edit_root,
        cuda_devices=cuda_devices,
        use_vllm=args.use_vllm,
        parallel_workers=args.parallel_workers,
        peft_methods=peft_methods,
        ranks=ranks,
        seeds=seeds,
        global_seed=args.seed,
        log_level=args.log_level,
    )

    # Run sweep
    results = run_sweep(
        runs_root=args.runs_root,
        tasks=tasks,
        policies=policies,
        config=config,
        skip_existing=not args.force,
        parallel=not args.sequential,
        max_runs=args.max_runs,
    )

    print(f"\nSweep complete!")
    print(f"Results: {config.results_dir}")
    print(f"Reports: {config.reports_dir}")


def cmd_summarize(args: argparse.Namespace):
    """Run the summarize command."""
    from .summarize import summarize_results, print_summary_table
    from .utils import setup_logging

    setup_logging(args.log_level)

    config = PESSConfig(
        out_root=args.out_root,
        log_level=args.log_level,
    )

    output_md = Path(args.out_root) / "reports" / "summary.md"
    output_csv = Path(args.out_root) / "results" / "summary.csv"
    output_json = Path(args.out_root) / "reports" / "summary.json"

    summary = summarize_results(
        config=config,
        output_md=output_md,
        output_csv=output_csv,
        output_json=output_json,
    )

    print_summary_table(summary)
    print(f"\nSummary saved to:")
    print(f"  Markdown: {output_md}")
    print(f"  CSV: {output_csv}")
    print(f"  JSON: {output_json}")


def main():
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="pess",
        description="PEFT Spectral Edit Suite - Unified toolkit for LoRA spectral editing and evaluation",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"pess {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Discover command
    discover_parser = subparsers.add_parser(
        "discover",
        help="Scan runs_root and build manifest JSON",
    )
    discover_parser.add_argument(
        "--runs_root",
        type=str,
        required=True,
        help="Root directory containing training runs",
    )
    add_common_args(discover_parser)
    add_filter_args(discover_parser)

    # Edit command
    edit_parser = subparsers.add_parser(
        "edit",
        help="Generate edited adapters for selected runs and policies",
    )
    edit_parser.add_argument(
        "--runs_root",
        type=str,
        required=True,
        help="Root directory containing training runs",
    )
    edit_parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to manifest JSON (alternative to runs_root scanning)",
    )
    edit_parser.add_argument(
        "--policies",
        type=str,
        default=None,
        help=f"Comma-separated policies (default: all). Options: {','.join(SUPPORTED_POLICIES)}",
    )
    edit_parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-editing even if output exists",
    )
    add_common_args(edit_parser)
    add_filter_args(edit_parser)
    add_gpu_args(edit_parser)

    # Eval command
    eval_parser = subparsers.add_parser(
        "eval",
        help="Evaluate baseline and edited adapters on tasks",
    )
    eval_parser.add_argument(
        "--runs_root",
        type=str,
        required=True,
        help="Root directory containing training runs",
    )
    eval_parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to manifest JSON (alternative to runs_root scanning)",
    )
    eval_parser.add_argument(
        "--policies",
        type=str,
        default=None,
        help=f"Comma-separated policies (default: all). Options: {','.join(SUPPORTED_POLICIES)}",
    )
    eval_parser.add_argument(
        "--use_vllm",
        action="store_true",
        default=True,
        help="Use vLLM for evaluation (default: True)",
    )
    eval_parser.add_argument(
        "--no_vllm",
        action="store_true",
        help="Disable vLLM, use transformers instead",
    )
    eval_parser.add_argument(
        "--sequential",
        action="store_true",
        help="Run evaluations sequentially instead of in parallel",
    )
    eval_parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-evaluation even if results exist",
    )
    add_common_args(eval_parser)
    add_filter_args(eval_parser)
    add_gpu_args(eval_parser)

    # Sweep command
    sweep_parser = subparsers.add_parser(
        "sweep",
        help="End-to-end: discover -> edit -> eval -> summarize",
    )
    sweep_parser.add_argument(
        "--runs_root",
        type=str,
        required=True,
        help="Root directory containing training runs",
    )
    sweep_parser.add_argument(
        "--policies",
        type=str,
        default=None,
        help=f"Comma-separated policies (default: all). Options: {','.join(SUPPORTED_POLICIES)}",
    )
    sweep_parser.add_argument(
        "--use_vllm",
        action="store_true",
        default=True,
        help="Use vLLM for evaluation (default: True)",
    )
    sweep_parser.add_argument(
        "--no_vllm",
        action="store_true",
        help="Disable vLLM, use transformers instead",
    )
    sweep_parser.add_argument(
        "--sequential",
        action="store_true",
        help="Run evaluations sequentially instead of in parallel",
    )
    sweep_parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-processing even if outputs exist",
    )
    sweep_parser.add_argument(
        "--max_runs",
        type=int,
        default=None,
        help="Maximum runs per task (for testing)",
    )
    add_common_args(sweep_parser)
    add_filter_args(sweep_parser)
    add_gpu_args(sweep_parser)

    # Summarize command
    summarize_parser = subparsers.add_parser(
        "summarize",
        help="Aggregate results to CSV/JSONL/Markdown tables",
    )
    add_common_args(summarize_parser)

    # Parse args
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Handle --no_vllm flag
    if hasattr(args, "no_vllm") and args.no_vllm:
        args.use_vllm = False

    # Dispatch to command
    commands = {
        "discover": cmd_discover,
        "edit": cmd_edit,
        "eval": cmd_eval,
        "sweep": cmd_sweep,
        "summarize": cmd_summarize,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
