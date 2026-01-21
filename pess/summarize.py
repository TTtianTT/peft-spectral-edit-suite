"""
Summarize and aggregate results to CSV, JSONL, and Markdown tables.
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Any

from .config import PESSConfig, TASK_EVAL_MAP, SUPPORTED_POLICIES, EvalStatus
from .io import read_jsonl, write_csv, save_json
from .utils import get_logger


def is_successful_result(result: Dict[str, Any]) -> bool:
    """
    Check if a result represents a successful evaluation.

    Uses the status field if available (new format), falls back to
    checking for error field (backwards compatibility).

    Args:
        result: Result dictionary

    Returns:
        True if the result is successful
    """
    # New format: use status field
    if "status" in result:
        return result["status"] == EvalStatus.OK

    # Backwards compatibility: check error field
    return result.get("error") is None


def summarize_results(
    config: PESSConfig,
    output_md: Optional[Path] = None,
    output_csv: Optional[Path] = None,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Aggregate results and generate summary tables.

    Args:
        config: PESSConfig
        output_md: Path for Markdown summary
        output_csv: Path for CSV summary
        output_json: Path for JSON summary

    Returns:
        Summary dictionary
    """
    logger = get_logger()

    # Load results
    results_path = config.results_dir / "results.jsonl"
    if not results_path.exists():
        logger.warning(f"No results found at {results_path}")
        return {"error": "No results found"}

    results = read_jsonl(results_path)
    logger.info(f"Loaded {len(results)} results")

    # Filter out errors using status column (with backwards compatibility)
    valid_results = [r for r in results if is_successful_result(r)]
    error_results = [r for r in results if not is_successful_result(r)]

    logger.info(f"Valid results: {len(valid_results)}, Errors: {len(error_results)}")

    # Organize by task and policy
    by_task_policy = defaultdict(lambda: defaultdict(list))
    for r in valid_results:
        task = r.get("task", "unknown")
        policy = r.get("policy", "unknown")
        by_task_policy[task][policy].append(r)

    # Compute statistics
    summary = {
        "total_results": len(results),
        "valid_results": len(valid_results),
        "error_results": len(error_results),
        "tasks": {},
        "by_task_policy": {},
    }

    for task in sorted(by_task_policy.keys()):
        summary["tasks"][task] = {}
        summary["by_task_policy"][task] = {}

        for policy in sorted(by_task_policy[task].keys()):
            policy_results = by_task_policy[task][policy]
            values = [r.get("metric_value", 0.0) for r in policy_results]

            if values:
                mean_val = sum(values) / len(values)
                min_val = min(values)
                max_val = max(values)
            else:
                mean_val = min_val = max_val = 0.0

            summary["by_task_policy"][task][policy] = {
                "count": len(policy_results),
                "mean": mean_val,
                "min": min_val,
                "max": max_val,
                "metric_name": policy_results[0].get("metric_name", "score") if policy_results else "score",
            }

            if policy == "baseline":
                summary["tasks"][task]["baseline"] = mean_val

    # Calculate deltas from baseline
    for task in summary["by_task_policy"]:
        baseline = summary["tasks"].get(task, {}).get("baseline", 0.0)
        for policy in summary["by_task_policy"][task]:
            mean_val = summary["by_task_policy"][task][policy]["mean"]
            summary["by_task_policy"][task][policy]["delta"] = mean_val - baseline
            summary["by_task_policy"][task][policy]["delta_pct"] = (
                (mean_val - baseline) / baseline * 100 if baseline > 0 else 0
            )

    # Generate Markdown
    if output_md:
        md_content = generate_markdown_summary(summary, valid_results)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        with open(output_md, "w") as f:
            f.write(md_content)
        logger.info(f"Saved Markdown summary to {output_md}")

    # Generate summary CSV
    if output_csv:
        csv_records = generate_summary_csv_records(summary)
        write_csv(output_csv, csv_records, lock=False)
        logger.info(f"Saved CSV summary to {output_csv}")

    # Save JSON summary
    if output_json:
        save_json(output_json, summary)
        logger.info(f"Saved JSON summary to {output_json}")

    return summary


def generate_markdown_summary(summary: Dict[str, Any], results: List[Dict]) -> str:
    """Generate Markdown summary report."""
    lines = [
        "# PESS Evaluation Summary",
        "",
        f"**Total evaluations:** {summary['total_results']}",
        f"**Successful:** {summary['valid_results']}",
        f"**Errors:** {summary['error_results']}",
        "",
    ]

    # Main results table
    lines.extend([
        "## Results by Task and Policy",
        "",
        "| Task | Policy | Count | Mean | Min | Max | Delta | Delta % |",
        "|------|--------|-------|------|-----|-----|-------|---------|",
    ])

    for task in sorted(summary["by_task_policy"].keys()):
        for policy in sorted(summary["by_task_policy"][task].keys()):
            stats = summary["by_task_policy"][task][policy]
            delta = stats.get("delta", 0)
            delta_pct = stats.get("delta_pct", 0)
            delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
            delta_pct_str = f"+{delta_pct:.2f}%" if delta_pct >= 0 else f"{delta_pct:.2f}%"

            lines.append(
                f"| {task} | {policy} | {stats['count']} | {stats['mean']:.4f} | "
                f"{stats['min']:.4f} | {stats['max']:.4f} | {delta_str} | {delta_pct_str} |"
            )

    lines.append("")

    # Per-task breakdowns
    for task in sorted(summary["by_task_policy"].keys()):
        lines.extend([
            f"### {task.upper()}",
            "",
            f"Evaluation type: **{TASK_EVAL_MAP.get(task, task)}**",
            "",
        ])

        # Bar chart representation
        policies = sorted(summary["by_task_policy"][task].keys())
        max_val = max(
            summary["by_task_policy"][task][p]["mean"]
            for p in policies
        ) or 1.0

        for policy in policies:
            mean = summary["by_task_policy"][task][policy]["mean"]
            bar_len = int(mean / max_val * 30)
            bar = "█" * bar_len + "░" * (30 - bar_len)
            lines.append(f"- **{policy:15s}**: {bar} {mean:.4f}")

        lines.append("")

    # Error summary
    if summary["error_results"] > 0:
        lines.extend([
            "## Errors",
            "",
            "Some evaluations failed. Check the detailed logs for more information.",
            "",
        ])

        # Group errors by type
        error_counts = defaultdict(int)
        for r in results:
            # This is valid results, errors are in original list
            pass

        lines.append("")

    # Footer
    lines.extend([
        "---",
        "*Generated by PESS (PEFT Spectral Edit Suite)*",
    ])

    return "\n".join(lines)


def generate_summary_csv_records(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate records for summary CSV."""
    records = []

    for task in sorted(summary["by_task_policy"].keys()):
        for policy in sorted(summary["by_task_policy"][task].keys()):
            stats = summary["by_task_policy"][task][policy]
            records.append({
                "task": task,
                "policy": policy,
                "eval_type": TASK_EVAL_MAP.get(task, task),
                "count": stats["count"],
                "mean": stats["mean"],
                "min": stats["min"],
                "max": stats["max"],
                "delta": stats.get("delta", 0),
                "delta_pct": stats.get("delta_pct", 0),
                "metric_name": stats.get("metric_name", "score"),
            })

    return records


def print_summary_table(summary: Dict[str, Any]):
    """Print summary table to console."""
    logger = get_logger()

    logger.info("")
    logger.info("=" * 80)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 80)

    header = f"{'Task':<12} {'Policy':<15} {'Count':>6} {'Mean':>8} {'Delta':>10}"
    logger.info(header)
    logger.info("-" * len(header))

    for task in sorted(summary.get("by_task_policy", {}).keys()):
        for policy in sorted(summary["by_task_policy"][task].keys()):
            stats = summary["by_task_policy"][task][policy]
            delta = stats.get("delta", 0)
            delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"

            logger.info(
                f"{task:<12} {policy:<15} {stats['count']:>6} "
                f"{stats['mean']:>8.4f} {delta_str:>10}"
            )

    logger.info("=" * 80)


def compare_policies(
    results: List[Dict[str, Any]],
    baseline_policy: str = "baseline",
    comparison_policies: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compare policies against baseline.

    Args:
        results: List of result dictionaries
        baseline_policy: Name of baseline policy
        comparison_policies: Policies to compare (default: all non-baseline)

    Returns:
        Comparison summary
    """
    if comparison_policies is None:
        comparison_policies = [p for p in SUPPORTED_POLICIES if p != baseline_policy]

    # Group results (only successful ones)
    by_run_task = defaultdict(lambda: defaultdict(dict))
    for r in results:
        if not is_successful_result(r):
            continue
        run_id = r.get("run_id")
        task = r.get("task")
        policy = r.get("policy")
        by_run_task[run_id][task][policy] = r.get("metric_value", 0)

    # Compute deltas
    comparisons = defaultdict(lambda: defaultdict(list))

    for run_id, tasks in by_run_task.items():
        for task, policies in tasks.items():
            baseline_val = policies.get(baseline_policy, 0)

            for policy in comparison_policies:
                if policy in policies:
                    delta = policies[policy] - baseline_val
                    comparisons[task][policy].append({
                        "run_id": run_id,
                        "baseline": baseline_val,
                        "value": policies[policy],
                        "delta": delta,
                    })

    # Aggregate
    summary = {}
    for task in comparisons:
        summary[task] = {}
        for policy in comparisons[task]:
            deltas = [c["delta"] for c in comparisons[task][policy]]
            summary[task][policy] = {
                "count": len(deltas),
                "mean_delta": sum(deltas) / len(deltas) if deltas else 0,
                "wins": sum(1 for d in deltas if d > 0),
                "ties": sum(1 for d in deltas if d == 0),
                "losses": sum(1 for d in deltas if d < 0),
            }

    return summary
