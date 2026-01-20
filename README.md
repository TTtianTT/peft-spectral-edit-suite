# PESS (PEFT Spectral Edit Suite)

PESS is a CLI and Python library for running LoRA spectral editing experiments end-to-end. It
finds adapter runs, applies spectral edits with `lora-spectral-edit`, evaluates with
`peft-sft-lab`/`lora-spectral-edit`, and summarizes results into CSV and Markdown.

## Features

- Discover and manifest LoRA adapters across training runs.
- Apply five spectral edit policies (baseline + 4 edits).
- Evaluate on GSM8K, HumanEval, IFEval, and CommonsenseQA.
- Multi-GPU execution with optional vLLM acceleration.
- Reproducibility capture (git hashes, seeds, configs).

## Requirements

- Python 3.9+
- CUDA GPUs for editing/eval
- Local checkouts of:
  - `peft-sft-lab` (default: `/home/zailongtian/workspace/peft-sft-lab`)
  - `lora-spectral-edit` (default: `/home/zailongtian/workspace/lora-spectral-edit`)

Override the repo paths with `--peft_sft_lab_root` and `--lora_spectral_edit_root`.

## Install

```bash
pip install -e .
# Optional: vLLM acceleration for evaluation
pip install -e ".[vllm]"
```

## Quick start

```bash
pess sweep \
  --runs_root /path/to/runs/meta-llama-Llama-3.1-8B \
  --tasks metamath,magicoder,alpaca,csqa \
  --cuda_devices 0,1,2,3
```

vLLM is enabled by default for evaluation; disable with `--no_vllm`.

## Command overview

- `pess discover`: Scan runs and write a manifest.
- `pess edit`: Apply spectral edits to adapters.
- `pess eval`: Evaluate baseline and edited adapters.
- `pess sweep`: Discover -> edit -> eval -> summarize.
- `pess summarize`: Aggregate results into CSV/JSON/Markdown.

Examples:

```bash
pess discover --runs_root /path/to/runs --tasks metamath,csqa --out_root ./artifacts
pess edit --runs_root /path/to/runs --policies baseline,abs_select --cuda_devices 0,1
pess eval --runs_root /path/to/runs --policies baseline,abs_select --no_vllm
pess sweep --runs_root /path/to/runs --max_runs 1 --sequential
pess summarize --out_root ./artifacts
```

Common flags:

- `--manifest` use a previously generated manifest (edit/eval).
- `--force` re-run even if outputs exist.
- `--sequential` disable parallel evaluation.
- `--parallel_workers` set worker count (default: 4).
- `--cuda_devices` comma-separated list of GPU IDs (default: 0,1,2,3).

## Runs layout

PESS expects one of these layouts under `--runs_root`:

```
{runs_root}/{base_model_slug}/{task}/{peft_method}/{profile}/{rank}/seed{N}/
```

or when `runs_root` already points at `{base_model_slug}`:

```
{runs_root}/{task}/{peft_method}/{profile}/{rank}/seed{N}/
```

Each `seed{N}` directory must include:

- `adapter_config.json`
- `adapter_model.safetensors` or `adapter_model.bin`

Directories named `checkpoint-*` are ignored.

## Output layout

Default output root is `./artifacts`:

```
artifacts/
  manifests/
  edited_adapters/
  results/
  reports/
```

Key files:

- `artifacts/manifests/manifest_*.json`
- `artifacts/edited_adapters/{run_id}/{policy}/`
- `artifacts/results/results.jsonl` and `artifacts/results/results.csv`
- `artifacts/results/summary.csv`
- `artifacts/reports/summary.md`, `artifacts/reports/summary.json`
- `artifacts/reports/sweep_info.json`, `artifacts/reports/sweep_summary.json`

## Policies

| Policy | Description |
|--------|-------------|
| `baseline` | Original adapter (no edit) |
| `random_index` | Random component selection (control) |
| `smooth_abs` | Continuous sigmoid gating by gradient magnitude |
| `abs_select` | Discrete selection: amplify high-gradient, suppress low-gradient |
| `grad_direction` | Gradient-descent update on singular values |

## Task to evaluation mapping

| Training task | Evaluation |
|--------------|------------|
| `metamath` | GSM8K (5-shot, greedy) |
| `magicoder` | HumanEval (pass@1) |
| `alpaca` | IFEval (compliance rate) |
| `csqa` | CommonsenseQA (accuracy) |

## Programmatic usage

```python
from pess import (
    discover_runs,
    edit_adapters,
    evaluate_adapters,
    summarize_results,
    PESSConfig,
)

config = PESSConfig(
    runs_root="/path/to/runs",
    out_root="./artifacts",
    cuda_devices=[0, 1, 2, 3],
    use_vllm=True,
)
config.ensure_dirs()

entries = discover_runs(
    runs_root=config.runs_root,
    tasks=["metamath", "csqa"],
)

edit_adapters(
    entries=entries,
    policies=["baseline", "abs_select"],
    config=config,
)

evaluate_adapters(
    entries=entries,
    policies=["baseline", "abs_select"],
    tasks=["metamath", "csqa"],
    config=config,
)

summarize_results(config=config)
```

## Adding a new policy

1. Add the policy to `SUPPORTED_POLICIES` in `pess/config.py`.
2. Add a mode mapping in `pess/edit.py` (`POLICY_TO_MODE`).
3. Update defaults in `EditConfig.for_policy()` in `pess/config.py`.

## Reproducibility

`sweep` captures git hashes, environment info, and config values in
`artifacts/reports/sweep_info.json`. A stage summary is saved to
`artifacts/reports/sweep_summary.json`.

## Troubleshooting

- "Invalid adapter": ensure `adapter_config.json` and adapter weights exist.
- vLLM OOM: lower `--parallel_workers`, use fewer `--cuda_devices`, or pass `--no_vllm`.
- Editing timeout: increase the 30-minute timeout in `pess/edit.py` if needed.

## License

MIT
