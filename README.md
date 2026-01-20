# PESS - PEFT Spectral Edit Suite

A unified toolkit for LoRA spectral editing and evaluation, integrating:
- **peft-sft-lab**: Training and evaluation pipeline for PEFT methods
- **lora-spectral-edit**: Post-hoc spectral editing of LoRA adapters

## Quick Start

### Installation

```bash
cd /home/zailongtian/workspace/peft-spectral-edit-suite
pip install -e .

# For vLLM support (recommended for faster evaluation)
pip install -e ".[vllm]"
```

### One-Command Full Sweep (Llama-3.1-8B)

```bash
pess sweep \
  --runs_root /home/zailongtian/workspace/peft-sft-lab/runs/meta-llama-Llama-3.1-8B \
  --tasks metamath,magicoder,alpaca,csqa \
  --cuda_devices 0,1,2,3 \
  --use_vllm
```

This will:
1. **Discover** all trained adapters under the runs directory
2. **Edit** each adapter with all 5 policies (baseline + 4 edits)
3. **Evaluate** each edited adapter on its corresponding task
4. **Summarize** results into CSV/Markdown reports

## CLI Commands

### `pess discover` - Scan and Build Manifest

Scans the runs directory and creates a manifest JSON file listing all discovered adapters.

```bash
pess discover \
  --runs_root /path/to/runs \
  --tasks metamath,csqa \
  --out_root ./artifacts
```

### `pess edit` - Generate Edited Adapters

Applies spectral editing policies to adapters.

```bash
pess edit \
  --runs_root /path/to/runs \
  --policies baseline,abs_select,smooth_abs \
  --cuda_devices 0,1
```

### `pess eval` - Evaluate Adapters

Evaluates adapters (baseline or edited) on their respective tasks.

```bash
pess eval \
  --runs_root /path/to/runs \
  --policies baseline,abs_select \
  --use_vllm \
  --cuda_devices 0,1,2,3
```

### `pess sweep` - End-to-End Pipeline

Runs the complete pipeline: discover → edit → eval → summarize.

```bash
pess sweep \
  --runs_root /path/to/runs \
  --tasks metamath,magicoder,alpaca,csqa \
  --policies baseline,random_index,smooth_abs,abs_select,grad_direction \
  --cuda_devices 0,1,2,3 \
  --use_vllm
```

### `pess summarize` - Aggregate Results

Generates summary tables from evaluation results.

```bash
pess summarize --out_root ./artifacts
```

## Supported Policies

| Policy | Description |
|--------|-------------|
| `baseline` | No editing (original adapter) |
| `random_index` | Random selection of components (control baseline) |
| `smooth_abs` | Continuous sigmoid gating based on gradient magnitude |
| `abs_select` | Discrete selection: amplify high-gradient, suppress low-gradient |
| `grad_direction` | Gradient descent update on singular values |

## Task-Evaluation Mapping

| Training Task | Evaluation |
|---------------|------------|
| `metamath` | GSM8K (5-shot, greedy) |
| `magicoder` | HumanEval (pass@1) |
| `alpaca` | IFEval (compliance rate) |
| `csqa` | CommonsenseQA (accuracy) |

## Directory Structure

### Runs Directory (Input)

Expected structure under `--runs_root`:

```
{runs_root}/
├── {task}/                          # e.g., metamath, csqa
│   ├── {peft_method}/               # e.g., lora, pissa
│   │   ├── {profile}/               # e.g., profile-paper_math_ift_3ep
│   │   │   ├── {rank}/              # e.g., rank-16
│   │   │   │   └── seed{N}/         # e.g., seed42
│   │   │   │       ├── adapter_config.json
│   │   │   │       ├── adapter_model.safetensors
│   │   │   │       ├── run_args.json
│   │   │   │       └── ...
```

**Note:** `checkpoint-*` directories are automatically excluded.

### Output Directory (Artifacts)

```
./artifacts/
├── manifests/
│   └── manifest_2024-01-15T10-30-00.json
├── edited_adapters/
│   └── {run_id}/
│       ├── baseline/
│       ├── abs_select/
│       ├── smooth_abs/
│       └── ...
├── results/
│   ├── results.jsonl
│   ├── results.csv
│   ├── summary.csv
│   └── eval_outputs/
│       └── {run_id}/{policy}/{task}/
└── reports/
    ├── summary.md
    ├── summary.json
    └── sweep_info.json
```

## GPU Control

- Only CUDA devices 0, 1, 2, 3 are allowed
- Use `--cuda_devices` to specify which GPUs to use
- Parallel workers are distributed across GPUs in round-robin fashion

```bash
# Use only GPUs 0 and 2
pess sweep --runs_root /path/to/runs --cuda_devices 0,2 --parallel_workers 2
```

## Adding a New Policy

1. Add the policy name to `SUPPORTED_POLICIES` in `pess/config.py`
2. Add the mode mapping in `POLICY_TO_MODE` in `pess/edit.py`
3. Implement any policy-specific CLI arguments in `pess/edit.py`
4. Update the policy defaults in `EditConfig.for_policy()` in `pess/config.py`

Example:
```python
# In config.py
class EditPolicy(str, Enum):
    ...
    MY_NEW_POLICY = "my_new_policy"

# In edit.py
POLICY_TO_MODE = {
    ...
    "my_new_policy": "lora_spectral_edit_mode_name",
}
```

## Reproducibility

PESS captures reproducibility information for each sweep:

- Git commit hashes of all three repositories (pess, peft-sft-lab, lora-spectral-edit)
- Git status (clean/dirty) for each repo
- Global random seed
- Python version
- Timestamp

This information is saved to `artifacts/reports/sweep_info.json`.

### Setting Seeds

```bash
pess sweep --runs_root /path/to/runs --seed 42
```

## Smoke Test

Run a quick test on a single adapter:

```bash
# Test with one adapter, two policies, sequential execution
pess sweep \
  --runs_root /home/zailongtian/workspace/peft-sft-lab/runs/meta-llama-Llama-3.1-8B \
  --tasks csqa \
  --policies baseline,abs_select \
  --max_runs 1 \
  --sequential \
  --cuda_devices 0
```

## Programmatic Usage

```python
from pess import (
    discover_runs,
    edit_adapters,
    evaluate_adapters,
    summarize_results,
    PESSConfig,
)

# Build config
config = PESSConfig(
    runs_root="/path/to/runs",
    out_root="./artifacts",
    cuda_devices=[0, 1, 2, 3],
    use_vllm=True,
)
config.ensure_dirs()

# Discover runs
entries = discover_runs(
    runs_root=config.runs_root,
    tasks=["metamath", "csqa"],
)

# Edit adapters
edit_adapters(
    entries=entries,
    policies=["baseline", "abs_select"],
    config=config,
)

# Evaluate
evaluate_adapters(
    entries=entries,
    policies=["baseline", "abs_select"],
    tasks=["metamath", "csqa"],
    config=config,
)

# Summarize
summarize_results(config=config)
```

## Troubleshooting

### "Invalid adapter" errors

Ensure the adapter directory contains:
- `adapter_config.json`
- `adapter_model.safetensors` or `adapter_model.bin`

### vLLM out of memory

- Reduce `--parallel_workers`
- Use fewer `--cuda_devices`
- Use `--no_vllm` to fall back to transformers

### Editing timeout

Editing uses a 30-minute timeout. For very large models, you may need to modify this in `pess/edit.py`.

## Dependencies

Core:
- torch >= 2.0.0
- transformers >= 4.40.0
- peft >= 0.10.0
- datasets >= 2.18.0
- safetensors >= 0.4.0

Optional:
- vllm >= 0.4.0 (for faster evaluation)

External (referenced, not bundled):
- peft-sft-lab (at `/home/zailongtian/workspace/peft-sft-lab`)
- lora-spectral-edit (at `/home/zailongtian/workspace/lora-spectral-edit`)

## License

MIT
