# AI Scientist — Multi-Agent Research Pipeline with Progressive GPU Scaling

An automated AI research system that takes a research idea and produces a complete paper, progressively scaling experiments from CPU pilot runs to full GPU training.

## Architecture

```
                         ┌──────────────┐
                         │   PROPOSER   │  idea → detailed proposal
                         └──────┬───────┘
                                │
                         ┌──────▼───────┐
                         │   REVIEWER   │  proposal → critical review
                         └──────┬───────┘
                                │
              ┌─────────────────▼─────────────────────────────────┐
              │          PROGRESSIVE SCALING LOOP                  │
              │                                                    │
              │  for each stage (pilot → small → medium → full):   │
              │                                                    │
              │    ┌────────────────┐                               │
              │    │ SCALING PLANNER│  prev results → go/revise/stop│
              │    └───────┬────────┘                               │
              │            │                                        │
              │    ┌───────▼────────┐                               │
              │    │   ENGINEER     │  plan + context → code        │
              │    └───────┬────────┘                               │
              │            │                                        │
              │    ┌───────▼────────┐     ┌──────────┐             │
              │    │   EXECUTOR     │────▶│ DEBUGGER │ (loop ≤5x)  │
              │    │ (local or SSH) │◀────│          │             │
              │    └───────┬────────┘     └──────────┘             │
              │            │ results                                │
              └────────────┼──────────────────────────────────────┘
                           │
                    ┌──────▼───────┐
                    │   ANALYST    │  all stage results → analysis
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │    WRITER    │  everything → research paper
                    └──────────────┘
```

## Progressive Scaling Stages

| Stage  | Where  | Time   | Model Size | Data Size | Purpose                          |
|--------|--------|--------|------------|-----------|----------------------------------|
| pilot  | CPU    | ~2 min | ~100K      | ~500      | Sanity check — code runs, loss ↓ |
| small  | 1 GPU  | ~15 min| ~5M        | ~5K       | Validate methodology             |
| medium | 1 GPU  | ~1 hr  | ~50M       | ~50K      | HP tuning + ablations            |
| full   | 1+ GPU | ~4 hr  | ~500M      | full      | Paper-quality results            |

Between stages, the **Scaling Planner** agent analyzes previous results and decides:
- **PROCEED**: scale up to next stage
- **REVISE**: fix methodology issues before continuing
- **STOP**: fundamental problems, halt scaling

## Setup

```bash
pip install -r requirements.txt    # anthropic + paramiko
pip install torch numpy             # for running generated experiments locally
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Usage Examples

### 1. Local Only (pilot on CPU)

```bash
python main.py \
    --idea "Can a 2-layer MLP learn modular arithmetic via grokking?" \
    --stages pilot
```

### 2. Lambda Cloud

```bash
# Launch an instance at cloud.lambdalabs.com, get its IP
python main.py \
    --idea "Does curriculum learning help transformers generalize?" \
    --gpu-host 129.146.xx.xx \
    --gpu-key ~/.ssh/lambda_key \
    --gpu-provider lambda \
    --gpu-type A100 \
    --stages pilot,small,medium
```

### 3. Lightning AI

```bash
# Create a Studio at lightning.ai, get SSH access
python main.py \
    --idea "Investigating lottery ticket hypothesis in vision transformers" \
    --gpu-host XXXXX.lightning.ai \
    --gpu-user teamspace \
    --gpu-key ~/.ssh/lightning_key \
    --gpu-provider lightning \
    --stages pilot,small,medium,full
```

### 4. RunPod

```bash
# Launch a GPU pod at runpod.io with SSH enabled
python main.py \
    --idea "Sparse attention mechanisms for long-context transformers" \
    --gpu-host ssh.runpod.io \
    --gpu-port 22345 \
    --gpu-user root \
    --gpu-key ~/.ssh/runpod_key \
    --gpu-provider runpod \
    --gpu-type A100 \
    --stages pilot,small,medium
```

### 5. Vast.ai

```bash
python main.py \
    --idea "Knowledge distillation from large to small language models" \
    --gpu-host ssh5.vast.ai \
    --gpu-port 34567 \
    --gpu-user root \
    --gpu-key ~/.ssh/vast_key \
    --gpu-provider vast \
    --stages pilot,small
```

### 6. Any SSH Machine

```bash
python main.py \
    --idea "Your research idea" \
    --gpu-host your-server.com \
    --gpu-user your_user \
    --gpu-key ~/.ssh/id_rsa \
    --gpu-provider generic \
    --gpu-work-dir /home/your_user/experiments \
    --gpu-conda-env pytorch \
    --gpu-setup-cmd "export NCCL_P2P_DISABLE=1" \
    --stages pilot,small,medium,full
```

### 7. Full Auto (all stages)

```bash
python main.py \
    --idea "Your idea" \
    --gpu-host YOUR_HOST \
    --gpu-key ~/.ssh/YOUR_KEY
    # --stages defaults to "all" = pilot,small,medium,full
```

## CLI Reference

### Core Options

| Flag                    | Default   | Description                          |
|-------------------------|-----------|--------------------------------------|
| `--idea`, `-i`          | (prompt)  | Research idea text                   |
| `--output-dir`, `-o`    | `outputs` | Where to save artifacts              |
| `--max-debug-attempts`  | `5`       | Debug retries per stage              |
| `--api-key`, `-k`       | env var   | Anthropic API key                    |
| `--stages`              | `all`     | Stages: pilot,small,medium,full      |

### GPU Options

| Flag                | Default       | Description                           |
|---------------------|---------------|---------------------------------------|
| `--gpu-host`        | (none)        | SSH hostname/IP                       |
| `--gpu-port`        | `22`          | SSH port                              |
| `--gpu-user`        | from preset   | SSH username                          |
| `--gpu-key`         | (none)        | SSH private key path                  |
| `--gpu-password`    | (none)        | SSH password (alt to key)             |
| `--gpu-provider`    | `generic`     | Provider preset                       |
| `--gpu-type`        | (none)        | GPU model for logging                 |
| `--gpu-count`       | `1`           | Number of GPUs                        |
| `--gpu-work-dir`    | from preset   | Remote working directory              |
| `--gpu-python`      | `python3`     | Python binary on remote               |
| `--gpu-conda-env`   | (none)        | Conda env to activate                 |
| `--gpu-venv`        | (none)        | Virtualenv path to activate           |
| `--gpu-setup-cmd`   | (none)        | Extra setup cmd (repeatable)          |

## Output Structure

```
outputs/
├── 01_proposal.md
├── 02_review.md
├── stage_pilot/
│   ├── scaling_plan.md
│   ├── code.py
│   ├── code_debug_1.py          # if debugging happened
│   ├── workspace/
│   │   └── experiment_pilot.py
│   ├── stdout.txt
│   ├── stderr.txt
│   └── results.json
├── stage_small/
│   ├── scaling_plan.md
│   ├── code.py
│   ├── workspace/
│   │   └── experiment_small.py
│   ├── stdout.txt
│   └── results.json
├── stage_medium/
│   └── ...
├── stage_full/
│   └── ...
├── 05_analysis.md               # cross-stage analysis
├── 06_paper.md                  # final paper
├── pipeline_state.json          # metadata
└── gpu_workspace/               # files fetched from GPU
```

## Project Structure

```
ai-scientist/
├── main.py            # CLI entry point
├── pipeline.py        # Pipeline orchestrator with progressive scaling
├── agents.py          # All 7 agent implementations
├── llm_client.py      # Claude API wrapper (streaming + retries)
├── gpu_executor.py    # SSH-based GPU executor + local executor
├── config.py          # Prompts, GPU presets, scaling stages
├── requirements.txt
└── README.md
```

## How It Works

### Execution Flow
1. **Proposer** generates a research proposal from your idea
2. **Reviewer** critiques the proposal, scores feasibility, mandates revisions
3. For each **scaling stage** (pilot → small → medium → full):
   - **Scaling Planner** reviews previous results, decides PROCEED/REVISE/STOP
   - **Engineer** writes code for this stage, incorporating previous code + results
   - **Executor** runs code (locally for pilot, SSH to GPU for others)
   - **Debugger** fixes errors if execution fails (up to 5 retries)
4. **Analyst** produces cross-stage analysis comparing all results
5. **Writer** synthesizes everything into a complete research paper

### GPU Execution (SSH)
The `GPUExecutor` uses paramiko to:
- SSH into your GPU instance
- Create a working directory
- Install dependencies (torch, numpy)
- Upload the generated code via SFTP
- Execute with `PYTHONUNBUFFERED=1` for real-time streaming
- Stream stdout back to your terminal line-by-line
- Download `results.json` and any other output files via SFTP

### Scaling Intelligence
The **Scaling Planner** is the key agent for progressive scaling. After each stage it:
- Analyzes training curves, final metrics, convergence behavior
- Determines optimal hyperparameters for the next stage (e.g., best LR from pilot → small)
- Decides whether to proceed, revise methodology, or stop
- Plans what new experiments to add (ablations, baselines, HP sweeps)

### Code Evolution
Each stage's code builds on the previous. The engineer receives:
- The previous stage's code as a starting point
- Previous stage's results for setting hyperparameters
- The scaling plan with specific modifications
- The stage's constraints (max epochs, model size, data size, runtime)

## Extending

### Add a Provider
Add a preset to `PROVIDER_PRESETS` in `config.py`:
```python
PROVIDER_PRESETS["my_provider"] = dict(
    user="my_user",
    remote_work_dir="/my/path",
)
```

### Custom Scaling Stages
```python
from config import ScaleStage
my_stages = [
    ScaleStage(name="debug", description="...", run_local=True, max_epochs=2, ...),
    ScaleStage(name="production", description="...", gpu_required=True, num_gpus=4, ...),
]
# Pass to Pipeline(stages=my_stages)
```

### Multi-GPU / Distributed
Set `num_gpus > 1` in a ScaleStage. The engineer prompt will instruct it to use
`DistributedDataParallel`. Your GPU instance needs multiple GPUs available.

### Different Models
Edit `config.py`:
```python
MODEL = "claude-sonnet-4-20250514"  # or any Anthropic model
```
