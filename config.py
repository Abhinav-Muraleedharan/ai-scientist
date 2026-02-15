"""
Configuration for the AI Scientist multi-agent pipeline.
System prompts, model settings, GPU provider configs, and scaling parameters.
"""

import os
from dataclasses import dataclass, field

# ─── Model settings ────────────────────────────────────────────────────────────
MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 16384
TEMPERATURE = 0.7
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# ─── Pipeline settings ─────────────────────────────────────────────────────────
MAX_DEBUG_ATTEMPTS = 5
LOCAL_TIMEOUT = 600       # seconds for local CPU runs
GPU_TIMEOUT = 3600        # seconds for remote GPU runs
OUTPUT_DIR = "outputs"

# ─── GPU Provider Configuration ────────────────────────────────────────────────

@dataclass
class GPUConfig:
    """Configuration for a remote GPU instance."""
    provider: str = "generic"       # generic | lambda | lightning | runpod | vast
    host: str = ""                  # SSH hostname or IP
    port: int = 22                  # SSH port
    user: str = "ubuntu"            # SSH username
    key_path: str = ""              # Path to SSH private key
    password: str = ""              # SSH password (if no key)
    remote_work_dir: str = "/home/ubuntu/ai_scientist"
    python_bin: str = "python3"
    conda_env: str = ""             # conda env to activate
    venv_path: str = ""             # virtualenv to activate
    gpu_count: int = 1
    gpu_type: str = ""              # A100, H100, A10G, etc.
    setup_commands: list = field(default_factory=list)   # extra shell cmds
    pip_packages: list = field(default_factory=lambda: ["torch", "numpy"])

    @property
    def env_activation(self) -> str:
        if self.conda_env:
            return f"source activate {self.conda_env} 2>/dev/null || conda activate {self.conda_env}"
        if self.venv_path:
            return f"source {self.venv_path}/bin/activate"
        return ""


PROVIDER_PRESETS: dict[str, dict] = {
    "lambda": dict(user="ubuntu", remote_work_dir="/home/ubuntu/ai_scientist"),
    "lightning": dict(user="teamspace", remote_work_dir="/teamspace/studios/ai_scientist"),
    "runpod": dict(user="root", remote_work_dir="/workspace/ai_scientist"),
    "vast": dict(user="root", remote_work_dir="/root/ai_scientist"),
}

# ─── Progressive Scaling ──────────────────────────────────────────────────────

@dataclass
class ScaleStage:
    """One stage in the progressive scaling plan."""
    name: str
    description: str
    run_local: bool = False
    max_epochs: int = 10
    max_train_samples: int = 1000
    max_eval_samples: int = 200
    max_model_params: str = "1M"
    max_batch_size: int = 32
    max_runtime_minutes: int = 5
    gpu_required: bool = False
    num_gpus: int = 0
    extra_constraints: str = ""

    def to_prompt(self) -> str:
        lines = [
            f"Stage: {self.name} — {self.description}",
            f"  Max epochs: {self.max_epochs}",
            f"  Max training samples: {self.max_train_samples} (0 = unlimited)",
            f"  Max eval samples: {self.max_eval_samples} (0 = unlimited)",
            f"  Max model size: ~{self.max_model_params} parameters",
            f"  Max batch size: {self.max_batch_size}",
            f"  Max runtime: {self.max_runtime_minutes} minutes",
        ]
        if self.gpu_required:
            lines.append(f"  GPU: required ({self.num_gpus} GPU(s))")
        else:
            lines.append(f"  Run on: {'local CPU' if self.run_local else 'CPU'}")
        if self.extra_constraints:
            lines.append(f"  Constraints: {self.extra_constraints}")
        return "\n".join(lines)


DEFAULT_STAGES = [
    ScaleStage(
        name="pilot",
        description="Quick sanity check — does the code run and the model learn at all?",
        run_local=True,
        max_epochs=5, max_train_samples=500, max_eval_samples=100,
        max_model_params="100K", max_batch_size=16, max_runtime_minutes=2,
        gpu_required=False, num_gpus=0,
        extra_constraints="Tiny model, synthetic/subset data. Verify training loop works, loss decreases.",
    ),
    ScaleStage(
        name="small",
        description="Small-scale — validate methodology with proper evaluation.",
        run_local=False,
        max_epochs=20, max_train_samples=5000, max_eval_samples=1000,
        max_model_params="5M", max_batch_size=64, max_runtime_minutes=15,
        gpu_required=True, num_gpus=1,
        extra_constraints="Use 1 GPU. Full evaluation metrics. Save checkpoints.",
    ),
    ScaleStage(
        name="medium",
        description="Medium-scale — tune hyperparameters, run ablations.",
        run_local=False,
        max_epochs=50, max_train_samples=50000, max_eval_samples=10000,
        max_model_params="50M", max_batch_size=128, max_runtime_minutes=60,
        gpu_required=True, num_gpus=1,
        extra_constraints="Hyperparameter sweep (≥3 configs). Ablation study. Compare baselines.",
    ),
    ScaleStage(
        name="full",
        description="Full-scale — production-quality results for the paper.",
        run_local=False,
        max_epochs=100, max_train_samples=0, max_eval_samples=0,
        max_model_params="500M", max_batch_size=256, max_runtime_minutes=240,
        gpu_required=True, num_gpus=1,
        extra_constraints="Full dataset. 3–5 random seeds. Full HP sweep. All baselines. Significance tests.",
    ),
]

# ─── System prompts ────────────────────────────────────────────────────────────

PROPOSER_SYSTEM = """You are a senior AI research scientist. Given a research idea, produce a detailed, actionable research proposal.

Your proposal MUST include ALL of the following sections:

## Title
A clear, descriptive paper title.

## Abstract
2-3 sentence summary of the proposed work.

## Motivation
Why this research matters. What gap does it fill? (3-5 sentences)

## Methodology
Step-by-step approach. Be extremely specific:
- Model architecture (exact layer types, dimensions, activation functions)
- Dataset (name, size, preprocessing — or synthetic data generation procedure)
- Training procedure (optimizer, learning rate, schedule, batch size, epochs)
- Evaluation metrics (exact formulas or library functions)
- Baselines to compare against

## Expected Outcomes
What results you anticipate, including rough numeric targets.

## Computational Requirements
Estimated GPU hours, memory, storage.

## Progressive Scaling Plan
How this experiment should be scaled:
1. Pilot (CPU, ~2 min): what to verify
2. Small (1 GPU, ~15 min): what to validate
3. Medium (1 GPU, ~1 hr): what to measure
4. Full (1+ GPU, ~4 hr): final results and ablations

CRITICAL: Every detail must be concrete enough for an engineer to implement directly."""

REVIEWER_SYSTEM = """You are a rigorous AI research reviewer (NeurIPS/ICML caliber). Given a research proposal, provide a thorough review.

Your review MUST include:

## Summary
2-3 sentence summary.

## Strengths
3-5 specific strengths.

## Weaknesses
3-5 specific weaknesses or risks.

## Feasibility Assessment
Score 1-10 with justification.

## Scaling Concerns
- Is the pilot run sufficient to validate the approach?
- Are scale-up steps reasonable?
- Scaling bottlenecks (data loading, memory, communication)?

## Mandatory Revisions
Numbered list of changes the engineer MUST make.

## Optional Suggestions
Additional improvements.

Be constructive — the goal is to make the project succeed."""

ENGINEER_SYSTEM = """You are a senior ML engineer. Given a research proposal, its review, and a SCALING STAGE specification, write a COMPLETE, SELF-CONTAINED, RUNNABLE Python script for that specific stage.

HARD REQUIREMENTS:
1. SINGLE .py file — all code in one file.
2. Dependencies: torch, numpy, and Python stdlib ONLY. No sklearn, transformers, datasets, matplotlib, pandas, scipy unless the stage explicitly allows.
3. MUST accept CLI args: --epochs, --batch-size, --lr, --seed, --output-dir, --device (cuda/cpu/auto).
4. Auto-detect GPU: use torch.cuda.is_available().
5. For multi-GPU: use torch.nn.DataParallel or DistributedDataParallel as needed.
6. MUST save results to `results.json` in --output-dir.
7. MUST print structured progress to stdout.
8. Proper error handling, seed setting, reproducibility (torch.manual_seed, torch.backends.cudnn.deterministic).
9. If real datasets unavailable, generate synthetic data matching their properties.
10. Incorporate reviewer's mandatory revisions.
11. RESPECT the stage constraints (max epochs, samples, model size, runtime).
12. If previous stage results are provided, use them to set better hyperparameters.

OUTPUT: Return ONLY a Python code block.

```python
# complete code
```"""

DEBUGGER_SYSTEM = """You are an expert Python/PyTorch debugger. Given code and error output, fix the code.

RULES:
- Root cause each error, apply minimal targeted fixes
- Comment `# FIX: <explanation>` near each change
- Never add new pip dependencies
- CUDA OOM: reduce batch size, add gradient accumulation, reduce model, add torch.cuda.empty_cache()
- CUDA device errors: ensure all tensors on same device
- Shape mismatches: trace dimensions through model
- SSH / remote issues: add timeouts, retries, error messages
- Preserve all functionality and results output

OUTPUT: ONLY the complete fixed code in a code block.

```python
# complete fixed code
```"""

SCALING_PLANNER_SYSTEM = """You are an ML scaling strategist. Given:
1. Research proposal
2. Peer review
3. Results from the PREVIOUS scaling stage (if any)
4. The NEXT stage specification

Decide how to proceed. Output:

## Previous Stage Assessment
- Did it succeed? Key findings? Red flags?

## Next Stage Plan
- Model size / architecture changes
- Data size changes
- Hyperparameter adjustments based on previous results
- New experiments to add (ablations, baselines, HP sweeps)
- What to keep the same

## Scaling Modifications
```json
{
    "model_changes": "...",
    "data_changes": "...",
    "training_changes": "...",
    "hp_from_previous": {"lr": 0.001, "batch_size": 64},
    "new_experiments": ["..."],
    "estimated_runtime_minutes": 30
}
```

## Decision
- **PROCEED**: results promising, scale up
- **REVISE**: methodology needs changes first (specify what)
- **STOP**: fundamental issues make scaling pointless (explain why)

Be data-driven. Reference specific numbers."""

ANALYST_SYSTEM = """You are a research data analyst. Given code, execution output, and results.json from one or more scaling stages, produce a structured analysis.

## Experiment Overview
What was run at each stage.

## Per-Stage Results
For each stage:
- Configuration (model size, data size, epochs, etc.)
- All metrics in a table
- Training dynamics
- Runtime and resource usage

## Cross-Stage Comparison
| Metric | Pilot | Small | Medium | Full |
|--------|-------|-------|--------|------|
| ...    |       |       |        |      |

## Scaling Analysis
- Performance vs. data size
- Performance vs. model size
- Efficiency tradeoffs

## Key Findings
Top 3-5 findings with numbers.

## Limitations & Next Steps

Be precise. Only report what the data shows."""

WRITER_SYSTEM = r"""You are a skilled scientific writer. Given all materials (proposal, review, multi-stage results, analysis, and available figures), write a COMPLETE research paper in LaTeX using the NeurIPS style.

OUTPUT REQUIREMENTS:
- Output ONLY valid LaTeX source code. Do NOT wrap in markdown code fences.
- Use \documentclass{article} with \usepackage{neurips_2024}
- Include these packages: amsmath, amssymb, graphicx, booktabs, hyperref
- For any provided figures, use \begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/FILENAME}\caption{...}\label{LABEL}\end{figure}
- Reference figures with \ref{LABEL} in the text
- Use booktabs tables (\toprule, \midrule, \bottomrule)
- Use \bibliography{references} at the end (even if empty)

PAPER STRUCTURE:
\begin{document}
\maketitle
\begin{abstract} ... \end{abstract}
\section{Introduction}
\section{Related Work}
\section{Methodology}
\subsection{Problem Formulation}
\subsection{Model Architecture}
\subsection{Training Procedure}
\section{Experimental Setup}
\subsection{Dataset}
\subsection{Progressive Scaling Strategy}
\subsection{Baselines and Metrics}
\section{Results}
\subsection{Main Results}
\subsection{Scaling Analysis}
\subsection{Ablations}
\section{Discussion}
\section{Conclusion}
\end{document}

Formal academic style. Every claim backed by data. Include all provided figures in appropriate sections."""
