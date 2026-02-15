#!/usr/bin/env python3
"""
AI Scientist — CLI Entry Point (Progressive Scaling Edition)
════════════════════════════════════════════════════════════

Usage:

  # Local-only (pilot stage on CPU):
  python main.py --idea "Can MLPs learn modular addition?" --stages pilot

  # With a Lambda GPU:
  python main.py \\
      --idea "Does curriculum learning help transformers generalize?" \\
      --gpu-host 129.146.xx.xx \\
      --gpu-key ~/.ssh/lambda_key \\
      --gpu-provider lambda \\
      --stages pilot,small,medium

  # With a RunPod instance:
  python main.py \\
      --idea "Grokking in small networks" \\
      --gpu-host ssh.runpod.io \\
      --gpu-port 22345 \\
      --gpu-user root \\
      --gpu-key ~/.ssh/runpod_key \\
      --gpu-provider runpod \\
      --gpu-type A100 \\
      --stages pilot,small,medium,full

  # Full auto (all 4 stages):
  python main.py \\
      --idea "Your idea" \\
      --gpu-host YOUR_HOST \\
      --gpu-key ~/.ssh/YOUR_KEY

Environment:
  ANTHROPIC_API_KEY  — required
"""

import argparse
import sys
import os

from config import GPUConfig, ScaleStage, DEFAULT_STAGES, PROVIDER_PRESETS
from pipeline import Pipeline


def parse_stages(stage_str: str) -> list[ScaleStage]:
    """Parse comma-separated stage names into ScaleStage objects."""
    if not stage_str or stage_str.lower() == "all":
        return DEFAULT_STAGES

    names = [s.strip().lower() for s in stage_str.split(",")]
    stage_map = {s.name: s for s in DEFAULT_STAGES}
    result = []
    for name in names:
        if name in stage_map:
            result.append(stage_map[name])
        else:
            valid = ", ".join(stage_map.keys())
            print(f"ERROR: Unknown stage '{name}'. Valid stages: {valid}")
            sys.exit(1)
    return result


def build_gpu_config(args) -> GPUConfig | None:
    """Build GPUConfig from CLI args + provider presets."""
    if not args.gpu_host:
        return None

    # Start with provider preset
    preset = PROVIDER_PRESETS.get(args.gpu_provider, {})

    return GPUConfig(
        provider=args.gpu_provider,
        host=args.gpu_host,
        port=args.gpu_port,
        user=args.gpu_user or preset.get("user", "ubuntu"),
        key_path=args.gpu_key or "",
        password=args.gpu_password or "",
        remote_work_dir=args.gpu_work_dir or preset.get("remote_work_dir", "/home/ubuntu/ai_scientist"),
        python_bin=args.gpu_python or "python3",
        conda_env=args.gpu_conda_env or "",
        venv_path=args.gpu_venv or "",
        gpu_count=args.gpu_count,
        gpu_type=args.gpu_type,
        setup_commands=args.gpu_setup_cmd or [],
        pip_packages=["torch", "numpy"],
    )


def main():
    p = argparse.ArgumentParser(
        description="AI Scientist: Multi-agent research pipeline with progressive GPU scaling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Core ───────────────────────────────────────────────────────────────
    p.add_argument("--idea", "-i", type=str, default=None,
                   help="Research idea (prompts interactively if omitted)")
    p.add_argument("--output-dir", "-o", type=str, default="outputs",
                   help="Output directory (default: outputs/)")
    p.add_argument("--max-debug-attempts", "-d", type=int, default=5,
                   help="Max debug attempts per stage (default: 5)")
    p.add_argument("--api-key", "-k", type=str, default=None,
                   help="Anthropic API key (default: ANTHROPIC_API_KEY env var)")

    # ── Scaling ────────────────────────────────────────────────────────────
    p.add_argument("--stages", type=str, default="all",
                   help="Comma-separated stages to run: pilot,small,medium,full or 'all' (default: all)")

    # ── GPU Connection ─────────────────────────────────────────────────────
    gpu = p.add_argument_group("GPU Configuration")
    gpu.add_argument("--gpu-host", type=str, default="",
                     help="GPU instance hostname/IP (required for GPU stages)")
    gpu.add_argument("--gpu-port", type=int, default=22,
                     help="SSH port (default: 22)")
    gpu.add_argument("--gpu-user", type=str, default="",
                     help="SSH username (default: from provider preset)")
    gpu.add_argument("--gpu-key", type=str, default="",
                     help="Path to SSH private key")
    gpu.add_argument("--gpu-password", type=str, default="",
                     help="SSH password (if not using key)")
    gpu.add_argument("--gpu-provider", type=str, default="generic",
                     choices=["generic", "lambda", "lightning", "runpod", "vast"],
                     help="GPU provider for presets (default: generic)")
    gpu.add_argument("--gpu-type", type=str, default="",
                     help="GPU type for logging, e.g. A100, H100")
    gpu.add_argument("--gpu-count", type=int, default=1,
                     help="Number of GPUs (default: 1)")
    gpu.add_argument("--gpu-work-dir", type=str, default="",
                     help="Remote working directory")
    gpu.add_argument("--gpu-python", type=str, default="python3",
                     help="Python binary on remote (default: python3)")
    gpu.add_argument("--gpu-conda-env", type=str, default="",
                     help="Conda env to activate on remote")
    gpu.add_argument("--gpu-venv", type=str, default="",
                     help="Virtualenv path to activate on remote")
    gpu.add_argument("--gpu-setup-cmd", type=str, action="append",
                     help="Extra setup command to run on remote (can repeat)")

    args = p.parse_args()

    # ── Validate ───────────────────────────────────────────────────────────
    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: No API key. Set ANTHROPIC_API_KEY or pass --api-key")
        sys.exit(1)

    # ── Get idea ───────────────────────────────────────────────────────────
    idea = args.idea
    if not idea:
        print("╔══════════════════════════════════════════════════════════════╗")
        print("║       AI SCIENTIST — Progressive Scaling Pipeline           ║")
        print("╚══════════════════════════════════════════════════════════════╝")
        print("\nEnter your research idea (press Enter twice to submit):\n")
        lines = []
        while True:
            try:
                line = input()
                if line == "" and lines and lines[-1] == "":
                    break
                lines.append(line)
            except EOFError:
                break
        idea = "\n".join(lines).strip()
        if not idea:
            print("No idea provided. Exiting.")
            sys.exit(0)

    # ── Build configs ──────────────────────────────────────────────────────
    stages = parse_stages(args.stages)
    gpu_config = build_gpu_config(args)

    # ── Print summary ──────────────────────────────────────────────────────
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║       AI SCIENTIST — Starting Pipeline                      ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Stages: {', '.join(s.name for s in stages):<50}║")
    if gpu_config and gpu_config.host:
        print(f"║  GPU: {gpu_config.provider} @ {gpu_config.host}:{gpu_config.port:<24}║")
        if gpu_config.gpu_type:
            print(f"║  GPU type: {gpu_config.gpu_type:<48}║")
    else:
        print(f"║  GPU: none (local execution only){' ' * 26}║")
    print(f"║  Output: {args.output_dir:<50}║")
    print(f"║  Max debug attempts: {args.max_debug_attempts:<38}║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()

    # ── Run ────────────────────────────────────────────────────────────────
    pipeline = Pipeline(
        idea=idea,
        api_key=api_key,
        gpu_config=gpu_config,
        stages=stages,
        output_dir=args.output_dir,
        max_debug_attempts=args.max_debug_attempts,
    )

    state = pipeline.run()

    # ── Report ─────────────────────────────────────────────────────────────
    if state.status == "success":
        print(f"\nAll artifacts saved to: {args.output_dir}/")
        print("\nKey files:")
        print(f"  {args.output_dir}/01_proposal.md")
        print(f"  {args.output_dir}/02_review.md")
        for stage in stages:
            print(f"  {args.output_dir}/stage_{stage.name}/code.py")
            print(f"  {args.output_dir}/stage_{stage.name}/results.json")
        print(f"  {args.output_dir}/05_analysis.md")
        print(f"  {args.output_dir}/figures/  (auto-generated plots)")
        print(f"  {args.output_dir}/07_paper.tex")
        print(f"  {args.output_dir}/07_paper.pdf  (if pdflatex available)")
    else:
        print(f"\nPipeline failed: {state.error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
